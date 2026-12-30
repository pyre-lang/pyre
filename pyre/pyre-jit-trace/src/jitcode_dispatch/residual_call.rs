//! Residual-call dispatch: the tracer path for a callee that cannot be
//! folded or inlined and must be recorded as a residual `CALL_*` operation.
//!
//! **Parity:** trace-side counterpart of `pyjitpl.py`'s
//! `opimpl_residual_call_*`; the executor fast paths call into
//! `majit-metainterp/executor.rs` (`executor.py`). PyPy keeps these opimpls
//! inside `pyjitpl.py`'s `MIFrame`; the split into this file is pyre-local
//! navigability, not a PyPy file boundary.
//!
//! Relocated verbatim from `jitcode_dispatch/mod.rs`. Covers the per-shape
//! dispatchers (`dispatch_residual_call_{iRd,iIRd,iIRFd}_kind`), the
//! executor (`try_execute_residual_call_via_executor_inner`) and the
//! post-call record (`record_ordinary_residual_after_execute`), opcode
//! selection and arg binding, the pre-call vable/vref sync, result
//! writeback, and the residual-call body classification helpers. The
//! `residual_call_*` opname arms themselves stay in `handle` (mod.rs) and
//! call into these.

use super::symbolic_fold::try_fold_registered_symbolic_residual;
use super::{InlineParentBlackhole, InlineParentFrame, *};
use pyre_interpreter::{locals_w, locals_w_mut};

/// [`pyre_interpreter::jit_trace_fnaddr_rows`] ordered by address.
static PUBLISHED_PATHS_BY_FNADDR: std::sync::LazyLock<Box<[(i64, &'static str)]>> =
    std::sync::LazyLock::new(|| {
        let mut rows: Box<[(i64, &'static str)]> = pyre_interpreter::jit_trace_fnaddr_rows()
            .iter()
            .map(|&(path, addr)| (addr, path))
            .collect();
        rows.sort_unstable_by_key(|row| row.0);
        rows
    });

/// The published fnaddrs with a registered path that matches the predicate.
/// Membership tests the paths of the queried address, so no class walks the
/// whole registry.
struct FnaddrClass(fn(&str) -> bool);

impl FnaddrClass {
    fn contains(&self, fnaddr: &i64) -> bool {
        let rows = &*PUBLISHED_PATHS_BY_FNADDR;
        let first = rows.partition_point(|row| row.0 < *fnaddr);
        rows[first..]
            .iter()
            .take_while(|row| row.0 == *fnaddr)
            .any(|row| (self.0)(row.1))
    }
}

/// Address a walker fold compares a residual's funcbox against.
///
/// The JitCode constant is patched from `jit_trace_fnaddrs` (`fnaddr_for_target`
/// / `direct_funcptr_value`, then `patch_constants_i_fnaddrs`), so the match
/// must use [`crate::runtime_fnaddr_patch::runtime_fnaddr_by_path`] rather than
/// a second `fn as usize`: wasm32 table slots are not stable across cast sites.
///
/// `None` on every path falls back to `raw` so an unpublished name cannot
/// silently disable the fold on native, where the two casts agree. An
/// unpublished path is a unit-test failure, not a production decline.
fn walker_published_fnaddr(paths: &[&'static str], raw: i64) -> i64 {
    paths
        .iter()
        .copied()
        .find_map(crate::runtime_fnaddr_patch::runtime_fnaddr_by_path)
        .unwrap_or(raw)
}

static TAKE_LAST_EXEC_CTX_FNADDR: std::sync::LazyLock<i64> = std::sync::LazyLock::new(|| {
    walker_published_fnaddr(
        &["pyre_interpreter::call::take_last_exec_ctx"],
        pyre_interpreter::residual_word_addr!(fn 0, pyre_interpreter::call::take_last_exec_ctx)
            as i64,
    )
});

/// `_pure_issubtype` / `w_type_issubtype` (`typeobject.py`). Pure MRO
/// membership; a rewind repeats the same test.
static W_TYPE_ISSUBTYPE_FNADDRS: FnaddrClass =
    FnaddrClass(|name| name.ends_with("::w_type_issubtype") || name.contains("pure_issubtype"));

pub(crate) fn is_pure_mro_issubtype_residual(fnaddr: i64) -> bool {
    W_TYPE_ISSUBTYPE_FNADDRS.contains(&fnaddr)
}

/// Residuals whose registered path names a `bigint` helper: their Ref slots
/// carry `*mut BigInt` payloads, not `PyObject`s.
static BIGINT_FNADDRS: FnaddrClass = FnaddrClass(|name| name.contains("bigint"));

/// The eval-loop `BINARY_OP` helper, which can arrive with
/// `RuntimeHelperKind::None` and so is identified by address.
static BINARY_VALUE_FROM_TAG_FNADDRS: FnaddrClass =
    FnaddrClass(|name| name.ends_with("binary_value_from_tag"));

/// The eval-loop `COMPARE_OP` helper, identified the same way.
static COMPARE_VALUE_FROM_TAG_FNADDRS: FnaddrClass =
    FnaddrClass(|name| name.ends_with("compare_value_from_tag"));

/// `space.newutf8` / `w_str_from_storage_and_length`, identified by path.
static NEWUTF8_FNADDRS: FnaddrClass =
    FnaddrClass(|name| name.ends_with("w_str_from_storage_and_length"));

/// Residuals that only materialise a `PyError` into a `W_BaseException` (or
/// the reverse).
///
/// The fused `pyerror_*_to_exc_object` constructors stay `dont_look_inside`
/// (`rlib/jit.py dont_look_inside`) so their allocation body stays out of
/// every raising JitCode. `pyerror_to_exc_object` / `pyerror_from_exc_object`
/// are looked inside for the un-normalized carrier
/// (`error.py OperationError.setup` with `_w_value is None`); a same-trace
/// raise→catch records `new_with_vtable` + setfield and virtualize DCE's
/// both objects. When a conversion still residualises (the materialise
/// arm, or a fused ctor), the conversion writes only the exception object
/// being built; a rewind discards that object, and rebuilding it is the
/// same raise path. Classifying the residual as
/// `ExtraEffect::RandomEffects` (the default for an un-lowered graph)
/// would refuse the descent the residual exists to keep.
static EXC_MATERIALIZE_FNADDRS: FnaddrClass = FnaddrClass(is_rewindable_exc_materialize_path);

/// Whether a published residual path names a `PyError` materialisation.
pub(crate) fn is_rewindable_exc_materialize_path(path: &str) -> bool {
    let leaf = path.rsplit("::").next().unwrap_or(path);
    let leaf = leaf.strip_prefix("__majit_call_target_").unwrap_or(leaf);
    leaf == "pyerror_from_exc_object"
        || (leaf.starts_with("pyerror_") && leaf.ends_with("_to_exc_object"))
}

/// Whether `fnaddr` is a `PyError` materialisation residual.
pub(crate) fn is_rewindable_exc_materialize_residual(fnaddr: i64) -> bool {
    EXC_MATERIALIZE_FNADDRS.contains(&fnaddr)
}

/// Void `list_write_barrier` only. [`is_list_write_barrier`] also matches
/// `prepare_list_ref_store` / `current_gc_ref`, which return the list or
/// value and must not be recorded as void `CondCallGcWb`.
static VOID_LIST_WRITE_BARRIER_FNADDRS: FnaddrClass = FnaddrClass(|name| {
    name.ends_with("::listobject::list_write_barrier") || name == "pyre_object::list_write_barrier"
});

/// Object-strategy in-place store: write-barrier plus the relocated value.
static PREPARE_LIST_REF_STORE_FNADDRS: FnaddrClass = FnaddrClass(|name| {
    name.ends_with("::listobject::prepare_list_ref_store")
        || name == "pyre_object::prepare_list_ref_store"
});

/// Post-safepoint reload residual. Identity after `CondCallGcWb`.
static CURRENT_GC_REF_FNADDRS: FnaddrClass = FnaddrClass(|name| {
    name.ends_with("::listobject::current_gc_ref") || name == "pyre_object::current_gc_ref"
});

/// `frame_locals_proxy::proxy_list_append`, identified by leaf. The slot
/// scan records this wrapper; the append descent substitutes
/// `w_list_append_inner` when the address matches.
static PROXY_LIST_APPEND_FNADDRS: FnaddrClass = FnaddrClass(|name| {
    name.rsplit("::").next().is_some_and(|leaf| {
        let leaf = leaf.strip_prefix("__majit_call_target_").unwrap_or(leaf);
        leaf == "proxy_list_append"
    })
});

pub(crate) fn is_proxy_list_append_residual<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    funcptr: OpRef,
) -> bool {
    residual_funcptr_addr(ctx, funcptr)
        .is_some_and(|addr| PROXY_LIST_APPEND_FNADDRS.contains(&(addr as i64)))
}

fn residual_funcptr_addr<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    funcptr: OpRef,
) -> Option<usize> {
    ctx.trace_ctx.box_value(funcptr).and_then(|v| match v {
        majit_ir::Value::Int(n) => Some(n as usize),
        _ => None,
    })
}

/// `record_list_write_barrier_residual` may emit `GetfieldGc` while it
/// decides the rewrite, and those reads consult the heapcache. Invalidate
/// only after that record when the funcptr is one of the three rewrite
/// targets; every other residual invalidates first
/// (`_record_helper_varargs`).
fn list_wb_records_before_invalidate<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    funcptr: OpRef,
) -> bool {
    let Some(addr) = residual_funcptr_addr(ctx, funcptr) else {
        return false;
    };
    let addr_i = addr as i64;
    VOID_LIST_WRITE_BARRIER_FNADDRS.contains(&addr_i)
        || PREPARE_LIST_REF_STORE_FNADDRS.contains(&addr_i)
        || CURRENT_GC_REF_FNADDRS.contains(&addr_i)
}

/// `rewrite.py` `gen_write_barrier` on the list (`SETFIELD_GC` of that
/// pointer). A void `list_write_barrier` has no following store, so the
/// Object arm also needs the array half (`handle_write_barrier_setarrayitem`
/// / `gen_write_barrier_array`): `list_object_custom_trace` forwards a
/// young block and does not re-scan an already-old one.
/// `gen_write_barrier_array` falls back to `gen_write_barrier` when the
/// length is small or the index is absent — this residual has no index,
/// so `CondCallGcWb` on the array.
///
/// Emit the array half only on the Object arm. `list_write_barrier_impl`
/// Phase L2 barriers `list_gc_ref_items_block` (`items` of an Object, Ascii
/// or Bytes list) when the block is non-null and GC-owned. An Empty list has
/// no block, and the block of an Integer or Float list holds no references.
/// `assembler.py` `_write_barrier_fastpath` does `TEST8` at
/// `base + jit_wb_if_flag_byteofs` with no null check (aarch64
/// `emit_write_barrier_fastpath_for_base` `LDRB` the same), so a
/// Getfield of `items` that is not on the Object arm must not be barred.
fn record_list_and_items_cond_call_gc_wb<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    list_op: OpRef,
    barrier_items_if_object: bool,
) -> OpRef {
    let wb = ctx.trace_ctx.record_op(OpCode::CondCallGcWb, &[list_op]);
    if !barrier_items_if_object {
        return wb;
    }
    if !list_strategy_is_object(ctx, list_op) {
        return wb;
    }
    let items = crate::state::opimpl_getfield_gc_r(
        ctx.trace_ctx,
        list_op,
        crate::descr::list_items_descr(),
    );
    ctx.trace_ctx.record_op(OpCode::CondCallGcWb, &[items]);
    wb
}

/// True when this residual is on the Object arm: a proven `ConstInt`
/// (`rewrite.rs` `is_null_constant` / `history.py` ConstInt) equal to
/// `ListStrategy::Object`, or the same Int the strategy Getfield holds
/// after the match guard this arm already recorded. That guard is the
/// compiled loop's strategy, so the Object `items` block stays
/// allocated; it is not the tracing-time `box_value` of `list.items`.
fn list_strategy_is_object<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    list_op: OpRef,
) -> bool {
    let strategy = crate::state::opimpl_getfield_gc_i(
        ctx.trace_ctx,
        list_op,
        crate::descr::list_strategy_descr(),
    );
    let object = pyre_object::listobject::ListStrategy::Object as i64;
    match ctx.trace_ctx.const_typed_value(strategy) {
        Some(majit_ir::Value::Int(n)) => n == object,
        _ => match ctx.trace_ctx.box_value(strategy) {
            Some(majit_ir::Value::Int(n)) => n == object,
            _ => false,
        },
    }
}

/// Record the list write-barrier residual as `rewrite.py gen_write_barrier`
/// would: `CondCallGcWb` on the list, not a `CallN`/`CallR` every append.
/// A void Object `list_write_barrier` also bars the items array (Phase L2).
/// `prepare_list_ref_store` is always followed by `ll_setitem_fast`
/// (`rlist.py`), which is `setarrayitem_gc`; `rewrite.py`
/// `handle_write_barrier_setarrayitem` / `gen_write_barrier_array` emit
/// `COND_CALL_GC_WB[_ARRAY]` on that store, so the residual is only the
/// list half.
///
/// `prepare_list_ref_store` still returns the value — only the barrier half
/// becomes `CondCallGcWb`. `current_gc_ref` after that barrier is identity
/// (`CondCallGcWb` is a header-flag check, not a moving collection). After a
/// real collecting residual the reload stays a `Call*`.
///
/// Returns `(recorded, rewrote)`. `rewrote` skips `_record_helper_varargs`
/// heapcache invalidation (`COND_CALL_GC_WB` is not a call).
///
/// `value` is the already-computed result of a `CALL_MAY_FORCE`
/// (`direct_call_may_force` / `history.record_nospec`). Rewrite arms return
/// an existing box and ignore it; the executor stamps that box.
fn record_list_write_barrier_residual<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    funcptr: OpRef,
    allboxes: &[OpRef],
    call_opcode: OpCode,
    descr: DescrRef,
    value: Option<Value>,
) -> (OpRef, bool) {
    let Some(addr) = residual_funcptr_addr(ctx, funcptr) else {
        return (
            ctx.trace_ctx
                .record_op_with_descr_value(call_opcode, allboxes, descr, value),
            false,
        );
    };
    let addr_i = addr as i64;
    if VOID_LIST_WRITE_BARRIER_FNADDRS.contains(&addr_i) {
        let list_op = *allboxes.get(1).unwrap_or(&allboxes[0]);
        // Phase L2 of `list_write_barrier_impl` barriers Object `items` and
        // also the Ascii/Bytes `GcArray(GCREF)` block. Folding to
        // `CondCallGcWb` on the list (plus Object `items`) drops that
        // array half for Ascii/Bytes: `list_object_custom_trace` forwards
        // the block pointer and does not re-scan an already-old one.
        // `assembler.py` `_write_barrier_fastpath` TESTs the header with
        // no null check, and empty Ascii/Bytes keep a null block, so
        // those arms cannot grow a `Getfield` + `CondCallGcWb`. Keep the
        // residual Call: the helper is `is_list_write_barrier` (not a
        // body effect) and runs Phase L2, including the null check.
        if list_strategy_is_object(ctx, list_op) {
            return (
                record_list_and_items_cond_call_gc_wb(ctx, list_op, true),
                true,
            );
        }
        return (
            ctx.trace_ctx
                .record_op_with_descr_value(call_opcode, allboxes, descr, value),
            false,
        );
    }
    if PREPARE_LIST_REF_STORE_FNADDRS.contains(&addr_i) {
        let list_op = *allboxes.get(1).unwrap_or(&allboxes[0]);
        // `rlist.py ll_setitem_fast` follows; rewrite
        // `handle_write_barrier_setarrayitem` owns the array half.
        let _wb = ctx.trace_ctx.record_op(OpCode::CondCallGcWb, &[list_op]);
        // Executor stamps the (possibly relocated) value onto this box.
        let value_op = *allboxes.get(2).unwrap_or(&allboxes[0]);
        return (value_op, true);
    }
    if CURRENT_GC_REF_FNADDRS.contains(&addr_i) && last_non_guard_is_cond_call_gc_wb(ctx) {
        let obj_op = *allboxes.get(1).unwrap_or(&allboxes[0]);
        return (obj_op, true);
    }
    (
        ctx.trace_ctx
            .record_op_with_descr_value(call_opcode, allboxes, descr, value),
        false,
    )
}

/// `CondCallGcWb` cannot raise, but the residual it replaced may have been
/// classified `can_raise` and already grown a `GuardNoException`. Skip those
/// when deciding whether the preceding barrier was a moving safepoint.
fn last_non_guard_is_cond_call_gc_wb<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) -> bool {
    // Byte-mode `ops()` is empty until materialize. Opcode lives on
    // `FrontendSlot` (`history.py AbstractResOp.getopnum`). Walk the
    // recorded-op sequence `opcode_at` indexes; `num_ops()` is
    // `History.length` and counts dead failarg holes.
    let n = ctx.trace_ctx.opcode_at_len();
    for i in (0..n).rev() {
        let Some(opcode) = ctx.trace_ctx.opcode_at(i) else {
            continue;
        };
        match opcode {
            OpCode::GuardNoException | OpCode::GuardNotForced | OpCode::GuardException => {
                continue;
            }
            OpCode::CondCallGcWb => return true,
            _ => return false,
        }
    }
    false
}

thread_local! {
    static ACTIVE_FRAME_ESCAPE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// Classification of the most recent matched escape, read at the force
    /// site to attribute the token clear (and hence the abort) to the portal
    /// or the published-callee disjunct.
    static LAST_ESCAPE_WAS_CALLEE_ONLY: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// The concrete frame a residual forced that the escape flush did NOT
    /// write: an inline callee published on the execution context, matched by
    /// [`flush_active_frame_escape`]'s second disjunct while the flush stays
    /// keyed on the traced virtualizable (the portal frame).
    ///
    /// `virtualizable.py write_boxes` writes the array of the virtualizable it
    /// forces, with no way to decline.  pyre forces here on behalf of a frame
    /// that is NOT the traced virtualizable, so nothing writes that frame's
    /// `locals_cells_stack_w`, and every value the compiled trace was holding
    /// in a register for it stays absent.  A blackhole level resumed on such a
    /// frame reads those slots as Python NULL.
    ///
    /// Nested `compile_and_run_once` parks this with the outer walk
    /// (`park_walk_tls` / `ParkedWalkTls`); `warmstate.py bound_reached`
    /// starts each attempt as a fresh MetaInterp, so the inner
    /// `reset_unflushed_escaped_callee` must not drop the outer record.
    pub(crate) static UNFLUSHED_ESCAPED_CALLEE: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Pre-force frame snapshot so a legacy replay can put the live frame
    /// back.  `virtualizable.py force_now` on TOKEN_TRACING_RESCALL writes
    /// nothing, so this capture is identity for the stack and scalars; it
    /// still arms [`LiveLastInstrGuard`] to keep the executing `last_instr`
    /// after the residual, and the walk-end epilogue restores it only on the
    /// replay leg (`mark_escape_flush_undo_pending`).
    ///
    /// Nested `compile_and_run_once` parks the armed capture on
    /// `ParkedWalkTls`; the inner walk's `discard_escape_flush_undo` then
    /// starts from an empty slot.
    pub(crate) static ESCAPE_FLUSH_UNDO: std::cell::RefCell<Option<EscapeFlushUndo>> =
        const { std::cell::RefCell::new(None) };
    /// Set when the force arm withdrew its commit: the pre-flush frame has to
    /// come back, but only on the legacy-replay leg (see
    /// `mark_escape_flush_undo_pending`).  Parked with the capture above.
    pub(crate) static ESCAPE_FLUSH_UNDO_PENDING: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Force-time image of the single live tracing frame.  The
    /// color-indexed concrete banks cease to exist when dispatch unwinds, so
    /// the MIFrame must be assembled beside `tracing_after_residual_call` and
    /// carried to the walk-end VableEscaped leg.
    static FBW_SINGLE_FRAME_BLACKHOLE: std::cell::RefCell<Option<LatchedSingleFrameBlackhole>> =
        const { std::cell::RefCell::new(None) };
    /// Force-time image of the paused caller chain plus the live innermost
    /// tracing frame.  Like the single-frame latch, this outlives the walk
    /// contexts whose concrete banks supplied it.
    static FBW_MULTI_FRAME_BLACKHOLE: std::cell::RefCell<Option<LatchedMultiFrameBlackhole>> =
        const { std::cell::RefCell::new(None) };
}

/// The concrete red frame owned by the current inlined MIFrame.
///
/// RPython carries this identity directly on every `MIFrame`; pyre's walker
/// brackets the corresponding per-thread execution state with
/// [`InlineConcreteFrameGuard`].  Vable writes use this accessor to keep that
/// frame's own heap image coherent for a later multi-frame blackhole handoff.
///
/// Read back out of the guard's root rather than from a raw copy: the value
/// is compared for identity against the concrete bank's own `Value::Ref`,
/// which the collector forwards, so a relocated frame would make the two
/// disagree and silently drop the mirror write.
pub(crate) fn current_inline_concrete_frame() -> usize {
    INLINE_CONCRETE_FRAME.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(0, |owner_root| owner_root.get().0)
    })
}

/// Concrete executing Python pc from the portal virtualizable's `last_instr`
/// static. `pyopcode.py dispatch_bytecode` writes
/// `self.last_instr = intmask(next_instr)` before every opcode;
/// `pyjitpl.py _opimpl_setfield_vable` records that store into
/// `virtualizable_boxes`.
pub(crate) fn portal_vable_last_instr_py_pc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Option<u32> {
    let op = ctx
        .trace_ctx
        .virtualizable_box_at(crate::virtualizable_spec::LAST_INSTR_VABLE_FIELD_INDEX)?;
    match ctx.trace_ctx.concrete_of_opref(op) {
        Some(majit_ir::Value::Int(v)) if (0..=i64::from(u32::MAX)).contains(&v) => Some(v as u32),
        _ => None,
    }
}

pub(crate) struct EscapeFlushUndo {
    pub(crate) frame: usize,
    /// Owner-root for `frame`. A minor collection forwards the nursery
    /// object and then poisons the old address, so a later
    /// `gc_current_object_address` on the captured word cannot find it.
    /// [`Self::current_frame`] re-reads the slot the collector updates.
    pub(crate) frame_root: Option<majit_gc::shadow_stack::OwnerRootGuard>,
    pub(crate) last_instr: isize,
    pub(crate) valuestackdepth: usize,
    pub(crate) slots: Vec<pyre_object::PyObjectRef>,
    /// The region as the flush left it.  The restore compares against this to
    /// tell a slot the flush wrote from one the residual's user Python wrote
    /// after the capture; empty means no flush image was recorded, and the
    /// restore then puts every captured slot back as it always did.
    pub(crate) flush_image: Vec<pyre_object::PyObjectRef>,
}

impl EscapeFlushUndo {
    /// Address of the frame now. The captured word stays the identity the
    /// guards compare; dereferences go through the root.
    fn current_frame(&self) -> usize {
        self.frame_root
            .as_ref()
            .map(|root| root.get().0)
            .unwrap_or(self.frame)
    }
}

#[track_caller]
pub(crate) fn owner_root_if_gc(addr: usize) -> Option<majit_gc::shadow_stack::OwnerRootGuard> {
    if addr == 0 || !majit_gc::gc_owns_object(addr) {
        return None;
    }
    Some(majit_gc::shadow_stack::OwnerRootGuard::new(
        majit_ir::GcRef(addr),
    ))
}

/// `pin_argbox_ref_roots` / `framework.py` `push_roots` for residual
/// `execute_varargs` Ref arguments. Held across last_instr publish and the
/// callee itself. The i64 word is a `Copy` the collector does not see.
///
/// The vector is an extra area: a residual can itself publish or rewind the
/// translated shadow stack, so a native `RootScope` around the call would
/// truncate slots its caller still owns (`framework.py push_roots`).
struct ResidualArgPins {
    // Retire the area before its stable vector storage (field drop order).
    _area: majit_gc::shadow_stack::MutatorExtraAreaGuard,
    words: Box<Vec<std::cell::Cell<majit_ir::GcRef>>>,
    map: Vec<Option<usize>>,
}

unsafe fn walk_residual_arg_pins(data: *const (), visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    // The guard retains this boxed vector until after area retirement. Its
    // owner is quiescent while this mutator's extra areas are walked.
    let words = unsafe { &*data.cast::<Vec<std::cell::Cell<majit_ir::GcRef>>>() };
    for word in words {
        let mut root = word.get();
        visitor(&mut root);
        word.set(root);
    }
}

impl ResidualArgPins {
    fn capture(args: &[i64], is_ref: &[bool]) -> Self {
        let mut words = Vec::new();
        let mut map = Vec::with_capacity(args.len());
        for (&value, &is_ref) in args.iter().zip(is_ref) {
            if is_ref && value != 0 {
                // Publish every typed Ref before any ownership/forwarding
                // query. Unmanaged refs remain unchanged.
                map.push(Some(words.len()));
                words.push(std::cell::Cell::new(majit_ir::GcRef(value as usize)));
                continue;
            }
            map.push(None);
        }
        let words = Box::new(words);
        let area = unsafe {
            majit_gc::shadow_stack::MutatorExtraAreaGuard::new(
                walk_residual_arg_pins,
                std::ptr::from_ref(words.as_ref()).cast(),
                "residual_args",
            )
        };
        Self {
            _area: area,
            words,
            map,
        }
    }

    fn refresh(&self, args: &mut [i64]) {
        for (slot, mapped) in args.iter_mut().zip(&self.map) {
            if let Some(index) = *mapped {
                *slot = self.words[index].get().0 as i64;
            }
        }
    }
}

/// A frame address a guard displaces from a walk-TLS publication cell and
/// writes back on drop.  The registered root area walks the cell, not the
/// guard, so while the residual runs the displaced address is held as an
/// owner root and read back from it: a collection inside the residual
/// forwards it in place, the way `executioncontext.py enter` keeps the
/// displaced `topframeref` in the GC field `frame.f_backref`.
struct DisplacedFrameAddr {
    addr: usize,
    root: Option<majit_gc::shadow_stack::OwnerRootGuard>,
}

impl DisplacedFrameAddr {
    fn new(addr: usize) -> Self {
        Self {
            addr,
            root: owner_root_if_gc(addr),
        }
    }

    fn get(&self) -> usize {
        self.root.as_ref().map_or(self.addr, |root| root.get().0)
    }
}

/// An object the tracer holds for the whole span of a walk.
///
/// A guard can fail inside a helper that has a `push_roots` bracket open. The
/// walk that resumes there closes that bracket, which cuts the root stack
/// back to where the helper opened it, below anything the tracer pushed after
/// the guard. An owner root has a slot of its own that no bracket close
/// reaches, the way a `MIFrame` field keeps its object alive without a
/// shadow-stack entry. An address outside the collector is returned as given.
pub(crate) struct WalkSpanRoot(DisplacedFrameAddr);

impl WalkSpanRoot {
    pub(crate) fn new(addr: usize) -> Self {
        Self(DisplacedFrameAddr::new(addr))
    }

    pub(crate) fn get(&self) -> usize {
        self.0.get()
    }
}

/// One [`owner_root_if_gc`] per `Ref` concrete, for a fold that carries an
/// operand list across the Trace-pool appends of its guards and sub-walk.
pub(crate) fn owner_roots_for_concretes(
    values: &[ConcreteValue],
) -> Vec<Option<majit_gc::shadow_stack::OwnerRootGuard>> {
    values
        .iter()
        .map(|value| match *value {
            ConcreteValue::Ref(obj) => owner_root_if_gc(obj as usize),
            _ => None,
        })
        .collect()
}

/// Rewrite each pinned `Ref` in `values` to the address its root tracks now.
pub(crate) fn refresh_pinned_concretes(
    values: &mut [ConcreteValue],
    pins: &[Option<majit_gc::shadow_stack::OwnerRootGuard>],
) {
    for (value, pin) in values.iter_mut().zip(pins) {
        if let Some(pin) = pin {
            *value = ConcreteValue::Ref(pin.get().0 as pyre_object::PyObjectRef);
        }
    }
}

/// [`owner_roots_for_concretes`] for a list the fold also rewrites: an entry
/// replaced since it was pinned keeps its replacement.
pub(crate) struct PinnedConcretes {
    pins: Vec<
        Option<(
            pyre_object::PyObjectRef,
            majit_gc::shadow_stack::OwnerRootGuard,
        )>,
    >,
}

impl PinnedConcretes {
    pub(crate) fn new(values: &[ConcreteValue]) -> Self {
        let pins = values
            .iter()
            .map(|value| match *value {
                ConcreteValue::Ref(obj) => owner_root_if_gc(obj as usize).map(|pin| (obj, pin)),
                _ => None,
            })
            .collect();
        Self { pins }
    }

    /// Rewrite each entry still holding its pinned object to the address the
    /// root tracks now.
    pub(crate) fn refresh(&mut self, values: &mut [ConcreteValue]) {
        for (value, pin) in values.iter_mut().zip(self.pins.iter_mut()) {
            let Some((seen, root)) = pin else {
                continue;
            };
            if !matches!(*value, ConcreteValue::Ref(obj) if obj == *seen) {
                continue;
            }
            let live = root.get().0 as pyre_object::PyObjectRef;
            *value = ConcreteValue::Ref(live);
            *seen = live;
        }
    }
}

/// The Ref concretes of one `MIFrame.setup_call`, rooted from the caller's
/// CALL until the callee frame is popped.
///
/// The argboxes are one list from `perform_call` to `setup_call`
/// (`pyjitpl.py`); each layer between the two passes this value on instead of
/// rooting a copy of its own.
pub(crate) struct PinnedRefArgs {
    values: Vec<ConcreteValue>,
    pins: PinnedConcretes,
}

impl PinnedRefArgs {
    pub(crate) fn new(values: &[ConcreteValue]) -> Self {
        Self {
            values: values.to_vec(),
            pins: PinnedConcretes::new(values),
        }
    }

    /// Re-read every entry after a point that can collect.
    pub(crate) fn refresh(&mut self) {
        self.pins.refresh(&mut self.values);
    }

    pub(crate) fn values(&self) -> &[ConcreteValue] {
        &self.values
    }
}

/// Owner-root for the walk's live frame across one residual.
///
/// The call collects. Afterwards the nursery word is poison, and
/// `gc_current_object_address` cannot recover the new address. Drop
/// publishes the forwarded word onto `live_vable_frame_addr` so the next
/// residual does not start from the abandoned address.
struct LiveFrameRoot<Sym: WalkSym> {
    root: Option<majit_gc::shadow_stack::OwnerRootGuard>,
    sym: *mut Sym,
}

impl<Sym: WalkSym> LiveFrameRoot<Sym> {
    fn current(&self, fallback: usize) -> usize {
        self.root
            .as_ref()
            .map(|root| root.get().0)
            .unwrap_or(fallback)
    }
}

impl<Sym: WalkSym> Drop for LiveFrameRoot<Sym> {
    fn drop(&mut self) {
        let Some(root) = self.root.as_ref() else {
            return;
        };
        let now = root.get().0;
        if now != 0 && !self.sym.is_null() {
            unsafe { (*self.sym).set_live_vable_frame_addr(now) };
        }
    }
}

/// The operand stack an abort image publishes, resolved from the
/// virtualizable's boxes at the latched jitcode pc.
///
/// `synchronize_virtualizable` (`pyjitpl.py`, `virtualizable.py`
/// `write_box_at`) writes `virtualizable_boxes` to the frame before
/// `run_blackhole_interp_to_cancel_tracing` → `convert_and_run_from_pyjitpl`
/// / `_copy_data_from_miframe` (`blackhole.py`). Slots the opcode already
/// popped are gone; nothing reconstructs the stack as of opcode entry.
/// Locals come from `write_back_outer_locals` of the same shadow.
pub(crate) struct MirrorStackImage {
    /// Python pc of the opcode the walk stopped inside. Diagnostic only;
    /// publish uses [`Self::last_instr`] from the virtualizable.
    pub(crate) py_pc: usize,
    pub(crate) slots: Vec<pyre_object::PyObjectRef>,
    /// The virtualizable's `valuestackdepth` (absolute) at the latch.  A walk
    /// that stops inside an opcode may already have run that opcode's
    /// `emit_popvalue_ref!`; the MIFrame resumes past it, so the frame must
    /// carry the popped depth, as `synchronize_virtualizable` leaves it after
    /// every `opimpl_setfield_vable`.
    pub(crate) valuestackdepth: Option<usize>,
    /// The virtualizable's `last_instr` at the latch: the opcode's own pc, or
    /// one of its cache words once it has advanced over them.  The walk stops
    /// inside the opcode after those stores and the MIFrame resumes past them,
    /// so a callee reading `f_lasti` must see them.
    pub(crate) last_instr: Option<isize>,
}

impl MirrorStackImage {
    pub(crate) fn capture_for(
        &self,
        live_frame: usize,
    ) -> Option<crate::state::CapturedFrameStack> {
        crate::state::capture_frame_stack_from_vable(
            live_frame,
            &self.slots,
            self.valuestackdepth?,
            self.last_instr?,
        )
    }
}

/// One FBW abort frame: jitcode/pc on the MIFrame, typed `setarg_*` words
/// on the banks. `_copy_data_from_miframe` (`blackhole.py`) reads
/// `box.getint()` / `getref_base()` / `getfloatstorage()`; these banks
/// are those raw words. A colour with a box but no recoverable concrete
/// refuses the image: an unstamped FrontendOp's `getint` is 0.
pub(crate) struct AbortHandoffFrame {
    pub(crate) miframe: majit_metainterp::MIFrame,
    pub(crate) banks: majit_metainterp::BlackholeAbortBanks,
}

fn mint_abort_handoff_miframe(
    jitcode: std::sync::Arc<majit_metainterp::jitcode::JitCode>,
    pc: usize,
) -> majit_metainterp::MIFrame {
    majit_metainterp::take_standalone_frame(jitcode, pc)
}

fn abort_handoff_from_minted(miframe: majit_metainterp::MIFrame) -> AbortHandoffFrame {
    let banks = majit_metainterp::BlackholeAbortBanks::from_miframe_const_boxes(&miframe);
    AbortHandoffFrame { miframe, banks }
}

pub(crate) struct LatchedSingleFrameBlackhole {
    pub(crate) miframe: majit_metainterp::MIFrame,
    pub(crate) banks: majit_metainterp::BlackholeAbortBanks,
    pub(crate) last_exc_value: i64,
    pub(crate) raising_exception: bool,
    /// The walker's resolved operand-stack image, captured by whichever latch
    /// stops the walk.  The adopter publishes this image for every leg.  The
    /// single-frame portal latch fills it from the virtualizable's boxes.
    ///
    /// `None` means the walk had no resolvable image, and the adopt then
    /// declines rather than publishing a partial stack.
    pub(crate) mirror_stack: Option<MirrorStackImage>,
    /// Root brackets the traced frames hold open at the latch.
    pub(crate) root_brackets: majit_metainterp::blackhole::OpenRootBrackets,
    /// Which latch published this image.  Every latch supplies the resume
    /// coordinate from a different source, so an image that resumes at a
    /// coordinate the jitcode cannot dispatch is only attributable once the
    /// adopter can name its producer.
    pub(crate) origin: &'static str,
}

pub(crate) struct LatchedMultiFrameBlackhole {
    pub(crate) framestack: majit_metainterp::MIFrameStack,
    pub(crate) banks: Vec<majit_metainterp::BlackholeAbortBanks>,
    pub(crate) last_exc_value: i64,
    pub(crate) raising_exception: bool,
    pub(crate) mirror_stack: Option<MirrorStackImage>,
    /// Root brackets the traced frames hold open at the latch.
    pub(crate) root_brackets: majit_metainterp::blackhole::OpenRootBrackets,
    /// Which latch published this image — see the single-frame counterpart.
    pub(crate) origin: &'static str,
}

pub(crate) fn single_frame_blackhole_cell_ptr()
-> *const std::cell::RefCell<Option<LatchedSingleFrameBlackhole>> {
    FBW_SINGLE_FRAME_BLACKHOLE.with(|cell| cell as *const _)
}

pub(crate) fn take_single_frame_blackhole() -> Option<LatchedSingleFrameBlackhole> {
    FBW_SINGLE_FRAME_BLACKHOLE.with(|slot| slot.borrow_mut().take())
}

/// Read-only counterpart of the single-frame adopter's operand-stack gate, for
/// the legs that publish from the virtualizable boxes instead of from the
/// tracing snapshot's slot array.
///
/// [`latch_abort_blackhole`] proves every capability the snapshot-array source
/// needs, ending at `can_publish_frame_stack`. The vable image carries a
/// condition of its own: `capture_frame_stack_from_vable` declines when
/// `valuestackdepth` is not `nlocals + slots.len()`, rather than publish a
/// shifted stack. A leg whose adopt treats a decline as an assert has
/// to answer that here, before it commits to the abort.
pub(crate) fn latched_single_frame_mirror_publishable() -> bool {
    FBW_SINGLE_FRAME_BLACKHOLE.with(|slot| {
        let borrow = slot.borrow();
        let Some(latched) = borrow.as_ref() else {
            return false;
        };
        let Some(mirror) = latched.mirror_stack.as_ref() else {
            return false;
        };
        let Ok(jitcode_index) = i32::try_from(latched.miframe.jitcode.index()) else {
            return false;
        };
        let (frame_reg, _) = crate::state::portal_red_regs_at(jitcode_index);
        let vable_frame = latched.banks.ref_word(frame_reg as usize).unwrap_or(0) as usize;
        vable_frame != 0 && mirror.capture_for(vable_frame).is_some()
    })
}

pub(crate) fn multi_frame_blackhole_cell_ptr()
-> *const std::cell::RefCell<Option<LatchedMultiFrameBlackhole>> {
    FBW_MULTI_FRAME_BLACKHOLE.with(|cell| cell as *const _)
}

pub(crate) fn take_multi_frame_blackhole() -> Option<LatchedMultiFrameBlackhole> {
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| slot.borrow_mut().take())
}

pub(crate) fn multi_frame_blackhole_is_latched() -> bool {
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| slot.borrow().is_some())
}

/// True when an abort-recovery image is already staged.
///
/// The INNERMOST abort owns the handoff: its [`WalkContext`] is the one holding
/// the concrete banks of the frame the walk actually stopped in, and
/// `build_multi_frame_miframe` already appends every paused caller from
/// [`WalkSession::framestack`].  As the error propagates back out through the
/// enclosing `walk()` frames, each would otherwise re-latch and overwrite that
/// image with one rooted at the caller — resuming the blackhole above the frame
/// whose opcode was left half-executed.
pub(crate) fn abort_blackhole_latched() -> bool {
    FBW_SINGLE_FRAME_BLACKHOLE.with(|slot| slot.borrow().is_some())
        || FBW_MULTI_FRAME_BLACKHOLE.with(|slot| slot.borrow().is_some())
}

pub(crate) fn reset_single_frame_blackhole() {
    FBW_SINGLE_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = None;
    });
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

/// Put a single-frame image back after `try_adopt_single_frame_blackhole`
/// declined. The adopt `take`s the TLS latch; a decline used to drop it,
/// so `convert_and_run_from_pyjitpl` fell through to the GUARD-rebuilt
/// `MetaInterp.framestack`. The abort epilogue publishes the relatched
/// image onto `TraceCtx.aborted_framestack`.
pub(crate) fn relatch_single_frame_blackhole(latched: LatchedSingleFrameBlackhole) {
    FBW_SINGLE_FRAME_BLACKHOLE.with(|slot| {
        debug_assert!(
            slot.borrow().is_none(),
            "relatch_single_frame_blackhole overwrites a live latch"
        );
        *slot.borrow_mut() = Some(latched);
    });
}

/// Put a multi-frame image back after `try_adopt_multi_frame_blackhole`
/// declined. Same consumer as [`relatch_single_frame_blackhole`].
pub(crate) fn relatch_multi_frame_blackhole(latched: LatchedMultiFrameBlackhole) {
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        debug_assert!(
            slot.borrow().is_none(),
            "relatch_multi_frame_blackhole overwrites a live latch"
        );
        *slot.borrow_mut() = Some(latched);
    });
}

/// Unused abort image for `run_blackhole_interp_to_cancel_tracing`.
///
/// `dispatch_via_miframe` does not publish `aborted_framestack`. A walk
/// that latched and then declined adopt still owns the live walker
/// frames; convert-before-rewind should copy those, not the GUARD
/// rebuild sitting on `MetaInterp.framestack`.
///
/// Banks stay with the frames so publish can mint Const boxes onto the
/// MIFrame (`blackhole.py` `_copy_data_from_miframe` reads the boxes);
/// `last_exc_value` / `raising_exception` travel with the stack.
struct LatchedAbortImage {
    framestack: majit_metainterp::MIFrameStack,
    banks: Vec<majit_metainterp::BlackholeAbortBanks>,
    last_exc_value: i64,
    raising_exception: bool,
    root_brackets: majit_metainterp::blackhole::OpenRootBrackets,
}

fn take_latched_abort_framestack() -> Option<LatchedAbortImage> {
    if let Some(latched) = take_multi_frame_blackhole() {
        return Some(LatchedAbortImage {
            framestack: latched.framestack,
            banks: latched.banks,
            last_exc_value: latched.last_exc_value,
            raising_exception: latched.raising_exception,
            root_brackets: latched.root_brackets,
        });
    }
    let latched = take_single_frame_blackhole()?;
    Some(LatchedAbortImage {
        framestack: majit_metainterp::MIFrameStack::new(latched.miframe),
        banks: vec![latched.banks],
        last_exc_value: latched.last_exc_value,
        raising_exception: latched.raising_exception,
        root_brackets: latched.root_brackets,
    })
}

/// `pyjitpl.py run_blackhole_interp_to_cancel_tracing` converts the live
/// walker frames (`MIFrame.run_one_step` keeps `pc` current;
/// `blackhole.py convert_and_run_from_pyjitpl` copies each `MIFrame.pc`).
/// FBW latches that image into TLS; the Abort arm stages
/// `TraceCtx.aborted_framestack` first, then the GUARD-rebuilt
/// `MetaInterp.framestack`. Publish the latch so convert starts at the
/// walk's current pc. The raw register words, last exception, and raising flag
/// travel together in `AbortedWalkImage`; no Const boxes are minted merely to
/// hand the same words back to the blackhole.
pub(crate) fn publish_latched_abort_framestack(ctx: &mut majit_metainterp::TraceCtx) -> bool {
    if ctx.aborted_framestack.is_some() {
        return true;
    }
    let Some(mut image) = take_latched_abort_framestack() else {
        return false;
    };
    ctx.aborted_walk = Some(majit_metainterp::AbortedWalkImage {
        banks: image.banks,
        last_exc_value: image.last_exc_value,
        raising_exception: image.raising_exception,
        root_brackets: image.root_brackets,
    });
    for frame in image.framestack.frames.iter_mut() {
        // Stamp `box_bits` onto Const boxes so `_copy_data_from_miframe` /
        // `getref_base` (`blackhole.py`) read the word after the recorder
        // is dropped, the same freeze `abort_trace` applies to a guard's
        // resume image.
        frame.freeze_values_into_const_boxes(ctx);
    }
    ctx.aborted_framestack = Some(image.framestack);
    true
}

/// Discard a staged abort that will not be adopted: the latched image and
/// the session's coordinate claim together.
///
/// `claim_abort_coordinate` is one-shot. Dropping only the image leaves
/// `WalkSession::abort_in_subwalk` set, so a later abort in the same walk
/// cannot latch and falls back to entry replay. `convert_and_run_from_pyjitpl`
/// (`blackhole.py`) never replays; the claim has to die with the image.
pub(crate) fn discard_staged_abort(session: &std::cell::RefCell<WalkSession>) {
    reset_single_frame_blackhole();
    session.borrow_mut().abort_in_subwalk = false;
    census_record("DiscardStagedAbort");
    if fbw_debug_abort_enabled() {
        eprintln!("[discard-staged-abort] image+claim");
    }
}

/// Complete-framestack latch, or nothing.
///
/// `convert_and_run_from_pyjitpl` (`blackhole.py`) copies every
/// `metainterp.framestack` level. An image that is missing ancestor helper
/// frames resumes the innermost helper and returns into the wrong frame, so a
/// failed ancestor splice is not a latch: discard the staged image and let
/// the caller apply [`helper_too_long_decision`].
pub(crate) fn finish_helper_abort_latch(
    session: &std::cell::RefCell<WalkSession>,
    splice_ok: bool,
) -> bool {
    if abort_blackhole_latched() && splice_ok {
        return true;
    }
    if abort_blackhole_latched() {
        discard_staged_abort(session);
    }
    false
}

/// After `MIFrame.run_one_step` returns, `blackhole_if_trace_too_long`
/// (`pyjitpl.py` `_interpret`). A SubReturn / SubRaise is `finishframe` /
/// `finishframe_exception` first. A complete helper+ancestor image raises
/// `SwitchToBlackhole(ABORT_TOO_LONG)`. A declined latch with nothing
/// executed lets the enclosing Python CALL latch. An effectful walk without
/// an image keeps executing (`execute_varargs`).
///
/// `HelperReturn::CalleePrologue` uses this same table: there is no
/// helper-identity exemption from the trace limit. Helper sub-walks
/// consult it at `ChangeFrame` (a nested call or a return), not after
/// every walker instruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HelperTooLongDecision {
    DeliverOutcome,
    Abort,
    KeepExecuting,
}

pub(crate) fn helper_too_long_decision(
    snapshot_safe: bool,
    latched_complete: bool,
    executed_effects: usize,
) -> HelperTooLongDecision {
    if !snapshot_safe {
        HelperTooLongDecision::DeliverOutcome
    } else if latched_complete || executed_effects == 0 {
        HelperTooLongDecision::Abort
    } else {
        HelperTooLongDecision::KeepExecuting
    }
}

/// Whether a helper too_long latch stays the convert image.
///
/// A 0-effect walk Aborts so the enclosing Python CALL latches
/// (`mod2730-too-long`). Keeping the helper image would convert that
/// helper (`blackhole.py convert_and_run_from_pyjitpl`) with a `(0, 0)`
/// virtualizable (`portal_red_regs_at`); `reject_unresolved_call` then
/// stamps the portal CALL (`handle_jitexception`) while vable dest-writes
/// already applied to portal locals no longer match the iterator the
/// CALL-entry image holds.
pub(crate) fn helper_too_long_keeps_helper_image(
    latched_complete: bool,
    executed_effects: usize,
) -> bool {
    latched_complete && executed_effects > 0
}

/// `_interpret` (`pyjitpl.py`) `blackhole_if_trace_too_long` at the
/// ChangeFrame where an opcode's own MIFrame exits. The portal
/// (`interp_jit.py` `PyFrame.dispatch`) reaches each opcode through
/// `self.handle_bytecode(...)`, a separate MIFrame. `RETURN_VALUE`'s
/// `Return`, or an `OperationError` with no handler, leaves that frame
/// first, so `_interpret` runs the length check before the portal
/// frame's `except Return: return self.popvalue()` reaches `finishframe` /
/// `finishframe_exception` → `compile_done_with_this_frame` /
/// `compile_exit_frame_with_exception`. Those compile paths have no
/// length check of their own; this seam is the check that precedes them.
/// `fbw_store_token_in_vable` is recorded after this seam, as
/// `compile_done_with_this_frame` / `compile_exit_frame_with_exception`
/// record `store_token_in_vable` after `_interpret`'s
/// `blackhole_if_trace_too_long`, and not at all when it aborts.
///
/// FBW records those unwind/return ops inside this opcode's SubRaise /
/// SubReturn / Terminate handling, so the cut runs here after the
/// frame-exit ops (and after the current-frame handler scan found no
/// handler, for SubRaise) and before the FINISH compile. Inlined
/// SubReturn / SubRaise is not this helper: those continue the walk.
///
/// Does not return `TraceTooLong`: the callee already ran and
/// `fbw_terminate_with_*` stashed the pending return or exception
/// (`FBW_FINISH_CONCRETE`). The Terminate consumer keeps TraceCtx
/// live, marks the session, and still emits `TraceAction::Finish`.
/// `compile_finish_from_active_session` has no length check
/// (`compile_segmented_trace_prefix`); the mark makes it return
/// `Err(SwitchToBlackhole)` after jitdriver publishes CRN banks —
/// `finishframe_exception` after `except SwitchToBlackhole as stb:
/// self.aborted_tracing`.
pub(crate) fn blackhole_if_trace_too_long_before_portal_finish<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) {
    if !ctx.is_top_level || !ctx.trace_ctx.is_too_long() {
        return;
    }
    crate::state::note_root_trace_too_long(
        ctx.trace_ctx.current_merge_points_first_green_key_pair(),
        ctx.trace_ctx.resumekey_original_loop_token().cloned(),
        ctx.trace_ctx,
        ctx.metainterp,
    );
    ctx.session.borrow_mut().trace_too_long = true;
}

#[cfg(test)]
pub(crate) fn stage_test_helper_abort_image() {
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = Some(LatchedMultiFrameBlackhole {
            framestack: majit_metainterp::MIFrameStack::empty(),
            banks: Vec::new(),
            last_exc_value: 0,
            raising_exception: false,
            mirror_stack: None,
            root_brackets: Default::default(),
            origin: "test-splice-fail",
        });
    });
}

#[cfg(test)]
pub(crate) fn stage_test_multi_frame_stack(framestack: majit_metainterp::MIFrameStack) {
    let banks = framestack
        .frames
        .iter()
        .map(majit_metainterp::BlackholeAbortBanks::sized_for)
        .collect();
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = Some(LatchedMultiFrameBlackhole {
            framestack,
            banks,
            last_exc_value: 0,
            raising_exception: false,
            mirror_stack: None,
            root_brackets: Default::default(),
            origin: "test-splice-dedup",
        });
    });
}

#[cfg(test)]
pub(crate) fn latched_multi_frame_names() -> Vec<String> {
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        slot.borrow().as_ref().map_or_else(Vec::new, |latched| {
            latched
                .framestack
                .frames
                .iter()
                .map(|frame| frame.jitcode.name().to_string())
                .collect()
        })
    })
}

/// Origin and `(jitcode name, pc)` of each latched multi-frame level, for
/// comparing the slot before and after a carrier abort tail.
#[cfg(test)]
pub(crate) fn latched_multi_frame_view() -> Option<(&'static str, Vec<(String, usize)>)> {
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        slot.borrow().as_ref().map(|latched| {
            (
                latched.origin,
                latched
                    .framestack
                    .frames
                    .iter()
                    .map(|frame| (frame.jitcode.name().to_string(), frame.pc))
                    .collect(),
            )
        })
    })
}

#[cfg(test)]
pub(crate) fn stage_test_helper_abort_image_at(
    jitcode: std::sync::Arc<majit_metainterp::jitcode::JitCode>,
    pc: usize,
    origin: &'static str,
) {
    let mut framestack = majit_metainterp::MIFrameStack::empty();
    framestack.push(majit_metainterp::MIFrame::new(jitcode, pc));
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = Some(LatchedMultiFrameBlackhole {
            framestack,
            banks: Vec::new(),
            last_exc_value: 0,
            raising_exception: false,
            mirror_stack: None,
            root_brackets: Default::default(),
            origin,
        });
    });
}

/// Name each decline under `PYRE_FBW_DEBUG_ABORT`, the way `build_multi_frame_
/// miframe`'s `s2dbg!` and `try_adopt_multi_frame_blackhole`'s `mfdbg!` name
/// theirs: an unlatched abort and a latch that was never reached both end in the
/// same replay, and the two want different fixes.
macro_rules! latchdbg {
    ($($a:tt)*) => {
        if fbw_debug_abort_enabled() {
            eprintln!("[latch-decline] {}", format!($($a)*));
        }
    };
}

/// The operand stack of the frame at the latched jitcode pc as the
/// virtualizable holds it.  `synchronize_virtualizable` (`pyjitpl.py`) writes
/// these boxes to the frame before `convert_and_run_from_pyjitpl` copies the
/// registers, so slots the opcode already popped are gone and nothing is
/// reconstructed from Python pcs.
pub(crate) fn capture_vable_shadow_stack_image<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    vable_frame: usize,
    origin: &'static str,
) -> Option<MirrorStackImage> {
    let (Some(valuestackdepth), Some(last_instr)) = latched_vable_scalars(ctx) else {
        latchdbg!("origin={origin} shadow-scalars-unresolved");
        return None;
    };
    let Some(nlocals) = crate::state::concrete_nlocals(vable_frame) else {
        latchdbg!("origin={origin} shadow-nlocals");
        return None;
    };
    let base = ctx.trace_ctx.virtualizable_info()?.num_static_extra_boxes;
    if valuestackdepth < nlocals {
        latchdbg!("origin={origin} shadow-depth-below-nlocals");
        return None;
    }
    let mut slots = Vec::with_capacity(valuestackdepth - nlocals);
    for abs in nlocals..valuestackdepth {
        let opref = ctx.trace_ctx.virtualizable_box_at(base + abs)?;
        match ctx.trace_ctx.concrete_of_opref(opref) {
            Some(majit_ir::Value::Ref(value)) if value != majit_ir::GcRef::NO_CONCRETE => {
                slots.push(value.as_usize() as pyre_object::PyObjectRef);
            }
            other => {
                latchdbg!(
                    "origin={origin} shadow-slot {abs} unresolved opref={opref:?} \
                     concrete={other:?}"
                );
                return None;
            }
        }
    }
    Some(MirrorStackImage {
        // Diagnostic only (`capture_for` publishes `last_instr`). The
        // executing coordinate is the virtualizable static
        // `dispatch_bytecode` wrote (`_opimpl_setfield_vable`).
        py_pc: usize::try_from(last_instr).unwrap_or(0),
        slots,
        valuestackdepth: Some(valuestackdepth),
        last_instr: Some(last_instr),
    })
}

/// The portal virtualizable's `valuestackdepth` and `last_instr` as the trace
/// holds them at the latch.  `opimpl_setfield_vable` (`pyjitpl.py`) calls
/// `synchronize_virtualizable()` after every write, so the frame
/// `convert_and_run_from_pyjitpl` copies already carries them.
fn latched_vable_scalars<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> (Option<usize>, Option<isize>) {
    latched_vable_scalar_pair(ctx.trace_ctx)
}

fn latched_vable_scalar_pair(ctx: &TraceCtx) -> (Option<usize>, Option<isize>) {
    let vable_int = |name: &str| {
        ctx.virtualizable_info()
            .and_then(|info| info.static_field_index_by_name(name))
            .and_then(|idx| ctx.virtualizable_entry_at(idx))
            .and_then(|(_, value)| match value {
                majit_ir::Value::Int(value) => Some(value),
                _ => None,
            })
    };
    let valuestackdepth =
        vable_int("valuestackdepth").and_then(|depth| usize::try_from(depth).ok());
    let last_instr = vable_int("last_instr").and_then(|pc| isize::try_from(pc).ok());
    (valuestackdepth, last_instr)
}

/// Live portal PyFrame `latch_abort_blackhole` validates as the
/// virtualizable (`initialize_virtualizable` / `read_boxes`): the forwarded
/// red frame, else `tracing_vable_frame_addr`.
fn portal_vable_frame_for_shadow<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) -> Option<usize> {
    if ctx.fbw_mode.snapshot_sym.is_null() {
        return None;
    }
    let sym = unsafe { &*ctx.fbw_mode.snapshot_sym };
    let forwarded_live_root = match ctx.trace_ctx.lookup_opref_concrete(sym.frame()) {
        Some(majit_ir::Value::Ref(value)) if value.0 != 0 => value.0,
        _ => sym.live_vable_frame_addr(),
    };
    let cf_addr = sym.tracing_vable_frame_addr();
    let root = if forwarded_live_root != 0 {
        forwarded_live_root
    } else {
        cf_addr
    };
    (root != 0).then_some(root)
}

/// Portal red-frame register word, accepted only when it equals the live root
/// `latch_abort_blackhole` publishes.
fn portal_vable_frame_from_banks<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    jitcode_index: i32,
    banks: &majit_metainterp::BlackholeAbortBanks,
) -> Option<usize> {
    let root = portal_vable_frame_for_shadow(ctx)?;
    let (frame_reg, _) = crate::state::portal_red_regs_at(jitcode_index);
    let vable_frame = banks.ref_word(frame_reg as usize).unwrap_or(0) as usize;
    (vable_frame != 0 && vable_frame == root).then_some(vable_frame)
}

/// Frame `_opimpl_setfield_vable` last wrote for the paused portal parent
/// (`tracing_vable_frame_addr`). `None` when the snapshot or the concrete
/// frame is missing.
fn paused_parent_vable_frame<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) -> Option<usize> {
    if ctx.fbw_mode.snapshot_sym.is_null() {
        return None;
    }
    let addr = unsafe { (*ctx.fbw_mode.snapshot_sym).tracing_vable_frame_addr() };
    (addr != 0).then_some(addr)
}

/// After an inlined Python CALL that skipped remaining CALL jitcode
/// (`emit_popvalue_ref!` / `emit_pushvalue_ref!`), apply the CALL net
/// operand-stack effect.
///
/// The vstack mirror still holds CALL-entry extra at the residual
/// (`reconcile_vstack_at_boundary` runs at the next opcode). Inlining
/// returns `Continue` at `op.next_pc`, which can skip the trailing push
/// and leave CloseLoop extra high. Advance the mirror to the fallthrough
/// so the next opcode does not apply CALL's effect a second time.
/// Code object and Python pc of the CALL that owns residual `op_pc`.
///
/// An inline sub-walk's `op.pc` indexes the callee jitcode. The portal
/// `snapshot_sym` tables do not name that offset.
fn executing_call_site<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    op_pc: usize,
) -> Option<(*const pyre_interpreter::CodeObject, usize)> {
    if ctx.fbw_mode.inline_subwalk {
        let call_pc = inline_callee_py_pc(ctx, op_pc)?;
        let consts = ctx.inline_callee_consts?;
        let pjc = crate::state::pyjitcode_for_jitcode_index(consts.jitcode_index)?;
        if pjc.code_ptr.is_null() {
            return None;
        }
        return Some((pjc.code_ptr, call_pc as usize));
    }
    if ctx.fbw_mode.snapshot_sym.is_null() {
        return None;
    }
    let sym = unsafe { &*ctx.fbw_mode.snapshot_sym };
    if sym.jitcode().is_null() {
        return None;
    }
    let jc = unsafe { &*sym.jitcode() };
    if jc.payload.code_ptr.is_null() {
        return None;
    }
    let call_pc = executing_py_pc(&jc.payload, op_pc) as usize;
    Some((jc.payload.code_ptr, call_pc))
}

fn apply_inlined_call_stack_effect_after_success<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    r_args: &[OpRef],
    dst_bank: char,
    dst: usize,
    outcome: &DispatchOutcome,
    op_pc: usize,
) {
    if !matches!(outcome, DispatchOutcome::Continue) {
        return;
    }
    let Some((code_ptr, call_pc)) = executing_call_site(ctx, op_pc) else {
        return;
    };
    let code = unsafe { &*code_ptr };
    if r_args.len() < 2 {
        return;
    }
    // Residual sits mid-CALL. Bytecode liveness at the CALL pc is the
    // CALL-entry extra (`stack_effects`). The walk mirror can sit below
    // that when an inlined LOAD_ATTR method form or LOAD_GLOBAL NULL
    // sentinel did not step; using the smaller extra under-applies and
    // leaves valuestackdepth at entry. An unseeded sub-walk starts at
    // extra 0 — then only the callee liveness table is usable.
    let (mirror_extra, vstack_valid) = {
        let state = ctx.frame_state.borrow();
        (state.vstack_depth, state.vstack_valid)
    };
    let live_extra = crate::liveness::liveness_for(code_ptr)
        .depth_at_py_pc()
        .get(call_pc)
        .copied()
        .unwrap_or(0) as usize;
    let extra = match (
        vstack_valid && mirror_extra >= r_args.len(),
        live_extra >= r_args.len(),
    ) {
        (true, true) => mirror_extra.max(live_extra),
        (true, false) => mirror_extra,
        (false, _) => live_extra,
    };
    if extra < r_args.len() {
        return;
    }
    let Some((instr, _)) = pyre_interpreter::decode_instruction_at(code, call_pc) else {
        return;
    };
    if !matches!(
        instr,
        pyre_interpreter::bytecode::Instruction::Call { .. }
            | pyre_interpreter::bytecode::Instruction::CallKw { .. }
            | pyre_interpreter::bytecode::Instruction::CallFunctionEx
    ) {
        return;
    }
    let after_extra = extra - r_args.len() + 1;
    let fallthrough = crate::pyjitpl::semantic_fallthrough_pc(code, call_pc);
    let result = if dst_bank == 'r' {
        ctx.registers_r.get(dst)
    } else {
        let last = ctx.frame_state.borrow().vstack_last_ref;
        (last != OpRef::NONE).then_some(last)
    };
    if vstack_valid {
        let mut state = ctx.frame_state.borrow_mut();
        state.vstack_depth = after_extra;
        state.vstack_cur_pypc = fallthrough as u32;
        state.vstack_boxes.truncate(after_extra);
        if state.vstack_boxes.len() < after_extra {
            state.vstack_boxes.resize(after_extra, OpRef::NONE);
        }
        if after_extra > 0 {
            if let Some(res) = result {
                state.vstack_boxes[after_extra - 1] = res;
                state.vstack_last_ref = res;
            }
        }
    }
    // Concrete / vable vsd belong to the portal frame. An inlined
    // callee's residual must not write the outer frame's depth.
    if ctx.fbw_mode.inline_subwalk {
        return;
    }
    if ctx.fbw_mode.snapshot_sym.is_null() {
        return;
    }
    let sym = unsafe { &*ctx.fbw_mode.snapshot_sym };
    let nlocals = sym.nlocals();
    let frame = sym.tracing_vable_frame_addr();
    let entry_vsd = nlocals + extra;
    let after_vsd = nlocals + after_extra;
    let after_pops_vsd = nlocals + extra.saturating_sub(r_args.len());
    let concrete = crate::state::concrete_stack_depth(frame);
    // Jitcode pops update the virtualizable (`_opimpl_setarrayitem_vable`)
    // before residual; Continue at `op.next_pc` can still skip the
    // trailing push. Stamp after-call valuestackdepth when the frame
    // is still at CALL-entry extra or at the post-pop extra.
    let write_vsd = concrete == Some(entry_vsd) || concrete == Some(after_pops_vsd);
    if write_vsd {
        crate::state::set_concrete_stack_depth(frame, after_vsd);
        let opref = ctx.trace_ctx.const_int(after_vsd as i64);
        crate::trace_opcode::mirror_vable_static_to_boxes(
            ctx.trace_ctx,
            "valuestackdepth",
            opref,
            majit_ir::Value::Int(after_vsd as i64),
        );
        crate::trace_opcode::null_vable_dead_array_tail(ctx.trace_ctx, after_vsd);
        let sym = unsafe { &mut *(ctx.fbw_mode.snapshot_sym as *mut Sym) };
        sym.set_valuestackdepth(after_vsd);
    }
}

/// CALL-entry extra at residual `op_pc`, from the walk mirror and the
/// bytecode liveness table. Same selection as
/// [`apply_inlined_call_stack_effect_after_success`].
fn call_site_entry_extra<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    r_args: &[OpRef],
    op_pc: usize,
) -> Option<(*const pyre_interpreter::CodeObject, usize, usize)> {
    if r_args.len() < 2 {
        return None;
    }
    let (code_ptr, call_pc) = executing_call_site(ctx, op_pc)?;
    let code = unsafe { &*code_ptr };
    let (instr, _) = pyre_interpreter::decode_instruction_at(code, call_pc)?;
    if !matches!(
        instr,
        pyre_interpreter::bytecode::Instruction::Call { .. }
            | pyre_interpreter::bytecode::Instruction::CallKw { .. }
            | pyre_interpreter::bytecode::Instruction::CallFunctionEx
    ) {
        return None;
    }
    let (mirror_extra, vstack_valid) = {
        let state = ctx.frame_state.borrow();
        (state.vstack_depth, state.vstack_valid)
    };
    let live_extra = crate::liveness::liveness_for(code_ptr)
        .depth_at_py_pc()
        .get(call_pc)
        .copied()
        .unwrap_or(0) as usize;
    let extra = match (
        vstack_valid && mirror_extra >= r_args.len(),
        live_extra >= r_args.len(),
    ) {
        (true, true) => mirror_extra.max(live_extra),
        (true, false) => mirror_extra,
        (false, _) => live_extra,
    };
    if extra < r_args.len() {
        return None;
    }
    Some((code_ptr, call_pc, extra))
}

/// Stamp after-pop CALL extra and remaining operand-stack slots onto the
/// virtualizable before residual flush/capture.
///
/// Jitcode pops update the live frame (`setarrayitem_vable`); `emit_vsd!`
/// is graph-only, so `virtualizable_boxes` `valuestackdepth` can stay the
/// loop-header extra. `flush_live_virtualizable_before_residual_call`
/// would then write that header extra over the live after-pop depth.
/// Guard capture reads those boxes, so a compiled CRN at the CALL CACHE
/// would resume with extra 0 plus the residual result (extra 1) instead
/// of remaining `[callable-setup...]` plus the result.
///
/// Remaining slots are the CALL-entry stack below `r_args`. Do not write
/// valuestackdepth without those slots.
fn restore_call_stack_before_residual<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    r_args: &[OpRef],
    op_pc: usize,
) {
    if ctx.fbw_mode.inline_subwalk {
        return;
    }
    if ctx.fbw_mode.snapshot_sym.is_null() {
        return;
    }
    let Some((_, _, extra)) = call_site_entry_extra(ctx, r_args, op_pc) else {
        return;
    };
    let after_pops = extra - r_args.len();
    let sym = unsafe { &*ctx.fbw_mode.snapshot_sym };
    let nlocals = sym.nlocals();
    let frame = sym.tracing_vable_frame_addr();
    let after_pops_vsd = nlocals + after_pops;
    let nvs = crate::virtualizable_gen::NUM_VABLE_SCALARS;
    for s in 0..after_pops {
        let idx = nvs + nlocals + s;
        let boxed = {
            let vstack = ctx.frame_state.borrow();
            vstack
                .vstack_boxes
                .get(s)
                .copied()
                .filter(|&v| v != OpRef::NONE)
        }
        .or_else(|| {
            ctx.trace_ctx
                .virtualizable_box_at(idx)
                .filter(|&v| v != OpRef::NONE)
        });
        let Some(boxed) = boxed else {
            return;
        };
        if let Some(val) = ctx.trace_ctx.concrete_of_opref(boxed).or_else(|| {
            ctx.trace_ctx
                .virtualizable_entry_at(idx)
                .map(|(_, value)| value)
        }) {
            ctx.trace_ctx.set_virtualizable_entry_at(idx, boxed, val);
            ctx.trace_ctx.synchronize_virtualizable_at(idx);
        } else {
            ctx.trace_ctx.set_virtualizable_box_at(idx, boxed);
        }
    }
    let opref = ctx.trace_ctx.const_int(after_pops_vsd as i64);
    crate::trace_opcode::mirror_vable_static_to_boxes(
        ctx.trace_ctx,
        "valuestackdepth",
        opref,
        majit_ir::Value::Int(after_pops_vsd as i64),
    );
    crate::trace_opcode::null_vable_dead_array_tail(ctx.trace_ctx, after_pops_vsd);
    if frame != 0 {
        crate::state::set_concrete_stack_depth(frame, after_pops_vsd);
    }
    let sym = unsafe { &mut *(ctx.fbw_mode.snapshot_sym as *mut Sym) };
    sym.set_valuestackdepth(after_pops_vsd);
}

/// Operand-stack slots `nlocals..valuestackdepth` of the standard
/// virtualizable (`_opimpl_setarrayitem_vable` stores into
/// `metainterp.virtualizable_boxes`).
fn stack_slots_from_vable_boxes(
    ctx: &TraceCtx,
    nlocals: usize,
    valuestackdepth: usize,
) -> Option<Vec<pyre_object::PyObjectRef>> {
    let info = ctx.virtualizable_info()?;
    let lengths = ctx.virtualizable_array_lengths()?;
    let array_idx = info.array_field_index_by_name("locals_cells_stack_w")?;
    if valuestackdepth < nlocals {
        return None;
    }
    let array_len = *lengths.get(array_idx)?;
    if valuestackdepth > array_len {
        return None;
    }
    let mut slots = Vec::with_capacity(valuestackdepth - nlocals);
    for item in nlocals..valuestackdepth {
        let flat = info.get_index_in_array(array_idx, item, lengths);
        match ctx.virtualizable_entry_at(flat) {
            Some((_, majit_ir::Value::Ref(value))) if value != majit_ir::GcRef::NO_CONCRETE => {
                slots.push(value.as_usize() as pyre_object::PyObjectRef);
            }
            _ => return None,
        }
    }
    Some(slots)
}

/// Frame 0 is the portal virtualizable; its operand stack, `valuestackdepth`
/// and `last_instr` are the virtualizable boxes as they stand at the latch
/// (`pyjitpl.py` `synchronize_virtualizable`), the same source as the
/// single-frame arm; `ctx` being the innermost callee does not change which
/// boxes those are; `py_pc` is frame 0's resume coordinate, only a label for
/// a synchronized image.
fn capture_root_vable_stack_image<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    origin: &'static str,
) -> Option<MirrorStackImage> {
    let Some(vable_frame) = paused_parent_vable_frame(ctx) else {
        latchdbg!("origin={origin} root-vable: no paused vable frame");
        return None;
    };
    // Every refusal below names itself: an adopter that declines on a missing
    // root-parent stack reports only "not capturable", so without these the
    // silent `?` exits are indistinguishable from "never reached".
    macro_rules! need {
        ($opt:expr, $what:literal) => {
            match $opt {
                Some(value) => value,
                None => {
                    latchdbg!("root-parent-stack: {}", $what);
                    return None;
                }
            }
        };
    }
    let resume_py_pc = {
        let (jitcode_index, call_jitcode_pc, resume_pc, resume_coord) = {
            let session = ctx.session.borrow();
            let parent = need!(
                need!(session.first_inline(), "empty framestack")
                    .parents
                    .first(),
                "innermost frame has no parent"
            );
            (
                parent.jitcode_index,
                parent.call_jitcode_pc,
                parent.resume_pc,
                parent.resume_coord,
            )
        };
        // Session borrow ends before resolve_resume_coord_py_pc: that callee can
        // reach a collection, and walk_session_roots borrows the session mutably.
        // `resume_pc` is `MIFrame.pc` (`setup_resume_at_op`, the pc half of
        // `read_jitcode_pos_pc`). `call_jitcode_pc` stays the Rewind arm: a
        // bridge root leaves it unset. A live inline still resolves
        // `CallFallthrough` through that arm.
        if call_jitcode_pc.is_none()
            && let Some(resume_pc) = resume_pc
        {
            need!(
                resolve_resume_coord_py_pc(jitcode_index, ParentResumeCoord::Backxlat(resume_pc),),
                "parent resume py_pc unresolved"
            ) as usize
        } else {
            need!(
                resolve_resume_coord_py_pc(jitcode_index, resume_coord),
                "parent resume py_pc unresolved"
            ) as usize
        }
    };
    let mut image = capture_vable_shadow_stack_image(ctx, vable_frame, origin)?;
    image.py_pc = resume_py_pc;
    Some(image)
}

/// Runtime `JitCode` for a translated helper at `MetaInterpStaticData.jitcodes[index]`.
///
/// Build-time helpers live in the charon table (`get_runtime_jitcode_by_index`).
/// A test-installed payload sits above that range and resolves through
/// `pyjitcode_for_jitcode_index`. Either Arc is a real `MIFrame.jitcode`
/// (`blackhole.py` `_copy_data_from_miframe` / `setposition`).
pub(crate) fn helper_jitcode_arc(
    index: usize,
) -> Option<std::sync::Arc<majit_metainterp::jitcode::JitCode>> {
    crate::jitcode_runtime::get_runtime_jitcode_by_index(index).or_else(|| {
        crate::state::pyjitcode_for_jitcode_index(index as i32).map(|pjc| pjc.jitcode.clone())
    })
}

/// Jitcode index of the helper body about to be walked.
///
/// `SubJitCodeBody.jitcode_index` is `JitCode.index` (`MIFrame.jitcode`).
/// A synthetic test body has no table slot. The splice reads
/// `transparent_helper_jitcode_index.or(body.jitcode_index)` and does
/// not scan by code pointer.
pub(crate) fn helper_index_for_sub_body(sub_body: &SubJitCodeBody) -> Option<usize> {
    sub_body.jitcode_index
}

/// Operand-stack image of the Python portal paused under a helper.
///
/// `capture_root_vable_stack_image` needs `first_inline()`; a helper
/// entered from the portal has only `framestack[0]` (`InlineFrame::portal`)
/// plus `bind_paused_caller_regs` live banks.
///
/// Portal jitcode that pops before the CALL has already run
/// `_opimpl_setarrayitem_vable` / `_opimpl_setfield_vable`. The published
/// image is that post-pop stack from the ordinary vable boxes
/// (`pyjitpl.py` `capture_resumedata` passes `virtualizable_boxes` as they
/// stand; `blackhole.py` `_copy_data_from_miframe`).
pub(crate) fn capture_paused_portal_mirror_stack<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    origin: &'static str,
) -> Option<MirrorStackImage> {
    if ctx
        .session
        .borrow()
        .framestack
        .last()
        .and_then(|frame| frame.paused_live())
        .is_none()
    {
        return None;
    }
    let py_pc = ctx.fbw_mode.inline_caller_py_pc.unwrap_or(0) as usize;
    let nlocals = {
        let sym = ctx.fbw_mode.snapshot_sym;
        if sym.is_null() {
            latchdbg!("origin={origin} paused-portal-mirror no-snapshot-sym");
            return None;
        }
        // SAFETY: pointer live for the full-body walk; read-only.
        let n = unsafe { (*sym).nlocals() };
        let frame = unsafe { (*sym).live_vable_frame_addr() };
        crate::state::concrete_nlocals(frame).unwrap_or(n)
    };
    let (valuestackdepth, last_instr) = latched_vable_scalars(ctx);
    let valuestackdepth = valuestackdepth?;
    if valuestackdepth < nlocals {
        latchdbg!(
            "origin={origin} paused-portal-mirror vsd={valuestackdepth} \
             below nlocals={nlocals}"
        );
        return None;
    }
    let slots = stack_slots_from_vable_boxes(ctx.trace_ctx, nlocals, valuestackdepth)?;
    Some(MirrorStackImage {
        py_pc,
        slots,
        valuestackdepth: Some(valuestackdepth),
        last_instr,
    })
}

/// Portal `MIFrame` sitting at the CALL that entered a root helper.
///
/// `_setup_return_value_*` (`blackhole.py`) writes `code[position-1]`, so
/// this frame resumes at the CALL's `next_pc` with that dest color unset.
fn build_paused_portal_miframe<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    paused: Option<&LiveFrameRegs>,
    origin: &'static str,
) -> Option<AbortHandoffFrame> {
    if ctx.fbw_mode.snapshot_sym.is_null() {
        latchdbg!("origin={origin} paused-portal no-snapshot-sym");
        return None;
    }
    let jitcode = unsafe {
        let sym = &*ctx.fbw_mode.snapshot_sym;
        if sym.jitcode().is_null() {
            latchdbg!("origin={origin} paused-portal snapshot jitcode null");
            return None;
        }
        (&(*sym.jitcode()).payload).jitcode.clone()
    };
    let call_jit_pc = match ctx.entry_py_pc {
        EntryPyPc::Jit(pc) => Some(pc),
        EntryPyPc::Py(_) => None,
    };
    // `_setup_return_value_*` writes `code[position-1]`. The Python-opcode
    // resume marker is the CALL's enclosing instruction, not the CALL end.
    let resume_pc =
        paused_parent_resume_pc(call_jit_pc, ctx.outer_resume_marker_jit_pc, &jitcode.code)?;
    if !instruction_starts_at(&jitcode, resume_pc) {
        latchdbg!("origin={origin} paused-portal resume_pc={resume_pc} not an instruction start");
        return None;
    }
    let paused = paused?;
    let skip_result = call_jit_pc.and_then(|pc| {
        let index = i32::try_from(jitcode.index()).ok()?;
        crate::state::pyjitcode_for_jitcode_index(index)
            .and_then(|pjc| parent_call_result_color(&pjc, pc))
    });
    let miframe = mint_abort_handoff_miframe(jitcode, resume_pc);
    let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&miframe);
    fill_abort_miframe_register_banks(
        ctx.trace_ctx,
        &mut banks,
        &paused.registers_i,
        &paused.registers_r,
        &paused.registers_f,
        &[],
        paused.frame_state(),
        skip_result,
    )
    .then_some(AbortHandoffFrame { miframe, banks })
}

/// Insert unpublished ancestor helper frames immediately below the latched
/// innermost.
///
/// `convert_and_run_from_pyjitpl` copies every `MIFrame` outermost-first
/// (`_copy_data_from_miframe`, `MetaInterp.newframe`). Published helper
/// levels already sit on the latched stack from `build_multi_frame_miframe`.
/// `helpers` is only the activations `session.framestack` does not yet
/// hold, outermost-first — the innermost-ward suffix
/// `enter_helper_level` left unpublished. An empty list is already the
/// one-MIFrame-per-level image. Each helper carries its abort banks as
/// raw `setarg_*` words (`BlackholeAbortBanks`).
pub(crate) fn splice_helper_frames_before_innermost(helpers: Vec<AbortHandoffFrame>) -> bool {
    if helpers.is_empty() {
        return true;
    }
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let Some(latched) = borrow.as_mut() else {
            return false;
        };
        let Some(innermost) = latched.framestack.pop() else {
            return false;
        };
        let Some(innermost_banks) = latched.banks.pop() else {
            return false;
        };
        for helper in helpers {
            latched.framestack.push(helper.miframe);
            latched.banks.push(helper.banks);
        }
        latched.framestack.push(innermost);
        latched.banks.push(innermost_banks);
        true
    })
}

/// Paused helper `MIFrame` at the CALL that entered its child.
pub(crate) fn build_helper_parent_miframe(
    trace_ctx: &TraceCtx,
    jitcode: std::sync::Arc<majit_metainterp::jitcode::JitCode>,
    resume_pc: usize,
    registers_i: &RegisterBank,
    registers_r: &RegisterBank,
    registers_f: &RegisterBank,
    concrete_registers_i: &[ConcreteValue],
    frame_state: &WalkFrameState,
    skip_result: Option<(char, usize)>,
) -> Option<AbortHandoffFrame> {
    if !instruction_starts_at(&jitcode, resume_pc) {
        return None;
    }
    let miframe = mint_abort_handoff_miframe(jitcode, resume_pc);
    let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&miframe);
    fill_abort_miframe_register_banks(
        trace_ctx,
        &mut banks,
        registers_i,
        registers_r,
        registers_f,
        concrete_registers_i,
        frame_state,
        skip_result,
    )
    .then_some(AbortHandoffFrame { miframe, banks })
}

#[cfg(test)]
fn latch_test_helper_without_snapshot<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    resume_pc: usize,
    origin: &'static str,
    last_exc_value: i64,
) -> bool {
    let Some(index) = ctx.fbw_mode.transparent_helper_jitcode_index else {
        latchdbg!("origin={origin} test-helper no jitcode index");
        return false;
    };
    let Some(jitcode) = helper_jitcode_arc(index) else {
        latchdbg!("origin={origin} test-helper jitcode {index} unresolved");
        return false;
    };
    let Some(AbortHandoffFrame { miframe, banks }) =
        build_trace_too_long_single_frame_miframe(ctx, jitcode, resume_pc)
    else {
        latchdbg!("origin={origin} test-helper fill declined pc={resume_pc}");
        return false;
    };
    let mut framestack = majit_metainterp::MIFrameStack::empty();
    framestack.push(miframe);
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = Some(LatchedMultiFrameBlackhole {
            framestack,
            banks: vec![banks],
            last_exc_value,
            raising_exception: false,
            mirror_stack: None,
            root_brackets: Default::default(),
            origin,
        });
    });
    true
}

/// `_get_opimpl_method` (`pyjitpl.py`) advances `MIFrame.pc` past dest
/// before the residual opimpl. Abort convert copies that pc once dest
/// is populated (`make_result_of_lastop`).
pub(crate) fn note_residual_pc_advanced<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    call_pc: usize,
    next_pc: usize,
) {
    let mut state = ctx.frame_state.borrow_mut();
    state.residual_call_next_pc = Some(next_pc);
    state.residual_call_pc = Some(call_pc);
    state.residual_dest_written = false;
}

pub(crate) fn clear_residual_pc_advanced<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) {
    let mut state = ctx.frame_state.borrow_mut();
    // `live/` (and any other op that is not a new residual) must not
    // drop the unpopulated CALL: the missing-value abort is the next
    // opcode that reads dest (`setarrayitem_vable`).
    if let Some(pc) = state.residual_call_pc.take() {
        state.unpopulated_residual_call_pc = Some(pc);
    }
    state.residual_call_next_pc = None;
    state.residual_dest_written = false;
}

/// Drop residual-call rewind state when control leaves the call via an
/// exception edge (`pyjitpl.py` `finishframe_exception` moves `MIFrame.pc`
/// to the `catch_exception` target). A raising call never populates its
/// normal-return dest, so parking `residual_call_pc` into
/// `unpopulated_residual_call_pc` would make any later abort inside the
/// handler or operation-error preamble rewind blackhole execution back to
/// the raising CALL with registers already overwritten by the handler.
pub(crate) fn discard_residual_pc_advanced_in_state(state: &mut WalkFrameStateData) {
    state.residual_call_pc = None;
    state.unpopulated_residual_call_pc = None;
    state.residual_call_next_pc = None;
    state.residual_dest_written = false;
}

pub(crate) fn discard_residual_pc_advanced<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) {
    discard_residual_pc_advanced_in_state(&mut ctx.frame_state.borrow_mut());
}

pub(crate) fn abort_latch_resume_pc_from_state(
    state: &WalkFrameStateData,
    opcode_position: usize,
) -> usize {
    if state.residual_dest_written {
        state.residual_call_next_pc.unwrap_or(opcode_position)
    } else if let Some(call_pc) = state.residual_call_pc {
        call_pc
    } else if let Some(call_pc) = state.unpopulated_residual_call_pc {
        call_pc
    } else {
        opcode_position
    }
}

pub(crate) fn abort_latch_resume_pc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    opcode_position: usize,
) -> usize {
    let resume = abort_latch_resume_pc_from_state(&ctx.frame_state.borrow(), opcode_position);
    if fbw_debug_abort_enabled() {
        let state = ctx.frame_state.borrow();
        eprintln!(
            "[abort-latch-resume] dest_written={} next={:?} call={:?} unpopulated={:?} \
             opcode={} resume={}",
            state.residual_dest_written,
            state.residual_call_next_pc,
            state.residual_call_pc,
            state.unpopulated_residual_call_pc,
            opcode_position,
            resume,
        );
    }
    resume
}

/// When convert has no standing exception, do not resume at
/// `last_exception` / `last_exc_value`.
///
/// `blackhole.py convert_and_run_from_pyjitpl` with
/// `raising_exception=False` seeds `exception_last_value` from this
/// latch. `bhimpl_last_exception` asserts that slot. `handle_exception_in_frame`
/// is what jumps to the catch landing with the cell set; an abort inside
/// `handle_operation_error_attach_tb` has already cleared it
/// (`execute_varargs` `clear_exception`). Resume at the prefix end — the
/// `inline_call` of attach_tb — matching `generate_guard(resumepc=orgpc)`
/// past `flatten.py generate_last_exc`.
fn abort_resume_pc_past_unseeded_last_exception<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    resume_pc: usize,
    last_exc_value: i64,
) -> usize {
    if last_exc_value != 0 {
        return resume_pc;
    }
    let Some(index) = ctx.walk_jitcode_index() else {
        return resume_pc;
    };
    let Ok(index) = i32::try_from(index) else {
        return resume_pc;
    };
    let Some(payload) = crate::state::pyjitcode_for_jitcode_index(index) else {
        return resume_pc;
    };
    super::resume_snapshot::resume_pc_skip_last_exception_prefix(&payload, resume_pc)
}

fn latched_last_exc_value<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) -> i64 {
    match ctx.last_exc_value_concrete() {
        ConcreteValue::Ref(value) if !value.is_null() => value as i64,
        _ => ctx
            .last_exc_value()
            .and_then(|op| ctx.trace_ctx.lookup_opref_concrete(op))
            .and_then(|value| match value {
                majit_ir::Value::Ref(gcref) if gcref.0 != 0 => Some(gcref.0 as i64),
                _ => None,
            })
            .unwrap_or(0),
    }
}

/// Whether a helper abort / `blackhole_if_trace_too_long` (`pyjitpl.py`)
/// must resume the enclosing Python CALL instead of this helper.
///
/// A helper whose return is not the CALL's result, or any helper nested
/// under one, is not latched: `blackhole.py convert_and_run_from_pyjitpl`
/// would dest-write the helper's return into the CALL.
///
/// - `HelperReturn::CalleePrologue` (`call_trace` / nested `gettrace`):
///   `pyframe.py execute_frame` runs the helper before the body, and its
///   void return is not the CALL's result.
/// - [`FbwWalkMode::call_entry_helper_chain`]: a descent whose return the
///   walk takes back while still inside the CALL
///   ([`HelperResultUse::TakenBack`]), such as `call_trace`, and every
///   helper below it.
///
/// A `Converted` descent that writes its return to the CALL's dest still
/// latches as its own frame.
///
/// Too-long still uses [`helper_too_long_decision`]; a declined latch with
/// nothing executed Aborts so the enclosing Python CALL latches the
/// CALL-entry image.
pub(crate) fn helper_blackhole_resumes_at_call<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> bool {
    ctx.fbw_mode.transparent_helper_subwalk
        && (ctx.fbw_mode.helper_return == HelperReturn::CalleePrologue
            || ctx.fbw_mode.call_entry_helper_chain)
}

/// Whether the blackhole would find `address`, the native `Arguments` of a
/// `_match_signature` descent ([`FbwWalkMode::native_arguments`]), in a
/// register of `frame`.
///
/// Only the registers live at `frame.pc` count. A pc without a `-live-`
/// marker, such as the entry of a helper, names no live set, so every
/// register that holds a word counts there.
///
/// The binder reads `self` before its first effect, so the enclosing Python
/// CALL can still run the whole call again when the image is declined.
pub(crate) fn frame_holds_native_arguments(
    frame: &majit_metainterp::MIFrame,
    banks: &majit_metainterp::BlackholeAbortBanks,
    address: usize,
) -> bool {
    // `Arguments` (`argument.py`) is a GC object that a frame of the image
    // would keep alive. Here it is a native box that the descent frees before
    // the blackhole runs. Once `Arguments` is a GC object, this check and
    // `native_arguments` go away.
    let live = frame.jitcode.try_index().and_then(|index| {
        crate::state::try_frame_liveness_reg_indices_by_bank_at_with_jitcode_pc(
            i32::try_from(index).ok()?,
            i32::try_from(frame.pc).ok()?,
        )
    });
    let holds = |(color, word): (usize, Option<i64>), live: Option<&Vec<u32>>| {
        word == Some(address as i64) && live.is_none_or(|live| live.contains(&(color as u32)))
    };
    let (live_r, live_i) = live
        .as_ref()
        .map_or((None, None), |live| (Some(&live.ref_), Some(&live.int)));
    banks
        .ref_words()
        .enumerate()
        .any(|slot| holds(slot, live_r))
        || (banks.registers_i.iter().copied().enumerate()).any(|slot| holds(slot, live_i))
}

/// [`latch_abort_blackhole`] for `blackhole_if_trace_too_long`
/// (`pyjitpl.py`) in a Python frame.
///
/// A Python callee entered below a taken-back helper (`zip()`'s
/// `space.iter` calling `__iter__`) has that helper in its image, and
/// `blackhole.py _setup_return_value_r` would make the helper's return the
/// CALL's result. Declining keeps `helper_too_long_decision`'s two answers:
/// with nothing executed the enclosing CALL latches its entry image, and
/// after an effect the walk keeps recording until the CALL is complete.
pub(crate) fn latch_too_long_blackhole<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    resume_pc: usize,
    origin: &'static str,
) -> bool {
    if ctx.fbw_mode.call_entry_helper_chain {
        latchdbg!("origin={origin} below-taken-back-helper");
        return false;
    }
    latch_abort_blackhole(ctx, resume_pc, origin)
}

/// Snapshot the live meta-interpreter framestack for an abort at `resume_pc`.
/// RPython's `run_blackhole_interp_to_cancel_tracing` routes every
/// `SwitchToBlackhole` through `convert_and_run_from_pyjitpl`, which copies the
/// current frame and all paused callers at their current program counters.
/// [`WalkContext`] and [`WalkSession::framestack`] own the corresponding banks.
///
/// The caller must supply the next instruction for a completed step, or the
/// stopped instruction for a capability gap.  Propagation through enclosing
/// `walk()` calls must preserve the first image; otherwise the caller would
/// replace the innermost frame where execution stopped.
///
/// Return `false` without publishing a partial image when any live value is
/// unresolved.  `blackhole_if_trace_too_long` still raises; convert then
/// declines to entry replay when no image is representable.
pub(crate) fn latch_abort_blackhole<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    resume_pc: usize,
    origin: &'static str,
) -> bool {
    if !ctx.is_authoritative_executor {
        latchdbg!("origin={origin} not-authoritative");
        return false;
    }
    // `descroperation.py _call_binop_impl` checks the dunder's result for
    // `NotImplemented` in its own frame. A rewind region records no such
    // frame, so an image taken inside it would deliver `NotImplemented` as
    // the operator's result. The region has committed nothing: unwinding to
    // the operator and running it whole is exact.
    if ctx.session.borrow().in_rewind_region() {
        latchdbg!("origin={origin} rewind-region");
        return false;
    }
    if helper_blackhole_resumes_at_call(ctx) {
        latchdbg!("origin={origin} call-entry-helper");
        return false;
    }
    let last_exc_value = latched_last_exc_value(ctx);
    let resume_pc = abort_resume_pc_past_unseeded_last_exception(ctx, resume_pc, last_exc_value);

    if ctx.session.borrow().at_portal()
        && !ctx.fbw_mode.inline_subwalk
        && !ctx.fbw_mode.transparent_helper_subwalk
    {
        let Some((jitcode, cf_addr, live_root_addr)) = (unsafe {
            if ctx.fbw_mode.snapshot_sym.is_null() {
                None
            } else {
                let sym = &*ctx.fbw_mode.snapshot_sym;
                let jitcode = sym.jitcode();
                let forwarded_live_root = match ctx.trace_ctx.lookup_opref_concrete(sym.frame()) {
                    Some(majit_ir::Value::Ref(value)) if value.0 != 0 => value.0,
                    _ => sym.live_vable_frame_addr(),
                };
                (!jitcode.is_null()).then(|| {
                    (
                        (&(*jitcode).payload).jitcode.clone(),
                        sym.tracing_vable_frame_addr(),
                        forwarded_live_root,
                    )
                })
            }
        }) else {
            latchdbg!("origin={origin} no-snapshot-sym-jitcode");
            return false;
        };
        let Some(AbortHandoffFrame { miframe, banks }) =
            build_trace_too_long_single_frame_miframe(ctx, jitcode, resume_pc)
        else {
            latchdbg!("origin={origin} sf-build-miframe");
            return false;
        };
        // `walk()` has already executed this step, so returning TraceTooLong
        // is safe only when every pre-drive adopter gate is known to pass.
        // RPython's `run_blackhole_interp_to_cancel_tracing()` cannot return
        // to entry replay. An incomplete image still raises `ABORT_TOO_LONG`;
        // convert then declines to entry replay.
        let Some(jitcode_index) = i32::try_from(miframe.jitcode.index()).ok() else {
            latchdbg!("origin={origin} sf-jitcode-index");
            return false;
        };
        if ctx.trace_ctx.virtualizable_info().is_none()
            || crate::state::concrete_nlocals(cf_addr).is_none()
        {
            latchdbg!("origin={origin} sf-no-vinfo-or-nlocals");
            return false;
        }
        let root_addr = if live_root_addr != 0 {
            live_root_addr
        } else {
            cf_addr
        };
        let (frame_reg, _) = crate::state::portal_red_regs_at(jitcode_index);
        let vable_frame = banks.ref_word(frame_reg as usize).unwrap_or(0) as usize;
        if vable_frame == 0
            || vable_frame != root_addr
            || crate::state::capture_frame_locals(vable_frame).is_none()
            || !crate::state::can_write_back_outer_locals(ctx.trace_ctx, vable_frame)
            || !crate::state::can_publish_frame_stack(cf_addr, vable_frame)
        {
            latchdbg!("origin={origin} sf-vable-frame-mismatch");
            return false;
        }
        // Keep the per-frame red identity seeded by `frame_box`.  The
        // walk traces the live virtualizable (`initialize_virtualizable` /
        // `read_boxes`); the adopter validates this identity before
        // driving the blackhole.
        // `ctx` IS the root walk on this arm, so the virtualizable's boxes describe
        // the very frame whose operand stack the adopter publishes.  The MIFrame
        // resumes at a jitcode pc that may sit inside a Python opcode, after that
        // opcode's pops; `synchronize_virtualizable` (`pyjitpl.py`) hands the
        // blackhole the virtualizable as it stands there, so the stack comes from
        // those boxes, not from an opcode-entry reconstruction.
        let mirror_stack = capture_vable_shadow_stack_image(ctx, vable_frame, origin);
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[latch-accept] origin={origin} single-frame pc={} jitcode={:?} index={:?}",
                miframe.pc,
                miframe.jitcode.name(),
                miframe.jitcode.try_index(),
            );
        }
        FBW_SINGLE_FRAME_BLACKHOLE.with(|slot| {
            *slot.borrow_mut() = Some(LatchedSingleFrameBlackhole {
                miframe,
                banks,
                last_exc_value,
                // `SwitchToBlackhole(ABORT_TOO_LONG)` / walk-abort / qmut
                // (`history.py` default `raising_exception=False`). A
                // `vable_after_residual_call` ABORT_ESCAPE latches earlier
                // via escape-flush with the residual's raising flag;
                // `abort_image_latchable_for` will not overwrite it.
                raising_exception: false,
                mirror_stack,
                root_brackets: ctx.session.borrow().open_root_brackets(),
                origin,
            });
        });
        true
    } else if ctx.fbw_mode.inline_subwalk || ctx.fbw_mode.transparent_helper_subwalk {
        // Unit-test WalkContexts leave `snapshot_sym` null, so
        // `build_paused_portal_miframe` / `multi_frame_blackhole_preflight`
        // cannot run. Stage the helper MIFrame the walk already holds so
        // tests can observe `convert_and_run_from_pyjitpl` /
        // `_copy_data_from_miframe` (`blackhole.py`) of that level.
        #[cfg(test)]
        if ctx.fbw_mode.transparent_helper_subwalk && ctx.fbw_mode.snapshot_sym.is_null() {
            return latch_test_helper_without_snapshot(ctx, resume_pc, origin, last_exc_value);
        }
        let Some((framestack, banks)) =
            build_multi_frame_miframe(ctx, resume_pc, InnermostMiframeBuild::TraceTooLong, origin)
        else {
            latchdbg!("origin={origin} mf-build-miframe");
            return false;
        };
        if ctx
            .fbw_mode
            .native_arguments
            .as_ref()
            .is_some_and(|arguments| {
                let address = std::rc::Rc::as_ptr(arguments) as usize;
                framestack
                    .frames
                    .iter()
                    .zip(&banks)
                    .any(|(frame, banks)| frame_holds_native_arguments(frame, banks, address))
            })
        {
            latchdbg!("origin={origin} mf-native-arguments");
            return false;
        }
        if !multi_frame_blackhole_preflight(ctx, &framestack, &banks, origin) {
            latchdbg!("origin={origin} mf-preflight");
            return false;
        }
        // Frame 0's operand stack is the portal virtualizable's boxes
        // (`synchronize_virtualizable` in `pyjitpl.py`), the same source as
        // the single-frame arm, which is why `ctx` (the innermost callee)
        // does not matter.  A helper entered from the portal has no
        // `first_inline()`; use the paused portal banks
        // `bind_paused_caller_regs` stored instead.
        //
        // The MIFrame stack is the convert image (`pyjitpl.py`
        // `run_blackhole_interp_to_cancel_tracing`, `blackhole.py`
        // `convert_and_run_from_pyjitpl` / `_copy_data_from_miframe`).
        // Frame 0's operand stack is the adopter's live-frame publish
        // (`capture_frame_stack_from_vable`). A reconstructed bridge-root
        // parent has no CALL offset (`call_jitcode_pc: None`), so the image
        // is missing; that is not an incomplete MIFrame.
        // `build_multi_frame_miframe` / `multi_frame_blackhole_preflight`
        // already returned above. Latch the stack anyway (same as the
        // escape-flush arm). Adopt of WalkAbort / VableEscape / TraceTooLong
        // declines and relatches when the image is missing; convert still
        // copies the walk pcs.
        let mirror_stack = if ctx.session.borrow().at_portal() {
            capture_paused_portal_mirror_stack(ctx, origin)
        } else {
            capture_root_vable_stack_image(ctx, origin)
        };
        if fbw_debug_abort_enabled() {
            let names: Vec<&str> = framestack
                .frames
                .iter()
                .map(|frame| frame.jitcode.name())
                .collect();
            let pcs: Vec<usize> = framestack.frames.iter().map(|frame| frame.pc).collect();
            eprintln!(
                "[latch-accept] origin={origin} multi-frame depth={} helper={} \
                 pc={} names={names:?} pcs={pcs:?}",
                framestack.frames.len(),
                ctx.fbw_mode.transparent_helper_subwalk,
                resume_pc,
            );
        }
        FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
            *slot.borrow_mut() = Some(LatchedMultiFrameBlackhole {
                framestack,
                banks,
                last_exc_value,
                // Same flag as the single-frame arm: the Abort this
                // latch precedes is ABORT_TOO_LONG / walk-abort / qmut.
                raising_exception: false,
                mirror_stack,
                root_brackets: ctx.session.borrow().open_root_brackets(),
                origin,
            });
        });
        true
    } else {
        latchdbg!(
            "origin={origin} no-arm framestack_empty={} inline_subwalk={}",
            ctx.session.borrow().at_portal(),
            ctx.fbw_mode.inline_subwalk
        );
        false
    }
}

/// Helper crossed `trace_limit` with a Continue snapshot.
///
/// `blackhole_if_trace_too_long` (`pyjitpl.py`) always raises
/// `SwitchToBlackhole(ABORT_TOO_LONG)`. `convert_and_run_from_pyjitpl`
/// (`blackhole.py`) copies the live helper frame when the latch published
/// one; a declined preflight lets the enclosing Python CALL latch at that
/// CALL (`latch_abort_blackhole`, origin `mod2730-too-long`).
pub(crate) fn helper_too_long_result<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    pc: usize,
) -> DispatchError {
    let ops = ctx.trace_ctx.num_recorded_ops();
    DispatchError::TraceTooLong { pc, ops }
}

/// Prepare a quasi-immutable abort raised at `resume_pc`.
///
/// RPython's `_get_opimpl_method` advances `MIFrame.pc` before calling
/// `opimpl_jit_force_quasi_immutable`; `convert_and_run_from_pyjitpl` therefore
/// resumes after the qmut marker.  Pyre synthesizes that marker immediately
/// before the residual operation it protects, so `resume_pc` is the same
/// next-to-run position.  Inline aborts capture the whole framestack; a root
/// walk latches the portal MIFrame at this jitcode pc
/// (`latch_abort_blackhole`). `convert_and_run_from_pyjitpl` (`blackhole.py`)
/// resumes that image; there is no opcode-entry stack and no Python-opcode
/// re-dispatch.
pub(crate) fn prepare_force_quasi_immutable_abort<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    resume_pc: usize,
) {
    if ctx.fbw_mode.inline_subwalk {
        // This is a new unwind, so a retained image and claim from a
        // recovered sub-walk must not replace its coordinate.
        discard_staged_abort(ctx.session);
        let latched = latch_abort_blackhole(ctx, resume_pc, "force-qmut");
        // Same ancestor splice as `walk`'s `blackhole_if_trace_too_long`
        // arm (`finish_helper_abort_latch`). `SwitchToBlackhole` resumes
        // every `metainterp.framestack` level (`convert_and_run_from_pyjitpl`);
        // portal + innermost `mutated` alone returns into the portal at the
        // next Python opcode and skips `_setitem_str_cell_known`'s store.
        if latched && ctx.fbw_mode.transparent_helper_subwalk {
            let splice_ok =
                super::inline_call::splice_active_driver_ancestors::<Sym>(ctx.trace_ctx);
            let _ = finish_helper_abort_latch(ctx.session, splice_ok);
        }
    } else {
        // Root walk, including a bridge: `opimpl_jit_force_quasi_immutable`
        // raises `SwitchToBlackhole(ABORT_FORCE_QUASIIMMUT)` and
        // `convert_and_run_from_pyjitpl` resumes this MIFrame at the jitcode
        // pc already advanced past the marker.
        let _ = latch_abort_blackhole(ctx, resume_pc, "force-qmut");
    }
    // The session flag survives recovered sub-walks; always overwrite it at
    // the raise site so a later root-frame abort cannot inherit `true`.
    // A failed helper splice discarded the image and the claim, so the
    // enclosing Python CALL may latch (`mod2730`).
    ctx.session.borrow_mut().abort_in_subwalk = if ctx.fbw_mode.transparent_helper_subwalk {
        abort_blackhole_latched()
    } else {
        ctx.fbw_mode.inline_subwalk
    };
}

/// Whether the blackhole may stop inside this remaining level instead of
/// finishing it.
///
/// `blackhole.py bhimpl_inline_call_*` calls `jitcode.fnaddr` and every
/// `bhimpl_residual_call_*` target is a linked address, so an upstream
/// blackhole never stops inside a frame. Pyre byte-interprets an
/// `inline_call_*` whose callee has only a symbolic address, and a symbolic
/// residual reached that way aborts the frame (`reject_unresolved_call`). The
/// abort hands the root's stamped coordinate to the interpreter, not this
/// level's, so the statement in flight below the root is dropped. A
/// Python-code level cannot reach such a body: the flattener emits
/// `inline_call_*` only for a fully bound callee (`fully_bound_callee_body`).
/// A transparent helper frame is entered through the indirect call instead and
/// was never vetted, so its body is read here from the positions
/// `_copy_data_from_miframe` / `setposition` actually resume at: `pc`.
/// `last_opcode_position` is added only when it is still in flight (the
/// blackhole would dispatch it). A CALL whose next instruction is already
/// `pc` has run; `run` starts at `pc` and `handle_exception_in_frame` reads
/// the `catch_exception` sitting there, so that CALL is not a start.
/// `bhimpl_catch_exception` is a no-op on the `run` path. Its `L` target is
/// followed when a reachable instruction in this frame is that catch's
/// predecessor, and, for a non-innermost level, when
/// `in_flight_callee_may_raise` so `_resume_mainloop` can deliver the
/// callee's exception to the landing catch (`_run_forever`).
/// An `OperatorTail` opens with an `inline_call_*` that only names the
/// return register and never runs.
/// `abort` is an op the codewriter could not lower; a frame that reaches one stops there.
pub(crate) fn level_may_stop_blackhole(
    frame: &majit_metainterp::MIFrame,
    in_flight_callee_may_raise: bool,
    banks: Option<&majit_metainterp::BlackholeAbortBanks>,
) -> bool {
    // `BlackholeInterpreter.run` (`blackhole.py` `_run_forever` /
    // `_resume_mainloop`) dispatches CFG successors from the resume pc,
    // including both arms of `goto_if_not*` / `switch`. After an
    // executed CALL, `blackhole_scan_root_pcs` starts at `pc` so that
    // CALL is not re-dispatched; `catch_predecessor_is_reachable` then
    // skips only that call's landing catch.
    if remaining_param_fed_residual_uncallable(frame, in_flight_callee_may_raise, banks) {
        return true;
    }
    codeless_level_may_stop_cfg(frame, in_flight_callee_may_raise)
}

/// Ancestor helpers, outermost first, may stop the blackhole. The already
/// latched innermost level is the in-flight callee of the last helper.
/// `_resume_mainloop` (`blackhole.py`) returns a newly raised exception
/// to `_run_forever`, which delivers it into the caller's landing catch
/// (`handle_exception_in_frame`).
pub(crate) fn spliced_helpers_may_stop_blackhole(helpers: &[AbortHandoffFrame]) -> bool {
    if helpers.is_empty() {
        return false;
    }
    let mut deeper_may_raise = FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(|latched| latched.framestack.frames.last())
            .map(|frame| level_may_raise(frame, false))
            .unwrap_or(true)
    });
    for helper in helpers.iter().rev() {
        if level_may_stop_blackhole(&helper.miframe, deeper_may_raise, Some(&helper.banks)) {
            return true;
        }
        deeper_may_raise = level_may_raise(&helper.miframe, deeper_may_raise);
    }
    false
}

fn codeless_level_may_stop_cfg(
    frame: &majit_metainterp::MIFrame,
    in_flight_callee_may_raise: bool,
) -> bool {
    let mut may_stop = false;
    fold_resume_facts(frame, in_flight_callee_may_raise, |facts| {
        may_stop |= facts.may_stop;
    });
    may_stop
}

/// Funcptr registers of the `residual_call_*` at `starts` that the body
/// never writes and no constant reaches: parameter-fed ones.
pub(crate) fn param_fed_residual_regs(
    jitcode: &majit_metainterp::jitcode::JitCode,
    starts: &[usize],
) -> Vec<usize> {
    use majit_jitcode::codewriter::call::{int_register_constant_sources, int_register_is_written};
    let Some(all_starts) = jitcode.startpoints.as_ref() else {
        return Vec::new();
    };
    let num_regs_i = jitcode.num_regs_i();
    let mut regs = Vec::new();
    for &pc in starts {
        let Some(op) = decode_op_at(&jitcode.code, pc) else {
            continue;
        };
        if !op.opname.starts_with("residual_call") {
            continue;
        }
        let Some(&funcptr_reg) = jitcode.code.get(pc + 1) else {
            continue;
        };
        let funcptr_reg = funcptr_reg as usize;
        if funcptr_reg >= num_regs_i {
            continue;
        }
        regs.push(funcptr_reg);
    }
    regs.sort_unstable();
    regs.dedup();
    if regs.is_empty() {
        return regs;
    }
    let written = int_register_is_written(&jitcode.code, all_starts.iter().copied(), num_regs_i);
    let register_sources = int_register_constant_sources(
        &jitcode.code,
        all_starts.iter().copied(),
        num_regs_i,
        &jitcode.constants_i,
    );
    regs.retain(|&reg| register_sources[reg].is_empty() && !written[reg]);
    regs
}

/// Remaining `residual_call_*` whose funcptr is a working register the
/// jitcode never writes: read the live word from this level's
/// `MIFrame.int_regs` (`pyjitpl.py` `registers_i`) and refuse convert
/// when it is not `is_callable_fnaddr`.
///
/// A register with static constant sources, or one that is a dest in the
/// body (`int_register_is_written`, including getfield / call results),
/// keeps the cached scan. Parameter-fed registers have neither.
/// The jitcode half is memoized in [`crate::pyjitcode::BlackholeResumeFacts`]; the live word is read on every abort.
fn remaining_param_fed_residual_uncallable(
    frame: &majit_metainterp::MIFrame,
    in_flight_callee_may_raise: bool,
    banks: Option<&majit_metainterp::BlackholeAbortBanks>,
) -> bool {
    let mut param_fed = false;
    fold_resume_facts(frame, in_flight_callee_may_raise, |facts| {
        param_fed |= facts.param_fed_residual;
    });
    if !param_fed {
        return false;
    }
    let jitcode = frame.jitcode.as_ref();
    let Some(all_starts) = jitcode.startpoints.as_ref() else {
        return false;
    };
    let remaining = match blackhole_level_starts(frame, in_flight_callee_may_raise) {
        Some(starts) => starts,
        None => all_starts.iter().copied().collect(),
    };
    param_fed_residual_regs(jitcode, &remaining)
        .into_iter()
        .any(|reg| {
            !live_int_reg_value(frame, banks, reg)
                .is_some_and(majit_jitcode::codewriter::call::is_callable_fnaddr)
        })
}

/// Live int word for a working register at convert preflight.
///
/// `MIFrame::int_value_for_blackhole` is `history.py` `AbstractValue.getint`
/// / `blackhole.py` `_copy_data_from_miframe` `box.getint()`: a `ConstInt` in
/// `int_regs[reg]` (`pyjitpl.py` `registers_i`). A non-Const box has no
/// inline word yet; the latch's `BlackholeAbortBanks.registers_i[reg]` holds
/// the concrete captured for that color.
fn live_int_reg_value(
    frame: &majit_metainterp::MIFrame,
    banks: Option<&majit_metainterp::BlackholeAbortBanks>,
    reg: usize,
) -> Option<i64> {
    if let Some(op) = frame.int_regs.get(reg).copied().flatten()
        && let Some(value) = op.inline_const_to_value()
    {
        return Some(value.as_raw_i64());
    }
    banks.and_then(|banks| banks.registers_i.get(reg).copied().flatten())
}

fn blackhole_scan_root_pcs(frame: &majit_metainterp::MIFrame) -> Vec<usize> {
    let pc = frame.pc;
    let lastop = frame.last_opcode_position;
    if lastop == pc {
        return vec![pc];
    }
    // `_copy_data_from_miframe` `setposition`s `miframe.pc`. A CALL already
    // sitting behind that pc is not re-dispatched.
    if decode_op_at(&frame.jitcode.code, lastop).is_some_and(|op| {
        (op.opname.starts_with("inline_call") || op.opname.starts_with("residual_call"))
            && op.next_pc == pc
    }) {
        return vec![pc];
    }
    vec![lastop, pc]
}

fn blackhole_level_starts(
    frame: &majit_metainterp::MIFrame,
    in_flight_callee_may_raise: bool,
) -> Option<Vec<usize>> {
    let code = &frame.jitcode.code;
    blackhole_scan_root_pcs(frame)
        .into_iter()
        .map(|start| {
            let follow_callee = in_flight_callee_may_raise && start == frame.pc;
            crate::jitcode_runtime::blackhole_resume_reachable_starts(
                code,
                start,
                follow_callee,
                Some(frame.jitcode.as_ref()),
            )
        })
        .try_fold(Vec::new(), |mut all, starts| {
            all.extend(starts?);
            Some(all)
        })
        .map(|mut starts| {
            starts.sort_unstable();
            starts.dedup();
            starts
        })
}

/// Remaining body from this level's resume pc may raise in
/// `BlackholeInterpreter`. Conservative: a `switch`, an undecodable
/// instruction, an uncaught in-flight callee, or any reachable op whose
/// `bhimpl_*` is not on the cannot-raise allow-list. Call ops consult
/// the descr EffectInfo (`call.py CallControl.getcalldescr`,
/// `effectinfo.py EffectInfo.check_can_raise`).
fn level_may_raise(frame: &majit_metainterp::MIFrame, in_flight_callee_may_raise: bool) -> bool {
    if in_flight_callee_may_raise
        && crate::jitcode_runtime::landing_catch_pc(&frame.jitcode.code, frame.pc).is_none()
    {
        return true;
    }
    let mut may_raise = false;
    fold_resume_facts(frame, in_flight_callee_may_raise, |facts| {
        if facts.switch_or_undecodable || facts.may_raise {
            may_raise = true;
        }
    });
    may_raise
}

/// Per-root-pc remaining-body facts, memoized on the jitcode when the
/// frame's body is in `MetaInterpStaticData.jitcodes`.
fn fold_resume_facts(
    frame: &majit_metainterp::MIFrame,
    in_flight_callee_may_raise: bool,
    mut visit: impl FnMut(crate::pyjitcode::BlackholeResumeFacts),
) {
    let pjc = frame
        .jitcode
        .try_index()
        .and_then(|index| i32::try_from(index).ok())
        .and_then(crate::state::pyjitcode_for_jitcode_index);
    for start in blackhole_scan_root_pcs(frame) {
        let follow_callee = in_flight_callee_may_raise && start == frame.pc;
        let facts = match pjc.as_ref() {
            Some(pjc) => pjc.blackhole_resume_facts(start, follow_callee),
            None => crate::pyjitcode::compute_blackhole_resume_facts(
                frame.jitcode.as_ref(),
                start,
                follow_callee,
            ),
        };
        visit(facts);
    }
}

fn first_raising_opname(
    frame: &majit_metainterp::MIFrame,
    in_flight_callee_may_raise: bool,
) -> Option<&'static str> {
    if in_flight_callee_may_raise
        && crate::jitcode_runtime::landing_catch_pc(&frame.jitcode.code, frame.pc).is_none()
    {
        return Some("<uncaught-callee>");
    }
    match blackhole_level_starts(frame, in_flight_callee_may_raise) {
        None => Some("<switch-or-undecodable>"),
        Some(starts) => {
            for &pc in &starts {
                match decode_op_at(&frame.jitcode.code, pc) {
                    None => return Some("<undecodable>"),
                    Some(op)
                        if !crate::jitcode_runtime::blackhole_decoded_op_cannot_raise(
                            &frame.jitcode.code,
                            &op,
                            Some(frame.jitcode.as_ref()),
                        ) =>
                    {
                        return Some(op.opname);
                    }
                    _ => {}
                }
            }
            None
        }
    }
}

fn reachable_op_labels(
    frame: &majit_metainterp::MIFrame,
    in_flight_callee_may_raise: bool,
) -> Vec<String> {
    match blackhole_level_starts(frame, in_flight_callee_may_raise) {
        None => vec!["<switch-or-undecodable>".to_string()],
        Some(starts) => starts
            .iter()
            .filter_map(|&pc| {
                decode_op_at(&frame.jitcode.code, pc).map(|op| {
                    if crate::jitcode_runtime::blackhole_op_is_call(op.opname) {
                        let info = crate::jitcode_runtime::call_op_effect_debug(
                            &frame.jitcode.code,
                            &op,
                            Some(frame.jitcode.as_ref()),
                        );
                        format!("{}@{} {info}", op.opname, pc)
                    } else {
                        format!("{}@{}", op.opname, pc)
                    }
                })
            })
            .collect(),
    }
}

/// Read-only counterpart of every adopter gate that can reject a latched
/// multi-frame image.  `ABORT_TOO_LONG` runs after the opcode's effects, so it
/// may publish the image only when the later handoff cannot fall back to entry
/// replay.  RPython needs no split preflight: `SwitchToBlackhole`
/// (`pyjitpl.py`) leaves the live framestack in place and
/// `convert_and_run_from_pyjitpl` (`blackhole.py`) continues every frame from
/// its current pc. Pyre's `BailToInterpreter` has no such handoff: a non-root
/// reject resumes the root's stamped CALL, so a remaining non-root level that
/// may stop cannot be published.
fn multi_frame_blackhole_preflight<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    framestack: &majit_metainterp::MIFrameStack,
    banks: &[majit_metainterp::BlackholeAbortBanks],
    origin: &'static str,
) -> bool {
    if ctx.trace_ctx.virtualizable_info().is_none() || ctx.fbw_mode.snapshot_sym.is_null() {
        latchdbg!("origin={origin} pf-no-vinfo-or-sym");
        return false;
    }
    let sym = unsafe { &*ctx.fbw_mode.snapshot_sym };
    let snapshot = sym.tracing_vable_frame_addr();
    let live_root = match ctx.trace_ctx.lookup_opref_concrete(sym.frame()) {
        Some(majit_ir::Value::Ref(value)) if value.0 != 0 => value.0,
        _ => sym.live_vable_frame_addr(),
    };
    let root = if live_root != 0 { live_root } else { snapshot };
    // Named by the first capability that refuses, and reported only then.
    // Emitted ahead of the test, the line announced every passing preflight
    // under the decline tag as well, so a census could not tell a rejected root
    // from an accepted one.
    let refused = if crate::state::concrete_nlocals(snapshot).is_none() {
        Some("nlocals")
    } else if crate::state::capture_frame_locals(root).is_none() {
        Some("locals")
    } else if !crate::state::can_write_back_outer_locals(ctx.trace_ctx, root) {
        Some("writeback")
    } else if !crate::state::can_publish_frame_stack(snapshot, root) {
        Some("publish")
    } else {
        None
    };
    if let Some(refused) = refused {
        latchdbg!(
            "origin={origin} pf-root-caps snapshot={snapshot:#x} root={root:#x} refused={refused}"
        );
        return false;
    }

    let mut seen = Vec::with_capacity(framestack.frames.len());
    for (index, frame) in framestack.frames.iter().enumerate() {
        let Ok(jitcode_index) = i32::try_from(frame.jitcode.index()) else {
            latchdbg!("origin={origin} pf-jitcode-index");
            return false;
        };
        let frame_reg = crate::state::portal_red_regs_at(jitcode_index).0;
        // Codeless continuation (`ctor_continuation`, `OperatorTail`):
        // `PyJitCode::from_core_degenerate` leaves `portal_frame_reg` at
        // `u16::MAX`. Skip PyFrame / virtualizable validation; keep the
        // MIFrame so `_setup_return_value_r` (`blackhole.py`) lands the
        // callee return in this level. `convert_and_run_from_pyjitpl`
        // copies every framestack level, including one without a
        // virtualizable. The remaining-body scan below covers every
        // non-root level, Python and MAX.
        if frame_reg == u16::MAX {
            continue;
        }
        let Some(frame_ptr) = banks
            .get(index)
            .and_then(|frame_banks| frame_banks.ref_word(frame_reg as usize))
        else {
            latchdbg!(
                "origin={origin} pf-frame-ptr-unset index={index}/{} jitcode={} frame_reg={frame_reg}",
                framestack.frames.len(),
                frame.jitcode.name()
            );
            return false;
        };
        let frame_ptr = frame_ptr as usize;
        let Some(stack_base) = crate::state::concrete_nlocals(frame_ptr) else {
            latchdbg!(
                "origin={origin} pf-nlocals index={index}/{} jitcode={} frame_reg={frame_reg} \
                 frame_ptr={frame_ptr:#x}",
                framestack.frames.len(),
                frame.jitcode.name()
            );
            return false;
        };
        let Some(stack_depth) = crate::state::concrete_stack_depth(frame_ptr) else {
            latchdbg!("origin={origin} pf-stack-depth");
            return false;
        };
        let Some(array_len) = crate::state::concrete_frame_array_len(frame_ptr) else {
            latchdbg!("origin={origin} pf-array-len");
            return false;
        };
        if stack_depth < stack_base
            || stack_depth > array_len
            || (index == 0 && frame_ptr != root)
            || (index > 0 && frame_ptr == root)
            || seen.contains(&frame_ptr)
        {
            latchdbg!(
                "origin={origin} pf-shape index={index}/{} jitcode={} \
                 frame_ptr={frame_ptr:#x} root={root:#x} stack_depth={stack_depth} \
                 stack_base={stack_base} array_len={array_len}",
                framestack.frames.len(),
                frame.jitcode.name()
            );
            return false;
        }
        seen.push(frame_ptr);
    }
    if seen.is_empty() {
        latchdbg!("origin={origin} pf-all-codeless");
        return false;
    }

    // Innermost first: every non-innermost level has an in-flight callee in
    // this image. `_resume_mainloop` (`blackhole.py`) can deliver that
    // callee's exception to the landing `catch_exception`. Index 0 is the
    // root: a bail there resumes at its own stamped coordinate, so it is not
    // a replay. Every deeper level, Python or MAX, is a `BailToInterpreter`
    // hole.
    let mut deeper_may_raise = false;
    for (index, frame) in framestack.frames.iter().enumerate().rev() {
        let Ok(jitcode_index) = i32::try_from(frame.jitcode.index()) else {
            latchdbg!("origin={origin} pf-jitcode-index");
            return false;
        };
        let frame_reg = crate::state::portal_red_regs_at(jitcode_index).0;
        let in_flight = deeper_may_raise;
        if index > 0 {
            // The blackhole must be able to finish this level. Declining
            // leaves `helper_too_long_decision` to latch at the enclosing CALL
            // or to keep executing. After an executed residual neither
            // fallback is valid: `SwitchToBlackhole` unwinds, and the
            // enclosing CALL would run the residual again.
            if frame_reg == u16::MAX && fbw_debug_abort_enabled() {
                let ops = reachable_op_labels(frame, in_flight);
                let raising = first_raising_opname(frame, in_flight);
                eprintln!(
                    "[codeless-scan] jitcode={} pc={} inflight={} may_raise={} raising={raising:?} ops={ops:?}",
                    frame.jitcode.name(),
                    frame.pc,
                    in_flight,
                    raising.is_some(),
                );
            }
            if level_may_stop_blackhole(frame, in_flight, banks.get(index)) {
                if frame_reg == u16::MAX {
                    latchdbg!(
                        "origin={origin} pf-codeless-symbolic-residual index={index} jitcode={} raising={:?}",
                        frame.jitcode.name(),
                        first_raising_opname(frame, in_flight)
                    );
                } else {
                    latchdbg!(
                        "origin={origin} pf-nonroot-may-stop index={index} jitcode={} raising={:?}",
                        frame.jitcode.name(),
                        first_raising_opname(frame, in_flight)
                    );
                }
                return false;
            }
            if frame_reg == u16::MAX {
                latchdbg!(
                    "origin={origin} pf-codeless-continuation index={index} jitcode={} pc={}",
                    frame.jitcode.name(),
                    frame.pc
                );
            }
        }
        deeper_may_raise = level_may_raise(frame, in_flight);
    }
    true
}

fn build_single_frame_miframe<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    jitcode: std::sync::Arc<majit_metainterp::jitcode::JitCode>,
    resume_pc: usize,
    lastop_result: Option<(char, usize, i64)>,
) -> Option<majit_metainterp::MIFrame> {
    // An MIFrame is only representable at a `-live-` anchored startpoint: the
    // blackhole reads its registers straight out of the copied banks, so a
    // coordinate whose live set cannot be decoded must decline here rather
    // than yield a frame with every register unset.  All callers pass a
    // post-call `next_pc` today, which always resolves; the precondition is
    // what keeps that true as the pc domain widens.
    let live = crate::state::try_frame_liveness_reg_indices_cached(
        i32::try_from(jitcode.index()).ok()?,
        i32::try_from(resume_pc).ok()?,
    )?;
    let mut miframe = mint_abort_handoff_miframe(jitcode.clone(), resume_pc);

    // pyjitpl.py make_result_of_lastop: the residual returned before its
    // ordinary dispatcher writeback, while `resume_pc` already points past
    // the call.  Stamp the just-produced value first: its destination is
    // normally live at `resume_pc`, but the concrete shadow still contains
    // Null/old data and must not make the all-live-color pass decline.
    if let Some((bank, color, value)) = lastop_result {
        match bank {
            'i' => *miframe.int_regs.get_mut(color)? = Some(OpRef::const_int(value)),
            'r' => {
                *miframe.ref_regs.get_mut(color)? =
                    Some(OpRef::const_ptr(majit_ir::GcRef(value as usize)))
            }
            'f' => {
                *miframe.float_regs.get_mut(color)? =
                    Some(OpRef::const_float(f64::from_bits(value as u64)))
            }
            'v' => {}
            _ => return None,
        }
    }

    // An `OpRef::None` register is an ABSENT BOX, not an unresolved one: the
    // walk never defined this color.  `blackhole.py _copy_data_from_miframe
    // _copy_data_from_miframe` copies a register only `if box`, so upstream
    // leaves the blackhole's slot exactly as unset as the MIFrame's, and the
    // drive cannot read it — every path that reaches this coordinate with the
    // color live also defines it, or the jitcode would read an undefined
    // register.  It arrives undefined here because a `-live-` set is the union
    // over the paths INTO its coordinate, and the walk took one of them.
    // Declining refused the whole image over a register nothing will read; the
    // shape it kept on the replay path is a `CALL_FUNCTION_EX` whose escape
    // fell back to a legacy replay of an already-executed frame.
    // A color that HAS a box but no recoverable concrete still declines: there
    // the drive can read it and the walk lost the value.
    for &color in &live.int {
        let color = color as usize;
        if miframe.int_regs.get(color).copied().flatten().is_some() {
            continue;
        }
        if let Some(value) = recover_int_reg_concrete(ctx, color) {
            *miframe.int_regs.get_mut(color)? = Some(OpRef::const_int(value));
        } else if ctx.concrete_registers_i.get(color).is_none() {
            return None;
        } else if ctx.registers_i.get(color)?.is_none() {
            continue;
        } else {
            return None;
        }
    }
    for &color in &live.ref_ {
        let color = color as usize;
        if miframe.ref_regs.get(color).copied().flatten().is_some() {
            continue;
        }
        let value = match ctx
            .frame_state
            .borrow()
            .concrete_registers_r
            .get(color)
            .copied()?
        {
            ConcreteValue::Ref(value) => value as i64,
            // ConcreteValue::Null is the walker's "unknown" sentinel, not a
            // proven Python null.  The register shadow never held this color's
            // concrete — recover it from the recorded box's producer (a getfield
            // chain rooted at a seeded input arg an inlined sub-walk read but
            // never concretized in this frame's shadow); decline only when even
            // that cannot resolve it.
            _ => {
                let opref = ctx.registers_r.get(color)?;
                if opref.is_none() {
                    continue;
                }
                let Some(value) = recover_ref_reg_concrete(ctx, color, opref) else {
                    return None;
                };
                value
            }
        };
        *miframe.ref_regs.get_mut(color)? = Some(OpRef::const_ptr(majit_ir::GcRef(value as usize)));
    }
    for &color in &live.float {
        let color = color as usize;
        if miframe.float_regs.get(color).copied().flatten().is_some() {
            continue;
        }
        let opref = ctx.registers_f.get(color)?;
        if opref.is_none() {
            continue;
        }
        let Some(value) = recover_float_reg_concrete(ctx, opref) else {
            return None;
        };
        *miframe.float_regs.get_mut(color)? = Some(OpRef::const_float(value));
    }

    // `_copy_data_from_miframe` (`blackhole.py`) copies every non-None box
    // of each bank over `range(num_regs_i/r/f())`. The live pass above is
    // the completeness check; this remaining walk fills every other colour
    // that still holds a box. A leftover concrete on a colour whose
    // register box is `OpRef::NONE` is not a box and is not copied.
    if !fill_remaining_miframe_register_banks(ctx, &mut miframe) {
        return None;
    }

    Some(miframe)
}

/// Concrete recovery the live-color pass uses for each bank.
fn recover_int_reg_concrete<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    color: usize,
) -> Option<i64> {
    match ctx.concrete_registers_i.get(color).copied() {
        Some(ConcreteValue::Int(value)) => Some(value),
        _ => None,
    }
}

fn recover_ref_reg_concrete<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    color: usize,
    opref: OpRef,
) -> Option<i64> {
    match ctx
        .frame_state
        .borrow()
        .concrete_registers_r
        .get(color)
        .copied()?
    {
        ConcreteValue::Ref(value) => Some(value as i64),
        _ => match ctx.trace_ctx.recover_ref_value(opref, 8) {
            Some(majit_ir::Value::Ref(gc)) => Some(gc.0 as i64),
            _ => None,
        },
    }
}

fn recover_float_reg_concrete<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    opref: OpRef,
) -> Option<f64> {
    match ctx.trace_ctx.concrete_of_opref(opref) {
        Some(majit_ir::Value::Float(value)) => Some(value),
        _ => None,
    }
}

/// Whole-bank remaining walk: every colour of each bank that still holds a
/// box, matching `fill_abort_miframe_register_banks` (no `skip_result`;
/// dest is already stamped).
fn fill_remaining_miframe_register_banks<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    miframe: &mut majit_metainterp::MIFrame,
) -> bool {
    for color in 0..miframe.int_regs.len() {
        if miframe.int_regs.get(color).copied().flatten().is_some() {
            continue;
        }
        let Some(opref) = ctx.registers_i.get(color) else {
            continue;
        };
        if opref == OpRef::NONE {
            continue;
        }
        let Some(value) = recover_int_reg_concrete(ctx, color) else {
            return false;
        };
        let Some(slot) = miframe.int_regs.get_mut(color) else {
            return false;
        };
        *slot = Some(OpRef::const_int(value));
    }
    for color in 0..miframe.ref_regs.len() {
        if miframe.ref_regs.get(color).copied().flatten().is_some() {
            continue;
        }
        let Some(opref) = ctx.registers_r.get(color) else {
            continue;
        };
        if opref == OpRef::NONE {
            continue;
        }
        let Some(value) = recover_ref_reg_concrete(ctx, color, opref) else {
            return false;
        };
        let Some(slot) = miframe.ref_regs.get_mut(color) else {
            return false;
        };
        *slot = Some(OpRef::const_ptr(majit_ir::GcRef(value as usize)));
    }
    for color in 0..miframe.float_regs.len() {
        if miframe.float_regs.get(color).copied().flatten().is_some() {
            continue;
        }
        let Some(opref) = ctx.registers_f.get(color) else {
            continue;
        };
        if opref == OpRef::NONE {
            continue;
        }
        let Some(value) = recover_float_reg_concrete(ctx, opref) else {
            return false;
        };
        let Some(slot) = miframe.float_regs.get_mut(color) else {
            return false;
        };
        *slot = Some(OpRef::const_float(value));
    }
    true
}

/// Build the `ABORT_TOO_LONG` image at an arbitrary post-step JitCode pc.
///
/// Unlike the residual-call handoff above, this coordinate need not be a
/// `-live-` marker: RPython copies the complete MIFrame banks after every
/// `run_one_step`. Requiring marker liveness here would make an effectful
/// straight-line tail unbounded again whenever the limit lands between
/// markers.
pub(crate) fn build_trace_too_long_single_frame_miframe<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    jitcode: std::sync::Arc<majit_metainterp::jitcode::JitCode>,
    resume_pc: usize,
) -> Option<AbortHandoffFrame> {
    // The blackhole `setposition`s straight onto this coordinate and dispatches
    // there, so it has to start an instruction. Dropping the `-live-`
    // requirement above widened the pc domain to every post-step position, and
    // nothing else narrows it back: a coordinate inside an instruction's
    // operands reads the next operand byte as an opcode. That is where
    // `dispatch_step: unwired opcode=0x5 pos=18 jitcode="__new__"` came from —
    // byte 5 is the result-register operand of a `residual_call_ir_r/iIRd>r`
    // spanning pc 8..19, and no build emits byte 5 as an opcode at all.
    //
    // `build_multi_frame_miframe` already declines this class for its own
    // innermost frame. A declined fill is not a rollback: `_interpret`
    // still raises `SwitchToBlackhole(ABORT_TOO_LONG)`
    // (`blackhole_if_trace_too_long`) so the enclosing CALL can latch.
    if !instruction_starts_at(&jitcode, resume_pc) {
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[s2-fill-decline] resume_pc={resume_pc} is not an instruction \
                 start in jitcode {:?} (len {})",
                jitcode.name,
                jitcode.code.len(),
            );
        }
        return None;
    }
    let miframe = mint_abort_handoff_miframe(jitcode, resume_pc);
    let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&miframe);
    fill_trace_too_long_register_banks(ctx, &mut banks)
        .then_some(AbortHandoffFrame { miframe, banks })
}

/// Whether `pc` is an instruction boundary of `jitcode`.
///
/// `startpoints` (`jitcode.py:40`) is the assembler's own record of where
/// instructions begin, and the authority the blackhole already uses for this
/// question — `blackhole.py dispatch_loop` asserts its position against it.
/// Assembled
/// jitcodes always populate it; a hand-built one leaves it `None`
/// (`jitcode.py setup(..., startpoints=None)`), so fall back to walking the
/// fallthrough layout. `decoded_ops` starts at 0 and stops at the first byte it
/// cannot decode, so a pc it never yields is either inside an instruction or
/// past a decode failure — neither is a coordinate the blackhole may dispatch
/// from. The end of the code is a boundary either way: a frame that resumes
/// there returns without dispatching.
fn instruction_starts_at(jitcode: &majit_metainterp::jitcode::JitCode, pc: usize) -> bool {
    if pc == jitcode.code.len() {
        return true;
    }
    if jitcode.startpoints.is_some() {
        jitcode.is_valid_startpoint(pc)
    } else {
        crate::jitcode_runtime::decoded_ops(&jitcode.code).any(|op| op.pc == pc)
    }
}

/// Fill every currently-known register color, matching
/// `blackhole.py:_copy_data_from_miframe`.
///
/// The vable-escape latch above still requires a `-live-` marker so the
/// blackhole can `setposition` there, but the drive can continue to a
/// `jit_merge_point` whose live set is larger than the force-pc marker, so
/// that latch also copies every register that holds a box. `ABORT_TOO_LONG`
/// is the same copy from an arbitrary post-step pc rather than a marker.
/// RPython copies all three complete MIFrame banks; do the same for this
/// abort instead of relying on the narrower resume-liveness cache.
///
/// `_copy_data_from_miframe` (`blackhole.py`) guards every bank entry
/// with `if box is not None` and has no failing path. `OpRef::NONE` is
/// upstream's `box is None` and stays unset. A leftover concrete on a
/// colour with no box is not copied: that is how a dead colour kept an
/// already-materialized `W_ListObject` in the slot `newlist_from_array`
/// reads as an array length. A colour that has a box but no concrete
/// refuses the frame (`blackhole.py` `_copy_data_from_miframe` copies
/// `box.getint()` / `getref_base()` / `getfloatstorage()`).
fn fill_trace_too_long_register_banks<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    banks: &mut majit_metainterp::BlackholeAbortBanks,
) -> bool {
    fill_abort_miframe_register_banks(
        ctx.trace_ctx,
        banks,
        ctx.registers_i,
        ctx.registers_r,
        ctx.registers_f,
        ctx.concrete_registers_i,
        &ctx.frame_state,
        None,
    )
}

/// Seed the abort banks from the walker's boxes.
///
/// Walk `0..bank len` for every colour that still holds a box
/// (`_copy_data_from_miframe` walks `range(num_regs_i/r/f())`).
/// `skip_result` is the dest of a CALL this paused parent sits on:
/// `_setup_return_value_*` writes that color when the callee finishes.
/// A colour with a box but no recoverable concrete refuses the image:
/// `_copy_data_from_miframe` (`blackhole.py`) copies `box.getint()` /
/// `getref_base()` / `getfloatstorage()`, and an unstamped FrontendOp
/// reads as 0 / NULL / 0.0.
pub(crate) fn fill_abort_miframe_register_banks(
    trace_ctx: &TraceCtx,
    banks: &mut majit_metainterp::BlackholeAbortBanks,
    registers_i: &RegisterBank,
    registers_r: &RegisterBank,
    registers_f: &RegisterBank,
    concrete_registers_i: &[ConcreteValue],
    frame_state: &WalkFrameState,
    skip_result: Option<(char, usize)>,
) -> bool {
    // Name the declining bank and color under `PYRE_FBW_DEBUG_ABORT`, the way
    // `build_multi_frame_miframe` names its own: "innermost declined" alone
    // does not say which register had no concrete.
    macro_rules! s2dbg {
        ($($a:tt)*) => {
            if fbw_debug_abort_enabled() {
                eprintln!("[s2-fill-decline] {}", format!($($a)*));
            }
        };
    }
    for color in 0..banks.registers_i.len() {
        if skip_result == Some(('i', color)) {
            continue;
        }
        let Some(opref) = registers_i.get(color) else {
            continue;
        };
        if opref == OpRef::NONE {
            continue;
        }
        if let Some(value) =
            concrete_registers_i
                .get(color)
                .copied()
                .and_then(|value| match value {
                    ConcreteValue::Int(value) => Some(value),
                    ConcreteValue::Bool(value) => Some(i64::from(value)),
                    _ => None,
                })
        {
            banks.registers_i[color] = Some(value);
            continue;
        }
        let Some(majit_ir::Value::Int(value)) = trace_ctx.concrete_of_opref(opref) else {
            s2dbg!("int color={color} opref={opref:?} has no concrete");
            return false;
        };
        banks.registers_i[color] = Some(value);
    }

    for color in 0..banks.num_refs() {
        if skip_result == Some(('r', color)) {
            continue;
        }
        let Some(opref) = registers_r.get(color) else {
            continue;
        };
        if opref == OpRef::NONE {
            continue;
        }
        let forwarded = match trace_ctx
            .lookup_opref_concrete(opref)
            .or_else(|| trace_ctx.recover_ref_value(opref, 8))
        {
            Some(majit_ir::Value::Ref(value)) => Some(value.0 as i64),
            _ => None,
        };
        let from_shadow = frame_state
            .borrow()
            .concrete_registers_r
            .get(color)
            .copied()
            .and_then(|value| match value {
                ConcreteValue::Ref(value) => Some(value as i64),
                _ => None,
            });
        // Every bool a comparison leaves in a Ref register is now a real Ref —
        // either the `space.newbool` singleton behind its truth guard or the
        // residual box — so `forwarded` reads it directly.  A raw-truth Int was
        // once written into this bank as a dead-box marker, which neither arm
        // above can represent; the color was skipped and the blackhole read
        // NULL, and `is_true(NULL)` is false, sending a `while` straight to its
        // exit arm and dropping every remaining iteration.
        if let Some(value) = forwarded.or(from_shadow) {
            let pin = owner_root_if_gc(value as usize);
            let live = pin.as_ref().map_or(value as usize, |p| p.get().0);
            banks.set_ref_word(color, live as i64);
        } else {
            s2dbg!("ref color={color} opref={opref:?} has no concrete");
            return false;
        }
    }

    for color in 0..banks.registers_f.len() {
        if skip_result == Some(('f', color)) {
            continue;
        }
        if banks.registers_f[color].is_some() {
            continue;
        }
        let Some(opref) = registers_f.get(color) else {
            continue;
        };
        if opref == OpRef::NONE {
            continue;
        }
        let Some(majit_ir::Value::Float(value)) = trace_ctx.concrete_of_opref(opref) else {
            s2dbg!("float color={color} opref={opref:?} has no concrete");
            return false;
        };
        banks.registers_f[color] = Some(value.to_bits() as i64);
    }
    true
}

/// Resume pc of a paused parent sitting on a CALL.
///
/// `_setup_return_value_*` (`blackhole.py`) writes `code[position-1]`, so
/// the parent must sit at the CALL's `next_pc`. The Python-opcode resume
/// marker is only the fallback when this frame has no CALL coordinate
/// (`descr_call` / operator tails).
pub(crate) fn paused_parent_resume_pc(
    call_jit_pc: Option<usize>,
    outer_resume_marker_jit_pc: Option<usize>,
    code: &[u8],
) -> Option<usize> {
    call_jit_pc
        .and_then(|pc| decode_op_at(code, pc).map(|op| op.next_pc))
        .or(outer_resume_marker_jit_pc)
}

/// Result-register of the CALL this paused parent sits on, if the op returns
/// a value.  `_setup_return_value_*` writes that color when the callee
/// finishes, so the captured image must leave it unset.
pub(crate) fn parent_call_result_color(
    pjc: &crate::pyjitcode::PyJitCode,
    call_jit_pc: usize,
) -> Option<(char, usize)> {
    let call = decode_op_at(&pjc.jitcode.code, call_jit_pc)?;
    let result_bank = call.result_argcode();
    if result_bank == 'v' {
        return None;
    }
    let color = pjc.jitcode.code.get(call.next_pc.checked_sub(1)?)?;
    Some((result_bank, usize::from(*color)))
}

fn parent_resume_pc(
    parent: &InlineParentFrame,
    pjc: &crate::pyjitcode::PyJitCode,
) -> Option<usize> {
    if let Some(concrete) = parent.blackhole.as_ref() {
        return Some(concrete.resume_pc);
    }
    paused_parent_resume_pc(
        parent.call_jitcode_pc,
        parent.resume_marker_jit_pc,
        &pjc.jitcode.code,
    )
}

/// One paused caller as an `MIFrame`. Prefer the CALL-site blackhole capture;
/// if that capture missed, reconstruct from the live banks `attach_live_caller`
/// stored. Continuation tails (`descr_call`, operator) own no banks: they
/// still become their own `MIFrame` at `resume_marker_jit_pc`, which is what
/// `_setup_return_value_r` (`blackhole.py`) needs so the dunder return lands
/// in the tail rather than the caller's result slot.
fn build_parent_miframe<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    parent: &InlineParentFrame,
    origin: &'static str,
    index: usize,
) -> Option<AbortHandoffFrame> {
    let Some(pjc) = crate::state::pyjitcode_for_jitcode_index(parent.jitcode_index as i32) else {
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[s2-build-decline] origin={origin} frame {index}: no pyjitcode for parent \
                 jitcode_index={}",
                parent.jitcode_index
            );
        }
        return None;
    };
    if let Some(concrete) = parent.blackhole.as_ref() {
        return copy_captured_parent_blackhole(ctx, &pjc, concrete, origin, index);
    }
    if parent.call_jitcode_pc.is_none()
        && parent.registers_i.is_none()
        && parent.registers_r.is_none()
        && parent.registers_f.is_none()
    {
        return build_codeless_continuation_parent(ctx, parent, &pjc, origin, index);
    }
    build_parent_miframe_from_live_banks(ctx, parent, &pjc, origin, index)
}

/// `MIFrame.opimpl_jit_merge_point` finishes the recursive portal before
/// `do_recursive_call`. If that call escapes, `vable_after_residual_call`
/// converts the remaining callers, with `make_result_of_lastop` already
/// applied; the completed portal must not be converted and called again.
pub(crate) fn latch_finished_callee_escape<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    result: Option<OpRef>,
) -> bool {
    let origin = "finished-callee-escape";
    let Some(mut parents) = super::resume_snapshot::finished_callee_parent_frames(ctx) else {
        return false;
    };
    let Some(mirror_stack) = capture_root_vable_stack_image(ctx, origin) else {
        return false;
    };
    let mut framestack = majit_metainterp::MIFrameStack::empty();
    let mut banks = Vec::with_capacity(parents.len());
    let parent_count = parents.len();
    for (index, parent) in parents.iter_mut().enumerate() {
        super::resume_snapshot::refresh_paused_parent_blackhole(parent);
        let Some(mut handoff) = build_parent_miframe(ctx, parent, origin, index) else {
            return false;
        };
        if index + 1 == parent_count
            && let Some(result) = result
        {
            let Some(marker) = parent.resume_marker_jit_pc else {
                return false;
            };
            match super::call_result_register(parent.jitcode_index, marker) {
                CallResultRegister::Reg('r', color) => {
                    let Some(Value::Ref(value)) = ctx.trace_ctx.concrete_of_opref(result) else {
                        return false;
                    };
                    handoff.banks.set_ref_word(color, value.0 as i64);
                }
                CallResultRegister::Void => {}
                _ => return false,
            }
        }
        framestack.push(handoff.miframe);
        banks.push(handoff.banks);
    }
    if !multi_frame_blackhole_preflight(ctx, &framestack, &banks, origin) {
        return false;
    }
    let last_exc_value = latched_last_exc_value(ctx);
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = Some(LatchedMultiFrameBlackhole {
            framestack,
            banks,
            last_exc_value,
            raising_exception: result.is_none(),
            mirror_stack: Some(mirror_stack),
            root_brackets: ctx.session.borrow().open_root_brackets(),
            origin,
        });
    });
    true
}

/// `descr_call` / operator tails: jitcode and resume pc only, no live banks.
/// Boxes are the resume `-live-` in liveness order (`resume.py` `number`).
/// `ctor_continuation` keeps the instance in `INSTANCE_REG` and `__init__`'s
/// result in `INIT_RESULT_REG`. Operator tails stamp `boxes[0]` into r0: a
/// post-return guard carries the dunder result already there, and
/// `_setup_return_value_r` still writes that slot after an in-dunder abort.
/// Format also stamps `boxes[1]` into r1, the receiver
/// `descroperation.py format` names in the TypeError.
fn build_codeless_continuation_parent<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    parent: &InlineParentFrame,
    pjc: &crate::pyjitcode::PyJitCode,
    origin: &'static str,
    index: usize,
) -> Option<AbortHandoffFrame> {
    let Some(resume_pc) = parent.resume_marker_jit_pc else {
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[s2-build-decline] origin={origin} frame {index}: continuation tail \
                 has no resume_marker_jit_pc"
            );
        }
        return None;
    };
    if !instruction_starts_at(&pjc.jitcode, resume_pc) {
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[s2-build-decline] origin={origin} frame {index}: continuation \
                 resume_pc={resume_pc} is not an instruction start"
            );
        }
        return None;
    }
    let miframe = mint_abort_handoff_miframe(pjc.jitcode.clone(), resume_pc);
    let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&miframe);
    // `blackhole.py _copy_data_from_miframe` copies the three typed banks
    // independently. A transparent helper's `parent.boxes` is the compact
    // live list in JitCode bank/color order (Int, then Ref, then Float —
    // `state.rs` `recipe_live_boxes`), not a dense Ref bank.
    if crate::state::jitcode_is_transparent_helper(parent.jitcode_index as i32) {
        let live = crate::state::try_frame_liveness_reg_indices_by_bank_at_with_jitcode_pc(
            parent.jitcode_index as i32,
            resume_pc as i32,
        )?;
        if parent.boxes.len() > live.total_len() {
            if fbw_debug_abort_enabled() {
                eprintln!(
                    "[s2-build-decline] origin={origin} frame {index}: continuation \
                     helper boxes {} exceed live colors {}",
                    parent.boxes.len(),
                    live.total_len()
                );
            }
            return None;
        }
        let result = super::call_result_register(parent.jitcode_index, resume_pc);
        let mut position = 0usize;
        for (bank, colors) in [
            ('i', live.int.as_slice()),
            ('r', live.ref_.as_slice()),
            ('f', live.float.as_slice()),
        ] {
            for &color in colors {
                let color = color as usize;
                let Some(&boxed) = parent.boxes.get(position) else {
                    if fbw_debug_abort_enabled() {
                        eprintln!(
                            "[s2-build-decline] origin={origin} frame {index}: continuation \
                             live {bank} color {color} is missing or NO_CONCRETE"
                        );
                    }
                    return None;
                };
                position += 1;
                if matches!(
                    result,
                    super::CallResultRegister::Reg(b, c) if b == bank && c == color
                ) {
                    continue;
                }
                let value = ctx.trace_ctx.concrete_of_opref(boxed);
                let mut pin = None;
                let (len, word) = match (bank, value) {
                    ('i', Some(majit_ir::Value::Int(value))) => (banks.registers_i.len(), value),
                    ('r', Some(majit_ir::Value::Ref(value)))
                        if value != majit_ir::GcRef::NO_CONCRETE =>
                    {
                        pin = owner_root_if_gc(value.0);
                        (
                            banks.num_refs(),
                            pin.as_ref().map_or(value.0, |p| p.get().0) as i64,
                        )
                    }
                    ('f', Some(majit_ir::Value::Float(value))) => {
                        (banks.registers_f.len(), value.to_bits() as i64)
                    }
                    _ => {
                        if fbw_debug_abort_enabled() {
                            eprintln!(
                                "[s2-build-decline] origin={origin} frame {index}: continuation \
                                 live {bank} color {color} is missing or NO_CONCRETE"
                            );
                        }
                        return None;
                    }
                };
                if color >= len {
                    if fbw_debug_abort_enabled() {
                        let bank_name = match bank {
                            'i' => "int",
                            'r' => "ref",
                            'f' => "float",
                            _ => unreachable!(),
                        };
                        eprintln!(
                            "[s2-build-decline] origin={origin} frame {index}: continuation \
                             {bank_name} color {color} out of range (len {len})"
                        );
                    }
                    return None;
                }
                match bank {
                    'i' => banks.registers_i[color] = Some(word),
                    'r' => banks.set_ref_word(color, word),
                    _ => banks.registers_f[color] = Some(word),
                }
                drop(pin);
            }
        }
        return Some(AbortHandoffFrame { miframe, banks });
    }
    // `_copy_data_from_miframe` (`blackhole.py`) copies every live box the
    // MIFrame holds. The only register that may still be empty is the
    // pending call result `_setup_return_value_r` has not written
    // (`pyjitpl.py` `MIFrame.make_result_of_lastop`): `INIT_RESULT_REG` on
    // a `descr_call` tail, otherwise the inline-call dest
    // `call_result_register` / `result_slot` names. Any other missing or
    // `NO_CONCRETE` live ref declines the whole image.
    let pending_result_color =
        if crate::ctor_continuation::is_installed_level(parent.jitcode_index as i32) {
            Some(crate::ctor_continuation::INIT_RESULT_REG as usize)
        } else {
            match super::call_result_register(parent.jitcode_index, resume_pc) {
                super::CallResultRegister::Reg('r', color) => Some(color),
                _ => match parent.result_slot {
                    super::CallResultSlot::At(slot) => Some(slot),
                    _ => None,
                },
            }
        };
    for (color, &boxed) in parent.boxes.iter().enumerate() {
        let gc = match ctx.trace_ctx.concrete_of_opref(boxed) {
            Some(majit_ir::Value::Ref(gc)) if gc != majit_ir::GcRef::NO_CONCRETE => gc,
            _ => {
                if pending_result_color == Some(color) {
                    continue;
                }
                if fbw_debug_abort_enabled() {
                    eprintln!(
                        "[s2-build-decline] origin={origin} frame {index}: continuation \
                         live ref color {color} is missing or NO_CONCRETE"
                    );
                }
                return None;
            }
        };
        if color >= banks.num_refs() {
            if fbw_debug_abort_enabled() {
                eprintln!(
                    "[s2-build-decline] origin={origin} frame {index}: continuation \
                     ref color {color} out of range (len {})",
                    banks.num_refs()
                );
            }
            return None;
        }
        let pin = owner_root_if_gc(gc.0);
        let live_gc = pin.as_ref().map_or(gc, |p| p.get());
        banks.set_ref_word(color, live_gc.0 as i64);
    }
    Some(AbortHandoffFrame { miframe, banks })
}

/// Whether the operator-tail resume image can be captured at all.
///
/// `capture_resumedata` (`pyjitpl.py`) requires the live framestack, the
/// virtualizable operand stack, and every paused parent to be copyable
/// before a call is entered. The same gates are what
/// [`latch_operator_tail_return`] would refuse after the dunder ran;
/// testing them first lets the walk take the ordinary residual instead of
/// replaying an effectful body.
pub(crate) fn operator_tail_resume_image_capturable<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    tail: crate::operator_continuation::OperatorTail,
    receiver: Option<OpRef>,
) -> bool {
    prepare_operator_tail_latch(ctx, None, tail, None, receiver).is_some()
}

/// Same image as [`latch_operator_tail_return`], without a result box yet.
///
/// The dunder has not run; the tail still carries its placeholder in r0.
/// Result concreteness is an execution-driven walk invariant, checked only
/// when publishing the returned box.
pub(crate) fn can_latch_operator_tail_return<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    caller: &InlineParentFrame,
    tail: crate::operator_continuation::OperatorTail,
    receiver: Option<OpRef>,
) -> bool {
    prepare_operator_tail_latch(ctx, Some(caller), tail, None, receiver).is_some()
}

/// Latch the enclosing frames, the immediate caller, and the operator tail
/// after the dunder has already returned.
///
/// `_inline_frame` has dropped, so the session framestack no longer holds
/// the tail. `convert_and_run_from_pyjitpl` / `_copy_data_from_miframe`
/// (`blackhole.py`) copy every frame, and `multi_frame_blackhole_preflight`
/// requires frame 0 to be the walked portal, so start from every existing
/// paused parent, outermost first — the same walk as
/// `build_multi_frame_miframe`. Then the immediate caller and the tail with
/// the returned box in r0. Format also carries the formatted receiver in r1
/// (`descroperation.py format`). TypeCallNew carries the `(w_type, *args)`
/// tuple in r1 (`typeobject.py descr_call`). BinopLast carries the
/// `(lhs, rhs, w_op_tag)` operand tuple in r1 (`descroperation.py binop_impl`).
/// The convert continues in the tail, which runs the operator's post-call
/// check and never re-enters the dunder.
pub(crate) fn latch_operator_tail_return<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    caller: &InlineParentFrame,
    tail: crate::operator_continuation::OperatorTail,
    result: OpRef,
    receiver: Option<OpRef>,
) -> bool {
    let Some(image) = prepare_operator_tail_latch(ctx, Some(caller), tail, Some(result), receiver)
    else {
        return false;
    };
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = Some(image);
    });
    census_record("OperatorTailReturnLatched");
    if fbw_debug_abort_enabled() {
        eprintln!("[operator-tail-return-latched] tail={}", tail.name());
    }
    true
}

/// Latch the enclosing frames, the immediate caller, and the operator tail
/// after the dunder has already raised.
///
/// `_inline_frame` has dropped, so the session framestack no longer holds
/// the tail. `convert_and_run_from_pyjitpl` (`blackhole.py`) copies every
/// frame with `raising_exception` set, so `handle_exception_in_frame` finds
/// the tail's `catch_exception` and runs the handler. Getattr's handler is
/// `bh_getattr_except`.
pub(crate) fn latch_operator_tail_raise<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    caller: &InlineParentFrame,
    tail: crate::operator_continuation::OperatorTail,
    receiver: Option<OpRef>,
) -> bool {
    let Some(mut image) = prepare_operator_tail_latch(ctx, Some(caller), tail, None, receiver)
    else {
        return false;
    };
    image.raising_exception = true;
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = Some(image);
    });
    census_record("OperatorTailRaiseLatched");
    if fbw_debug_abort_enabled() {
        eprintln!("[operator-tail-raise-latched] tail={}", tail.name());
    }
    true
}

fn prepare_operator_tail_latch<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    caller: Option<&InlineParentFrame>,
    tail: crate::operator_continuation::OperatorTail,
    result: Option<OpRef>,
    receiver: Option<OpRef>,
) -> Option<LatchedMultiFrameBlackhole> {
    let origin = "operator-tail-return";
    // `try_adopt_multi_frame_blackhole` requires the operand-stack image
    // for WalkAbort. Capture the virtualizable's boxes first so a missing
    // image publishes nothing, rather than a latch whose adopt then
    // declines into entry replay of the dunder.
    let mirror_stack = if ctx.fbw_mode.inline_subwalk {
        let Some(mirror_stack) = capture_root_vable_stack_image(ctx, origin) else {
            latchdbg!("origin={origin} mf-root-parent-stack");
            return None;
        };
        mirror_stack
    } else {
        let Some(mirror_stack) = portal_vable_frame_for_shadow(ctx)
            .and_then(|frame| capture_vable_shadow_stack_image(ctx, frame, origin))
        else {
            latchdbg!("origin={origin} shadow");
            return None;
        };
        mirror_stack
    };
    let mut framestack = majit_metainterp::MIFrameStack::empty();
    let mut banks = Vec::new();
    super::resume_snapshot::refresh_framestack_parent_blackholes(
        &mut ctx.session.borrow_mut().framestack,
    );
    let parents = {
        let session = ctx.session.borrow();
        // `capture_resumedata` numbers each framestack `MIFrame` once.
        // Flattening every `InlineFrame.parents` lists a parked helper twice
        // (`framestack_resume_parent_frames`).
        super::resume_snapshot::framestack_resume_parent_frames(&session.framestack)
    };
    // Session borrow ends before build_parent_miframe: that callee can reach a
    // collection, and walk_session_roots borrows the session mutably.
    for (index, parent) in parents.iter().enumerate() {
        let Some(handoff) = build_parent_miframe(ctx, parent, origin, index) else {
            latchdbg!("origin={origin} enclosing index={index}");
            return None;
        };
        framestack.push(handoff.miframe);
        banks.push(handoff.banks);
    }
    let enclosing = framestack.frames.len();
    if let Some(caller) = caller {
        let mut caller = caller.clone();
        super::resume_snapshot::refresh_paused_parent_blackhole(&mut caller);
        let Some(handoff) = build_parent_miframe(ctx, &caller, origin, enclosing) else {
            latchdbg!("origin={origin} caller");
            return None;
        };
        framestack.push(handoff.miframe);
        banks.push(handoff.banks);
    }
    let tail_parent = super::operator_continuation_parent_frame(tail, receiver.as_slice())?;
    // r0 is the dunder result (`_setup_return_value_r`). Keep the live word
    // on the abort banks; do not mint a ConstPtr into `boxes`. Format still
    // carries the receiver in boxes[1], which `build_codeless` copies.
    // TypeCallNew carries the `(w_type, *args)` tuple the same way.
    // BinopLast carries the `(lhs, rhs, w_op_tag)` operand tuple the same way.
    let mut result_pins = Vec::new();
    let result_word = if let Some(result) = result {
        Some(match ctx.trace_ctx.concrete_of_opref(result) {
            Some(majit_ir::Value::Ref(gc)) if gc != majit_ir::GcRef::NO_CONCRETE => {
                let pin = owner_root_if_gc(gc.0);
                let live = pin.as_ref().map_or(gc.0, |p| p.get().0);
                result_pins.push(pin);
                live as i64
            }
            Some(majit_ir::Value::Int(i)) => {
                let boxed = pyre_object::w_int_new(i);
                let pin = owner_root_if_gc(boxed as usize);
                let live = pin.as_ref().map_or(boxed as usize, |p| p.get().0);
                result_pins.push(pin);
                live as i64
            }
            _ => {
                latchdbg!("origin={origin} result-concrete");
                return None;
            }
        })
    } else {
        None
    };
    let pjc = crate::state::pyjitcode_for_jitcode_index(tail_parent.jitcode_index as i32)?;
    let tail_index = if caller.is_some() {
        enclosing + 1
    } else {
        enclosing
    };
    let mut tail_mf =
        build_codeless_continuation_parent(ctx, &tail_parent, &pjc, origin, tail_index)?;
    if let Some(word) = result_word {
        if tail_mf.banks.num_refs() == 0 {
            latchdbg!("origin={origin} result-r0");
            return None;
        }
        tail_mf.banks.set_ref_word(0, word);
    }
    framestack.push(tail_mf.miframe);
    banks.push(tail_mf.banks);
    // The preflight judges a stack that ends in a real frame below the
    // codeless tail. Without the caller the stack is not that shape yet;
    // `can_latch_operator_tail_return` runs it once the caller is built.
    if caller.is_some() && !multi_frame_blackhole_preflight(ctx, &framestack, &banks, origin) {
        return None;
    }
    let last_exc_value = latched_last_exc_value(ctx);
    let image = LatchedMultiFrameBlackhole {
        framestack,
        banks,
        last_exc_value,
        // The dunder has returned; `abort_operator_tail_after_return`
        // is a walk-abort (`SwitchToBlackhole` default False).
        raising_exception: false,
        mirror_stack: Some(mirror_stack),
        root_brackets: ctx.session.borrow().open_root_brackets(),
        origin,
    };
    drop(result_pins);
    Some(image)
}

/// Latch the paused callers plus `descr_call`'s assembler tail so a
/// tracing-time vable escape during a constructor `CALL_ASSEMBLER` resumes
/// inside `W_TypeObject.descr_call` after `get_and_call_args`.
///
/// `do_recursive_call` / `vable_after_residual_call` →
/// `SwitchToBlackhole(ABORT_ESCAPE)` (`pyjitpl.py`) blackholes the whole
/// framestack (`convert_and_run_from_pyjitpl`). `descr_call` stays on that
/// stack, checks `__init__`'s result, and returns `w_newobject`. The
/// assembler tail (`ctor_continuation` `assembler_resume_pc`) is that
/// level: instance and `__init__`'s executed return already live, then
/// `bh_check_init_returned_none` and `ref_return` of `INSTANCE_REG`. The
/// caller's CALL dest is filled by `_setup_return_value_r`, not by
/// stamping `__init__`'s return into it.
fn latch_constructor_assembler_escape<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_pc: usize,
    instance: OpRef,
    init_result: OpRef,
    last_exc_value: i64,
    raising_exception: bool,
) -> bool {
    let Some(tail_parent) = super::ctor_continuation_assembler_parent_frame(instance, init_result)
    else {
        latchdbg!("origin=ctor-assembler-escape tail");
        return false;
    };
    latch_assembler_continuation_escape(
        ctx,
        call_pc,
        tail_parent,
        None,
        last_exc_value,
        raising_exception,
        "ctor-assembler-escape",
        "ConstructorAssemblerEscapeLatched",
    )
}

/// Latch the paused callers plus `_send_ex`'s assembler tail so a
/// tracing-time vable escape during a generator-resume `CALL_ASSEMBLER`
/// resumes inside `_send_ex` after `_invoke_execute_frame`.
///
/// `opimpl_jit_merge_point` pops only the recursive portal; `_send_ex`
/// stays on the framestack, checks `frame_finished_execution`, and either
/// returns the portal result or raises `StopIteration`. The assembler tail
/// (`send_ex_continuation`) is that level: pending portal result and the
/// generator already live, then `bh_send_ex_tail` and `ref_return`.
fn latch_send_ex_assembler_escape<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_pc: usize,
    generator: OpRef,
    pending: OpRef,
    last_exc_value: i64,
    raising_exception: bool,
) -> bool {
    let Some(mut tail_parent) = super::send_ex_continuation_parent_frame(generator) else {
        latchdbg!("origin=send-ex-assembler-escape tail");
        return false;
    };
    match tail_parent.boxes.first_mut() {
        Some(slot) => *slot = pending,
        None => {
            latchdbg!("origin=send-ex-assembler-escape pending-slot");
            return false;
        }
    }
    latch_assembler_continuation_escape(
        ctx,
        call_pc,
        tail_parent,
        None,
        last_exc_value,
        raising_exception,
        "send-ex-assembler-escape",
        "SendExAssemblerEscapeLatched",
    )
}

/// Latch the paused callers plus an operator tail so a tracing-time vable
/// escape during a loop-bearing dunder's `CALL_ASSEMBLER` resumes in the
/// operator with the dunder's return pending.
#[allow(clippy::too_many_arguments)]
fn latch_operator_tail_assembler_escape<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_pc: usize,
    tail: crate::operator_continuation::OperatorTail,
    caller: InlineParentFrame,
    receiver: Option<OpRef>,
    pending: OpRef,
    last_exc_value: i64,
    raising_exception: bool,
) -> bool {
    let Some(mut tail_parent) =
        super::operator_continuation_parent_frame(tail, receiver.as_slice())
    else {
        latchdbg!("origin=operator-tail-assembler-escape tail");
        return false;
    };
    tail_parent.boxes[0] = pending;
    latch_assembler_continuation_escape(
        ctx,
        call_pc,
        tail_parent,
        Some(caller),
        last_exc_value,
        raising_exception,
        "operator-tail-assembler-escape",
        "OperatorTailAssemblerEscapeLatched",
    )
}

/// Paused callers plus a synthesised assembler-resume tail. Constructor,
/// send_ex and operator-tail `CALL_ASSEMBLER` share this latch:
/// `vable_after_residual_call` blackholes the framestack that
/// `do_recursive_call` recorded the call in.
#[allow(clippy::too_many_arguments)]
fn latch_assembler_continuation_escape<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_pc: usize,
    tail_parent: InlineParentFrame,
    caller: Option<InlineParentFrame>,
    last_exc_value: i64,
    raising_exception: bool,
    origin: &'static str,
    census: &'static str,
) -> bool {
    let mut mirror_stack = if ctx.fbw_mode.inline_subwalk {
        let Some(mirror_stack) = capture_root_vable_stack_image(ctx, origin) else {
            latchdbg!("origin={origin} mf-root-parent-stack");
            return false;
        };
        mirror_stack
    } else {
        let Some(mirror_stack) = portal_vable_frame_for_shadow(ctx)
            .and_then(|frame| capture_vable_shadow_stack_image(ctx, frame, origin))
        else {
            latchdbg!("origin={origin} shadow");
            return false;
        };
        mirror_stack
    };
    let mut framestack = majit_metainterp::MIFrameStack::empty();
    let mut banks = Vec::new();
    let parents = {
        let session = ctx.session.borrow();
        // Same numbering as `build_multi_frame_miframe`: one `MIFrame` per
        // live `WalkFrameState`, not one per stored parent list.
        super::resume_snapshot::framestack_resume_parent_frames(&session.framestack)
    };
    // Session borrow ends before build_parent_miframe: that callee can reach a
    // collection, and walk_session_roots borrows the session mutably.
    for (index, parent) in parents.iter().enumerate() {
        let Some(handoff) = build_parent_miframe(ctx, parent, origin, index) else {
            latchdbg!("origin={origin} enclosing index={index}");
            return false;
        };
        framestack.push(handoff.miframe);
        banks.push(handoff.banks);
    }
    let enclosing = framestack.frames.len();
    // The nested caller's stack array is a recorded getfield, so numbering it
    // can collect. The images taken above are plain words until they are
    // latched.
    let stack_pins: Vec<_> = mirror_stack
        .slots
        .iter()
        .map(|&slot| owner_root_if_gc(slot as usize))
        .collect();
    let bank_pins: Vec<Vec<_>> = banks
        .iter()
        .map(|bank: &majit_metainterp::BlackholeAbortBanks| {
            bank.ref_words()
                .map(|word| word.and_then(|word| owner_root_if_gc(word as usize)))
                .collect()
        })
        .collect();
    let caller = caller.or_else(|| super::compute_inline_caller_frame(ctx, call_pc).ok());
    let Some(mut caller) = caller else {
        latchdbg!("origin={origin} caller");
        return false;
    };
    for (slot, pin) in mirror_stack.slots.iter_mut().zip(&stack_pins) {
        *slot = pinned_obj(pin, *slot);
    }
    for (bank, pins) in banks.iter_mut().zip(&bank_pins) {
        for (color, pin) in pins.iter().enumerate() {
            if let Some(pin) = pin {
                bank.set_ref_word(color, pin.get().0 as i64);
            }
        }
    }
    super::refresh_paused_parent_blackhole(&mut caller);
    let Some(caller_mf) = build_parent_miframe(ctx, &caller, origin, enclosing) else {
        latchdbg!("origin={origin} caller-miframe");
        return false;
    };
    framestack.push(caller_mf.miframe);
    banks.push(caller_mf.banks);
    let Some(pjc) = crate::state::pyjitcode_for_jitcode_index(tail_parent.jitcode_index as i32)
    else {
        latchdbg!("origin={origin} tail-jitcode");
        return false;
    };
    let Some(tail_mf) =
        build_codeless_continuation_parent(ctx, &tail_parent, &pjc, origin, enclosing + 1)
    else {
        latchdbg!("origin={origin} tail-miframe");
        return false;
    };
    framestack.push(tail_mf.miframe);
    banks.push(tail_mf.banks);
    if !multi_frame_blackhole_preflight(ctx, &framestack, &banks, origin) {
        latchdbg!("origin={origin} mf-preflight");
        return false;
    }
    if fbw_debug_abort_enabled() {
        let names: Vec<&str> = framestack
            .frames
            .iter()
            .map(|frame| frame.jitcode.name())
            .collect();
        let pcs: Vec<usize> = framestack.frames.iter().map(|frame| frame.pc).collect();
        eprintln!(
            "[latch-accept] origin={origin} multi-frame depth={} \
             pc={} names={names:?} pcs={pcs:?}",
            framestack.frames.len(),
            call_pc,
        );
    }
    census_record(census);
    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
        *slot.borrow_mut() = Some(LatchedMultiFrameBlackhole {
            framestack,
            banks,
            last_exc_value,
            raising_exception,
            mirror_stack: Some(mirror_stack),
            root_brackets: ctx.session.borrow().open_root_brackets(),
            origin,
        });
    });
    true
}

fn copy_captured_parent_blackhole<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    pjc: &crate::pyjitcode::PyJitCode,
    concrete: &InlineParentBlackhole,
    origin: &'static str,
    index: usize,
) -> Option<AbortHandoffFrame> {
    let miframe = mint_abort_handoff_miframe(pjc.jitcode.clone(), concrete.resume_pc);
    let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&miframe);
    for &(color, value) in &concrete.int_values {
        let bank_len = banks.registers_i.len();
        let Some(slot) = banks.registers_i.get_mut(color) else {
            if fbw_debug_abort_enabled() {
                eprintln!(
                    "[s2-build-decline] origin={origin} frame {index}: int color {color} \
                     out of range (len {bank_len})"
                );
            }
            return None;
        };
        *slot = Some(value);
    }
    for (color, value) in &concrete.ref_values {
        let color = *color;
        let value = value.get();
        let bank_len = banks.num_refs();
        if color >= bank_len {
            if fbw_debug_abort_enabled() {
                eprintln!(
                    "[s2-build-decline] origin={origin} frame {index}: ref color {color} \
                     out of range (len {bank_len})"
                );
            }
            return None;
        }
        let pin = owner_root_if_gc(value as usize);
        let live = pin.as_ref().map_or(value as usize, |p| p.get().0);
        banks.set_ref_word(color, live as i64);
    }
    for &(color, opref) in &concrete.float_values {
        let Some(majit_ir::Value::Float(value)) = ctx.trace_ctx.concrete_of_opref(opref) else {
            if fbw_debug_abort_enabled() {
                eprintln!(
                    "[s2-build-decline] origin={origin} frame {index}: float opref {opref:?} \
                     not a stamped Float"
                );
            }
            return None;
        };
        let bank_len = banks.registers_f.len();
        let Some(slot) = banks.registers_f.get_mut(color) else {
            if fbw_debug_abort_enabled() {
                eprintln!(
                    "[s2-build-decline] origin={origin} frame {index}: float color {color} \
                     out of range (len {bank_len})"
                );
            }
            return None;
        };
        *slot = Some(value.to_bits() as i64);
    }
    Some(AbortHandoffFrame { miframe, banks })
}

fn build_parent_miframe_from_live_banks<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    parent: &InlineParentFrame,
    pjc: &crate::pyjitcode::PyJitCode,
    origin: &'static str,
    index: usize,
) -> Option<AbortHandoffFrame> {
    let Some(resume_pc) = parent_resume_pc(parent, pjc) else {
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[s2-build-decline] origin={origin} frame {index}: parent.blackhole None \
                 and no CALL resume pc (continuation tail / capture missing)"
            );
        }
        return None;
    };
    if !instruction_starts_at(&pjc.jitcode, resume_pc) {
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[s2-build-decline] origin={origin} frame {index}: resume_pc={resume_pc} \
                 is not an instruction start"
            );
        }
        return None;
    }
    let (Some(registers_i), Some(registers_r), Some(registers_f), Some(frame_state)) = (
        parent.registers_i.as_ref(),
        parent.registers_r.as_ref(),
        parent.registers_f.as_ref(),
        parent.frame_state.as_ref(),
    ) else {
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[s2-build-decline] origin={origin} frame {index}: parent.blackhole None \
                 and no live banks (descr_call / operator continuation)"
            );
        }
        return None;
    };
    let result = parent
        .call_jitcode_pc
        .and_then(|pc| parent_call_result_color(pjc, pc));
    let miframe = mint_abort_handoff_miframe(pjc.jitcode.clone(), resume_pc);
    let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&miframe);
    if !fill_abort_miframe_register_banks(
        ctx.trace_ctx,
        &mut banks,
        registers_i,
        registers_r,
        registers_f,
        &[],
        frame_state,
        result,
    ) {
        if fbw_debug_abort_enabled() {
            eprintln!("[s2-build-decline] origin={origin} frame {index}: live banks fill declined");
        }
        return None;
    }
    Some(AbortHandoffFrame { miframe, banks })
}

#[derive(Clone, Copy)]
enum InnermostMiframeBuild {
    LiveMarker(Option<(char, usize, i64)>),
    TraceTooLong,
}

/// The innermost frame is the callee `ctx` is actively sub-walking. In a
/// sub-walk its identity lives in `inline_callee_consts` — the copied
/// `snapshot_sym` still points at the outer portal, so resolving off it
/// pins the OUTER jitcode while `resume_pc` and the concrete banks are the
/// callee's, landing the resume mid-op in the wrong code. Resolve the
/// callee's own jitcode so all three share its coordinate space; fall back
/// to `snapshot_sym` for a top-level (non-sub-walk) abort. A translated
/// helper is its own `MIFrame` (`pyjitpl.py` `_interpret` /
/// `blackhole.py` `convert_and_run_from_pyjitpl`): use that helper's
/// jitcode, not the enclosing Python one.
pub(crate) fn innermost_walk_jitcode<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Option<std::sync::Arc<majit_metainterp::jitcode::JitCode>> {
    if ctx.fbw_mode.transparent_helper_subwalk {
        helper_jitcode_arc(ctx.fbw_mode.transparent_helper_jitcode_index?)
    } else if let Some(consts) = ctx.inline_callee_consts {
        crate::state::pyjitcode_for_jitcode_index(consts.jitcode_index)
            .map(|pjc| pjc.jitcode.clone())
    } else if !ctx.fbw_mode.snapshot_sym.is_null() {
        unsafe {
            let jitcode = (*ctx.fbw_mode.snapshot_sym).jitcode();
            if jitcode.is_null() {
                None
            } else {
                Some((&(*jitcode).payload).jitcode.clone())
            }
        }
    } else {
        None
    }
}

fn build_multi_frame_miframe<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    resume_pc: usize,
    innermost_build: InnermostMiframeBuild,
    origin: &'static str,
) -> Option<(
    majit_metainterp::MIFrameStack,
    Vec<majit_metainterp::BlackholeAbortBanks>,
)> {
    macro_rules! s2dbg {
        ($($a:tt)*) => {
            if fbw_debug_abort_enabled() {
                eprintln!("[s2-build-decline] {}", format!($($a)*));
            }
        };
    }
    // The build's one success report.  It has to carry its own tag: a census
    // groups these lines by their `[…-decline]` prefix, so a completed build
    // announced under that prefix is counted as a refusal.
    macro_rules! s2built {
        ($($a:tt)*) => {
            if fbw_debug_abort_enabled() {
                eprintln!("[s2-build-ok] {}", format!($($a)*));
            }
        };
    }
    if !ctx.session.borrow().at_portal() {
        super::resume_snapshot::refresh_framestack_parent_blackholes(
            &mut ctx.session.borrow_mut().framestack,
        );
    }
    let session = ctx.session.borrow();
    let mut frames = majit_metainterp::MIFrameStack::empty();
    let mut banks = Vec::new();
    if session.at_portal() {
        if !ctx.fbw_mode.transparent_helper_subwalk {
            s2dbg!(
                "origin={origin} framestack empty depth={} transparent_helper_subwalk={}",
                session.framestack.len(),
                ctx.fbw_mode.transparent_helper_subwalk
            );
            return None;
        }
        let paused = session
            .framestack
            .last()
            .and_then(|frame| frame.paused_live());
        drop(session);
        let Some(portal) = build_paused_portal_miframe(ctx, paused.as_ref(), origin) else {
            s2dbg!("origin={origin} paused-portal declined");
            return None;
        };
        frames.push(portal.miframe);
        banks.push(portal.banks);
    } else {
        // `opencoder.py` `capture_resumedata` / `_ensure_parent_resumedata`
        // numbers each `MIFrame` once. Helper levels store the immediate
        // caller, and a helper-reached portal stores that chain again
        // (`recursive_portal_inline_parents`). Identity is the live
        // `WalkFrameState` Rc (`framestack_resume_parent_frames`).
        let parents = super::resume_snapshot::framestack_resume_parent_frames(&session.framestack);
        drop(session);
        for (index, parent) in parents.iter().enumerate() {
            let Some(handoff) = build_parent_miframe(ctx, parent, origin, index) else {
                return None;
            };
            frames.push(handoff.miframe);
            banks.push(handoff.banks);
        }
    }

    let Some(innermost_jitcode) = innermost_walk_jitcode(ctx) else {
        s2dbg!("origin={origin} innermost jitcode unresolved");
        return None;
    };
    let innermost = match innermost_build {
        InnermostMiframeBuild::LiveMarker(lastop_result) => {
            build_single_frame_miframe(ctx, innermost_jitcode, resume_pc, lastop_result)
                .map(abort_handoff_from_minted)
        }
        InnermostMiframeBuild::TraceTooLong => {
            build_trace_too_long_single_frame_miframe(ctx, innermost_jitcode, resume_pc)
        }
    };
    let Some(innermost) = innermost else {
        s2dbg!("origin={origin} innermost build_single_frame_miframe declined");
        return None;
    };
    frames.push(innermost.miframe);
    banks.push(innermost.banks);
    s2built!(
        "origin={origin} BUILT multi-frame depth={}",
        frames.frames.len()
    );
    Some((frames, banks))
}

/// TLS cell pointer for the store-journal root area: the undo stays armed
/// from force time until the abort epilogue consumes it, and its slots can be
/// the ONLY reference to pre-walk locals the flush displaced — the area
/// walker forwards them across any minor collection on that whole window
/// (the resume-ref-roots stack cannot cover it: the residual's post-call
/// `pop_resume_ref_roots_to` truncates past a force-time push).
pub(crate) fn escape_flush_undo_cell_ptr() -> *const std::cell::RefCell<Option<EscapeFlushUndo>> {
    ESCAPE_FLUSH_UNDO.with(|cell| cell as *const _)
}

thread_local! {
    /// The concrete `PyFrame` the innermost inline sub-walk is executing, or
    /// `None` outside one.  Set by [`InlineConcreteFrameGuard`], and held as
    /// a translated-livevar root rather than a raw pointer, the way
    /// [`ResidualFrameChainGuard`] holds the `topframeref` it displaces.
    static INLINE_CONCRETE_FRAME: std::cell::RefCell<
        Option<majit_gc::shadow_stack::OwnerRootGuard>,
    > = const { std::cell::RefCell::new(None) };

    /// The concrete frame currently published on the interpreter chain by a
    /// live [`ResidualFrameChainGuard`], or null.  Distinct from
    /// [`INLINE_CONCRETE_FRAME`], which stays set across the whole sub-walk.
    pub(super) static PUBLISHED_INLINE_FRAME: std::cell::Cell<*mut pyre_interpreter::PyFrame> =
        const { std::cell::Cell::new(std::ptr::null_mut()) };
    /// The inline level's own locals shadow, published alongside
    /// [`PUBLISHED_INLINE_FRAME`] for the duration of one residual call.
    ///
    /// A force inside the residual runs from `force_pyframe`, which reaches
    /// only the `TraceCtx`; `virtualizable.py write_boxes` writes the array of
    /// the virtualizable it forces, so the level's own slot source has to be
    /// reachable there. Publish the shared owner, not a raw pointer into its
    /// RefCell: writeback may collect and forward the same shadow's fields.
    pub(super) static PUBLISHED_INLINE_SHADOW: std::cell::RefCell<Option<PublishedInlineShadow>> =
        const { std::cell::RefCell::new(None) };

    /// The frame a live [`LiveLastInstrGuard`] published the executing pc onto,
    /// with the resume coordinate it displaced.
    pub(super) static PUBLISHED_LAST_INSTR: std::cell::Cell<Option<PublishedLastInstr>> =
        const { std::cell::Cell::new(None) };
}

/// One level's published inline frame (`virtualizable.py write_boxes`).
pub(super) enum PublishedInlineShadow {
    /// Slots still held in the walk's `CalleeLocalsShadow`.
    Pending(super::WalkFrameState),
    /// `write_boxes` already wrote this frame (its address) in this
    /// residual; a later force of the same frame is a no-op.
    Written(usize),
}

/// See [`PUBLISHED_LAST_INSTR`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PublishedLastInstr {
    pub(super) frame: usize,
    /// What the guard writes back when the residual returns.
    pub(super) saved: isize,
}

/// The four inline-frame slots of the attempt being parked
/// (`fbw_state::park_walk_tls`). A nested attempt gets a fresh MetaInterp
/// upstream (`warmstate.py bound_reached`), so it sees no outer inlined
/// frame; leaving these set makes it re-enter the outer frame.
pub(super) struct ParkedInlineFrameTls {
    concrete_frame: Option<majit_gc::shadow_stack::OwnerRootGuard>,
    published_frame: *mut pyre_interpreter::PyFrame,
    published_shadow: Option<PublishedInlineShadow>,
    published_last_instr: Option<PublishedLastInstr>,
}

pub(super) fn take_inline_frame_tls() -> ParkedInlineFrameTls {
    ParkedInlineFrameTls {
        concrete_frame: INLINE_CONCRETE_FRAME.with(|c| c.borrow_mut().take()),
        published_frame: PUBLISHED_INLINE_FRAME.with(|c| c.replace(std::ptr::null_mut())),
        published_shadow: PUBLISHED_INLINE_SHADOW.with(|c| c.borrow_mut().take()),
        published_last_instr: PUBLISHED_LAST_INSTR.with(|c| c.replace(None)),
    }
}

pub(super) fn restore_inline_frame_tls(parked: ParkedInlineFrameTls) {
    INLINE_CONCRETE_FRAME.with(|c| *c.borrow_mut() = parked.concrete_frame);
    PUBLISHED_INLINE_FRAME.with(|c| c.set(parked.published_frame));
    PUBLISHED_INLINE_SHADOW.with(|c| *c.borrow_mut() = parked.published_shadow);
    PUBLISHED_LAST_INSTR.with(|c| c.set(parked.published_last_instr));
}

pub(crate) fn published_inline_frame_cell_ptr()
-> *const std::cell::Cell<*mut pyre_interpreter::PyFrame> {
    PUBLISHED_INLINE_FRAME.with(|c| c as *const _)
}

pub(crate) fn published_last_instr_cell_ptr() -> *const std::cell::Cell<Option<PublishedLastInstr>>
{
    PUBLISHED_LAST_INSTR.with(|c| c as *const _)
}

pub(crate) fn published_inline_shadow_cell_ptr()
-> *const std::cell::RefCell<Option<PublishedInlineShadow>> {
    PUBLISHED_INLINE_SHADOW.with(|c| c as *const _)
}

pub(crate) fn unflushed_escaped_callee_cell_ptr() -> *const std::cell::Cell<usize> {
    UNFLUSHED_ESCAPED_CALLEE.with(|c| c as *const _)
}

pub(crate) fn active_frame_escape_cell_ptr() -> *const std::cell::Cell<Option<usize>> {
    ACTIVE_FRAME_ESCAPE.with(|c| c as *const _)
}

/// Forward a raw managed address the way `walk_session_roots` forwards
/// `recording_frame_ptr`. `executioncontext.py topframeref` and `pyjitpl.py`
/// MIFrame boxes are GC edges; these TLS copies of the same word have to
/// move with the object.
pub(super) fn visit_raw_gc_addr(slot: &mut usize, visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    if *slot == 0 {
        return;
    }
    let mut root = majit_ir::GcRef(*slot);
    visitor(&mut root);
    *slot = root.0;
}

fn visit_pyframe_ptr(
    slot: &mut *mut pyre_interpreter::PyFrame,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    if slot.is_null() {
        return;
    }
    let mut addr = *slot as usize;
    visit_raw_gc_addr(&mut addr, visitor);
    *slot = addr as *mut pyre_interpreter::PyFrame;
}

fn walk_published_inline_shadow(
    shadow: &mut Option<PublishedInlineShadow>,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    if let Some(PublishedInlineShadow::Written(addr)) = shadow {
        visit_raw_gc_addr(addr, visitor);
    }
}

fn walk_published_last_instr(
    published: &mut Option<PublishedLastInstr>,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    if let Some(published) = published {
        visit_raw_gc_addr(&mut published.frame, visitor);
    }
}

impl ParkedInlineFrameTls {
    pub(super) fn walk_roots(&mut self, visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
        visit_pyframe_ptr(&mut self.published_frame, visitor);
        walk_published_inline_shadow(&mut self.published_shadow, visitor);
        walk_published_last_instr(&mut self.published_last_instr, visitor);
    }
}

/// Live walk-TLS copies of the published inline frame, last-instr, shadow
/// `Written` address, unflushed escaped callee, and active escape target.
/// `parked_stack` is the owner's cell; these pointers are too
/// (`rthread.py` `_trace_tlref`).
pub(crate) fn walk_live_inline_frame_addr_cells(
    published_frame: *const std::cell::Cell<*mut pyre_interpreter::PyFrame>,
    published_shadow: *const std::cell::RefCell<Option<PublishedInlineShadow>>,
    published_last_instr: *const std::cell::Cell<Option<PublishedLastInstr>>,
    unflushed_escaped_callee: *const std::cell::Cell<usize>,
    active_frame_escape: *const std::cell::Cell<Option<usize>>,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    // SAFETY: the owner is synchronously collecting or STW-quiesced; each
    // pointer is the cell published in `FbwStoreJournalRootArea`.
    let published = unsafe { &mut *(*published_frame).as_ptr() };
    visit_pyframe_ptr(published, visitor);
    let shadow = unsafe { &mut *(*published_shadow).as_ptr() };
    walk_published_inline_shadow(shadow, visitor);
    let last_instr = unsafe { &mut *(*published_last_instr).as_ptr() };
    walk_published_last_instr(last_instr, visitor);
    let unflushed = unsafe { &mut *(*unflushed_escaped_callee).as_ptr() };
    visit_raw_gc_addr(unflushed, visitor);
    if let Some(frame) = unsafe { &mut *(*active_frame_escape).as_ptr() }.as_mut() {
        visit_raw_gc_addr(frame, visitor);
    }
}

/// Preserve the instruction that raised when a residual-call traceback hook
/// has finalized the currently published frame.  On PyPy the dispatch loop's
/// `last_instr` store precedes `handle_operation_error`, so there is no older
/// resume coordinate to restore after that exception leaves the frame.
pub(super) fn finalize_published_last_instr(frame: usize, last_instr: isize) {
    PUBLISHED_LAST_INSTR.with(|slot| {
        if let Some(published) = slot.get()
            && published.frame == frame
        {
            slot.set(Some(PublishedLastInstr {
                saved: last_instr,
                ..published
            }));
        }
    });
    ESCAPE_FLUSH_UNDO.with(|slot| {
        if let Some(undo) = slot.borrow_mut().as_mut()
            && undo.frame == frame
        {
            undo.last_instr = last_instr;
        }
    });
}

/// `_opimpl_setfield_vable`'s heap half for the recording walk.  While a
/// residual runs concretely the live frame must name the EXECUTING opcode, so
/// that a frame reader inside the callee reports the line the opcode is on —
/// what `eval.rs` `frame.last_instr = pc` gives an interpreted opcode.  The
/// walk dispatches opcodes itself instead of through `execute_opcode_step`, so
/// nothing else advances the field and the frame still carries the pc of the
/// last resume point; `_warnings::setup_context` then keys its registry on
/// that line and re-issues a warning the interpreted run already deduplicated.
///
/// Restored on the way out, because `last_instr` doubles as the resume
/// coordinate: `flush_walk_end_state_to_frame_inner` writes `resume_py_pc - 1`
/// and the escape guard's resume pc is this same pc, so the two meanings
/// differ by exactly one and may only coexist for the residual's duration.
/// Leaving the executing value behind makes an abort replay one opcode late.
struct LiveLastInstrGuard {
    /// Re-read on drop: the object may have moved, and the publication cell
    /// it is compared against is forwarded by the root area.
    frame: DisplacedFrameAddr,
    saved: isize,
    prev: Option<PublishedLastInstr>,
    /// `prev.frame`, rooted while this guard displaces it.
    prev_frame: Option<DisplacedFrameAddr>,
}

impl LiveLastInstrGuard {
    /// Publishes onto the frame `py_pc` indexes.  Inside an inline sub-walk
    /// that is the callee's concrete frame, NOT the walk's virtualizable: a
    /// sub-walk's pc is in the callee's code, and writing it onto the outer
    /// frame strands that frame's replay on a stack depth it never had.
    fn enter(live_frame: usize, py_pc: u32, inline_py_pc: Option<u32>) -> Option<Self> {
        let inline = current_inline_concrete_frame() as *mut pyre_interpreter::PyFrame;
        // The frame and the pc have to name the same code.  Retargeting the
        // frame to the callee while keeping the caller's executing pc
        // publishes a pc from the CALLER's code onto the callee's frame.
        let (frame, py_pc) = match (inline.is_null(), inline_py_pc) {
            (false, Some(callee_pc)) => (inline, callee_pc),
            (false, None) => (inline, py_pc),
            (true, _) => (live_frame as *mut pyre_interpreter::PyFrame, py_pc),
        };
        Self::enter_frame(frame, py_pc)
    }

    fn enter_frame(frame: *mut pyre_interpreter::PyFrame, py_pc: u32) -> Option<Self> {
        if frame.is_null() {
            return None;
        }
        let saved = unsafe { (*frame).last_instr };
        unsafe { (*frame).last_instr = py_pc as isize };
        // Save/restore rather than set/clear: a residual can run user code that
        // records a nested walk whose own residual enters a second guard, and
        // clearing on the inner drop would leave the still-live outer
        // publication invisible — `capture_escape_flush_undo` would then snapshot
        // the executing pc as if it were the outer frame's resume coordinate.
        // Same discipline as [`InlineConcreteFrameGuard`] and
        // [`ResidualFrameChainGuard`].
        let prev = PUBLISHED_LAST_INSTR.with(|slot| {
            slot.replace(Some(PublishedLastInstr {
                frame: frame as usize,
                saved,
            }))
        });
        let prev_frame = prev.map(|published| DisplacedFrameAddr::new(published.frame));
        Some(Self {
            frame: DisplacedFrameAddr::new(frame as usize),
            saved,
            prev,
            prev_frame,
        })
    }
}

impl Drop for LiveLastInstrGuard {
    fn drop(&mut self) {
        let frame = self.frame.get();
        let prev = self.prev.map(|published| PublishedLastInstr {
            frame: self
                .prev_frame
                .as_ref()
                .map_or(published.frame, DisplacedFrameAddr::get),
            ..published
        });
        let restore = PUBLISHED_LAST_INSTR.with(|slot| {
            let current = slot.replace(prev);
            current
                .filter(|published| published.frame == frame)
                .map_or(self.saved, |published| published.saved)
        });
        // An armed [`capture_escape_flush_undo`] means this residual forced
        // the portal.  `virtualizable.py force_now` on TOKEN_TRACING_RESCALL
        // writes nothing, so the executing `last_instr` the guard published
        // stays; restoring the pre-call resume pc would move the live frame
        // off the jitcode-pc image `write_box_at` already stored.
        // `frame` is the rooted, current address; `undo.frame` keeps the
        // capture-time word, so compare against the undo's own root.
        let flushed = ESCAPE_FLUSH_UNDO.with(|slot| {
            slot.borrow()
                .as_ref()
                .is_some_and(|undo| undo.current_frame() == frame)
        });
        if !flushed {
            unsafe { (*(frame as *mut pyre_interpreter::PyFrame)).last_instr = restore };
        }
    }
}

/// Names the frame an inline sub-walk executes concretely for the duration of
/// that sub-walk.  Publishing it on the interpreter chain is left to
/// [`ResidualFrameChainGuard`], which brackets only the residual calls.
pub(crate) struct InlineConcreteFrameGuard(Option<majit_gc::shadow_stack::OwnerRootGuard>);

impl InlineConcreteFrameGuard {
    pub(crate) fn enter(frame: *mut pyre_interpreter::PyFrame) -> Self {
        // Set unconditionally, the empty case included: a nested sub-walk
        // whose seed block bailed has no frame of its own, and inheriting the
        // enclosing callee's frame would publish it for the inner callee's
        // residuals — resolving one level too shallow, the error this guard
        // exists to stop.  An empty slot makes `ResidualFrameChainGuard::enter`
        // publish nothing.
        //
        // The displaced root stays in this guard, so the enclosing level's
        // frame keeps its own root for the whole nested sub-walk.
        let entered = (!frame.is_null())
            .then(|| majit_gc::shadow_stack::OwnerRootGuard::new(majit_ir::GcRef(frame as usize)));
        Self(INLINE_CONCRETE_FRAME.with(|slot| slot.replace(entered)))
    }
}

impl Drop for InlineConcreteFrameGuard {
    fn drop(&mut self) {
        INLINE_CONCRETE_FRAME.with(|slot| *slot.borrow_mut() = self.0.take());
    }
}

/// `executioncontext.py enter` / `leave` around one concretely executed
/// residual call of an inline sub-walk.
///
/// Inlining a call elides the callee's real call sequence, so nothing
/// publishes the callee frame.  PyPy can leave the chain alone — its
/// metainterp never runs the callee for real while tracing — but the walker
/// does, and a residual that reads the chain (`sys._getframe`, a traceback)
/// would otherwise observe the caller as the running frame and resolve one
/// level too shallow.  Scoped to the call itself so the walk's own frame
/// bookkeeping outside it is untouched.
///
/// The displaced caller is parked in `frame.f_backref` and nowhere else:
/// `executioncontext.py enter` writes it there and `leave` reads it back off
/// the frame it is leaving, so the guard needs no saved copy of its own.  That
/// is also what keeps the value rooted — `f_backref` is a traced `Type::Ref`
/// field, so a minor collection inside the residual forwards a nursery
/// `JitVirtualRef` in place, where a raw copy in this struct would go stale.
/// Parking it on the shared shadow stack instead, which this guard used to do,
/// made its restore a LIFO slot the residual could not publish across: the
/// scope is one residual call, so anything the callee pushed sat above the
/// guard's own index and was truncated away when the guard exited.
struct ResidualFrameChainGuard {
    ec: *mut pyre_interpreter::PyExecutionContext,
    /// A root, not a raw copy.  The callee frame an inline sub-walk executes
    /// is a nursery allocation (`emit_new_pyframe_inline_with_params` ->
    /// `NewWithVtable`), so a minor collection inside the residual relocates
    /// it and `Drop`'s `f_backref` / `escaped()` reads would follow a stale
    /// address.  The collector forwards `OWNER_ROOTS` in place
    /// (`shadow_stack::walk_roots`), which is the same reason
    /// [`current_inline_concrete_frame`] reads its frame back out of a root
    /// rather than out of a copy.  Rooting is also why this can be an owner
    /// root and not a shadow-stack slot: the shadow stack is LIFO and the
    /// residual publishes across this scope.
    frame_root: majit_gc::shadow_stack::OwnerRootGuard,
    previous_published: DisplacedFrameAddr,
    previous_shadow: Option<PublishedInlineShadow>,
    /// The address of a displaced `PublishedInlineShadow::Written`.
    previous_shadow_written: Option<DisplacedFrameAddr>,
    /// Whether this guard performed the chain write, so `Drop` restores only
    /// what it changed.  False when `frame` is already top or an ancestor.
    entered: bool,
    /// Whether this guard displaced [`PUBLISHED_INLINE_FRAME`] / shadow.
    /// The portal call's chain publish (`enter_chain_only`) leaves the walk's
    /// inline frame as the escape target (`flush_active_frame_escape`).
    displaced_published: bool,

    /// `executioncontext.py leave`'s `got_exception`: the frame's own
    /// execution ended in an exception.  Only a guard whose scope IS that
    /// execution sets it (the portal call's frame); a frame that merely runs
    /// a raising residual carries on into its handler lookup.
    got_exception: std::cell::Cell<bool>,
}

/// Whether `frame` is already `topframeref` or an ancestor of it, walking
/// `f_backref` without forcing (`executioncontext.py` moves those slots with
/// no parens).
fn unforced_ec_chain_contains(
    topframeref: *mut pyre_interpreter::PyFrame,
    frame: *mut pyre_interpreter::PyFrame,
) -> bool {
    let mut cur = pyre_interpreter::executioncontext::vref_referent(topframeref);
    while !cur.is_null() {
        if std::ptr::eq(cur, frame) {
            return true;
        }
        cur = unsafe { pyre_interpreter::executioncontext::vref_referent((*cur).f_backref) };
    }
    false
}

impl ResidualFrameChainGuard {
    fn enter(frame: usize, shadow: Option<super::WalkFrameState>) -> Option<Self> {
        Self::enter_published(frame, frame, shadow)
    }

    /// [`Self::enter`] with the word `topframeref` takes named separately:
    /// the frame itself, or the `jit.virtual_ref` the trace recorded for it.
    fn enter_published(
        frame: usize,
        published: usize,
        shadow: Option<super::WalkFrameState>,
    ) -> Option<Self> {
        Self::enter_published_with(frame, published, shadow, true)
    }

    /// `executioncontext.py enter` on the chain only: `vm.py` `getframe` /
    /// `gettopframe_nohidden` see `published` while the executor runs
    /// `do_recursive_call`. The walk's inline frame stays the
    /// [`PUBLISHED_INLINE_FRAME`] escape target so a read of the portal
    /// callee is not `vable_after_residual_call`'s abort.
    fn enter_chain_only(frame: usize, published: usize) -> Option<Self> {
        Self::enter_published_with(frame, published, None, false)
    }

    fn enter_published_with(
        frame: usize,
        published: usize,
        shadow: Option<super::WalkFrameState>,
        displace_published: bool,
    ) -> Option<Self> {
        let frame = frame as *mut pyre_interpreter::PyFrame;
        if frame.is_null() {
            return None;
        }
        let ec = pyre_interpreter::call::getexecutioncontext()
            as *mut pyre_interpreter::PyExecutionContext;
        if ec.is_null() {
            return None;
        }
        let saved_topframeref = unsafe { (*ec).topframeref() };
        // `executioncontext.py` `enter` never re-links a frame already on the
        // chain: `interp_jit.py` puts `jit_merge_point` on `PyFrame.dispatch`,
        // below `execute_frame`'s enter, so a residual runs inside that
        // still-open activation. This guard is the concrete half of that enter
        // for a walker residual. A nested `execute_frame` the residual itself
        // runs (class body, dunder) leaves the inlined frame as an ancestor of
        // the new top; writing `frame.f_backref = topframeref` then stores the
        // descendant into the ancestor and closes a cycle. Drop restores
        // `topframeref` from that slot and does not put the previous caller
        // back, so the cycle survives the residual. Compare the unforced
        // referent: forcing would clear `TOKEN_TRACING_RESCALL` and
        // `tracing_after_residual_call` would read that as a callee escape.
        let entered = !unforced_ec_chain_contains(saved_topframeref, frame);
        if entered {
            // `executioncontext.py enter`: `frame.f_backref = self.topframeref`
            // then `self.topframeref = jit.virtual_ref(frame)`.  The portal
            // call's recorded enter (`record_ec_enter_virtual_ref`) is
            // recorded-only; this write is the concrete half so `vm.py`
            // `getframe` / `gettopframe_nohidden` see the callee while the
            // executor runs `do_recursive_call`.
            pyre_object::gc_hook::try_gc_write_barrier(frame as pyre_object::gc_hook::GCREF);
            majit_gc::bh_probe_note_store(
                frame as usize,
                crate::frame_layout::PYFRAME_F_BACKREF_OFFSET,
                2,
            );

            unsafe {
                (*frame).f_backref = saved_topframeref;
                (*ec).set_topframeref(published as *mut pyre_interpreter::PyFrame);
            }
        }
        // The walk's inline frame is the escape target
        // (`flush_active_frame_escape`). A portal chain publish names a
        // different frame on `topframeref` (`vm.py` `getframe`) and must
        // not steal that target, or a read of the portal callee is
        // `vable_after_residual_call`'s abort.
        let (previous_published, previous_shadow) = if displace_published {
            // `CalleeLocalsShadow::fold_retired`: publish `Written` so a later
            // force does not flush the pre-force slots over the heap array.
            let installed = shadow.map(|state| {
                let fold_retired = state
                    .borrow()
                    .callee_shadow
                    .as_ref()
                    .is_some_and(CalleeLocalsShadow::fold_retired);
                if fold_retired {
                    PublishedInlineShadow::Written(frame as usize)
                } else {
                    PublishedInlineShadow::Pending(state)
                }
            });
            (
                PUBLISHED_INLINE_FRAME.with(|slot| slot.replace(frame)),
                PUBLISHED_INLINE_SHADOW.with(|slot| slot.replace(installed)),
            )
        } else {
            (std::ptr::null_mut(), None)
        };
        let previous_shadow_written = match previous_shadow {
            Some(PublishedInlineShadow::Written(addr)) => Some(DisplacedFrameAddr::new(addr)),
            _ => None,
        };

        Some(Self {
            ec,
            frame_root: majit_gc::shadow_stack::OwnerRootGuard::new(majit_ir::GcRef(
                frame as usize,
            )),
            previous_published: DisplacedFrameAddr::new(previous_published as usize),
            previous_shadow,
            previous_shadow_written,
            entered,
            displaced_published: displace_published,
            got_exception: std::cell::Cell::new(false),
        })
    }

    /// The execution this guard brackets left through an exception.
    /// `executioncontext.py leave` consumes `got_exception` with
    /// `frame.escaped` when marking `f_back`.
    fn note_got_exception(&self) {
        self.got_exception.set(true);
    }

    /// The frame as the collector last left it.  Every read below goes through
    /// here rather than through a field, so a residual that collected cannot
    /// hand `Drop` an address from before the move.
    fn frame(&self) -> *mut pyre_interpreter::PyFrame {
        self.frame_root.get().0 as *mut pyre_interpreter::PyFrame
    }
}

impl Drop for ResidualFrameChainGuard {
    fn drop(&mut self) {
        unsafe {
            // `executioncontext.py leave` restores `topframeref` from
            // `frame.f_backref` when this guard wrote the chain.
            if self.displaced_published {
                let previous_published =
                    self.previous_published.get() as *mut pyre_interpreter::PyFrame;
                PUBLISHED_INLINE_FRAME.with(|slot| slot.set(previous_published));
                let mut previous_shadow = self.previous_shadow.take();
                if let (Some(PublishedInlineShadow::Written(addr)), Some(written)) = (
                    previous_shadow.as_mut(),
                    self.previous_shadow_written.as_ref(),
                ) {
                    *addr = written.get();
                }
                PUBLISHED_INLINE_SHADOW.with(|slot| slot.replace(previous_shadow));
            }
            if self.entered {
                // `executioncontext.py leave`: `self.topframeref = frame.f_backref`
                // (no parens).  The value `enter` displaced was written to
                // `f_backref`, so a collection during the residual forwarded
                // it in place.
                (*self.ec).set_topframeref((*self.frame()).f_backref);
            }
            let frame = self.frame();
            // Keep the nursery frame rooted until `topframeref` is restored;
            // a collection inside the residual forwarded it in place.
            let _ = self.frame_root.get();
            // `executioncontext.py leave`: `if frame.escaped or got_exception:`
            // then `f_back = frame.f_backref()` (`pyframe.py` `get_f_back`)
            // and `f_back.mark_as_escaped`. A frame handed to application
            // code (`vm.py` `getframe`) keeps a reference to its caller, so
            // the caller must stay materialised. `propagate_portal_frame_escape`
            // is the compiled-portal copy of this arm.
            if (*frame).escaped() || self.got_exception.get() {
                let f_back = (*frame).get_f_back();
                if !f_back.is_null() {
                    (*f_back).mark_as_escaped();
                }
            }
        }
    }
}

struct ActiveFrameEscapeGuard {
    prev: Option<DisplacedFrameAddr>,
}

impl ActiveFrameEscapeGuard {
    fn enter(frame: usize) -> Self {
        let current = (frame != 0).then_some(frame);
        Self {
            prev: ACTIVE_FRAME_ESCAPE
                .with(|slot| slot.replace(current))
                .map(DisplacedFrameAddr::new),
        }
    }
}

impl Drop for ActiveFrameEscapeGuard {
    fn drop(&mut self) {
        let prev = self.prev.as_ref().map(DisplacedFrameAddr::get);
        ACTIVE_FRAME_ESCAPE.with(|slot| slot.set(prev));
    }
}

/// Consume the classification recorded by the most recent matched escape and
/// tally which disjunct owns this token clear.
pub fn attribute_last_escape_force() {
    if let Some(callee_only) = LAST_ESCAPE_WAS_CALLEE_ONLY.with(|c| c.take()) {
        use crate::trace::fbw_diag;
        fbw_diag::bump(if callee_only {
            fbw_diag::ESCAPE_FORCE_BY_CALLEE_ONLY
        } else {
            fbw_diag::ESCAPE_FORCE_BY_PORTAL
        });
    }
}

/// Pair `virtualizable.py tracing_before_residual_call` with
/// `tracing_after_residual_call` when the walk returns `Err` between them.
///
/// `record_forced_inline_locals_before_call` and `record_call` sit after
/// the before-stamp and before `vable_after_residual_call`. A `?` there
/// leaves `TOKEN_TRACING_RESCALL` on the live frame. RPython's
/// `do_residual_call` aborts the whole `MetaInterp` and the next
/// `initialize_virtualizable` / `clear_vable_token` clears it; a pyre
/// helper subwalk `Err` can residualize again on the same recorder
/// (`residualize_inline_call_via_fnaddr`) without that clear.
struct ResidualTokenPairGuard {
    obj_slot: *mut i64,
    token_offset: usize,
    roots_depth: Option<usize>,
    disarmed: bool,
}

impl ResidualTokenPairGuard {
    fn idle() -> Self {
        Self {
            obj_slot: std::ptr::null_mut(),
            token_offset: 0,
            roots_depth: None,
            disarmed: true,
        }
    }

    fn arm(obj_slot: *mut i64, token_offset: usize, roots_depth: usize) -> Self {
        Self {
            obj_slot,
            token_offset,
            roots_depth: Some(roots_depth),
            disarmed: false,
        }
    }

    fn disarm(&mut self) {
        self.disarmed = true;
        self.roots_depth = None;
        self.obj_slot = std::ptr::null_mut();
    }
}

impl Drop for ResidualTokenPairGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        if !self.obj_slot.is_null() {
            unsafe {
                let ptr = *self.obj_slot as *mut u8;
                if !ptr.is_null() {
                    let token_ptr = ptr.add(self.token_offset) as *mut usize;
                    if *token_ptr
                        == majit_metainterp::virtualizable::token_tracing_rescall() as usize
                    {
                        *token_ptr = 0;
                    }
                }
            }
        }
        if let Some(depth) = self.roots_depth.take() {
            majit_gc::shadow_stack::pop_resume_ref_roots_to(depth);
        }
    }
}

/// `pyjitpl.py vable_after_residual_call`: after a residual that may force,
/// `vinfo.tracing_after_residual_call(virtualizable_boxes[-1])`. A cleared
/// token is `SwitchToBlackhole(Counters.ABORT_ESCAPE, raising_exception=True)`.
fn vable_after_residual_call(vable_obj: usize) -> bool {
    if vable_obj == 0 {
        return false;
    }
    let info = crate::frame_layout::build_pyframe_virtualizable_info();
    unsafe { info.tracing_after_residual_call(vable_obj as *mut u8) }
}

/// The frame [`flush_active_frame_escape`] forced without writing, if any.
///
/// A blackhole chain that has one of these as a level would run that level
/// against an array the force never materialized, so the adopt declines and
/// the walk keeps the legacy escape/replay path.
pub(crate) fn unflushed_escaped_callee() -> usize {
    UNFLUSHED_ESCAPED_CALLEE.with(|slot| slot.get())
}

/// Clear the record at the start of a walk, so a frame forced by an earlier
/// walk cannot decline this one's adopt.
pub(crate) fn reset_unflushed_escaped_callee() {
    UNFLUSHED_ESCAPED_CALLEE.with(|slot| slot.set(0));
}

/// `virtualizable.py write_boxes` for one published inline frame.
///
/// `Some(true)` — the shadow named `frame` and the write landed, or
/// `write_boxes` already wrote this frame in this residual.
/// `Some(false)` — a shadow was present and the write declined.  A pending
/// shadow that names a different frame is put back unchanged.
/// `None` — this slot has nothing for `frame` (never published, or it holds
/// another frame's written address).
fn materialize_published_callee_locals(frame: *mut pyre_interpreter::PyFrame) -> Option<bool> {
    enum Read {
        WrittenSame,
        Absent,
        Pending(super::WalkFrameState),
    }

    let frame_addr = frame as usize;
    // Leave a `Written` marker in the slot.  Taking it would make a second
    // force of the same frame look unpublished (`force_virtualizable_if_necessary`
    // on a token that is still 0 is a no-op, and `write_boxes` writes once).
    let read = PUBLISHED_INLINE_SHADOW.with(|slot| {
        let mut guard = slot.borrow_mut();
        match guard.take() {
            Some(PublishedInlineShadow::Written(written)) => {
                let same = written == frame_addr;
                *guard = Some(PublishedInlineShadow::Written(written));
                if same {
                    Read::WrittenSame
                } else {
                    Read::Absent
                }
            }
            Some(PublishedInlineShadow::Pending(state)) => Read::Pending(state),
            None => Read::Absent,
        }
    });
    let state = match read {
        Read::WrittenSame => return Some(true),
        Read::Absent => return None,
        Read::Pending(state) => state,
    };
    // The shadow describes ONE level's frame.  Only that frame may be
    // written from it: a nested residual publishes its own, and writing one
    // level's slots onto another's array would replace live values with
    // unrelated ones.  A mismatch puts the pending shadow back so the level
    // it does name can still be written.
    let matches_frame = state
        .borrow()
        .callee_shadow
        .as_ref()
        .is_some_and(|shadow| shadow.concrete_frame == frame_addr);
    if !matches_frame {
        PUBLISHED_INLINE_SHADOW.with(|slot| {
            slot.replace(Some(PublishedInlineShadow::Pending(state)));
        });
        return Some(false);
    }
    // `CalleeLocalsShadow::fold_retired`: heap array already authoritative.
    let fold_retired = state
        .borrow()
        .callee_shadow
        .as_ref()
        .is_some_and(CalleeLocalsShadow::fold_retired);
    if fold_retired {
        PUBLISHED_INLINE_SHADOW.with(|slot| {
            slot.replace(Some(PublishedInlineShadow::Written(frame_addr)));
        });
        return Some(true);
    }
    if super::flush_callee_locals_region(&state, frame) {
        // `tracing_after_residual_call` sees a cleared `virtual_token`.
        // This mark is that signal for the published inline callee: step 3
        // of `do_residual_call` records the forcing stores before
        // `direct_call_may_force`. `WrittenSame` keeps the mark from here.
        if let Some(shadow) = state.borrow_mut().callee_shadow.as_mut() {
            shadow.locals_forced = true;
        }
        PUBLISHED_INLINE_SHADOW.with(|slot| {
            slot.replace(Some(PublishedInlineShadow::Written(frame_addr)));
        });
        Some(true)
    } else {
        // The region could not be supplied.  Leave the slot empty so a later
        // force still declines rather than resuming on the unwritten array.
        Some(false)
    }
}

/// Whether `frame` is the traced virtualizable this residual armed
/// (`expected == frame`), so its tracing token must be forced.
///
/// `virtualizable.py force_virtualizable_if_necessary` forces only when that
/// object's own `vable_token` is set, then `force_now`.  `pyjitpl.py
/// vable_after_residual_call` reads `virtualizable_boxes[-1]` and raises
/// `SwitchToBlackhole(ABORT_ESCAPE)` only when `tracing_after_residual_call`
/// says that object escaped.  A published inline frame is not that object:
/// it is built with `vable_token: 0`.  `virtualizable.py write_boxes` writes
/// that frame's fields, on a loop and on a bridge, and the portal token
/// stays.  An escaped virtualref is `pyjitpl.py vrefs_after_residual_call`:
/// stop tracking that vref and do not raise `ABORT_ESCAPE`.
/// `executioncontext.py leave` still marks the caller when the frame escaped.
///
/// The walk holds the published frame's slots in `CalleeLocalsShadow`, and a
/// reader inside the residual would otherwise see nulls.  A successful write
/// leaves the heap matching the shadow and returns false.  A shadow that
/// cannot supply the region still returns true: the blackhole adopt declines
/// rather than resuming on the unwritten array (`UNFLUSHED_ESCAPED_CALLEE`).
/// That decline is not a trace-kind test.
///
/// Any other frame a residual callee inspects returns false.  A matched
/// portal frame escaped and must be forced; `virtualizable.py force_now` on
/// TOKEN_TRACING_RESCALL writes nothing.
pub fn flush_active_frame_escape(ctx: &TraceCtx, frame: *mut pyre_interpreter::PyFrame) -> bool {
    // `pyjitpl.py vable_after_residual_call` aborts only on the portal
    // virtualizable (`virtualizable_boxes[-1]`). An inlined frame is a
    // `jit.virtual_ref` (`executioncontext.py enter`); forcing it is
    // `virtualref.py force_virtual` TOKEN_TRACING_RESCALL, then
    // `vrefs_after_residual_call` / `stop_tracking_virtualref`.

    let escaped_published = PUBLISHED_INLINE_FRAME.with(|slot| {
        let published = slot.get();
        // Match only.  `f_back.mark_as_escaped` is
        // `executioncontext.py leave`, recorded by `walker_ec_leave`
        // (`pyjitpl.py` `setfield_gc` + `heapcache.setfield`).  Writing
        // the bit here is a concrete store the heapcache does not
        // see (`heapcache.py invalidate_unescaped` keeps an unescaped
        // allocation's constructor `flags=0`).
        !published.is_null() && std::ptr::eq(published, frame)
    });
    ACTIVE_FRAME_ESCAPE.with(|slot| {
        let Some(expected) = slot.get() else {
            return false;
        };
        let escaped_portal = expected == frame as usize;
        if escaped_published && !escaped_portal {
            use crate::trace::fbw_diag;
            fbw_diag::bump(fbw_diag::ESCAPE_PUBLISHED_CALLEE_ONLY);
            LAST_ESCAPE_WAS_CALLEE_ONLY.with(|c| c.set(Some(true)));
            ctx.force_virtualref_of_object_during_tracing(frame as usize);
            // `virtualizable.py write_boxes` writes the array of the frame
            // being forced; the portal flush below is keyed on the traced
            // virtualizable, so this arm writes the inlined frame the residual
            // handed out (`materialize_published_callee_locals`, once per
            // residual).
            let written = matches!(materialize_published_callee_locals(frame), Some(true));
            if !written {
                UNFLUSHED_ESCAPED_CALLEE.with(|slot| slot.set(frame as usize));
            }
            return false;
        }
        if escaped_portal {
            use crate::trace::fbw_diag;
            if escaped_published {
                fbw_diag::bump(fbw_diag::ESCAPE_PORTAL_AND_PUBLISHED_CALLEE);
            } else {
                fbw_diag::bump(fbw_diag::ESCAPE_PORTAL_ONLY);
            }
            LAST_ESCAPE_WAS_CALLEE_ONLY.with(|c| c.set(Some(false)));
            // `virtualizable.py force_now` on TOKEN_TRACING_RESCALL writes
            // nothing: `_opimpl_setfield_vable` / `_opimpl_setarrayitem_vable`
            // already `synchronize_virtualizable_at` → `write_box_at`, so the
            // live frame already holds the stack and scalars at this jitcode
            // pc.  Returning true is the matched-guard report
            // `tracing_after_residual_call` / `pyjitpl.py
            // vable_after_residual_call` use to clear the token and raise
            // `SwitchToBlackhole(ABORT_ESCAPE)`.
            //
            // The capture arms [`LiveLastInstrGuard`] to keep the executing
            // `last_instr` after the residual (the guard would otherwise
            // restore the pre-call resume pc) and gives the walk-end replay
            // leg a restore image.  It does not rewrite the live frame.
            capture_escape_flush_undo(expected);
            return true;
        }
        false
    })
}

/// Snapshot the frame region a successful escape flush overwrites (the whole
/// `locals_cells_stack_w` array plus `last_instr`/`valuestackdepth`).  GC:
/// the store-journal root area walks the armed capture's slots in place (see
/// [`escape_flush_undo_cell_ptr`]).  A second force in the same residual
/// keeps the OLDEST capture (the true pre-flush state); staleness across walk
/// attempts is impossible — the walk-start reset discards any leftover.
fn capture_escape_flush_undo(frame: usize) {
    ESCAPE_FLUSH_UNDO.with(|slot| {
        let mut slot = slot.borrow_mut();
        match slot.as_ref() {
            // Keep the oldest capture for the SAME frame (true pre-flush state).
            Some(existing) if existing.frame == frame => return,
            // A capture for a different frame is a stale leftover from an
            // unwound path; its frame may be dead — drop without restoring.
            Some(_) => *slot = None,
            None => {}
        }
        let pf = unsafe { &*(frame as *const pyre_interpreter::PyFrame) };
        // With a [`LiveLastInstrGuard`] live on this frame the field holds the
        // EXECUTING pc, not the resume coordinate.  The undo exists to hand a
        // legacy replay a pristine pre-flush frame, and a replay needs the
        // resume pc — so capture the value the guard displaced.
        let last_instr = PUBLISHED_LAST_INSTR
            .with(|slot| slot.get())
            .filter(|published| published.frame == frame)
            .map_or(pf.last_instr, |published| published.saved);
        *slot = Some(EscapeFlushUndo {
            frame,
            frame_root: owner_root_if_gc(frame),
            last_instr,
            valuestackdepth: pf.valuestackdepth,
            slots: locals_w!(pf).as_slice().to_vec(),
            flush_image: Vec::new(),
        });
    });
}

/// Report what the post-residual refresh left behind under `PYRE_FBW_DEBUG_ABORT`.
///
/// Every point that publishes walk state to the frame -- the escape flush, the
/// walk-end flush, the resume image, the undo restore -- writes the shadow over
/// the locals region.  `flush_image` is the region as the flush left it, so a
/// slot that has moved since is exactly one the residual wrote.
fn report_post_residual_shadow<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    live_frame: usize,
    frame_root: Option<&majit_gc::shadow_stack::OwnerRootGuard>,
    before: Option<&[pyre_object::PyObjectRef]>,
) {
    let diag = fbw_debug_abort_enabled();
    if !diag {
        return;
    }
    let base = match ctx.trace_ctx.virtualizable_info() {
        Some(info) => info.num_static_extra_boxes,
        None => return,
    };
    let heap = ctx.trace_ctx.diag_virtualizable_heap_ptr();
    // Baseline for "what the residual wrote".  A flush rewrote the locals region
    // from the shadow, so once there is a flush image that is the only sound
    // baseline: measuring from before the call would report the flush's own
    // stores as the residual's.  Measured, that difference is the loop
    // variable -- the flush writes it, the residual does not -- and adopting it
    // makes the compiled loop re-read its counter out of the array, one
    // iteration ahead.  With no flush the frame was never rewritten, so the
    // pre-call image is exact.
    let flushed = ESCAPE_FLUSH_UNDO.with(|slot| {
        let slot = slot.borrow();
        slot.as_ref()
            .filter(|undo| {
                (undo.frame == live_frame || undo.current_frame() == live_frame)
                    && !undo.flush_image.is_empty()
            })
            .map(|undo| undo.flush_image.clone())
    });
    let baseline: &[pyre_object::PyObjectRef] = match (flushed.as_deref(), before) {
        (Some(image), _) => image,
        (None, Some(image)) => image,
        (None, None) => {
            if diag {
                eprintln!("[fbw-post-residual] skip=no-baseline frame={live_frame:#x}");
            }
            return;
        }
    };
    let origin = if flushed.is_some() {
        "flush"
    } else {
        "pre-call"
    };
    if live_frame == 0 {
        if diag {
            eprintln!("[fbw-post-residual] skip=no-live-frame origin={origin}");
        }
        return;
    }
    // `flush_image.clone` above can collect. Re-read the owner root after
    // that allocation; the address argument is the word from before it.
    let frame = frame_root.map(|root| root.get().0).unwrap_or(live_frame);
    let pf = unsafe { &*(frame as *const pyre_interpreter::PyFrame) };
    let live = locals_w!(pf).as_slice();
    let n = live.len().min(baseline.len());
    let moved: Vec<(usize, pyre_object::PyObjectRef)> = (0..n)
        .filter(|&i| live[i] != baseline[i])
        .map(|i| (i, live[i]))
        .collect();
    if moved.is_empty() {
        return;
    }
    if diag {
        let stale: Vec<usize> = moved
            .iter()
            .filter(|(abs, live)| {
                ctx.trace_ctx
                    .virtualizable_entry_at(base + abs)
                    .is_none_or(|(_, v)| {
                        crate::state::boxed_slot_value_for_type(majit_ir::Type::Ref, &v) != *live
                    })
            })
            .map(|(abs, _)| *abs)
            .collect();
        eprintln!(
            "[fbw-post-residual] origin={origin} heap={heap:#x} frame={frame:#x} same={} moved={:?} shadow_stale={stale:?}",
            heap == frame,
            moved.iter().map(|(abs, _)| *abs).collect::<Vec<_>>(),
        );
    }
}

/// The frame a residual argument gives a live view of, following the one
/// wrapper a bound read puts in the way.
///
/// `p["x"]` hands the proxy to the residual directly, but `p.get("x")` binds
/// the method first and the CALL then carries a `Method` whose `__self__` is
/// the proxy.  Nothing deeper is followed: a wrapper that hides the receiver
/// from the residual's own arguments hides it from the compiled call too.
fn proxy_viewed_frame(obj: pyre_object::PyObjectRef) -> Option<pyre_object::PyObjectRef> {
    use pyre_interpreter::pyframe::frame_locals_proxy::viewed_frame;
    if obj.is_null() {
        return None;
    }
    // `llmodel.py check_is_object` / `gctypelayout.py T_IS_RPYTHON_INSTANCE`:
    // offset 0 is a class pointer only for an OBJECT-layout instance.
    // An rstr `STR` word is still a GC object (`Utf8Str.hash` at 0).
    if !majit_gc::check_is_object(majit_ir::GcRef(obj as usize)) {
        return None;
    }
    if unsafe { (*obj).ob_type.is_null() } {
        return None;
    }
    if let Some(frame) = viewed_frame(obj) {
        return Some(frame);
    }
    let receiver = unsafe { pyre_object::is_method(obj) }
        .then(|| unsafe { pyre_object::w_method_get_self(obj) })
        .filter(|recv| !recv.is_null())?;
    if !majit_gc::check_is_object(majit_ir::GcRef(receiver as usize)) {
        return None;
    }
    viewed_frame(receiver)
}

/// Whether a residual's Ref-bank operands may hold something other than an
/// object, so reading a type off one is not sound.
///
/// The operand list carries one word per `arg_types()` entry, which is a list
/// of objects only where every parameter is one machine word wide.  Two
/// families break that, and neither call is executed by the walk:
///
/// * a helper published with a parameter wider than a slot, which
///   [`pyre_interpreter::is_abi_unsound_argument_residual`] names;
/// * an un-lowered helper, whose funcbox is a symbolic hash rather than an
///   address and whose Rust signature nothing checked — `get_and_call_function`
///   takes `args_w: &[PyObjectRef]`, so its fourth Ref slot holds half of a
///   slice rather than an object.
///
/// [`try_execute_residual_call_via_executor_inner`] declines both on the same test,
/// but it runs after this write-back, so the scan cannot wait for its answer.
/// A one-word `'r'` operand that is a GC object still need not be an
/// OBJECT-layout instance; [`proxy_viewed_frame`] consults
/// [`majit_gc::check_is_object`] (`llmodel.py check_is_object`) before a
/// type load. `BIGINT_FNADDRS` stays here because a `*mut BigInt` is not a
/// GC object and has no header to consult.
fn residual_operands_are_not_all_objects<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    allboxes: &[OpRef],
) -> bool {
    let Some(&funcbox) = allboxes.first() else {
        return false;
    };
    let Some(majit_ir::Value::Int(addr)) = ctx.trace_ctx.box_value(funcbox) else {
        // A funcbox the walk cannot read is one it cannot classify, and the
        // executor declines on the same condition.
        return true;
    };
    majit_jitcode::codewriter::call::is_symbolic_fnaddr(addr)
        || pyre_interpreter::is_abi_unsound_argument_residual(addr as usize)
        || BIGINT_FNADDRS.contains(&addr)
}

/// Whether `obj` is a live proxy onto `frame_ptr`, or a type-9
/// `GcArray(OBJECTPTR)` that holds one.
///
/// `call_builtin_code_positional` publishes its `&[PyObjectRef]` as one array
/// word, so a proxy handed to `__getitem__` sits in that array rather than as
/// a direct CALL argument.
fn residual_arg_views_traced_proxy(obj: pyre_object::PyObjectRef, frame_ptr: usize) -> bool {
    if proxy_viewed_frame(obj).is_some_and(|frame| frame as usize == frame_ptr) {
        return true;
    }
    if obj.is_null() || (obj as usize) < majit_gc::header::GcHeader::SIZE {
        return false;
    }
    let header = unsafe {
        &*((obj as usize - majit_gc::header::GcHeader::SIZE) as *const majit_gc::header::GcHeader)
    };
    if header.type_id() != pyre_object::PY_OBJECT_ARRAY_GC_TYPE_ID {
        return false;
    }
    let items = unsafe { &*(obj as *const pyre_object::FixedObjectArray) }.as_slice();
    items.iter().any(|&item| {
        !item.is_null() && proxy_viewed_frame(item).is_some_and(|frame| frame as usize == frame_ptr)
    })
}

/// A residual the walk must not invoke: the residual ABI cannot describe its
/// signature.
///
/// [`pyre_interpreter::is_abi_unsound_argument_residual`] and
/// [`pyre_interpreter::is_abi_unsound_result_residual`] name helpers published
/// through the unsound hatches. Runtime helpers (`CallKw`, `BinaryOp`, the
/// portal shim, `bh_*`) stay executable; their addresses are bound by the
/// helper registry, not the unsound lists.
fn residual_fnaddr_is_not_executable(addr: usize) -> bool {
    pyre_interpreter::is_abi_unsound_argument_residual(addr)
        || pyre_interpreter::is_abi_unsound_result_residual(addr)
}

/// Word-ABI funcbox of a `residual_call_*` or a conditional call.
///
/// A pointer loaded from a field is the function's own entry; the residual
/// call needs the word-ABI one (`majit_ir::helper_fnaddr::word_entry`).
/// `handle_regular_indirect_call` has promoted the pointer, so its entry is a
/// Constant too. `handle_residual_indirect_call` leaves the pointer red: the
/// compiled call may meet another function than the traced one, so the
/// conversion is recorded.
///
/// A descr with a call stub passes the pointer itself to the stub
/// ([`fn_ptr_stub_subst`]). The word-ABI entry then only keys
/// `bytecode_for_address`, which looks at a Constant.
fn word_funcptr<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    descr_index: usize,
    funcptr: OpRef,
) -> OpRef {
    let traced = match ctx.trace_ctx.box_value(funcptr) {
        Some(majit_ir::Value::Int(addr)) => Some((addr, majit_ir::helper_fnaddr::word_entry(addr))),
        _ => None,
    };
    if funcptr.is_constant() {
        return match traced {
            Some((addr, word)) if word != addr => ctx.trace_ctx.const_int(word),
            _ => funcptr,
        };
    }
    if ctx.raw_descrs.fn_ptr_stub_at(descr_index).is_some() {
        return funcptr;
    }
    let convert = majit_ir::helper_fnaddr::word_entry as *const ();
    let effect = majit_ir::EffectInfo::new(
        majit_ir::ExtraEffect::ElidableCannotRaise,
        majit_ir::OopSpecIndex::None,
    );
    match traced {
        Some((addr, word)) => ctx.trace_ctx.call_typed_with_effect_pure(
            OpCode::CallI,
            convert,
            &[funcptr],
            &[Type::Int],
            Type::Int,
            effect,
            &[
                majit_ir::Value::Int(convert as usize as i64),
                majit_ir::Value::Int(addr),
            ],
            majit_ir::Value::Int(word),
        ),
        None => ctx
            .trace_ctx
            .call_int_typed_with_effect(convert, &[funcptr], &[Type::Int], effect),
    }
}

/// Write the traced frame's locals region out before a residual that reads it
/// through a live `FrameLocalsProxy`.
///
/// The proxy reads the frame's ARRAY, while a recording walk holds those locals
/// in the virtualizable's boxes.  The `f_locals` getter fold already writes the
/// region out when it hands a proxy over
/// (`specialize.rs walker_write_back_standard_frame_locals`), but a proxy is a
/// live view and outlives that write: bind one before a loop the JIT afterwards
/// compiles and every later read answers with what the local held at the bind.
/// Measured at `N=4000`, `p = f_locals` outside the loop and `p["x"]` in the
/// body reads 1041 -- the compile threshold -- where the same read spelled
/// `sys._getframe(0).f_locals["x"]`, which re-enters the fold each iteration,
/// reads 3999.
///
/// A force at the read accessor is the shape this does NOT take, and
/// `PyFrame::force_locals` records why: `hook_access_field` runs in residual
/// code while a trace redirects the same accesses to the shadow, so forcing on
/// every read forces the traced ones too and aborts the loop.  The write-back
/// is not a force -- it is a mirror onto the concrete frame plus the same store
/// into the trace, and none of its ops can reach `force_frame`.
///
/// Scoped to the standard virtualizable, gated on BOTH its red box and its
/// concrete pointer, exactly as the getter fold gates itself.  A proxy onto any
/// other frame is left alone: that frame's locals are in its own array already.
///
/// Every spelling of the read reaches the array through a residual that carries
/// the proxy itself -- `p["x"]`, `len(p)`, `dict(p)`, and a helper the proxy is
/// passed to, whose own subscript is the residual that carries it -- with one
/// exception: `p.get("x")` binds `get` first, so the CALL sees a `Method` and
/// the proxy only as its receiver.  [`proxy_viewed_frame`] takes that hop.
/// A published `call_builtin_code_positional` residual carries the proxy in
/// its args array; [`residual_arg_views_traced_proxy`] unwraps that word.
///
/// Called beside `vable_and_vrefs_before_residual_call` (step 1 of
/// `do_residual_call`), before the concrete call.  `CALL_MAY_FORCE` is
/// recorded after the call (`direct_call_may_force`), so these stores sit
/// between the token store and the CALL.  Emitting them from inside the
/// executor, after a CALL that had already been recorded, left the compiled
/// loop one iteration behind: `p["x"]` in a `x = i` body lagged on 1479 of
/// the 2958 iterations past the compile point on dynasm, and on none under
/// cranelift.  The concrete mirror was right either way; only the trace
/// order was not.
pub(crate) fn write_back_locals_for_proxy_reader<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    allboxes: &[OpRef],
) {
    let (Some(frame_box), Some(frame_ptr)) = (
        ctx.trace_ctx.standard_virtualizable_box(),
        ctx.trace_ctx.standard_virtualizable_ptr(),
    ) else {
        return;
    };
    if residual_operands_are_not_all_objects(ctx, allboxes) {
        return;
    }
    let mut reads_traced_frame = false;
    for &arg in allboxes {
        let Some(obj) = walker_concrete_ref_object(ctx, arg) else {
            continue;
        };
        if residual_arg_views_traced_proxy(obj, frame_ptr) {
            reads_traced_frame = true;
            break;
        }
    }
    if reads_traced_frame {
        // A decline writes nothing and leaves the read as it is today.
        let _ = crate::jitcode_dispatch::specialize::walker_write_back_standard_frame_locals(
            ctx, frame_box, frame_ptr,
        );
    }
}

/// Put the pre-flush frame state back so the legacy replay re-enters a
/// pristine frame.  Called from the unforced / rootless continuation (where
/// the walk goes on and must not see the moved frame) and, for a withdrawn
/// commit, from the walk-end epilogue once no resume-PAST continuation has
/// claimed the flushed frame.
pub(crate) fn restore_escape_flush_undo() {
    ESCAPE_FLUSH_UNDO.with(|slot| {
        let Some(undo) = slot.borrow_mut().take() else {
            return;
        };
        // A minor collection between the flush and this restore moves a
        // nursery frame and then drops the forwarding stub. Re-read the
        // owner root taken at capture; the captured word is the old address.
        let frame = undo.current_frame();
        unsafe {
            let pf = &mut *(frame as *mut pyre_interpreter::PyFrame);
            let arr_ptr = pf.locals_cells_stack_w;
            let dst = locals_w_mut!(pf);
            let n = undo.slots.len().min(dst.as_slice().len());
            // Three-way merge: pre-flush capture, the image the flush left,
            // and what the frame holds now.  A slot the residual did not touch
            // still reads as the flush left it, and only those go back to their
            // pre-flush value.  A slot that moved since carries a write made
            // after the capture -- `f_locals` write-through from the callee is
            // the reachable case -- and putting the capture back over it would
            // discard that write.  The force-#2 arm above already refuses to
            // re-flush for this reason; this is the same refusal on the way out.
            //
            // With no image (the flush declined, or an arm that never records
            // one) `merge` is false and every captured slot goes back, as before.
            let merge = undo.flush_image.len() >= n;
            // Report-only: `differs` counts the slots that moved since the
            // capture, `kept` those the merge leaves alone.  Gated, so a
            // production build pays nothing.
            if fbw_debug_abort_enabled() {
                let live = dst.as_slice();
                let differs = (0..n).filter(|&i| live[i] != undo.slots[i]).count();
                let kept = if merge {
                    (0..n).filter(|&i| live[i] != undo.flush_image[i]).count()
                } else {
                    0
                };
                if differs != 0 {
                    let moved: Vec<usize> =
                        (0..n).filter(|&i| live[i] != undo.slots[i]).collect();
                    let held: Vec<usize> = if merge {
                        (0..n).filter(|&i| live[i] != undo.flush_image[i]).collect()
                    } else {
                        Vec::new()
                    };
                    eprintln!(
                        "[fbw-undo-clobber] frame={frame:#x} n={n} differs={differs} moved={moved:?} kept={kept} held={held:?}"
                    );
                }
            }
            for (i, &v) in undo.slots.iter().take(n).enumerate() {
                if merge && dst.as_slice()[i] != undo.flush_image[i] {
                    continue;
                }
                // `setarrayitem_gc` / `ll_setitem_fast`. IndexMut is a raw
                // slot write: if TRACK_YOUNG_PTRS is already clear the trailing
                // `frame_array_write_barrier` is a no-op
                // (`incminimark.py write_barrier`).
                dst.set_ref(i, v);
            }
            pf.last_instr = undo.last_instr;
            pf.valuestackdepth = undo.valuestackdepth;
            // The forward flush arms this per store; the restore writes values
            // that are already boxed, so nothing allocates between them and one
            // arming covers the whole image.  Without it a pre-flush value that
            // is nursery-young goes back into an old-gen array with no
            // remembered-set entry to re-trace it.
            crate::state::frame_array_write_barrier(frame as *mut u8, arr_ptr);
        }
    });
}

pub(crate) fn discard_escape_flush_undo() {
    ESCAPE_FLUSH_UNDO.with(|slot| {
        *slot.borrow_mut() = None;
    });
    ESCAPE_FLUSH_UNDO_PENDING.with(|slot| slot.set(false));
}

/// Note that the forced residual's commit was withdrawn, so the pre-flush
/// frame has to come back IF the walk ends up on the legacy replay.  The
/// restore itself waits for [`take_escape_flush_undo_pending`] at walk end:
/// the resume-PAST continuation keeps the flushed frame (upstream's
/// `virtualizable.py write_boxes` has no undo once the vable is
/// forced), and only the replay-from-entry leg needs the pre-walk state back.
fn mark_escape_flush_undo_pending() {
    ESCAPE_FLUSH_UNDO_PENDING.with(|slot| slot.set(true));
}

/// Consume the deferred-restore request armed by the force arm.
pub(crate) fn take_escape_flush_undo_pending() -> bool {
    ESCAPE_FLUSH_UNDO_PENDING.with(|slot| slot.replace(false))
}

/// Reject a residual_call whose `allboxes` (funcbox + permuted args)
/// contains an `OpRef::NONE`.  RPython's `do_residual_call` resolves
/// each argbox through `env[box]`, where an unbound box is a `KeyError`;
/// recording the op anyway lets `OpRef::NONE` reach the backend's
/// `resolve_opref`, which aborts the process.  Returning
/// `ResidualCallArgUnbound` instead lets the outer walker fall back to a
/// trace abort — the same graceful outcome a pre-seam inline arm reached
/// when its payload read surfaced `GotoIfNotValueNotConcrete`.
pub(crate) fn ensure_residual_call_args_bound(
    allboxes: &[OpRef],
    pc: usize,
) -> Result<(), DispatchError> {
    if let Some(arg_index) = allboxes.iter().position(|b| b.is_none()) {
        return Err(DispatchError::ResidualCallArgUnbound { pc, arg_index });
    }
    Ok(())
}

/// EffectInfo-driven opcode selector shared by `dispatch_residual_call_*`
/// dispatchers. Mirrors `pyjitpl.py do_residual_call`'s
/// precedence:
///   1. **forces branch** (`pyjitpl.py`): outer check on
///      `assembler_call or check_forces_virtual_or_virtualizable()`
///      records `CALL_MAY_FORCE_*` after the concrete call
///      (`direct_call_may_force`) and unconditionally fires
///      `GUARD_NOT_FORCED`.  The release-gil sub-case
///      (`pyjitpl.py if effectinfo.is_call_release_gil()`) is
///      handled by [`direct_call_release_gil`] **before** this
///      selector is called — the dispatcher early-returns on
///      `ei.is_call_release_gil()` so this function only ever sees
///      EI values where the sub-case is not active.
///   2. `EF_LOOPINVARIANT` (`:2087-2110`): `CALL_LOOPINVARIANT_*`.
///   3. `check_is_elidable()` (`:2112-2126`): `CALL_PURE_*`.
///   4. default (`:2126`): plain `CALL_*`.
///
/// Returns the `Call*` opcode for the call itself, whether
/// `handle_possible_exception` should emit `GUARD_NO_EXCEPTION`
/// (`check_can_raise(False)`), and whether the unconditional
/// `GUARD_NOT_FORCED` from the forces branch (`pyjitpl.py`)
/// should fire.
///
/// Non-elidable concrete-execute inventory.
///
/// `do_residual_call` concrete-executes the helper at trace-record time
/// across the forces / loopinvariant (cache miss) / elidable / default
/// branches via `execute_varargs`. Two narrower branches sit outside this
/// uniform call:
///   * `OS_NOT_IN_TRACE` short-circuits through `do_not_in_trace_call` and
///     never reaches `executor.execute_varargs`.
///   * `is_call_release_gil()` runs the helper through `do_call_release_gil`.
///     [`direct_call_release_gil`] records `CALL_RELEASE_GIL_*` after
///     `vrefs_after_residual_call`; that op is not the opcode the executor runs.
/// `do_residual_call` records `CALL_MAY_FORCE_*` after the concrete call.
/// The forces arm runs `executor.execute_varargs`, then
/// `vrefs_after_residual_call` / `stop_tracking_virtualref`, then
/// `direct_call_may_force` (`history.record_nospec`) with the result already
/// in hand. The three dispatchers follow that order for `CallMayForce*`.
/// `CALL_LOOPINVARIANT_*`, `CALL_PURE_*` and plain `CALL_*` go through
/// `execute_varargs` → `execute_and_record_varargs`: the helper runs first,
/// then `_record_helper_varargs` (invalidate, then `history.record`). An
/// elidable call that returned normally continues into
/// `record_result_of_call_pure`.
///
/// Per-branch concrete-execute status (every residual call with concrete
/// operands executes during the walk, matching `do_residual_call`, which
/// runs `executor.execute_varargs` for the whole forces branch regardless
/// of EI):
///
/// | EI branch | Selected op | Pyre walker concrete-execute |
/// |---|---|---|
/// | `is_call_release_gil()` | (early-routed to [`direct_call_release_gil`], records `CALL_RELEASE_GIL_*` after `vrefs_after_residual_call`) | executed as `CallMayForce*` on the **original** `allboxes` via [`try_execute_residual_call_via_executor_inner`] |
/// | `check_forces_virtual_or_virtualizable()` | `CallMayForce*` + `GuardNotForced` | executed via [`try_execute_residual_call_via_executor_inner`]; the hook is `direct_call_may_force` (active vable bracketed by the token protocol) |
/// | `extraeffect == LoopInvariant` | `CallLoopinvariant*` | executed on cache miss through `execute_and_record_varargs`; [`loopinvariant_lookup`] reuses the cached OpRef on hit (no execute, no record) |
/// | `check_is_elidable()` | `CallPure*` | executed once via [`try_execute_residual_call_via_executor_inner`]. On a normal return [`record_ordinary_residual_after_execute`] runs `record_result_of_call_pure` (no `GUARD_NO_EXCEPTION` when the result is a `Const`). A raised call stays `CALL_PURE_*` and skips that patch. |
/// | default | `Call*` + (`GuardNoException` iff can_raise) | executed via [`try_execute_residual_call_via_executor_inner`] (`execute_and_record_varargs`) |
///
/// All three dispatch entry points — [`dispatch_residual_call_iRd_kind`]
/// (`_opimpl_residual_call1`), [`dispatch_residual_call_iIRd_kind`]
/// (`_opimpl_residual_call2`), [`dispatch_residual_call_iIRFd_kind`]
/// (`_opimpl_residual_call3`) — call [`select_residual_call_opcode`], then
/// [`finish_dispatch_residual_call`]. `CallMayForce*` is recorded inside
/// that helper, after `vrefs_after_residual_call` and before heapcache
/// invalidation (`direct_call_may_force`).
/// The other opcodes execute first; the hook then records
/// (`_record_helper_varargs`, and `record_result_of_call_pure` when an
/// elidable call returned normally). The executor self-gates and degrades
/// to recording-only when a precondition fails (non-authoritative walk,
/// non-const funcbox, unpatched symbolic fnaddr). A decline records the
/// symbolic op afterwards.
///
pub(crate) fn select_residual_call_opcode(
    ei: &majit_ir::EffectInfo,
    dst_bank: char,
    caller: &'static str,
) -> (OpCode, bool, bool) {
    // Release-gil sub-case is handled by `direct_call_release_gil`
    // before this selector runs.  Any `is_call_release_gil()` EI
    // reaching here is a dispatcher bug.
    debug_assert!(
        !ei.is_call_release_gil(),
        "{caller}: select_residual_call_opcode received an is_call_release_gil() EI; \
         dispatcher should have routed via direct_call_release_gil first"
    );
    let (call_op, pure_op, may_force_op, loopinvariant_op): (OpCode, OpCode, OpCode, OpCode) =
        match dst_bank {
            'r' => (
                OpCode::CallR,
                OpCode::CallPureR,
                OpCode::CallMayForceR,
                OpCode::CallLoopinvariantR,
            ),
            'i' => (
                OpCode::CallI,
                OpCode::CallPureI,
                OpCode::CallMayForceI,
                OpCode::CallLoopinvariantI,
            ),
            // `_irf_f/iIRFd>f` (`pyjitpl.py opimpl_residual_call_irf_f =
            // _opimpl_residual_call3`, `blackhole.py bhimpl_residual_call_irf_f`).
            // `resoperation.py Type::Float => CallF`. The `_r_f` /
            // `_ir_f` shapes do not exist upstream — the only float-result
            // residual_call variant routes through the `iIRFd` arglist.
            'f' => (
                OpCode::CallF,
                OpCode::CallPureF,
                OpCode::CallMayForceF,
                OpCode::CallLoopinvariantF,
            ),
            // `_*_v/iRd|iIRd|iIRFd` void variants (`pyjitpl.py
            // opimpl_residual_call_r_v = _opimpl_residual_call1`,
            // `:1351 opimpl_residual_call_ir_v = _opimpl_residual_call2`,
            // `:1355 opimpl_residual_call_irf_v = _opimpl_residual_call3`,
            // `blackhole.py bhimpl_residual_call_*_v`).
            // `resoperation.py Type::Void => CallN`. No dst writeback;
            // `write_residual_call_result_to_dst` no-ops on 'v'.
            'v' => (
                OpCode::CallN,
                OpCode::CallPureN,
                OpCode::CallMayForceN,
                OpCode::CallLoopinvariantN,
            ),
            _ => panic!("{caller}: unsupported dst_bank '{dst_bank}'"),
        };
    if ei.check_forces_virtual_or_virtualizable() {
        // pyjitpl.py forces-virtual-or-virtualizable branch
        // proper: CALL_MAY_FORCE_* + GUARD_NOT_FORCED.
        // `handle_possible_exception` also fires (forces always
        // satisfies check_can_raise).
        (may_force_op, ei.check_can_raise(false), true)
    } else if ei.extraeffect == majit_ir::ExtraEffect::LoopInvariant {
        // pyjitpl.py EF_LOOPINVARIANT branch: CALL_LOOPINVARIANT_*
        // via miframe_execute_varargs(..., exc=False). LoopInvariant
        // never raises (extraeffect=1 < CannotRaise=2 → check_can_raise=False).
        //
        // The `pyjitpl.py call_loopinvariant_known_result` lookup
        // and `pyjitpl.py call_loopinvariant_now_known` cache
        // update are wired at the dispatcher level via
        // [`loopinvariant_lookup`] and [`loopinvariant_now_known`]
        // around the `record_op_with_descr` call — they require the
        // dispatcher's `descr_index` and `arg0_int` so this opcode
        // selector cannot perform them on its own.
        (loopinvariant_op, ei.check_can_raise(false), false)
    } else if ei.check_is_elidable() {
        // pyjitpl.py elidable branch: CALL_PURE_*.
        (pure_op, ei.check_can_raise(false), false)
    } else {
        // pyjitpl.py default branch: CALL_*.
        (call_op, ei.check_can_raise(false), false)
    }
}

/// `record_result_of_call_pure` as `MIFrame.execute_varargs` reaches it:
/// the pure call has been executed and raised nothing.  An all-`Const`
/// argument list cuts the call back out of the trace and hands the result
/// back as a constant; any other argument list populates `call_pure_results`
/// so a later call with the same arguments reuses the value.  Returns the
/// OpRef that carries the result afterwards.
pub(crate) fn record_executed_pure_call_result<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_opcode: OpCode,
    allboxes: &[OpRef],
    descr: majit_ir::DescrRef,
    patch_pos: majit_metainterp::recorder::TracePosition,
    recorded: OpRef,
) -> OpRef {
    // Read inside this block so the copies die with the call into
    // `record_result_of_call_pure`. That call cuts, interns, and inserts
    // `call_pure_results`; none of those may be followed by the pre-call bits.
    let folded = {
        let arg_values = allboxes
            .iter()
            .map(|arg| {
                ctx.trace_ctx.box_value(*arg).unwrap_or_else(|| {
                    panic!(
                        "record_result_of_call_pure: argument box {arg:?} lost its value across the record"
                    )
                })
            })
            .collect::<Vec<_>>();
        let result_value = ctx.trace_ctx.box_value(recorded).unwrap_or_else(|| {
            panic!(
                "record_result_of_call_pure: result box {recorded:?} lost its value across the record"
            )
        });
        ctx.trace_ctx.record_result_of_call_pure(
            recorded,
            allboxes,
            &arg_values,
            descr,
            patch_pos,
            call_opcode,
            result_value,
        )
    };
    // Stamp only when the recorded result has a live slot in the active
    // recorder.  A deeper inlined / recursive frame's residual result may be
    // recorded in a context whose position is not allocated in the active
    // recorder; stamping it would violate the `*FrontendOp(pos, value)`
    // invariant.  Skipping leaves the result symbolic so the downstream branch
    // aborts the trace into the trait fallback instead of crashing.  A folded
    // constant carries its value inline and has nothing to stamp.  Re-read
    // the folded box: the value passed into the fold is not a root across
    // the cut and the re-record.
    if folded.inline_const_to_value().is_none()
        && let Some(live) = ctx.trace_ctx.box_value(folded)
    {
        ctx.trace_ctx.try_set_opref_concrete(folded, live);
    }
    folded
}

/// Diagnostic (`PYRE_FBW_DEBUG_ABORT`): dump the Python coordinate and per-arg
/// provenance behind a ValueUnavailable residual decline — the resume py_pc,
/// the decoded Python opcode, the declined arg's OpRef and whether it is a
/// constant, and its `box_value`.  Attributes an unj_val census walk to a
/// knowable-but-unpopulated value versus a genuinely-symbolic heap object
/// without re-instrumenting.
pub(crate) fn probe_resid_decline_ctx<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    why: &str,
    op_pc: usize,
    arg_index: usize,
    arg: OpRef,
    allboxes: &[OpRef],
) {
    let sym = ctx.fbw_mode.snapshot_sym;
    let (py_pc, opcode) = if !sym.is_null() {
        let s = unsafe { &*sym };
        if !s.jitcode().is_null() {
            let jc = unsafe { &*s.jitcode() };
            let code = (!jc.payload.code_ptr.is_null()).then(|| unsafe { &*jc.payload.code_ptr });
            let (pc, op) =
                crate::py_coord::py_op_name_for_jitcode_pc(&jc.payload.metadata, code, op_pc);
            (Some(pc), op)
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    let box_v = ctx.trace_ctx.box_value(arg);
    let arg_id = if arg.is_constant() || arg.is_none() {
        "const".to_string()
    } else {
        format!("r{}", arg.raw())
    };
    // The declined arg's semantic register slot and its index-keyed concrete
    // shadow (`concrete_registers_r`): a `Null` shadow at a found slot with a
    // `None` box_value is the bridge-resume seed gap (neither store populated).
    let reg_slot = ctx.registers_r.iter().position(|r| r == arg);
    let shadow = reg_slot.and_then(|s| {
        ctx.frame_state
            .borrow()
            .concrete_registers_r
            .get(s)
            .copied()
    });
    eprintln!(
        "[fbw-resid-decline] {why} op_pc={op_pc} py_pc={py_pc:?} py_op={opcode:?} \
         arg_index={arg_index} arg={arg_id} box_value={box_v:?} reg_slot={reg_slot:?} \
         reg_shadow={shadow:?} nargs={}",
        allboxes.len() - 1,
    );
}

/// Whether a residual call is a self-recursive call to the walk's own code —
/// the `CALL_ASSEMBLER` fold target running as a plain residual because the
/// fold declined (no compiled token yet, a non-concrete argument during a
/// bridge resume, etc.).  Mirrors the callee/self resolution in
/// `try_walker_call_assembler_self_recursive`.
pub(crate) fn residual_callee_is_walk_self_recursive<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    allboxes: &[OpRef],
    helper: majit_ir::RuntimeHelperKind,
) -> bool {
    if helper != majit_ir::RuntimeHelperKind::CallFn {
        return false;
    }
    let sym_ptr = ctx.fbw_mode.snapshot_sym;
    if sym_ptr.is_null() {
        return false;
    }
    // A `bh_call_fn` residual is `[funcptr, callable, null_or_self, arg0, ...]`;
    // the Python callable is `allboxes[1]`.
    let Some(&callable_box) = allboxes.get(1) else {
        return false;
    };
    let Some(majit_ir::Value::Ref(callable_ref)) = ctx.trace_ctx.box_value(callable_box) else {
        return false;
    };
    if callable_ref == majit_ir::GcRef::NO_CONCRETE || callable_ref.as_usize() == 0 {
        return false;
    }
    let callable = callable_ref.as_usize() as pyre_object::PyObjectRef;
    unsafe {
        let Some((w_code, _nparams, _has_closure)) = resolve_inlinable_callee(callable) else {
            return false;
        };
        let sym = &*sym_ptr;
        if sym.jitcode().is_null() {
            return false;
        }
        let caller_code = (&(*sym.jitcode()).payload).w_code.get();
        caller_code != 0 && w_code as usize == caller_code as usize
    }
}

/// Whether the callable's frame needs cells. The self-rec CALL_ASSEMBLER
/// fold is Branch A (`ncells == 0`); a closure or cell-bearing body
/// declines there and must not be inlined past `execute_frame` either.
fn residual_callable_has_closure_or_cells<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    callable: OpRef,
) -> bool {
    let Some(majit_ir::Value::Ref(callable_ref)) = ctx.trace_ctx.box_value(callable) else {
        return false;
    };
    if callable_ref == majit_ir::GcRef::NO_CONCRETE || callable_ref.as_usize() == 0 {
        return false;
    }
    let obj = callable_ref.as_usize() as pyre_object::PyObjectRef;
    unsafe {
        let Some((w_code, _nparams, has_closure)) = resolve_inlinable_callee(obj) else {
            return false;
        };
        if has_closure {
            return true;
        }
        let raw = pyre_interpreter::w_code_get_ptr(w_code as pyre_object::PyObjectRef);
        !raw.is_null() && pyre_interpreter::ncells(&*raw) != 0
    }
}

/// Helpers that do not call Python, whose descr stays `EF_RANDOM_EFFECTS`.
/// Recording the call inside a transparent helper is sound: their
/// `GUARD_NOT_FORCED` does not fail.
/// `module_spec_get_initializing` answers `-1` instead of running `__eq__`,
/// `__get__`, or `__bool__`. `bootstrap_handle_fromlist` and
/// `default_importlib_import_word` are the same kind of lookup: a miss is
/// null, and neither calls `_handle_fromlist`.
static TRANSPARENT_HELPER_RECORDABLE_FNADDRS: FnaddrClass =
    FnaddrClass(transparent_helper_recordable_leaf);

/// Whether `addr` is one of [`TRANSPARENT_HELPER_RECORDABLE_FNADDRS`].
fn records_inside_transparent_helper(addr: i64) -> bool {
    addr > 0 && TRANSPARENT_HELPER_RECORDABLE_FNADDRS.contains(&addr)
}

/// Portal-runner residual: `portal_runner_adr` (`do_recursive_call` /
/// `direct_assembler_call`).
fn is_jitdriver_portal_residual(addr: i64) -> bool {
    if addr <= 0 {
        return false;
    }
    let Some((driver, _)) = crate::driver::try_driver_pair() else {
        return false;
    };
    driver.shared_meta().staticdata.with_jitdrivers_sd(|jds| {
        jds.iter()
            .any(|jd| jd.portal_runner_adr != 0 && jd.portal_runner_adr == addr)
    })
}

fn transparent_helper_recordable_leaf(path: &str) -> bool {
    path.rsplit("::").next().is_some_and(|leaf| {
        let leaf = leaf.strip_prefix("__majit_call_target_").unwrap_or(leaf);
        matches!(
            leaf,
            "tuple_from_exact_list"
                | "extend_from_frame_locals_proxy"
                | "proxy_list_new"
                | "proxy_list_append"
                | "append_extra_locals"
                | "append_extra_locals_items"
                | "module_spec_get_initializing"
                | "bootstrap_handle_fromlist"
                | "default_importlib_import_word"
        )
    })
}

/// `jit_portal_call_3` is `space.call_method` (`baseobjspace.py`) as five
/// words. The codewriter leaves `runtime_helper` empty; the inliner enters
/// only for `CallFn`. Other helpers keep their own tag, so a `store_subscr`
/// residual is not read as a Python call.
fn portal_user_call_helper<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    funcptr: OpRef,
    helper: majit_ir::RuntimeHelperKind,
) -> majit_ir::RuntimeHelperKind {
    if helper != majit_ir::RuntimeHelperKind::None {
        return helper;
    }
    let Some(majit_ir::Value::Int(addr)) = ctx.trace_ctx.box_value(funcptr) else {
        return helper;
    };
    if pyre_interpreter::importing::residual_addr_is_jit_portal_call_3(addr) {
        majit_ir::RuntimeHelperKind::CallFn
    } else {
        helper
    }
}

/// Funcptr word of a residual that is NULL or a `symbolic_fnaddr` hash.
/// Other `ResidualDecline::Symbolic` causes (non-const funcbox, LoadConst)
/// stay recorded: those calls are real at runtime.
fn recorded_symbolic_funcptr<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    allboxes: &[OpRef],
) -> Option<i64> {
    let funcbox = allboxes.first()?;
    if !funcbox.is_constant() {
        return None;
    }
    match ctx.trace_ctx.box_value(*funcbox) {
        Some(majit_ir::Value::Int(addr))
            if addr == 0 || majit_jitcode::codewriter::call::is_symbolic_fnaddr(addr) =>
        {
            Some(addr)
        }
        _ => None,
    }
}

/// The symbolic decline, minted in one place so it carries provenance.
///
/// Ten preconditions inside [`try_execute_residual_call_via_executor_inner`] end in
/// this same value, and the walk only learns that ONE of them fired.  That is
/// enough while the decline is benign, but a decline taken after the walk has
/// already executed an unrecoverable effect leaves the walk with no sound
/// walk-end road, and then which precondition fired is the question.  Record
/// the caller and the opcode it refused for `PYRE_UNJOURNALED_SITE` to print.
#[track_caller]
fn declined_symbolic(call_opcode: OpCode) -> ResidualExecOutcome {
    // Read the caller OUTSIDE the closure: a closure body is not
    // `#[track_caller]`, so `Location::caller()` inside one names the closure.
    let site = std::panic::Location::caller();
    DECLINED_SYMBOLIC_SITE.with(|c| c.set(Some((site, call_opcode))));
    ResidualExecOutcome::Declined(ResidualDecline::Symbolic)
}

/// A cannot-raise `CallPure*` decline stays [`ResidualDecline::PureUnfolded`].
/// Remapping it to [`ResidualDecline::Symbolic`] would set the unjournaled
/// flag (`fbw_mark_unjournaled_effect`) and close the walk-end no-replay road.
/// `#[track_caller]` so a real symbolic decline still names its precondition.
#[track_caller]
fn decline_symbolic_or_pure(cannot_raise_pure: bool, call_opcode: OpCode) -> ResidualExecOutcome {
    if cannot_raise_pure {
        ResidualExecOutcome::Declined(ResidualDecline::PureUnfolded)
    } else {
        declined_symbolic(call_opcode)
    }
}

fn decline_unavailable_or_pure(cannot_raise_pure: bool) -> ResidualExecOutcome {
    ResidualExecOutcome::Declined(if cannot_raise_pure {
        ResidualDecline::PureUnfolded
    } else {
        ResidualDecline::ValueUnavailable
    })
}

thread_local! {
    static DECLINED_SYMBOLIC_SITE: std::cell::Cell<
        Option<(&'static std::panic::Location<'static>, OpCode)>,
    > = const { std::cell::Cell::new(None) };
}

/// Where the last symbolic decline of this thread was taken, for diagnostics.
pub(crate) fn last_declined_symbolic_site()
-> Option<(&'static std::panic::Location<'static>, OpCode)> {
    DECLINED_SYMBOLIC_SITE.with(|c| c.get())
}

/// Helper kinds whose residual mutates live heap while RETURNING a value, so
/// the `Void`-result write proxy the same discriminator opens with cannot see
/// them.  A kind missing from here is a store the executed-effect odometer does
/// not count, and a nested abort behind it rewinds and runs it twice.
pub(crate) fn helper_kind_writes_live_heap(helper: majit_ir::RuntimeHelperKind) -> bool {
    matches!(
        helper,
        majit_ir::RuntimeHelperKind::StoreSubscr
            | majit_ir::RuntimeHelperKind::SetCurrentException
            | majit_ir::RuntimeHelperKind::RestoreExcInfo
            | majit_ir::RuntimeHelperKind::StoreDeref
            | majit_ir::RuntimeHelperKind::BareSuperFromFrame
    )
}

fn residual_fnaddr_leaf(path: &str) -> &str {
    let leaf = path.rsplit("::").next().unwrap_or(path);
    leaf.strip_prefix("__majit_call_target_").unwrap_or(leaf)
}

/// Residuals that write only a freshly allocated object, identified by
/// published path. EffectInfo counts those writes, so identity is the
/// remaining proof they do not touch an object that existed before the call.
pub(crate) fn is_fresh_object_only_residual_path(path: &str) -> bool {
    let leaf = residual_fnaddr_leaf(path);
    leaf == "make_pyerror" || leaf.ends_with("alloc_and_set_nonnull_r_trampoline")
}

static FRESH_OBJECT_ONLY_RESIDUAL_FNADDRS: FnaddrClass =
    FnaddrClass(is_fresh_object_only_residual_path);

/// Raw allocators whose matching `raw_free` undoes the whole call. The
/// `add_memory_pressure` variants also notify the GC, which a free does not
/// take back.
pub(crate) fn is_raw_malloc_undone_by_free_path(path: &str) -> bool {
    let leaf = residual_fnaddr_leaf(path);
    (leaf.starts_with("raw_malloc_varsize")
        || leaf.starts_with("ll_raw_malloc_varsize")
        || leaf.starts_with("ll_raw_malloc_fixedsize"))
        && !leaf.contains("add_memory_pressure")
}

static RAW_MALLOC_FNADDRS: FnaddrClass = FnaddrClass(is_raw_malloc_undone_by_free_path);

static RAW_FREE_FNADDRS: FnaddrClass =
    FnaddrClass(|path| matches!(residual_fnaddr_leaf(path), "raw_free" | "ll_raw_free"));

/// Whether this residual frees a raw buffer that a call recorded at or after
/// `entry_index` allocated. Running the region again allocates and frees
/// another buffer.
fn residual_frees_raw_buffer_allocated_after<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    func_ptr: i64,
    allboxes: &[OpRef],
    entry_index: Option<u32>,
) -> bool {
    RAW_FREE_FNADDRS.contains(&func_ptr)
        && allboxes.get(1).is_some_and(|&buffer| {
            entry_index.is_none_or(|entry| opref_allocated_after(buffer, entry))
                && ctx
                    .trace_ctx
                    .call_funcbox_of(buffer)
                    .and_then(|funcbox| ctx.trace_ctx.box_value(funcbox))
                    .is_some_and(|value| {
                        matches!(value, majit_ir::Value::Int(addr)
                            if RAW_MALLOC_FNADDRS.contains(&addr))
                    })
        })
}

/// The `raw_memset` / `raw_memclear` operations (`lloperation.py`): their only
/// effect is to fill the block their first argument addresses.
pub(crate) fn is_raw_memset_path(path: &str) -> bool {
    residual_fnaddr_leaf(path) == "write_bytes__inst_u8"
}

static RAW_MEMSET_FNADDRS: FnaddrClass = FnaddrClass(is_raw_memset_path);

/// Whether this residual fills a block that was allocated in this trace at or
/// after `entry_index`.
///
/// `framework.py gct_zero_gc_pointers_inside` clears a fresh object with
/// `raw_memclear`. The destination is an address word, so
/// `residual_ref_args_are_unescaped` does not see the object; the recorded
/// `CAST_PTR_TO_INT` names it. Running the region again allocates and fills
/// another block. The cast itself clears `HF_IS_UNESCAPED`, so the test is
/// `HF_SEEN_ALLOCATION`.
fn residual_fills_block_allocated_after<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    func_ptr: i64,
    allboxes: &[OpRef],
    entry_index: Option<u32>,
) -> bool {
    RAW_MEMSET_FNADDRS.contains(&func_ptr)
        && allboxes
            .get(1)
            .and_then(|&dest| ctx.trace_ctx.cast_ptr_to_int_operand_of(dest))
            .is_some_and(|block| residual_ref_is_fresh_after_entry(ctx, block, entry_index, true))
}

/// Take back the effect count of raw frees once the subwalk that executed
/// them has completed into a caller whose region begins at `floor`.
///
/// Only the caller's region can run again from then on, and that allocates
/// its buffers anew. A buffer older than `floor` stays counted until an outer
/// caller is reached.
pub(crate) fn settle_raw_frees_of_completed_subwalk(
    session: &std::cell::RefCell<WalkSession>,
    floor: Option<majit_metainterp::recorder::TracePosition>,
) {
    let settled = {
        let frees = &mut session.borrow_mut().raw_frees_below_floor;
        let executed = frees.len();
        frees.retain(|&buffer| {
            floor.is_some_and(|floor| !opref_allocated_after(buffer, floor._box_id))
        });
        executed - frees.len()
    };
    fbw_unbump_executed_effects(settled);
}

/// Recorder `_index` of the outermost helper on `framestack`, if any.
///
/// CALL-entry replay re-runs from that level (`numbered_helper_guard_resume`),
/// so a write into an object allocated before this index would apply twice.
fn outermost_helper_entry_trace_index<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) -> Option<u32> {
    ctx.session
        .borrow()
        .framestack
        .iter()
        .rev()
        .take_while(|frame| frame.is_helper_level())
        .last()
        .map(|frame| frame.entry_trace_index)
}

/// Whether `opref` is a `new*` result recorded at or after `entry_index`
/// (`Trace.next_box_id` watermark / `FrontendOp` identity).
pub(crate) fn opref_allocated_after(opref: OpRef, entry_index: u32) -> bool {
    match opref {
        OpRef::RefOp(pos) | OpRef::IntOp(pos) | OpRef::FloatOp(pos) => pos >= entry_index,
        _ => false,
    }
}

/// Whether `arg` is a this-trace allocation recorded at or after the
/// outermost helper entry (`heapcache.py HeapCache.is_unescaped` /
/// `_seen_alloc`; `opencoder.py Trace._index`).
///
/// `allow_escaped_alloc` is for `OS_ARRAYCOPY` dest: `pin_root`
/// (`gc_roots.py`) residualises as `CALL_*` and `_escape_box` clears
/// `HF_IS_UNESCAPED` while leaving `HF_SEEN_ALLOCATION`. A GETFIELD dest
/// has neither flag. CALL-entry replay still re-runs the `new*`.
fn residual_ref_is_fresh_after_entry<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    arg: OpRef,
    entry_index: Option<u32>,
    allow_escaped_alloc: bool,
) -> bool {
    let heap = ctx.trace_ctx.heap_cache();
    if !heap.is_unescaped(arg) && !(allow_escaped_alloc && heap.saw_allocation(arg)) {
        return false;
    }
    match entry_index {
        Some(entry_index) => opref_allocated_after(arg, entry_index),
        None => true,
    }
}

/// Whether every Ref this residual can write is a this-trace allocation
/// recorded after `entry_index`.
/// (`heapcache.py HeapCache.is_unescaped` / `new`).
/// A Void residual with no Ref argument may write a supplied raw buffer
/// (Int), which this proof cannot see.
///
/// `rgc.py ll_arraycopy` / `jtransform.py do_fixed_list_ll_arraycopy`
/// (`OS_ARRAYCOPY`) writes dest only; source is read. CALL-entry replay
/// of the outermost helper re-allocates dest (`tuple_ll_newlist` /
/// `newlist_clear`), so a dest `NewArrayClear` after that entry is not
/// a double write (`jit_ll_arraycopy` in a BINARY_SLICE walk).
fn residual_ref_args_are_unescaped<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    call_descr: &dyn majit_ir::descr::CallDescr,
    allboxes: &[OpRef],
    entry_index: Option<u32>,
) -> bool {
    let types = call_descr.arg_types();
    let args = allboxes.get(1..).unwrap_or(&[]);
    let dest_only = call_descr.get_extra_info().oopspecindex == majit_ir::OopSpecIndex::Arraycopy;
    let mut saw_ref = false;
    for (i, ty) in types.iter().enumerate() {
        if *ty != majit_ir::Type::Ref {
            continue;
        }
        if dest_only && i != 1 {
            continue;
        }
        let Some(&arg) = args.get(i) else {
            return false;
        };
        if !residual_ref_is_fresh_after_entry(ctx, arg, entry_index, dest_only) {
            return false;
        }
        saw_ref = true;
    }
    saw_ref
}

/// Whether this residual is proven not to write any object that existed
/// before the call, so a CALL-entry replay may run it again.
///
/// Prefer empty write descrs (`effectinfo.py` /
/// `heapcache.invalidate_caches_varargs`): no
/// `check_forces_virtual_or_virtualizable`, not `EF_RANDOM_EFFECTS`.
/// Allocation-only callees write the object they just built, so that proof
/// fails; those stay exempt by resolved callee identity (`make_pyerror`,
/// `*alloc_and_set_nonnull_r_trampoline`), never by `RuntimeHelperKind`
/// and never by function-name families. A Void residual is exempt only
/// when every Ref it can write is unescaped and allocated after
/// `entry_index`. `OS_ARRAYCOPY` dest may use `_seen_alloc`
/// in place of `is_unescaped` (`pin_root` residual CALL).
fn residual_skips_heap_writing_odometer<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    call_descr: &dyn majit_ir::descr::CallDescr,
    func_ptr: i64,
    allboxes: &[OpRef],
    entry_index: Option<u32>,
) -> bool {
    if residual_is_rewindable(call_descr) {
        return true;
    }
    if FRESH_OBJECT_ONLY_RESIDUAL_FNADDRS.contains(&func_ptr) {
        return true;
    }
    if residual_frees_raw_buffer_allocated_after(ctx, func_ptr, allboxes, entry_index)
        || residual_fills_block_allocated_after(ctx, func_ptr, allboxes, entry_index)
    {
        return true;
    }
    call_descr.result_type() == majit_ir::Type::Void
        && residual_ref_args_are_unescaped(ctx, call_descr, allboxes, entry_index)
}

/// Whether a residual executed inside a declinable subwalk writes only objects
/// allocated after `floor_index`, so the subwalk's native re-run repeats it
/// against fresh allocations instead of applying it twice.
///
/// Narrower than `residual_skips_heap_writing_odometer`: a general Void
/// residual can write a raw buffer passed as an Int or global state, which the
/// Ref-argument proof cannot see. Only callees whose writes are fully known
/// qualify: allocation-only helpers, `raw_memset`, which writes the block it
/// is given, and `OS_ARRAYCOPY`, which writes its dest array alone
/// (`rgc.py ll_arraycopy`).
fn residual_rerun_safe_after_floor<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    call_descr: &dyn majit_ir::descr::CallDescr,
    func_ptr: i64,
    allboxes: &[OpRef],
    floor_index: u32,
) -> bool {
    let ei = call_descr.get_extra_info();
    if residual_is_rewindable(call_descr)
        || FRESH_OBJECT_ONLY_RESIDUAL_FNADDRS.contains(&func_ptr)
        || residual_frees_raw_buffer_allocated_after(ctx, func_ptr, allboxes, Some(floor_index))
        || residual_fills_block_allocated_after(ctx, func_ptr, allboxes, Some(floor_index))
    {
        return true;
    }
    ei.oopspecindex == majit_ir::OopSpecIndex::Arraycopy
        && call_descr.result_type() == majit_ir::Type::Void
        && residual_ref_args_are_unescaped(ctx, call_descr, allboxes, Some(floor_index))
}

/// Published address of `lowlevel_string::malloc_str_nofill`, the
/// `malloc(STR, length)` residual.
static STR_MALLOC_FNADDR: std::sync::LazyLock<Option<i64>> = std::sync::LazyLock::new(|| {
    crate::runtime_fnaddr_patch::runtime_fnaddr_by_path(STR_MALLOC_PATH)
});

pub(crate) const STR_MALLOC_PATH: &str = "pyre_object::lowlevel_string::malloc_str_nofill";

/// `incminimark.py malloc_fixedsize` residual: two signed arguments
/// (typeid, size) and a GCREF whose header tid is that typeid.
///
/// `pyjitpl.py execute_new` / `execute_new_with_vtable` stamp
/// `heapcache.new` (`HF_SEEN_ALLOCATION`). A destructor STRUCT stays a
/// residual (`jtransform.py rewrite_op_malloc` `alloc_with_del` /
/// `try_gc_alloc_nursery_raw` with a foreign write-barrier use), so the
/// walker has to stamp the same flag on this result. Otherwise
/// `setfield_gc_via_heapcache` journals the initializing stores
/// (`fbw_gc_store_journal_push` is for an object the walk did not
/// allocate) and `fbw_store_journal_rollback` restores leftover nursery
/// words into a destructor-registered object.
/// `pyjitpl.py execute_and_record` keeps those stores; abort convert
/// (`convert_and_run_from_pyjitpl`) sees a fully initialized object.
fn residual_result_is_gc_malloc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    call_descr: &dyn majit_ir::descr::CallDescr,
    allboxes: &[OpRef],
    recorded: OpRef,
) -> bool {
    if call_descr.result_type() != majit_ir::Type::Ref {
        return false;
    }
    // `malloc(STR, length)` carries the length alone, so its argument types
    // do not name the allocation (`jtransform.py rewrite_op_malloc_varsize`
    // emits `newstr` with the same single operand). Every call answers a new
    // string.
    if let Some(str_malloc) = *STR_MALLOC_FNADDR
        && let Some(&funcbox) = allboxes.first()
        && let Some(majit_ir::Value::Int(func)) = ctx.trace_ctx.box_value(funcbox)
        && func == str_malloc
    {
        return matches!(
            ctx.trace_ctx.box_value(recorded),
            Some(majit_ir::Value::Ref(r)) if r.0 != 0
        );
    }
    if !matches!(
        call_descr.arg_types(),
        [majit_ir::Type::Int, majit_ir::Type::Int]
    ) {
        return false;
    }
    let Some(&type_id_box) = allboxes.get(1) else {
        return false;
    };
    let Some(majit_ir::Value::Int(type_id)) = ctx.trace_ctx.box_value(type_id_box) else {
        return false;
    };
    if !(0..=u32::MAX as i64).contains(&type_id) {
        return false;
    }
    let Some(&size_box) = allboxes.get(2) else {
        return false;
    };
    let Some(majit_ir::Value::Int(size)) = ctx.trace_ctx.box_value(size_box) else {
        return false;
    };
    if size < 0 {
        return false;
    }
    let Some(majit_ir::Value::Ref(r)) = ctx.trace_ctx.box_value(recorded) else {
        return false;
    };
    if r.0 == 0 || !majit_gc::gc_owns_object(r.0) {
        return false;
    }
    let header_tid = unsafe { (*majit_gc::header::header_of(r.0)).type_id() };
    header_tid == type_id as u32
}

/// Allocation-only helpers whose residual creates a fresh object and cannot
/// mutate anything visible before the call.  Omitting one marks a non-pure
/// residual and `try_walker_call_assembler` denies a later `CALL_ASSEMBLER`.
pub(crate) fn runtime_helper_is_replay_safe_fresh_allocation(
    helper: majit_ir::RuntimeHelperKind,
) -> bool {
    matches!(
        helper,
        majit_ir::RuntimeHelperKind::NewtupleFromArray
            | majit_ir::RuntimeHelperKind::NewlistFromArray
            | majit_ir::RuntimeHelperKind::BuildStringFromArray
            | majit_ir::RuntimeHelperKind::NewEmptyDict
    )
}

/// The standard virtualizable word `try_execute_residual_call_via_executor_inner`
/// saves across a non-forcing residual, rooted for the duration of the call.
struct SavedVableRoot {
    slot: Box<i64>,
    depth: Option<usize>,
}

impl SavedVableRoot {
    fn push(ptr: Option<*const u8>) -> Self {
        let mut root = Self {
            slot: Box::new(ptr.map_or(0, |p| p as usize as i64)),
            depth: None,
        };
        if ptr.is_some() {
            root.depth = Some(majit_gc::shadow_stack::resume_ref_roots_depth());
            unsafe {
                majit_gc::shadow_stack::push_resume_ref_roots(std::slice::from_mut(
                    &mut *root.slot,
                ));
            }
        }
        root
    }

    fn forwarded(&self) -> Option<*const u8> {
        self.depth.map(|_| *self.slot as usize as *const u8)
    }
}

impl Drop for SavedVableRoot {
    fn drop(&mut self) {
        if let Some(depth) = self.depth {
            majit_gc::shadow_stack::pop_resume_ref_roots_to(depth);
        }
    }
}

/// Concrete result attached when the call is recorded.
/// `direct_call_may_force` / `history.record_nospec` uses it for a forces
/// call; `execute_and_record_varargs` uses the same value for
/// `CALL_*` / `CALL_LOOPINVARIANT_*` / `CALL_PURE_*`.
///
/// `executor.py _do_call`: a raising `bh_call_*` still returns a word
/// (`0` / `NULL` / `ZEROF`) after `execute_raised`. `History._make_op`
/// boxes that word. `execute_varargs` / `do_residual_call` then
/// `make_result_of_lastop` before `handle_possible_exception`, so the
/// dest is in `get_list_of_active_boxes` at the exception guard. A Ref
/// re-reads the rooted slot when the caller has one. Void has no result
/// box.
fn may_force_call_value(
    call_descr: &dyn majit_ir::descr::CallDescr,
    exec_result: Result<i64, i64>,
    rooted_ref: Option<i64>,
) -> Option<majit_ir::Value> {
    if call_descr.result_type() == majit_ir::Type::Void {
        return None;
    }
    let result_i64 = match exec_result {
        Ok(v) => rooted_ref.unwrap_or(v),
        Err(_) => 0,
    };
    match call_descr.result_type() {
        majit_ir::Type::Int => Some(majit_ir::Value::Int(result_i64)),
        majit_ir::Type::Ref => Some(majit_ir::Value::Ref(majit_ir::GcRef(result_i64 as usize))),
        majit_ir::Type::Float => Some(majit_ir::Value::Float(f64::from_bits(result_i64 as u64))),
        majit_ir::Type::Void => None,
    }
}

/// Conjuncts of the transparent-helper may-force gate other than
/// `helper_may_force_resumes_in_frame`. True means the residual is declined
/// unless that pre-check reports the post-call guards resume in the helper.
fn may_force_needs_helper_frame_resume<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    call_opcode: OpCode,
    call_descr: &dyn majit_ir::descr::CallDescr,
    addr: i64,
) -> bool {
    ctx.fbw_mode.transparent_helper_subwalk
        && call_opcode.is_call_may_force()
        // These helpers are `dont_look_inside_cannot_raise`. Their
        // call descr is still `EF_RANDOM_EFFECTS` because the graph
        // is top, so the opcode is may-force. They do not call back
        // into Python, so the post-call `GUARD_NOT_FORCED` does
        // not fail and the call can be recorded.
        && !records_inside_transparent_helper(addr)
        // `do_recursive_call` records CALL_ASSEMBLER / CALL_MAY_FORCE +
        // GUARD_NOT_FORCED from the live framestack, helper MIFrame
        // included (`rebuild_from_resumedata`). A residual of the
        // portal runner (or next_w's `_filter_jitdriver` ABI wrapper)
        // is that same call; refusing it aborts a bridge that resumed
        // mid-helper at the portal residual.
        && !is_jitdriver_portal_residual(addr)
        && !pyre_interpreter::is_rewindable_root_bracket_residual(addr as usize)
        // Fused `pyerror_*_to_exc_object` stay `dont_look_inside`, so the
        // graph is top (`EF_RANDOM_EFFECTS`) and the opcode is may-force.
        // They materialise a `W_BaseException`
        // (`error.py OperationError.get_w_value`); they do not call back
        // into Python, so `GUARD_NOT_FORCED` cannot fail. Leaving them in
        // this gate refuses the descent the residual exists to keep
        // (`EXC_MATERIALIZE_FNADDRS`). The look-inside conversion pair
        // still matches the same path when a walk residualises the
        // materialise arm.
        && !is_rewindable_exc_materialize_residual(addr)
        // `do_residual_call` runs `executor.execute_varargs` on
        // `call_external_function` (`ccall_*`), then
        // `direct_call_release_gil` records `CALL_RELEASE_GIL_*`
        // (`history.record_nospec`). The wrapper releases the GIL around
        // the C call, so it does not re-enter Python and
        // `GUARD_NOT_FORCED` cannot fail for a callback.
        && !call_descr.get_extra_info().is_call_release_gil()
        // `pyjitpl.py direct_libffi_call` executes `jit_ffi_call_impl_*`
        // and records `call_release_gil`. The helper is
        // `dont_look_inside` and does not re-enter Python; the forces
        // guard belongs to the recorded release-gil op.
        && call_descr.get_extra_info().oopspecindex != majit_ir::OopSpecIndex::LibffiCall
}

/// `_match_signature` (and nested finditem) records `CALL_MAY_FORCE` in its
/// numbered CallResult section (`pyjitpl.py` `perform_call` / `newframe`).
fn allow_numbered_may_force_record<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) -> bool {
    ctx.session.borrow().helper_chain() == super::HelperChain::Numbered
        && ctx.fbw_mode.allow_numbered_may_force
}

/// `executor.execute_varargs` for one residual, then the caller's
/// `record_after_execute` hook.
///
/// Forces callers (`direct_call_may_force`, `direct_call_release_gil`,
/// `direct_libffi_call`, `direct_assembler_call`) record after
/// `vrefs_after_residual_call`, with the concrete result already known
/// (`history.record_nospec`). Non-forces callers record where
/// `execute_and_record_varargs` does: as soon as the helper returns, before
/// any later op this executor emits for that call. `None` records nothing
/// here; the caller then records a symbolic op on a decline
/// (`!hook_state.ran`).
///
/// Escape handoff for a `CALL_ASSEMBLER` whose result is not the caller's
/// dest. Constructor: `descr_call`'s tail after `__init__`. Send-ex:
/// `_send_ex`'s tail after the portal return (`frame_finished_execution`).
#[derive(Clone)]
pub(crate) enum AssemblerContinuationEscape {
    Constructor {
        call_pc: usize,
        instance: OpRef,
    },
    SendEx {
        call_pc: usize,
        generator: OpRef,
    },
    /// The operator a loop-bearing dunder was called from, with the caller
    /// paused past the operator's opcode and the tail's extra ref.
    OperatorTail {
        call_pc: usize,
        tail: crate::operator_continuation::OperatorTail,
        caller: InlineParentFrame,
        receiver: Option<OpRef>,
    },
}

impl AssemblerContinuationEscape {
    /// The ref the tail still reads after the call.
    fn live_box(&self) -> Option<OpRef> {
        match *self {
            AssemblerContinuationEscape::Constructor { instance, .. } => Some(instance),
            AssemblerContinuationEscape::SendEx { generator, .. } => Some(generator),
            AssemblerContinuationEscape::OperatorTail { receiver, .. } => receiver,
        }
    }
}

/// Whether this residual would apply the first effect of the numbered helper
/// chain that a rewind to its CALL cannot undo, at a point the blackhole
/// could not continue from.
///
/// `MIFrame.pc` is already past the call when a later abort runs
/// `convert_and_run_from_pyjitpl`, so upstream continues after any effect. A
/// helper body here can still reach an operation the blackhole cannot run (an
/// `abort/` marker or a funcbox with no address), and then neither
/// continuing nor running the CALL again is right. Before the first effect
/// the CALL can still be made as one residual call, which is what
/// `policy.py look_inside_graph` gets for a graph the JIT cannot handle.
fn first_effect_is_unresumable<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_descr: &dyn majit_ir::descr::CallDescr,
    func_ptr: i64,
    allboxes: &[OpRef],
    op_pc: usize,
    post_call_pc: usize,
    pending_result: Option<(char, usize)>,
) -> bool {
    let helper = call_descr.get_extra_info().runtime_helper;
    let commits = (call_descr.result_type() == majit_ir::Type::Void
        || helper_kind_writes_live_heap(helper))
        && helper != majit_ir::RuntimeHelperKind::ClearInFlightException
        && !pyre_interpreter::is_list_write_barrier(func_ptr as usize)
        && !pyre_interpreter::is_rerunnable_bookkeeping_residual(func_ptr as usize)
        && !pyre_interpreter::is_rewindable_root_bracket_residual(func_ptr as usize)
        && !is_rewindable_exc_materialize_residual(func_ptr);
    if !commits {
        return false;
    }
    let (entry_index, already_applied) = {
        let session = ctx.session.borrow();
        if session.helper_chain() != super::HelperChain::Numbered {
            return false;
        }
        let Some(outer) = session
            .framestack
            .iter()
            .rev()
            .take_while(|frame| frame.is_helper_level())
            .last()
        else {
            return false;
        };
        (
            outer.entry_trace_index,
            fbw_heap_writing_effect_count() != outer.entry_heap_writing_effects,
        )
    };
    !already_applied
        && !residual_skips_heap_writing_odometer(
            ctx,
            call_descr,
            func_ptr,
            allboxes,
            Some(entry_index),
        )
        && !if call_descr.get_extra_info().check_can_raise(false) {
            super::resume_snapshot::helper_may_force_resumes_in_frame(
                ctx,
                op_pc,
                post_call_pc,
                pending_result,
            )
        } else {
            super::resume_snapshot::helper_continues_after_call(ctx, post_call_pc)
        }
}

/// The executor's up-front refusal, decided before anything runs: the
/// `(reason, funcptr, symbolic)` that makes
/// [`try_execute_residual_call_via_executor_inner`] return
/// `OrthodoxSubWalkTraceUnsupported` before executing the call.
/// `op_pc` is the residual's jitcode pc; `post_call_pc` is its next pc.
/// `pending_result` is the destination `make_result_of_lastop`
/// (`pyjitpl.py`) writes after `do_residual_call`; `None` when there is
/// none or the result is already in the banks.
pub(crate) fn residual_call_refused_up_front<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_opcode: OpCode,
    allboxes: &[OpRef],
    call_descr: &dyn majit_ir::descr::CallDescr,
    op_pc: usize,
    post_call_pc: usize,
    pending_result: Option<(char, usize)>,
) -> Option<(&'static str, i64, i64)> {
    // Orthodox sub-jitcode walk safety (#171 wall-5d): a residual call whose
    // funcbox is NULL or a `symbolic_fnaddr` placeholder — a 64-bit `DefaultHasher`
    // hash of an in-body helper's `CallPath`/`CallTarget`, minted when
    // `jit_trace_fnaddrs()` has no entry for it (e.g. the zero-arg
    // `SyntheticTransparentCtor "Tuple"` unit constructor inside
    // `w_list_append`) — must not be recorded while inlining a sub-jitcode
    // body.  The production fall-throughs below leave such a call symbolic when
    // folding declines, on the contract that it runs at runtime against live
    // state; but a sub-walk's recorded trace is committed and compiled, so the
    // backend bakes the hash as a code address and the trace branches straight
    // to it -> SIGSEGV.  Decline the whole descent so it aborts gracefully at
    // the first un-lowered helper.  Symbolic hashes carry the
    // `SYMBOLIC_FNADDR_BASE` high-16-bit tag no real funcptr can carry.
    //
    // A published address is the weaker claim that the funcptr is real, not
    // that its signature fits the residual ABI.  The executor writes one word
    // per `arg_types()` entry, so a helper taking a fat pointer receives its
    // second half from whichever register the caller last wrote, and reading
    // that as a length dereferences an address nothing chose --- a fault
    // inside the callee, past every check this walk makes.
    // `is_abi_unsound_argument_residual` / `is_abi_unsound_result_residual`
    // name exactly the helpers published with such a parameter or result, so
    // the descent declines before running one and the interpreter makes the
    // call with the value whole.
    //
    // A may-force residual inside a transparent helper is recorded when its
    // post-call GUARD_NOT_FORCED / GUARD_NO_EXCEPTION number the helper
    // section at the post-call `-live-` (`capture_resumedata` on the helper
    // `MIFrame`) and every section those later guards would number is
    // blocker-free (`numbered_helper_sections_blocker_free`). A later
    // plain guard runs `helper_resume_reaches_blocker`; refusing it after
    // the callback has executed rewinds that Python code. Otherwise it is
    // declined for the resume it would need.
    // Those guards fail after the Python code it called back into has run: a
    // callback that raises forces the caller's frame vref on `leave`, and so
    // does one that escapes its frame. When the helper section is not
    // numbered, the guards resume at the Python CALL that entered it, and
    // the CALL runs the callback a second time -- or, with the exception
    // still pending at that coordinate, lets it past the CALL's handler.
    // `post_call_pc` is the residual's next jitcode pc, the `-live-` the later
    // `ctx.live_after_jit_pc = op.next_pc` assigns before those guards are
    // captured; `usize::MAX` when there is none.
    // `_match_signature` (and nested finditem) sets `allow_numbered_may_force`
    // so a numbered CallResult section records even when the blocker-free
    // pre-check has not yet seen the post-call `-live-`.
    if !ctx.fbw_mode.inline_subwalk {
        return None;
    }
    let Some(&funcbox) = allboxes.first() else {
        return None;
    };
    if funcbox.is_constant()
        && let Some(majit_ir::Value::Int(addr)) = ctx.trace_ctx.box_value(funcbox)
    {
        if addr == 0 || majit_jitcode::codewriter::call::is_symbolic_fnaddr(addr) {
            // `symbolic` resolves against `symbolic_fnaddr_paths` in the
            // build's jit metadata, so carry the hash for the report.
            Some(("symbolic", addr, addr))
        } else if residual_fnaddr_is_not_executable(addr as usize) {
            // A real funcptr reached here, so there is no hash to carry, and
            // zero is what this variant spells for that.
            Some(("abi-unsound-arg", addr, 0))
        } else if may_force_needs_helper_frame_resume(ctx, call_opcode, call_descr, addr)
            && !allow_numbered_may_force_record(ctx)
            && !super::resume_snapshot::helper_may_force_resumes_in_frame(
                ctx,
                op_pc,
                post_call_pc,
                pending_result,
            )
        {
            Some(("may-force-in-transparent-helper", addr, 0))
        } else if first_effect_is_unresumable(
            ctx,
            call_descr,
            addr,
            allboxes,
            op_pc,
            post_call_pc,
            pending_result,
        ) {
            Some(("effect-before-unlowered-op", addr, 0))
        } else {
            None
        }
    } else if call_opcode.is_call_may_force()
        && ctx.fbw_mode.transparent_helper_subwalk
        && !allow_numbered_may_force_record(ctx)
    {
        // A red funcbox cannot run through `cpu.bh_call_*`
        // (`ConstInt.getint`). Falling through records it symbolically
        // (`do_residual_call` after `execute_varargs`) and lets a later
        // residual in this helper execute. The Const may-force gate
        // above already refuses that resume; a register target is the
        // same CALL_MAY_FORCE.
        Some(("may-force-in-transparent-helper", 0, 0))
    } else {
        None
    }
}

/// `assembler_continuation_escape` is the `CALL_ASSEMBLER` CALL pc plus the
/// box the synthesised tail still needs (constructor instance, or the
/// generator `_send_ex` reads). An escape latches that tail plus the caller,
/// rather than stamping the portal return into the CALL dest.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_execute_residual_call_via_executor_inner<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_opcode: OpCode,
    allboxes: &[OpRef],
    call_descr: &dyn majit_ir::descr::CallDescr,
    op_pc: usize,
    blackhole_result: Option<(usize, char, usize)>,
    assembler_continuation_escape: Option<AssemblerContinuationEscape>,
    namespace_write_journaled: bool,
    mut record_after_execute: Option<
        &mut dyn FnMut(
            &mut WalkContext<'_, '_, Sym>,
            Option<majit_ir::Value>,
        ) -> Result<OpRef, DispatchError>,
    >,
) -> Result<ResidualExecOutcome, DispatchError> {
    let _operand_boxes = super::vable_ops::OperandBoxGuard::enter(ctx.session, allboxes);
    // The hook, not the caller, births the op (`execute_and_record_varargs`
    // records after `executor.execute_varargs`). `OpRef::NONE` until then.
    let mut recorded = OpRef::NONE;
    // Root the tail's live box across the residual: a force inside `__init__`
    // or the generator portal can collect, and the assembler tail still needs
    // `w_newobject` / the generator `_send_ex` reads.
    let assembler_tail_pin = assembler_continuation_escape.as_ref().and_then(|escape| {
        let boxed = escape.live_box()?;
        match ctx.trace_ctx.concrete_of_opref(boxed) {
            Some(majit_ir::Value::Ref(gc)) if gc != majit_ir::GcRef::NO_CONCRETE => {
                owner_root_if_gc(gc.0)
            }
            _ => None,
        }
    });
    // `execute_varargs` clears the metainterp exception slot at residual-call
    // entry, before the helper can either run or leave the call recorded
    // symbolically. A handled exception from an earlier opcode must not survive
    // across the back edge and make a later linear `catch_exception/L` look like
    // it is handling a fresh raise.
    clear_walk_exception(ctx);

    // `_interpret` runs `run_one_step` (this residual) and only then
    // `blackhole_if_trace_too_long`. A previous Continue that already
    // crossed the limit either latched and raised, or is still executing
    // every call until a later post-step can hand off
    // (`helper_too_long_decision`). Do not residualize the CALL here
    // (`declined_symbolic`): that leaves subsequent steps without the
    // concrete result `execute_varargs` would have produced.

    // `blackhole_result`'s pc is the residual's next jitcode pc.
    // `pending_result` is the destination `make_result_of_lastop`
    // (`pyjitpl.py`) writes after `do_residual_call`; void (`'v'`) has none.
    let (post_call_pc, pending_result) = match blackhole_result {
        Some((pc, bank, color)) => (pc, (bank != 'v').then_some((bank, color))),
        None => (usize::MAX, None),
    };
    let unsupported_funcbox = residual_call_refused_up_front(
        ctx,
        call_opcode,
        allboxes,
        call_descr,
        op_pc,
        post_call_pc,
        pending_result,
    );
    if let Some((reason, addr, symbolic)) = unsupported_funcbox {
        // Every caller catches this variant to decline its whole fold, so
        // without a report here the helper that stopped the descent is
        // unnameable.
        if fbw_debug_abort_enabled() {
            let path = majit_metainterp::resolve_symbolic_fnaddr_path(addr);
            let live = pyre_interpreter::jit_trace_fnaddr_rows()
                .iter()
                .find(|(_, registered)| *registered == addr)
                .map(|(p, _)| *p);
            eprintln!(
                "[subwalk-unsupported] pc={op_pc} {reason}={addr:#x} path={path:?} live={live:?}"
            );
        }
        return Err(DispatchError::OrthodoxSubWalkTraceUnsupported {
            pc: op_pc,
            symbolic,
        });
    }
    // Authoritative-executor gate: fire ONLY when the walk is the sole
    // concrete-execution leg (the production full-body walk and its
    // inline sub-walks; the per-opcode arm walk is retired).  Shadow /
    // diagnostic-probe runs leave the flag `false` so the call is
    // recorded symbolically without re-running its side effects.
    if !ctx.is_authoritative_executor {
        return Ok(declined_symbolic(call_opcode));
    }
    let plain_or_loopinvariant = matches!(
        call_opcode,
        OpCode::CallI
            | OpCode::CallR
            | OpCode::CallF
            | OpCode::CallN
            | OpCode::CallLoopinvariantI
            | OpCode::CallLoopinvariantR
            | OpCode::CallLoopinvariantF
            | OpCode::CallLoopinvariantN
    );
    // `pyjitpl.py do_residual_call` forces branch: every
    // `CallMayForce*` is concrete-executed, with the active
    // virtualizable bracketed by the token protocol (set
    // TOKEN_TRACING_RESCALL before the call, probe-and-clear after —
    // see the doc bullet above).
    let is_may_force = matches!(
        call_opcode,
        OpCode::CallMayForceI
            | OpCode::CallMayForceR
            | OpCode::CallMayForceF
            | OpCode::CallMayForceN
    );
    // `execute_varargs` runs the helper before `record_result_of_call_pure`.
    // Cannot-raise and can-raise elidable calls both reach `execute_residual_call`
    // here, once. A cannot-raise decline stays `PureUnfolded`: that cause does
    // not mark the walk unjournaled (`fbw_mark_unjournaled_effect`).
    let is_pure = matches!(
        call_opcode,
        OpCode::CallPureI | OpCode::CallPureR | OpCode::CallPureF | OpCode::CallPureN
    );
    let cannot_raise_pure = is_pure && !call_descr.get_extra_info().check_can_raise(false);
    if !plain_or_loopinvariant && !is_may_force && !is_pure {
        return Ok(decline_symbolic_or_pure(cannot_raise_pure, call_opcode));
    }
    if allboxes.is_empty() {
        return Ok(decline_symbolic_or_pure(cannot_raise_pure, call_opcode));
    }
    // Funcbox must be a Const. `cpu.bh_call_*` reads it with `ConstInt.getint()`.
    // a non-const funcbox carries a stale stamp and dereferencing it as a
    // code address SEGVs.  pyjitpl.py forces the funcbox through
    // the executor's `cpu.bh_call_*` `ConstInt.getint()` path which
    // implicitly requires constness too (residual_call descrs always
    // carry a fixed funcptr at translation time).
    if !allboxes[0].is_constant() {
        return Ok(decline_symbolic_or_pure(cannot_raise_pure, call_opcode));
    }
    // The LOAD_CONST helper (oopspec `LoadConst`) has a dedicated fold in the
    // residual_call dispatchers: when the const index AND the code pointer
    // (`frame.pycode`) are both concrete, it materializes `co_consts[idx]`
    // directly and suppresses the residual.  When that fold declines — the
    // promoted `frame.pycode` is concrete for the portal frame but an inlined
    // callee sub-walk does not seed it — the residual is recorded so the
    // loop computes it at runtime from the live frame's real `pycode`.
    // Executing it concretely here would pass the unseeded (null/garbage)
    // code pointer to `bh_load_const_fn`, which dereferences it via
    // `w_code_get_ptr` and faults.  Leave it symbolic, mirroring the fold's
    // "falls through to the generic record" contract.
    if call_descr.get_extra_info().runtime_helper == majit_ir::RuntimeHelperKind::LoadConst {
        return Ok(decline_symbolic_or_pure(cannot_raise_pure, call_opcode));
    }
    let funcptr_val = ctx.trace_ctx.box_value(allboxes[0]);
    let func_ptr = match funcptr_val {
        Some(majit_ir::Value::Int(addr)) => addr,
        _ => return Ok(decline_symbolic_or_pure(cannot_raise_pure, call_opcode)),
    };
    // Safety gate — reject NULL (upstream's "no address" spelling in
    // `jitcode.py::JitCode.__init__`) and `symbolic_fnaddr_for_path`
    // placeholder values that escaped runtime patching.  Pyre's
    // codewriter mints a 64-bit hash of the helper's `CallPath` when
    // the build-time `pyre_interpreter::jit_trace_fnaddrs()` snapshot
    // has no entry for it (`symbolic_fnaddr_for_path` in
    // `majit-translate/src/codewriter/call.rs`).  `runtime_fnaddr_patch` rewrites
    // these to real runtime addresses only when the path appears in
    // both the build-time and runtime registries; helpers absent from
    // the runtime registry retain the hash and dereferencing it as a
    // code address SIGBUSes.  Hashes carry the `SYMBOLIC_FNADDR_BASE`
    // high-16-bit tag no real funcptr can carry on any target (a bit-47
    // range test would misclassify every real funcptr on aarch64 Linux,
    // whose 48-bit VA maps code at 0xaaab…/0xffff…).
    if func_ptr == 0 || majit_jitcode::codewriter::call::is_symbolic_fnaddr(func_ptr) {
        return Ok(decline_symbolic_or_pure(cannot_raise_pure, call_opcode));
    }
    // Same unsound-argument set the inline-subwalk gate consults above.
    // Top-level FBW (bridge retrace after a compiled-loop guard) used to
    // skip it and execute the helper with one word per `arg_types()` slot;
    // a fat-pointer parameter then reads the next register as a length and
    // memmoves from a wild address (`exception_reused_object_tb_not_doubled`
    // cranelift SIGSEGV in `try_execute_residual_call_via_executor_inner`).
    if residual_fnaddr_is_not_executable(func_ptr as usize) {
        // `declined_symbolic` skips only the tracing-time invocation and
        // leaves the residual CALL in the trace. The backend then supplies
        // one word per `arg_types()` entry to a helper that expects a
        // multiword parameter or result. Abort the enclosing walk the same
        // way the inline-subwalk gate above does.
        if fbw_debug_abort_enabled() {
            eprintln!("[subwalk-unsupported] pc={op_pc} abi-unsound={func_ptr:#x}");
        }
        // A cannot-raise pure call used to return before this gate. An `Err`
        // here would abort the walk with no recorded call; keep the decline.
        if cannot_raise_pure {
            return Ok(ResidualExecOutcome::Declined(ResidualDecline::PureUnfolded));
        }
        return Err(DispatchError::OrthodoxSubWalkTraceUnsupported {
            pc: op_pc,
            symbolic: 0,
        });
    }
    // A residual whose funcptr is a `PyFrame` operand-stack accessor
    // (`pop`/`push`/`peek`/`peek_at`) reads or mutates the live frame's
    // operand stack.  During a walk that stack is empty — the walk holds
    // operand values symbolically in its register banks, not on the real
    // frame (the portal lowers stack ops to vable array writes; these
    // accessors appear only inside inlined callee sub-jitcode bodies such as
    // `pop_value`).  Executing one here underflows `PyFrame::pop`'s
    // `valuestackdepth > stack_base()` assertion against the paused outer
    // frame.  Record it symbolically instead, mirroring the tracer's
    // never-mutate-the-traced-frame discipline; it runs at runtime against a
    // frame whose operand stack the compiled trace's preceding pushes have
    // populated.
    if pyre_interpreter::is_pyframe_operand_stack_accessor(func_ptr as usize) {
        return Ok(decline_symbolic_or_pure(cannot_raise_pure, call_opcode));
    }
    // The `list_write_barrier` residual (the #171 object-append fold's Object
    // arm leaves it as a residual because it is `#[dont_look_inside]`) is pure
    // idempotent GC bookkeeping — re-running it on a body replay only re-adds
    // the list to the remembered set, never doubling user-visible state.  It
    // must still EXECUTE concretely below — the walk mutates the live heap, so
    // the store it guards has really happened — but it is not a
    // body effect: keep it out of the in-flight-FOR_ITER body-effect accounting
    // so an Object-strategy comprehension append (`[(i, i) for …]`, `[None …]`)
    // is not refuse-dropped.  RPython treats the write barrier the same way —
    // `COND_CALL_GC_WB` is never executed by pyjitpl
    // (`rpython/jit/metainterp/executor.py:446`), is neither can-raise nor a
    // call (`resoperation.py:1124-1125`), and is inserted only by the backend
    // GC rewrite pass after optimization (`backend/llsupport/rewrite.py`),
    // so it never participates in the metainterp's side-effect analysis.
    let is_idempotent_gc_barrier = pyre_interpreter::is_list_write_barrier(func_ptr as usize);
    // The void bookkeeping residuals a descent into a translated body meets
    // before it reaches any real work: a stack check and a `OnceLock` lazy
    // init, both of which reach the same state when re-run.  Joined into
    // `provably_side_effect_free` below rather than repeated at each
    // accounting, so every consumer of that predicate — the nested sub-walk
    // decline included — reads one answer.  Before a callee body was traced
    // through, these ran inside one opaque residual that the caller's own
    // recognisers could exempt whole; tracing splits them out, and each split
    // piece has to carry the exemption the whole used to.
    let is_rerunnable_bookkeeping =
        pyre_interpreter::is_rerunnable_bookkeeping_residual(func_ptr as usize);
    // Same re-runnability question as `stack_check`: `dont_look_inside`
    // (`rlib/jit.py dont_look_inside`) residualises the call but does not
    // license the optimizer to drop it (`elidable`).  A rewind re-pins from
    // the save point it finds, so the odometer must not count the bracket
    // the way the descent scan already does not.
    let is_rewindable_root_bracket =
        pyre_interpreter::is_rewindable_root_bracket_residual(func_ptr as usize);
    let is_rewindable_exc_materialize = is_rewindable_exc_materialize_residual(func_ptr as i64);
    if allboxes.len() - 1 > majit_jitcode::codewriter::insns::MAX_HOST_CALL_ARITY {
        return Ok(decline_symbolic_or_pure(cannot_raise_pure, call_opcode));
    }
    // A void residual (CALL_N family) is a side effect with no result box, so
    // `do_residual_call` executes it EAGERLY during the walk and resumes the
    // compiled loop at iteration N+1 (the commit-invariant note below) — a
    // deferred void store is lost (its symbolic op fires only for N+1+).  When a
    // void call's arg cannot be resolved to a concrete (`GcRef(usize::MAX)` =
    // "no concrete known", or `None` = unbound), eager execution is impossible
    // AND deferral drops the store, so neither path is correct: abort the trace
    // gracefully (interpreter fallback) rather than silently drop it.  This is
    // the off-by-one for a module-global loop that builds and stores a heap
    // object then reads it back (`g = [n]; ... g[0]`): the `STORE_NAME` is a
    // void `CallN` whose value is the still-virtual `BUILD_LIST` result, so the
    // iteration-N store never reaches the cell.  A value-returning call with a
    // non-concrete arg is safe to leave symbolic — the compiled loop computes
    // its result at runtime with no lost side effect.
    let is_void = matches!(
        call_opcode,
        OpCode::CallN | OpCode::CallMayForceN | OpCode::CallLoopinvariantN
    );
    let mut args = Vec::with_capacity(allboxes.len() - 1);
    let mut arg_is_ref = Vec::with_capacity(allboxes.len() - 1);
    for (arg_index, &arg) in allboxes[1..].iter().enumerate() {
        let (v, is_ref) = match ctx.trace_ctx.box_value(arg) {
            Some(majit_ir::Value::Int(n)) => (n, false),
            Some(majit_ir::Value::Ref(r)) => {
                if r == majit_ir::GcRef::NO_CONCRETE {
                    if is_void {
                        return Err(DispatchError::ResidualCallArgUnbound {
                            pc: op_pc,
                            arg_index,
                        });
                    }
                    if fbw_debug_abort_enabled() {
                        probe_resid_decline_ctx(
                            ctx,
                            "NO_CONCRETE",
                            op_pc,
                            arg_index,
                            arg,
                            allboxes,
                        );
                    }
                    return Ok(decline_unavailable_or_pure(cannot_raise_pure));
                }
                (r.as_usize() as i64, true)
            }
            Some(majit_ir::Value::Float(f)) => (f.to_bits() as i64, false),
            Some(majit_ir::Value::Void) => (0, false),
            None => {
                if is_void {
                    return Err(DispatchError::ResidualCallArgUnbound {
                        pc: op_pc,
                        arg_index,
                    });
                }
                if fbw_debug_abort_enabled() {
                    probe_resid_decline_ctx(ctx, "box_value=None", op_pc, arg_index, arg, allboxes);
                }
                return Ok(decline_unavailable_or_pure(cannot_raise_pure));
            }
        };
        arg_is_ref.push(is_ref);
        args.push(v);
    }
    let residual_arg_pins = ResidualArgPins::capture(&args, &arg_is_ref);
    residual_arg_pins.refresh(&mut args);
    let helper = call_descr.get_extra_info().runtime_helper;
    // `bh_load_method_self_fn` dereferences `attr` (`is_method`) before it
    // looks at `obj`. A null or unaligned word is not a PyObject — a
    // bit-cast of 1 reaches this executor as an Int box the Ref null-check
    // below does not see. Decline; the compiled call runs with the real
    // operands.
    if helper == majit_ir::RuntimeHelperKind::LoadMethodSelf {
        let object_arg_unusable = args.iter().take(2).any(|&arg| {
            let bits = arg as usize;
            bits == 0 || bits % std::mem::align_of::<usize>() != 0
        });
        if object_arg_unusable {
            return Ok(decline_symbolic_or_pure(cannot_raise_pure, call_opcode));
        }
    }
    // #57 (Finding #1, in-place container mutation): an in-flight FOR_ITER
    // body's `acc += delta` is a bare `NB_INPLACE_*` `BinaryOp` residual (args
    // = [lhs, rhs, op_code]) that may mutate its receiver in place at the C
    // level — no Void result, no write tag, no user frame — so none of the
    // body-effect signals below see it.  A committed non-journaled in-place
    // mutation that an aborting walk delivers would be re-run (double); dropped,
    // it would lose the iteration's tail.  Two recoverable shapes are handled
    // here, decided BEFORE any vable/tracing-call state is set up so an early
    // decline strands nothing:
    //
    //  * `acc += [ints]` for two Integer-strategy lists — the extend keeps `acc`
    //    Integer-strategy, so `w_list_int_set_len` can rewind it.  Capture the
    //    pre-extend length; the success arm journals it so the abort rollback
    //    undoes the one extend and the deliver re-applies it exactly once.
    //  * an immutable receiver (`int`/`bool`/`float`/`tuple`/`str`/`bytes`) —
    //    `+=` yields a FRESH object and rebinds the journaled local, so a plain
    //    deliver re-run is exact with no journaling.
    //
    // Any OTHER *exact builtin* receiver — an object-/float-strategy list,
    // `bytearray`, `set`, `dict`, `array`, a mixed `int-list += non-ints` that
    // would change strategy, … — may commit a mutation the rollback cannot
    // rewind, so decline the walk here and let this loop run interpreted
    // (exact), like the gate refusing an unsupported body op.  A user instance
    // must not take that decline: its `__iadd__`/`__isub__`/… has not run yet,
    // while the in-flight `FOR_ITER` item has already been consumed.  The
    // permanent-abort path then drops that item (the conservative delivery
    // gate sees the loop's preceding `STORE_NAME`), silently skipping one
    // augmented-assignment iteration at the trace-entry boundary.  Let the
    // normal residual dispatch execute user special methods; its existing
    // user-frame effect accounting handles any later abort.
    let inplace_list_journal: Option<(pyre_object::PyObjectRef, usize)> =
        if call_descr.get_extra_info().runtime_helper == majit_ir::RuntimeHelperKind::BinaryOp
            && args.len() >= 3
            && pyre_interpreter::runtime_ops::binary_op_tag_is_inplace(args[2])
            && fbw_foriter_inflight_active()
        {
            let lhs = args[0] as usize as pyre_object::PyObjectRef;
            let rhs = args[1] as usize as pyre_object::PyObjectRef;
            unsafe {
                if pyre_object::pyobject::is_exact_list(lhs)
                    && pyre_object::listobject::w_list_is_integer_strategy(lhs)
                    && pyre_object::pyobject::is_exact_list(rhs)
                    && pyre_object::listobject::w_list_is_integer_strategy(rhs)
                {
                    Some((lhs, pyre_object::w_list_len(lhs)))
                } else if pyre_object::pyobject::is_int_or_long(lhs)
                    || pyre_object::pyobject::is_bool(lhs)
                    || pyre_object::pyobject::is_float(lhs)
                    || pyre_object::pyobject::is_tuple(lhs)
                    || pyre_object::unicodeobject::is_str(lhs)
                    || pyre_object::bytesobject::is_bytes(lhs)
                {
                    None
                } else if pyre_object::pyobject::is_exact_builtin_instance(lhs) {
                    // Hidden by the old cannot-raise early return. An `Err`
                    // would drop the call; decline as `PureUnfolded` instead.
                    if cannot_raise_pure {
                        return Ok(ResidualExecOutcome::Declined(ResidualDecline::PureUnfolded));
                    }
                    return Err(DispatchError::InplaceContainerMutationUnsupported { pc: op_pc });
                } else {
                    None
                }
            }
        } else {
            None
        };
    // A `jit_list_append(list, value)` residual (LIST_APPEND opcode, tagged
    // `ListAppendValue`) reaches this generic executor only when the orthodox
    // append fold DECLINED and fell through — most commonly at a realloc
    // boundary, where the backing block is full and the in-place fast-store
    // fold cannot lower the resize (`w_list_append`'s `Vec::push` else-leg is an
    // un-lowered allocating helper).  Executing it here mutates `list` in place
    // (resize + store); journal the pre-append length so an aborting walk's
    // rollback rewinds the one append and the deliver re-applies it exactly once
    // (the same `fbw_list_journal_push_append` contract the fold's own commit uses),
    // making the fall-through abort-safe instead of a silent double.
    let list_append_journal: Option<(pyre_object::PyObjectRef, usize)> =
        if call_descr.get_extra_info().runtime_helper
            == majit_ir::RuntimeHelperKind::ListAppendValue
        {
            let list = args
                .first()
                .map(|&a| a as usize as pyre_object::PyObjectRef);
            list.filter(|&l| !l.is_null() && unsafe { pyre_object::pyobject::is_list(l) })
                .map(|l| unsafe { (l, pyre_object::w_list_len(l)) })
        } else {
            None
        };
    // `execute_residual_call` and the `last_instr` publish ahead of it can
    // minor-collect (`gctransform/shadowstack.py` `push_roots` / `pop_roots`).
    // The copies in `inplace_list_journal` / `list_append_journal` are not
    // roots; these owner roots are. The Ok arm re-reads from them before
    // `fbw_list_journal_push_append`, the way the result slot is re-read
    // from `residual_result_scope`.
    let inplace_list_root = inplace_list_journal
        .as_ref()
        .and_then(|(lhs, _)| owner_root_if_gc(*lhs as usize));
    let list_append_root = list_append_journal
        .as_ref()
        .and_then(|(list, _)| owner_root_if_gc(*list as usize));
    // `do_residual_call` (pyjitpl.py for CALL_MAY_FORCE_N /
    // CALL_LOOPINVARIANT_N / CALL_N) runs `executor.execute_varargs` for a void
    // call exactly like the value-returning shapes, applying the side effect
    // once during tracing and then resuming the compiled loop at the *next*
    // iteration (`raise_continue_running_normally`, pyjitpl.py, hands
    // back the end-of-iteration-N state so iteration N is never re-run).  Pyre
    // mirrors the second half via the walk-end commit
    // (`flush_walk_end_state_to_frame`, run_perfn_walk): a successful commit
    // adopts the end-of-walk frame so the compiled loop enters at iteration
    // N+1, leaving the eagerly-applied side effect counted once.  Executing
    // void calls here (rather than recording-only) keeps that invariant whole —
    // a deferred void store would be lost on commit (its symbolic op only fires
    // for N+1+), which is why deferral previously forced the no-commit legacy
    // replay.  The replay path that re-runs iteration N has the symmetric
    // hazard for already-executed value calls (e.g. `list.insert` returns the
    // None ref, so it is not a void call yet still mutates) — eager-everything +
    // commit is the single consistent rule, matching `do_residual_call`.
    //
    // The standard virtualizable box pointer for a MayForce residual — a
    // force inside the callee could escape the frame.  None for non-forces
    // opcodes and when no live vable exists (the jitdriver has no standard
    // virtualizable, or unit-test init disabled the heap pointer) — nothing
    // the callee could force.  The token is armed further below, past every
    // decline gate.
    //
    // The token protocol is on `unwrap_virtualizable_box(virtualizable_boxes[-1])`
    // (`vable_and_vrefs_before_residual_call`).
    let mut vable_obj_root = if is_may_force {
        ctx.trace_ctx
            .standard_virtualizable_box()
            .and_then(|_| {
                ctx.trace_ctx
                    .standard_virtualizable_ptr()
                    .map(|p| p as *const u8)
            })
            .filter(|p| !p.is_null())
            .map(|p| Box::new(p as usize as i64))
    } else {
        None
    };
    // A Python-level callee re-enters the interpreter (`eval_loop_jit` →
    // `jit_merge_point`) while this walk still holds the driver. Suspend
    // re-entrant merge-point continuation so the callee's bytecodes are not
    // recorded onto THIS walk's `TraceCtx`. The portal runner may still start
    // a nested MetaInterp for a different green key (`warmstate.py`
    // `bound_reached`); that attempt parks this ctx. Plain C-helper callees
    // never re-enter, so the guard is a no-op for them.
    //
    // In RPython the tracing metainterp and the executing (blackhole /
    // compiled) interpreter are SEPARATE objects, so `do_residual_call`
    // never perturbs the tracer's virtualizable boxes. Pyre shares one
    // `TraceCtx` across the walk and any re-entrant JIT activity the
    // concrete call triggers. `set_vable_ptr` no longer retargets an
    // active ctx (`virtualizable.py write_boxes` stays on the frame the
    // boxes name), but a nested `initialize_virtualizable` or bridge
    // start on this same ctx still would. Snapshot the standard
    // virtualizable pointer and restore it after the call so the walk's
    // subsequent vable token protocol / field reads see the frame being
    // traced, mirroring RPython's separate-state isolation.
    let saved_vable_heap_ptr = ctx.trace_ctx.virtualizable_heap_ptr();
    // The call can allocate, and a minor collection moves a nursery frame.
    // `saved_vable_heap_ptr` is the live virtualizable
    // (`initialize_virtualizable` / `read_boxes`). Restore writes the
    // forwarded address (`pyjitpl.py` holds the virtualizable in a
    // box the GC traces).
    let mut saved_vable_root = Some(SavedVableRoot::push(
        saved_vable_heap_ptr.filter(|p| !p.is_null()),
    ));
    // #57 Option C (Finding #1, R1 double-apply guard): whether THIS residual
    // could commit an irreversible heap mutation the journals do not cover,
    // while an in-flight FOR_ITER item is already captured (a consume ran
    // earlier this iteration).  The journaled list ops (setitem / append) run
    // OUTSIDE this executor (`try_walker_orthodox_list_append`) and roll back
    // on abort, so they are not body-effect candidates here.
    //
    // The OLD allow-list (`StoreSubscr` / `CallFn` / `SetCurrentException`
    // only) MISSED the many statement-level mutators that reach this executor
    // concretely, succeed, and carry `RuntimeHelperKind::None` (`store_attr_fn` /
    // `delete_subscr_fn` / `delete_attr_fn` / `list_extend_fn` / `store_name_fn`
    // / `store_global` / `store_slice` …): a missed mutator is a silent double
    // on a body re-run (correctness-FATAL).  Track residuals that WRITE live
    // heap state outside the journals.
    //
    // The write discriminator is the residual's RESULT TYPE plus the
    // value-returning-mutator helper tags — NOT `extraeffect`, which cannot
    // separate a write from a read: `getattr_fn` (a pure `.append` bound-method
    // lookup) and `store_attr_fn` are BOTH `EF_FORCES_VIRTUAL_OR_VIRTUALIZABLE`
    // (the analyzer is stubbed, so `write_descrs_*` are empty for both).  A
    // `Void`-result residual produces no value, so it is executed solely for
    // its heap side effect → a write.  Every statement-level mutator above
    // lowers to a `residual_call_*_v` (Void); the benign reads (`getattr`,
    // `load_global`, `load_name`, `load_deref` …) all RETURN a value, so a
    // Void result is a clean write proxy that does not over-refuse a read.
    //
    // The few VALUE-returning writes the Void test cannot see are caught by
    // helper tag: `CallFn` (an opaque Python call returning its None ref may
    // mutate arbitrary state), `StoreSubscr` (a dict/object `o[k]=v` returning
    // the stored value), `SetCurrentException` / `RestoreExcInfo` (the TLS
    // exc-slot writes), and `StoreDeref` (an in-place closure-cell write
    // returning the slot value — `nonlocal n; n += 1`).  Over-refusing only
    // these (never a benign read)
    // keeps the journaled-append body (`for_mutate`) delivering, since its
    // `getattr`/append residuals return `Ref` and carry no write tag.
    //
    // Provably read-only/elidable residuals are exempt up front: `@jit.elidable`-
    // class (`check_is_elidable`: `EF_ELIDABLE_*`, the pure executor folds
    // these) or `EF_LOOPINVARIANT` (loop-hoisted).  The `for_iter_next` consume
    // itself ([`RuntimeHelperKind::ForIterNext`]) is excluded — it is the SOURCE of
    // the capture (it runs while the PRIOR iteration's item is still in flight),
    // not a body effect for that prior iteration.  Sampled BEFORE the call so
    // the success arm can flag an effect that committed AFTER the in-flight
    // consume.
    let ei = call_descr.get_extra_info();
    let helper = ei.runtime_helper;
    // The declared re-runnability class, the axis `EffectInfo` is decided on at
    // codewriter time (`jtransform.py:620-630`): re-executing the opcode that
    // contains this residual re-executes the residual, which is harmless only
    // for an elidable or loop-hoisted one.
    let reentrant_residual =
        ei.check_is_elidable() || ei.extraeffect == majit_ir::ExtraEffect::LoopInvariant;
    // PyPy traces through `str_descr_new` -> `space.str` and therefore knows
    // that an exact builtin scalar cannot dispatch to user `__str__` code.
    // Pyre reaches the same operation through the opaque `CallFn` helper; if
    // it remains classified as arbitrary here, a loop-bearing inlined caller
    // (for example `fold`'s `for ch in str(value)`) is denied at the nested
    // residual and the whole bridge is thrown away once before that caller is
    // learned as non-inlinable.
    //
    // This is deliberately an observed-value fact, not a blanket blessing of
    // `str(x)`: both the callable and operand must be exact builtins in the
    // concrete execution this walk may have to replay.  Exact immutable scalar
    // formatting allocates only its fresh result and cannot mutate live heap or
    // enter a user frame, so replay has the same safety as an elidable call.
    // A subclass/callable override misses pointer/type identity and keeps the
    // ordinary nested-residual decline.
    let observed_exact_scalar_str =
        helper == majit_ir::RuntimeHelperKind::CallFn && args.len() == 3 && {
            let callable = args[0] as pyre_object::PyObjectRef;
            let operand = args[2] as pyre_object::PyObjectRef;
            let str_type =
                pyre_interpreter::typedef::gettypeobject(&pyre_object::pyobject::STR_TYPE);
            !callable.is_null()
                && !operand.is_null()
                && std::ptr::eq(callable, str_type)
                && unsafe {
                    pyre_object::is_exact_builtin_instance(operand)
                        && (pyre_object::is_int_or_long(operand)
                            || pyre_object::is_float(operand)
                            || pyre_object::is_complex(operand)
                            || pyre_object::is_str(operand)
                            || pyre_object::is_none(operand))
                }
        };
    // PyPy traces `space.iter(w_exact_unicode)` through
    // `W_UnicodeObject.descr_iter` into a fresh sequence iterator.  Pyre's
    // tagged `GetIter` call has the same no-user-dispatch property for an
    // exact string; subclasses retain the conservative decline.
    let observed_exact_str_iter =
        helper == majit_ir::RuntimeHelperKind::GetIter && args.len() == 1 && {
            let operand = args[0] as pyre_object::PyObjectRef;
            !operand.is_null()
                && unsafe {
                    pyre_object::is_str(operand) && pyre_object::is_exact_builtin_instance(operand)
                }
        };
    // PyPy's `space.ord` reads the immutable unicode payload directly.  Match
    // both canonical builtin-code identity and the observed exact string so a
    // rebound `ord` or a user object cannot enter this replay-safe class.
    let observed_exact_str_ord = helper == majit_ir::RuntimeHelperKind::CallFn
        && args.len() == 3
        && pyre_interpreter::builtins::is_builtin_ord_function(args[0] as pyre_object::PyObjectRef)
        && {
            let operand = args[2] as pyre_object::PyObjectRef;
            !operand.is_null() && unsafe { pyre_object::is_str(operand) }
        };
    // `abstract_isinstance_w` handles a real type through
    // `p_recursive_isinstance_type_w`: first the side-effect-free MRO test,
    // then (only on a miss) `w_inst.__class__` (`abstractinst.py`).  A
    // hit is replay-safe directly.  A miss is replay-safe only when the
    // instance type has already proven and memoized that it inherits
    // `object.__getattribute__` AND its MRO resolves `__class__` to the
    // canonical `object.__class__` descriptor.  The first fact alone is not
    // enough: `@property def __class__` retains the default getattribute path
    // but runs user code here.  Type mutation invalidates both lookup facts.
    //
    // Require the canonical callable and an ordinary class whose metaclass is
    // exactly `type`; tuple/union classinfo and custom `__instancecheck__`
    // remain on the conservative nested-residual decline.
    let observed_replay_safe_isinstance = helper == majit_ir::RuntimeHelperKind::CallFn
        && args.len() == 4
        && args[1] == 0
        && pyre_interpreter::builtins::is_builtin_isinstance_function(
            args[0] as pyre_object::PyObjectRef,
        )
        && {
            let object = args[2] as pyre_object::PyObjectRef;
            let classinfo = args[3] as pyre_object::PyObjectRef;
            !object.is_null()
                && !classinfo.is_null()
                && pyre_interpreter::typedef::r#type(classinfo).is_some_and(|meta| {
                    std::ptr::eq(meta.as_ptr(), pyre_interpreter::typedef::w_type())
                })
                && pyre_interpreter::typedef::r#type(object).is_some_and(|actual| unsafe {
                    pyre_interpreter::baseobjspace::isinstance_w(object, classinfo)
                        || pyre_interpreter::baseobjspace::isinstance_miss_class_lookup_is_pure(
                            actual.as_ptr(),
                        )
                })
        };
    // `tuple(exact_list)` arrives through the generic `CallFn` helper, not the
    // BUILD_TUPLE or CALL_INTRINSIC_1 helpers.  `builtin_tuple`'s exact-list
    // arm reads the strategy-aware length/items through `w_list_len` and
    // `w_list_getitem`, then passes the copied items to `w_tuple_new`
    // (`builtins.rs`).  It neither calls user code nor writes the list, and it
    // always returns a fresh tuple.  The exact callable, no-receiver, one-arg,
    // exact-list checks below are therefore the complete replay-safe surface;
    // every other `CallFn` remains opaque and effectful.  It shares the `CallFn`
    // helper with the `str` and `ord` arms above and is separated from them by
    // the callable identity each one pins, so at most one can hold.
    let replay_safe_tuple_from_list = helper == majit_ir::RuntimeHelperKind::CallFn
        && args.len() == 3
        && args[1] == 0
        && args[0] as usize
            == pyre_interpreter::typedef::gettypeobject(&pyre_object::pyobject::TUPLE_TYPE)
                as usize
        && args[2] != 0
        && unsafe { pyre_object::is_exact_list(args[2] as usize as pyre_object::PyObjectRef) };
    // `operator.index(x)` reaches `space_index`, whose first test is
    // `is_int_or_long`: an int (or long) is returned as-is, before any
    // `__index__` lookup, so no user code runs and nothing is written.  Every
    // other argument type dispatches through `__index__` and stays opaque.
    // Pin the callable the way the `ord` / `isinstance` / `tuple` arms above
    // do — it shares the `CallFn` helper with them and is separated by the
    // identity each one pins, so at most one can hold, and a rebound
    // `operator.index` is a different object that keeps the conservative
    // treatment.  Observe the argument too: the callable alone does not bound
    // what `space_index` will do.  `randrange`'s `_index(start)` is the
    // shape that reaches here: it is the ONLY residual the aborted walk of a
    // `[randrange(k) for _ in ...]` body executes, and classifying it as a live
    // heap write refused the in-flight FOR_ITER delivery and dropped the
    // element.
    let observed_exact_int_index = helper == majit_ir::RuntimeHelperKind::CallFn
        && args.len() == 3
        && args[1] == 0
        && pyre_interpreter::module::operator::is_operator_index_function(
            args[0] as pyre_object::PyObjectRef,
        )
        && {
            let operand = args[2] as pyre_object::PyObjectRef;
            !operand.is_null() && unsafe { pyre_object::pyobject::is_int_or_long(operand) }
        };
    // `do_residual_call` (`pyjitpl.py`) runs at any framestack depth.
    // Exact-int `BINARY_OP` / `COMPARE_OP` has no user dunder and is not
    // the self-recursive `CALL_ASSEMBLER` trampoline the nested-decline
    // hazard names.  Refusing it inside `rec` aborted the inline before
    // `sys._getframe` could force a multi-frame carrier.
    // Name the helper first.  A descended `jit_bigint_*` residual also
    // has two Ref slots, but those are `*mut BigInt` payloads, not
    // `PyObject`s; `is_int` must not see them.
    let opcode_binop_or_compare_fnaddr = BINARY_VALUE_FROM_TAG_FNADDRS.contains(&(func_ptr as i64))
        || COMPARE_VALUE_FROM_TAG_FNADDRS.contains(&(func_ptr as i64));
    let binop_or_compare_helper = matches!(
        helper,
        majit_ir::RuntimeHelperKind::BinaryOp | majit_ir::RuntimeHelperKind::CompareOp
    ) || opcode_binop_or_compare_fnaddr;
    let is_exact_int_word = |word: i64| {
        let obj = word as pyre_object::PyObjectRef;
        !obj.is_null()
            && (word as usize).is_multiple_of(std::mem::align_of::<usize>())
            && unsafe {
                pyre_object::is_int(obj)
                    && !pyre_object::is_bool(obj)
                    && pyre_object::is_exact_builtin_instance(obj)
            }
    };
    let exact_int_binop_operands = binop_or_compare_helper && {
        let ref_operand_words: Vec<i64> = call_descr
            .arg_types()
            .iter()
            .enumerate()
            .filter(|(_, ty)| **ty == majit_ir::Type::Ref)
            .filter_map(|(i, _)| args.get(i).copied())
            .collect();
        ref_operand_words.len() == 2
            && is_exact_int_word(ref_operand_words[0])
            && is_exact_int_word(ref_operand_words[1])
    };
    let observed_exact_int_binop = matches!(
        helper,
        majit_ir::RuntimeHelperKind::BinaryOp | majit_ir::RuntimeHelperKind::CompareOp
    ) && exact_int_binop_operands;
    // A codewriter residual of the same helper can arrive with
    // `RuntimeHelperKind::None`.  The fnaddr only names the helper;
    // user `__add__` / `__eq__` still mutate, so keep the exact-int gate.
    let opcode_binop_or_compare = opcode_binop_or_compare_fnaddr && exact_int_binop_operands;
    // `BUILD_TUPLE` / `BUILD_LIST` / `BUILD_MAP 0` create a fresh container
    // (`pyopcode.py`).  Re-executing the allocation cannot mutate an object
    // visible before the call.  Upstream records list construction as
    // `opimpl_newlist` (`pyjitpl.py`) and allows residual calls at every
    // `MIFrame` depth (`pyjitpl.py`); it has no nested-callee abort for
    // these allocation helpers.
    //
    // Disjoint from the three observed-value classes above: those name `CallFn`
    // and `GetIter` over exact builtin scalars, this one names the allocation
    // helpers, and no helper kind is in both.
    let replay_safe_fresh_allocation = runtime_helper_is_replay_safe_fresh_allocation(helper);
    // A journaled cursor is replay-safe: `fbw_bridge_iter_journal_rollback`
    // puts it back.  A generator, `map`, dict/set iterator, itertools
    // iterator, or user `__next__` records nothing, so the consume is not
    // free — entry replay would call `__next__` again.
    // `convert_and_run_from_pyjitpl` continues from the framestack instead.
    let for_iter_journaled = helper == majit_ir::RuntimeHelperKind::ForIterNext
        && args
            .first()
            .is_some_and(|&iter| fbw_bridge_iter_journalable(iter as pyre_object::PyObjectRef));
    let provably_side_effect_free = reentrant_residual
        || is_rerunnable_bookkeeping
        || is_rewindable_root_bracket
        || is_rewindable_exc_materialize
        || for_iter_journaled
        || observed_exact_scalar_str
        || observed_exact_str_iter
        || observed_exact_str_ord
        || observed_replay_safe_isinstance
        || replay_safe_fresh_allocation
        || replay_safe_tuple_from_list
        || observed_exact_int_index
        || observed_exact_int_binop
        || opcode_binop_or_compare;
    let writes_live_heap = call_descr.result_type() == majit_ir::Type::Void
        || (helper == majit_ir::RuntimeHelperKind::CallFn && !replay_safe_tuple_from_list)
        || helper_kind_writes_live_heap(helper);
    // Inside an inline sub-walk, decline before any residual that is not
    // provably side-effect-free.  Ref-result getters/dunders/user `__next__`
    // can mutate live heap through user frames while `writes_live_heap` is
    // false, and rollback would miss that concrete mutation.  The helper no-ops
    // on an empty session framestack, so top-level depth-1 behavior is unchanged.
    if !provably_side_effect_free {
        fbw_abort_nested_unjournaled_residual(ctx, op_pc, None)?;
    }
    // The loop-variable binding store is the op at the in-flight FOR_ITER's
    // `body_pc` (the FOR_ITER continue-arm fallthrough), a STORE_NAME/
    // STORE_GLOBAL that writes the just-consumed item to the loop target (a
    // module/global-scope `for i in …`; a function-scope loop var is a
    // STORE_FAST frame local that never becomes a residual).  Re-delivery
    // re-runs the body from `body_pc`, re-storing the SAME re-delivered item to
    // the SAME name — an idempotent write, never an accumulating double.  Like
    // the `is_idempotent_gc_barrier` write barrier it still EXECUTES concretely
    // (the module dict must hold the binding for the walk's remaining reads) but
    // it is not a body effect: keep it out of the R1 in-flight-FOR_ITER
    // accounting so an escaping residual later in the same body does not
    // refuse-drop the whole iteration.
    // The store's executing Python pc is the jitcode pc of this residual
    // mapped through the live MIFrame (`walk_executing_py_pc`).
    // `inflight_foriter_body_pc` is `semantic_fallthrough_pc` of the
    // owning `FOR_ITER` (`handle_jit_marker__jit_merge_point` only at
    // instruction starts), so the loop-var store is the opcode at `body_pc`.
    let is_loop_var_binding_store = is_loop_var_binding_store(ctx, helper, op_pc);
    // PUSH_EXC_INFO's carrier clear is void-returning, so `writes_live_heap`
    // alone counts it.  The slot it writes exists only to keep a propagating
    // exception rooted for the collector — nothing reads it back as a value —
    // and `push_exc_info` performs the same clear at the same point, so a
    // re-run of the body reaches the same state rather than doubling anything.
    // That is the `is_idempotent_gc_barrier` category, and BOTH accountings of
    // it read this one binding: the gh#467 heap-write odometer below stated the
    // exemption while the R1 discriminator on the next line did not, so a `for`
    // body whose only committed residual was `except`'s clear had its delivery
    // refused and the whole iteration dropped — the outcome the refusal exists
    // to be safer than.
    let writes_gc_liveness_root_only =
        helper == majit_ir::RuntimeHelperKind::ClearInFlightException;
    // Store / list-append journals have rollback entry points; executing
    // those residuals is recoverable.  A namespace helper is recoverable
    // only when [`journal_walker_namespace_write`] actually recorded the
    // displaced binding.  A non-dict `exec` locals mapping returns `None`
    // — its `__setitem__` / `__delitem__` cannot be undone — so that write
    // stays a body effect.  A transparent helper sub-walk (`write_cell`,
    // `binary_value_from_tag`, …) is not a Python frame: its Void
    // write-barrier residuals belong to the journaled outer store, not to
    // the FOR_ITER body of the live frame.  Marking either class as
    // `body_effect_since_consume` makes [`fbw_foriter_inflight_take`]
    // refuse delivery and skip the cursor restore, which is how a
    // module-level `for` over journaled STORE_NAME cells lost iterations.
    let residual_will_be_journaled = inplace_list_journal.is_some()
        || list_append_journal.is_some()
        || namespace_write_journaled;
    let body_effect_candidate = !provably_side_effect_free
        && !is_idempotent_gc_barrier
        && !is_loop_var_binding_store
        && !writes_gc_liveness_root_only
        && writes_live_heap
        && fbw_foriter_inflight_active()
        && !residual_will_be_journaled
        && !ctx.fbw_mode.transparent_helper_subwalk;
    let live_frame = if ctx.fbw_mode.snapshot_sym.is_null() {
        0
    } else {
        // The symbol stores a raw address. A residual is a collection
        // point (`push_roots` below), so a nursery frame may have been
        // forwarded since the address was captured. RPython's live
        // virtualizable is a GC pointer and is rewritten in place;
        // follow the stub the same way `gc_current_object_address` does.
        let raw = unsafe { (*ctx.fbw_mode.snapshot_sym).live_vable_frame_addr() };
        if raw == 0 {
            0
        } else {
            majit_gc::gc_current_object_address(raw)
        }
    };
    // See [`LiveFrameRoot`].
    let live_frame_root = LiveFrameRoot {
        root: owner_root_if_gc(live_frame),
        sym: ctx.fbw_mode.snapshot_sym as *mut Sym,
    };
    // `virtualizable.py force_now` on TOKEN_TRACING_RESCALL: "The values in
    // the virtualizable are always correct during tracing."
    // `_opimpl_setfield_vable` / `_opimpl_setarrayitem_vable` already
    // `write_box_at` the live object (`synchronize_virtualizable_at`).
    // An inlined callee frame is not that object: publish its
    // `CalleeLocalsShadow` locals region before the residual may read it.
    // Nested `bound_reached` during that residual parks without a second
    // write: `force_now` only clears the token, and `vable_after_residual_call`
    // reloads `load_fields_from_virtualizable`. An unpublishable callee
    // region declines (`ResidualDecline::ValueUnavailable`) before the token
    // is armed, so a declined residual never strands TOKEN_TRACING_RESCALL.
    if !flush_live_virtualizable_before_residual_call(ctx, live_frame_root.current(live_frame)) {
        return Ok(ResidualExecOutcome::Declined(
            ResidualDecline::ValueUnavailable,
        ));
    }
    // `vinfo.tracing_before_residual_call(virtualizable)`
    // heap half: every decline gate has now passed, so the helper WILL
    // execute — set TOKEN_TRACING_RESCALL on the active virtualizable so a
    // force inside the callee is observable afterwards.  Armed AFTER the
    // inline-subwalk decline so a declined residual never strands the token:
    // tracing_before pairs with the tracing_after clear below only for
    // residuals that proceed, mirroring `do_residual_call` where
    // `vable_and_vrefs_before_residual_call` (pyjitpl.py) runs only past
    // the OS_NOT_IN_TRACE / force-virtual short-circuits. RPython mirror:
    // `pyjitpl.py`.
    // `vrefinfo.tracing_before_residual_call(vref)` for every live vref
    // (`pyjitpl.py`), which upstream runs first inside the same
    // `vable_and_vrefs_before_residual_call` the vable half below mirrors.
    // Stamps TOKEN_TRACING_RESCALL so the post-call check can tell "forced by
    // this callee" from "untouched".  Armed here, past every decline gate, for
    // the same reason the vable half is: a declined residual must not strand a
    // token.
    //
    // Gated on `is_may_force` — the walker's `check_forces_virtual_or_
    // virtualizable()` — because `do_residual_call` runs the whole preparation
    // block only for `assembler_call or effectinfo.check_forces_...`
    // (`pyjitpl.py`).  A call that cannot force needs no stamp, and
    // stamping one would leave `tracing_after_residual_call` reading a token
    // nobody will clear.
    if is_may_force {
        // How many pairs the bracket actually walks.  Both halves iterate
        // `virtualref_boxes`, and nothing in-tree reports its length, so
        // "the bracket iterates zero times" has never been a measured claim —
        // only a restatement of which call sites populate it.  Report the
        // count here so a sweep can settle it; gated like the rest of the
        // walk's build reporting.
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[vref-bracket] pairs={}",
                ctx.trace_ctx.virtualref_boxes_len() / 2
            );
        }
        ctx.trace_ctx.vrefs_before_residual_call();
    }
    // Resolved against the callee's OWN metadata; a callee jit_pc has no
    // meaning in the outer jitcode's py_pc tables.
    let inline_callee_pc = inline_callee_py_pc(ctx, op_pc);
    let mut saved_last_instr_shadow: Option<(OpRef, Value)> = None;
    let mut token_pair = ResidualTokenPairGuard::idle();
    let vable_root_depth = if let Some(obj) = vable_obj_root.as_mut() {
        let info = crate::frame_layout::build_pyframe_virtualizable_info();
        let root_depth = majit_gc::shadow_stack::resume_ref_roots_depth();
        // Publish the current Python pc so a force inside the callee reports
        // the executing line rather than the one the last resume point left
        // behind.
        //
        // Only while the pc indexes the walk's own virtualizable.  An inline
        // sub-walk's executing pc is in the CALLEE's code, and both halves
        // below name the outer frame, so publishing there stamps a foreign pc
        // onto it — `offset2lineno` then resolves it against the outer code
        // object and reports whatever line that byte happens to sit on.
        // [`LiveLastInstrGuard`] makes the matching retarget for the
        // concrete store, publishing onto the callee's own frame instead.
        if current_inline_concrete_frame() == 0 {
            // A transparent helper is not a Python frame. Publish the CALL-site
            // opcode instead of writing last_instr=0 over the portal coordinate.
            if let Some(py_pc) = portal_residual_last_instr_py_pc(ctx, op_pc)
                && !(ctx.fbw_mode.transparent_helper_subwalk && py_pc == 0)
            {
                let last_instr = ctx.trace_ctx.const_int(py_pc as i64);
                // Scope the box half to the residual just as
                // `LiveLastInstrGuard` scopes the heap half.  `_opimpl_setfield_vable`
                // leaves both halves equal (`pyjitpl.py`), and
                // `check_synchronized_virtualizable` asserts that invariant
                // (`pyjitpl.py`).
                if let Some(idx) = info.static_field_index_by_name("last_instr")
                    && let Some((prev_op, prev_val)) = ctx.trace_ctx.virtualizable_entry_at(idx)
                {
                    saved_last_instr_shadow = Some((prev_op, prev_val));
                }
                crate::trace_opcode::mirror_vable_static_to_boxes(
                    ctx.trace_ctx,
                    "last_instr",
                    last_instr,
                    majit_ir::Value::Int(py_pc as i64),
                );
                // Record the runtime heap half of the same `_opimpl_setfield_vable`
                // shape.  The mirror above synchronizes the tracing-time shadow
                // and live frame; this store keeps compiled execution paired too.
                //
                // Upstream needs neither at a residual call: its frame readers are
                // traced in and read `last_instr` off the virtual frame.  pyre
                // residualizes them and reads the heap, and the frame-chain walk no
                // longer forces (`ExecutionContext::force_frame`), so without this
                // store nothing keeps the field current in compiled code: left at
                // the last resume point, `_warnings::setup_context` keys its
                // registry on the wrong line and re-issues a warning the
                // interpreted run already deduplicated.
                //
                // A may-force / release-gil residual already recorded this store
                // in `record_portal_last_instr_before_residual_call`, before the
                // CALL, so `assembler.py _store_force_index` still sees
                // GUARD_NOT_FORCED at +1. Recording it here would sit between
                // CALL_RELEASE_GIL and that guard (`direct_call_release_gil`
                // records the CALL, then executes, then the guard).
                if !is_may_force
                    && let Some(vable_ref) = ctx.trace_ctx.standard_virtualizable_box()
                    && let Some(idx) = info.static_field_index_by_name("last_instr")
                {
                    // Record under `cpu.fielddescrof(VTYPE, name)`, the listed
                    // SizeDescr row `VirtualizableInfo.__init__` stores in
                    // `static_field_descrs`. That is the same Arc an ordinary
                    // `setfield_gc` carries, so this publish and the
                    // `handle_operation_error` last_instr vable write —
                    // same frame, same offset — supersede each other.
                    let descr = info.static_field_struct_descr(idx);
                    ctx.trace_ctx
                        .vable_setfield_descr(vable_ref, last_instr, descr);
                }
            }
        }
        unsafe {
            majit_gc::shadow_stack::push_resume_ref_roots(std::slice::from_mut(&mut **obj));
            info.tracing_before_residual_call(**obj as usize as *mut u8);
            // Upstream has one virtualizable object and one token
            // (`vable_and_vrefs_before_residual_call`). Portal/bridge walks
            // pin that same live object (`initialize_virtualizable` /
            // `read_boxes`); a callee that forces it
            // (`f_locals` / `sys._getframe` / `_current_frames`)
            // → `vable_after_residual_call` / `SwitchToBlackhole(ABORT_ESCAPE)`.
        }
        token_pair =
            ResidualTokenPairGuard::arm(&mut **obj as *mut i64, info.token_offset, root_depth);
        Some(root_depth)
    } else {
        None
    };
    // #57 Option C (Finding #1, user-frame signal): the Void/helper-tag write
    // discriminator above cannot see a body effect committed through USER
    // PYTHON CODE by a value-returning (`Ref`), `RuntimeHelperKind::None`,
    // `MayForce` residual: `obj.prop` (a `@property` getter / `__getattr__` /
    // descriptor `__get__`), `a + b` / `a == b` (user `__add__` / `__eq__`),
    // `iter(obj)` (user `__iter__`), `str(obj)` / `f"{obj}"` (user `__str__` /
    // `__format__`), `import name`.  Each RETURNS a value (so the Void proxy
    // misses it) and carries no write tag, yet its getter/dunder/module body
    // may mutate live heap.  Those mutations all run a USER PYTHON FRAME (the
    // getter's bytecode); a pure builtin path (`seen.append`'s C-level
    // bound-method lookup, `int.__add__`) does NOT.  Snapshot the monotonic
    // frame eval-loop entry odometer before the call; if it advanced while an
    // in-flight FOR_ITER item is active, the residual ran user bytecode that
    // could have committed an irreversible body effect → flag it (the success
    // arm compares post-call).  Sampled only when an item is in flight and the
    // residual is not provably read-only (an elidable / loop-invariant fold or
    // the `for_iter_next` consume itself never counts).
    let user_frame_snapshot = (!provably_side_effect_free && fbw_foriter_inflight_active())
        .then(pyre_interpreter::call::frame_entry_count);
    // #493: a NEW consume attempt for a FOR_ITER whose prior item is still in
    // flight means that item's body ran to completion — mark the entry BEFORE
    // the call so an attempt that aborts mid-way (a kept-stack guard on the
    // exhaustion arm) still records the completion; a successful attempt
    // replaces the entry with a fresh one anyway.
    if helper == majit_ir::RuntimeHelperKind::ForIterNext {
        // Journal the pre-advance cursor the way the range and zip FOR_ITER
        // specializations journal theirs.  A bridge recording that does not
        // commit restores it in the walk epilogue; a root walk keeps it until
        // the delivery site, which restores it only when it could not hand the
        // item back at the loop header.
        if let Some(&iter) = args.first() {
            let recorded = fbw_bridge_iter_journal_capture(iter as pyre_object::PyObjectRef);
            debug_assert_eq!(recorded, for_iter_journaled);
        }
        let body = fbw_foriter_body_from_op_pc(ctx, op_pc)
            .unwrap_or_else(|| InflightForiterBody::Py(ctx.entry_py_pc() as usize + 1));
        fbw_foriter_inflight_mark_attempt(InflightForiterOwner::current(ctx.session), body);
    }
    // gh#467: sample the user-frame odometer UNCONDITIONALLY (not only under an
    // in-flight FOR_ITER) so the concrete-heap-write gate can detect a callee
    // sub-walk mutation committed through a value-returning dunder body — the
    // same user-frame signal Finding #1 uses, generalized past FOR_ITER.
    let heap_write_odometer_before =
        (!provably_side_effect_free).then(pyre_interpreter::call::frame_entry_count);
    // A Ref result has to outlive `residual_locals_roots`. That bracket is
    // closed before the stamp, and `root_scope_close` truncates to its save
    // point, so a pin opened inside it does not reach `set_opref_concrete`.
    // Reserve the slot first; `RootScope::set` publishes the word after the
    // call returns, and the Ok arm re-reads it.
    //
    // A rewindable root-bracket residual (`pin_root`, `push_roots`, ...) grows
    // this stack itself, and the slot it publishes has to survive the call. A
    // scope opened before it would rewind past that slot on close, so its
    // result is pinned after the call instead.
    let (mut residual_result_scope, mut residual_result_index) = if !is_void
        && call_descr.result_type() == majit_ir::Type::Ref
        && !is_rewindable_root_bracket
    {
        let scope = pyre_object::gc_roots::push_roots();
        let index = scope.base();
        let _reserved = scope.pin_root(pyre_object::PY_NULL);
        (Some(scope), Some(index))
    } else {
        (None, None)
    };
    // The live frame's locals as they stood before the residual ran.  A
    // residual that writes fastlocals writes THIS object while the walk reads
    // its own copy, so the diff taken afterwards names exactly the slots the
    // residual changed.
    //
    // The copies live in real shadow-stack slots rather than in a plain `Vec`
    // (`gctransform/framework.py` push_roots/pop_roots around a collection
    // point).  The residual IS a collection point, and a minor collection
    // forwards the frame's own array in place while copies taken outside the
    // root stack keep their pre-collection words.  Diffing against those reads
    // every moved slot as a write.
    let mut residual_locals_roots = (fbw_debug_abort_enabled()
        && is_may_force
        && live_frame != 0
        && majit_gc::gc_owns_object(live_frame_root.current(live_frame)))
    .then(|| unsafe {
        // Re-read the owner root. The captured word is not chased: a
        // finished collection has already dropped the forwarding stub
        // (exception_reused_object_tb_not_doubled).
        let live_frame = live_frame_root.current(live_frame);
        let pf = &*(live_frame as *const pyre_interpreter::PyFrame);
        let snapshot = locals_w!(pf).as_slice().to_vec();
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.publish(&snapshot);
        roots.normalize(base, snapshot.len());
        (roots, base, snapshot.len())
    });
    // The `last_instr` publish above appends to `opencoder.py Trace._ops` and
    // can minor-collect after `args` was read. The i64 copy is not a GC
    // field; `ResidualArgPins` is the call-duration owner (`pin_argbox_ref_roots`).
    // `ResidualArgPins` is the one concrete-address readback path; the
    // `live_operand_boxes` owner keeps the corresponding Box identities live.
    residual_arg_pins.refresh(&mut args);
    let exec_result = {
        let escape_frame = if is_may_force { live_frame } else { 0 };
        // `virtualizable.py tracing_before_residual_call` stamps
        // TOKEN_TRACING_RESCALL; a force inside the callee is then
        // `flush_active_frame_escape` matching this frame.  The live
        // virtualizable already holds the jitcode-pc image
        // (`synchronize_virtualizable_at` / `write_box_at`).
        let _frame_escape = ActiveFrameEscapeGuard::enter(escape_frame);
        // `executioncontext.py enter` for the inlined callee this residual
        // runs inside of.
        // RPython's residual executes against `metainterp.framestack[-1]`:
        // the concrete frame belongs to the live MIFrame, not to the portal
        // root.  A forward inline publishes the same identity through
        // `InlineConcreteFrameGuard`; a bridge-reconstructed inline carries
        // it on its own `CalleeLocalsShadow`, because that frame must not be
        // installed as the walk's standard virtualizable.  Prefer the
        // per-context frame so bridge tracing cannot collapse `super()` /
        // `sys._getframe()` onto the caller, retaining the TLS value only for
        // older non-shadow inline paths.
        let concrete_inline_frame = ctx
            .frame_state
            .borrow()
            .callee_shadow
            .as_ref()
            .map(|shadow| shadow.concrete_frame)
            .filter(|&frame| frame != 0)
            .unwrap_or_else(current_inline_concrete_frame);
        // The level's own slot source travels with the frame: a force inside
        // this residual reaches only the `TraceCtx`, and the frame it forces is
        // this callee, not the traced virtualizable.
        let published_shadow = ctx
            .frame_state
            .borrow()
            .callee_shadow
            .as_ref()
            .map(|_| ctx.frame_state.clone());
        // `pyframe.py execute_frame`'s `ec.enter(self)` for the frame a
        // portal call runs: the portal runner continues a frame its caller
        // entered, and here the caller is this residual.
        let _frame_chain = ResidualFrameChainGuard::enter(concrete_inline_frame, published_shadow);
        let concrete_ref = |ctx: &WalkContext<'_, '_, Sym>, opref: OpRef| match ctx
            .trace_ctx
            .concrete_of_opref(opref)
        {
            Some(majit_ir::Value::Ref(gcref)) if gcref.0 != 0 => Some(gcref.0),
            _ => None,
        };
        let portal_call_frame = ctx.session.borrow().portal_call_frame;
        let portal_frame_chain = portal_call_frame
            .and_then(|(frame, vref)| Some((concrete_ref(ctx, frame)?, concrete_ref(ctx, vref)?)))
            .and_then(|(frame, vref)| ResidualFrameChainGuard::enter_chain_only(frame, vref));
        let live_py_pc = walk_executing_py_pc(ctx, op_pc);
        let _callee_last_instr = live_py_pc.and_then(|py_pc| {
            LiveLastInstrGuard::enter(live_frame_root.current(live_frame), py_pc, inline_callee_pc)
        });
        let _caller_last_instr = ctx.fbw_mode.inline_caller_py_pc.map(|py_pc| {
            LiveLastInstrGuard::enter_frame(
                live_frame_root.current(live_frame) as *mut pyre_interpreter::PyFrame,
                py_pc,
            )
        });
        let _suspend = majit_metainterp::TraceContinuationSuspendGuard::enter(ctx.trace_ctx);
        // The frame publication above can collect.
        residual_arg_pins.refresh(&mut args);
        let exec_result =
            majit_metainterp::executor::execute_residual_call(call_descr, func_ptr, &args);
        // `pyframe.py execute_frame`'s `finally: ec.leave(self, w_exitvalue,
        // got_exception)` for the frame the portal call ran.
        if exec_result.is_err() {
            if let Some(chain) = portal_frame_chain.as_ref() {
                chain.note_got_exception();
            }
        }
        exec_result
    };
    // `framework.py` `pop_roots` after the collecting call. The pin scope
    // must stay live through `execute_residual_call`; NLL would otherwise
    // drop it at the last refresh before the call.
    residual_arg_pins.refresh(&mut args);
    // `executor.py _do_call` wraps each `cpu.bh_call_*` in
    // `except Exception as e: metainterp.execute_raised(e)`, so the exception
    // lands in `MetaInterp.last_exc_value` before
    // `pyjitpl.py execute_and_record_varargs` records. The `Err` word is a
    // bare copy; recording below can leave it pointing at a moved nursery
    // object while `walk_session_roots` forwards the session slot.
    if let Err(exc) = exec_result {
        ctx.set_last_exc_value_concrete(ConcreteValue::Ref(
            exc as usize as pyre_object::PyObjectRef,
        ));
    }
    // Publish the Ref into the slot reserved above `residual_locals_roots`.
    // The word returned here is the address at publication. A later minor
    // forwards the slot; the Ok arm re-reads it.
    let exec_result = match exec_result {
        Ok(result_i64)
            if !is_void && call_descr.result_type() == majit_ir::Type::Ref && result_i64 != 0 =>
        {
            let obj = result_i64 as usize as pyre_object::PyObjectRef;
            if obj.is_null() {
                Ok(result_i64)
            } else if let (Some(scope), Some(index)) =
                (residual_result_scope.as_ref(), residual_result_index)
            {
                scope.set(index, obj);
                Ok(scope.get(index) as i64)
            } else {
                let scope = pyre_object::gc_roots::push_roots();
                let index = scope.base();
                let live = scope.pin_root(obj);
                residual_result_scope = Some(scope);
                residual_result_index = Some(index);
                Ok(live as i64)
            }
        }
        other => other,
    };
    // `execute_and_record_varargs` records as soon as `executor.execute_varargs`
    // returns. A non-forces call has no `vrefs_after_residual_call`, and nothing
    // between the call and here records an op (`vable_obj_root` is `None`).
    // Forces stay in the block below, after `vrefs_after_residual_call`
    // (`direct_call_may_force`, `direct_call_release_gil`, `direct_libffi_call`,
    // `direct_assembler_call`).
    if !is_may_force {
        if let Some(record_call) = record_after_execute.as_mut() {
            let rooted_ref = if call_descr.result_type() == majit_ir::Type::Ref {
                match (residual_result_scope.as_ref(), residual_result_index) {
                    (Some(scope), Some(index)) => Some(scope.get(index) as i64),
                    _ => None,
                }
            } else {
                None
            };
            let value = may_force_call_value(call_descr, exec_result, rooted_ref);
            recorded = record_call(ctx, value)?;
        }
    }
    if !provably_side_effect_free && !is_idempotent_gc_barrier {
        fbw_mark_executed_nonpure_residual();
    }
    // Restore `virtualizable_heap_ptr` from the rooted slot: a collection
    // during the residual forwards the live virtualizable.
    let restored_vable_heap_ptr = saved_vable_root
        .as_ref()
        .and_then(SavedVableRoot::forwarded)
        .or(saved_vable_heap_ptr)
        .unwrap_or(std::ptr::null());
    if vable_root_depth.is_none() {
        saved_vable_root.take();
    }
    ctx.trace_ctx
        .set_virtualizable_heap_ptr(restored_vable_heap_ptr);
    // `do_residual_call` steps 3 and 4. `vrefs_after_residual_call` /
    // `stop_tracking_virtualref` records `VIRTUAL_REF_FINISH` before the
    // CALL. A folded inline frame whose vref that walk stops — the
    // published callee, or an ancestor `force_vref` cleared — spills here
    // (`optimize_VIRTUAL_REF_FINISH`, one `SETARRAYITEM_GC` per shadow
    // slot) before `direct_call_may_force`, `direct_call_release_gil`,
    // `direct_libffi_call`, or `direct_assembler_call`. The hook records
    // that call with the result already in hand (`history.record_nospec`).
    // A non-forces opcode already recorded above
    // (`execute_and_record_varargs`) and does not enter this block. A vref
    // the callee handed to Python stops being tracked and its box becomes
    // ConstPtr(NULL). Same `is_may_force` gate as the pre-call token.
    if is_may_force {
        // `stop_tracking_virtualref` finishes a vref whose
        // `tracing_after_residual_call` saw `virtual_token` cleared.
        // The snapshot is the before-image of that pointer going to 0,
        // including an ancestor inlined frame `getframe` forced via
        // `force_vref` (not only the published callee
        // `materialize_published_callee_locals` writes).
        let vrefs_before = ctx.trace_ctx.snapshot_virtualref_boxes();
        ctx.trace_ctx.vrefs_after_residual_call();
        let after_call = 'record: {
            if let Err(err) = record_forced_inline_locals_before_call(ctx, op_pc, &vrefs_before) {
                break 'record Err(err);
            }
            if let Some(record_call) = record_after_execute.as_mut() {
                let rooted_ref = if call_descr.result_type() == majit_ir::Type::Ref {
                    match (residual_result_scope.as_ref(), residual_result_index) {
                        (Some(scope), Some(index)) => Some(scope.get(index) as i64),
                        _ => None,
                    }
                } else {
                    None
                };
                let value = may_force_call_value(call_descr, exec_result, rooted_ref);
                match record_call(ctx, value) {
                    Ok(result) => recorded = result,
                    Err(err) => break 'record Err(err),
                }
            }
            Ok(())
        };
        if let Err(err) = after_call {
            // The call has run, so `vable_after_residual_call` pairs with the
            // stamp whatever the recording did (`pyjitpl.py do_residual_call`
            // has no exit between the two). Leaving here with the token set
            // fails `tracing_before_residual_call`'s TOKEN_NONE assert at the
            // next residual.
            if let Some(obj) = vable_obj_root.as_ref() {
                let _ = vable_after_residual_call(**obj as usize);
            }
            if let Some(depth) = vable_root_depth {
                majit_gc::shadow_stack::pop_resume_ref_roots_to(depth);
            }
            saved_vable_root.take();
            return Err(err);
        }
    }
    // `vinfo.tracing_after_residual_call(virtualizable)`
    // heap half: a cleared token means the callee forced the virtualizable —
    // the frame escaped, the trace must abort (pyjitpl.py
    // `SwitchToBlackhole(Counters.ABORT_ESCAPE, raising_exception=True)`).
    // The interpreter resumes from the live frame, which the callee's force
    // path made heap-authoritative. Reload the walk shadow before aborting so
    // later cleanup cannot restore pre-force fields.  An intact token is
    // cleared back to TOKEN_NONE.
    if let Some(obj) = vable_obj_root.as_ref() {
        let forced = vable_after_residual_call(**obj as usize);
        if let Some(depth) = vable_root_depth {
            majit_gc::shadow_stack::pop_resume_ref_roots_to(depth);
        }
        token_pair.disarm();
        // Snapshot after identity: resume-ref roots pop LIFO (`push_roots`/`pop_roots`).
        saved_vable_root.take();
        // Match `LiveLastInstrGuard` by restoring both halves after the
        // residual.  A force is excluded because the callee made the heap
        // authoritative and its escape walk reloads the shadow; restoring a
        // pre-force value would violate `_opimpl_setfield_vable`'s equality
        // (`pyjitpl.py`) checked by
        // `check_synchronized_virtualizable` (`pyjitpl.py`).
        if !forced && let Some((prev_op, prev_val)) = saved_last_instr_shadow.take() {
            crate::trace_opcode::mirror_vable_static_to_boxes(
                ctx.trace_ctx,
                "last_instr",
                prev_op,
                prev_val,
            );
        }
        if forced {
            disarm_folded_inline_callee_after_escape(ctx, op_pc)?;
            if fbw_debug_abort_enabled() {
                eprintln!(
                    "[force-shape] helper={helper:?} rtype={:?} writes_live={writes_live_heap} \
                     reentrant={reentrant_residual} entered_frame={} bh={} \
                     fs={} subwalk={} bridge={} wf={:?} wa={:?} wi={:?} rnd={} fn=0x{:x} \
                     pc={op_pc}",
                    call_descr.result_type(),
                    heap_write_odometer_before
                        .is_some_and(|before| pyre_interpreter::call::frame_entry_count() != before),
                    blackhole_result.is_some() || assembler_continuation_escape.is_some(),
                    ctx.session.borrow().framestack.len(),
                    ctx.fbw_mode.inline_subwalk,
                    ctx.trace_ctx.is_bridge_trace,
                    ei._write_descrs_fields.as_ref().map(Vec::len),
                    ei._write_descrs_arrays.as_ref().map(Vec::len),
                    ei._write_descrs_interiorfields.as_ref().map(Vec::len),
                    ei.has_random_effects(),
                    func_ptr as usize,
                );
            }
            // The escaping residual either wrote live heap outside the
            // journals, or entered a user Python frame whose body may have
            // committed irreversible effects.  Either way a committed escape
            // resume would re-execute this opcode and so re-apply that write
            // / re-run that body.  Withdraw the commit AND restore the
            // pre-flush frame so the legacy replay re-enters pristine
            // pre-walk state (the flush moved the live frame mid-iteration;
            // replaying on top of it loses journal-rolled-back effects and
            // re-runs partial state).
            if writes_live_heap
                || heap_write_odometer_before
                    .is_some_and(|before| pyre_interpreter::call::frame_entry_count() != before)
            {
                // The restore is DEFERRED to the walk-end epilogue, which is
                // where the legacy replay is actually chosen.  Undoing it here
                // also undid `write_boxes`' locals materialization on the
                // resume-PAST path below — the blackhole then continued into a
                // frame whose fastlocals were back to their unwritten nulls
                // (`x = 1; a = sys._getframe(0); return x` returned NULL).
                // The capture stays armed; `run_perfn_walk` restores it only
                // when the force blackhole does not take over the continuation.
                mark_escape_flush_undo_pending();
            }
            // The writes-live-heap force shape cannot safely resume AT
            // this opcode, but a top-level one-frame walk can resume PAST it
            // through the existing blackhole when every live color has a
            // concrete value.  Build here, before WalkContext's concrete banks
            // disappear, and consume only in run_perfn_walk's VableEscaped
            // epilogue.  Every condition is additive under an exact opt-in;
            // failure leaves the pre-existing escape/replay path untouched.
            let odometer_unchanged = heap_write_odometer_before
                .is_some_and(|before| pyre_interpreter::call::frame_entry_count() == before);
            if fbw_debug_abort_enabled() && ctx.fbw_mode.inline_subwalk {
                eprintln!(
                    "[s2-gate] inline_subwalk fs={} writes_live={} odo_unchanged={} \
                     not_bridge={} bh_result_some={} sym_nonnull={}",
                    ctx.session.borrow().framestack.len(),
                    writes_live_heap,
                    odometer_unchanged,
                    !ctx.trace_ctx.is_bridge_trace,
                    blackhole_result.is_some() || assembler_continuation_escape.is_some(),
                    !ctx.fbw_mode.snapshot_sym.is_null(),
                );
            }
            // `vable_after_residual_call` has exactly one continuation for an
            // escape: `load_fields_from_virtualizable()` then
            // `SwitchToBlackhole(ABORT_ESCAPE, raising_exception=True)`.  It
            // never rewinds — the residual has run, its result is in hand, and
            // the blackhole picks up PAST the call.  A top-level one-frame walk
            // reaches that continuation whenever every live color has a
            // concrete value, so build the resume-past image here, before
            // WalkContext's concrete banks disappear, and consume it in
            // run_perfn_walk's VableEscaped epilogue.  The latch (portal,
            // not an inline sub-walk, resolvable snapshot sym) and the adopt
            // (`try_adopt_single_frame_blackhole` →
            // `apply_single_frame_blackhole_crn`, which validates every mapped
            // color and every live operand-stack slot before writing anything)
            // decline to the pre-existing escape/replay path on any unmet
            // condition, so this only ever replaces a replay that would have
            // produced the same state.  A bridge walk reaches the same
            // epilogue; excluding it left ABORT_ESCAPE on the legacy replay
            // path, which re-enters the loop at GET_ITER.
            //
            // Neither `writes_live_heap` nor the odometer gates it.  Both
            // describe hazards of RE-RUNNING the escaping opcode, which is what
            // the rewind latch and the legacy replay do; this leg resumes past
            // the opcode with the residual's result (or its raise) spliced in,
            // so the residual runs exactly once no matter what it wrote or
            // whether it entered a Python frame.  `writes_live_heap` is a static
            // helper-kind list that does not even contain `CallFunctionEx`,
            // whose callee is arbitrary user code; gating on it left exactly the
            // frames whose replay is unsound — a re-entry guard plus a
            // non-idempotent store ahead of the escaping call — on the replay
            // path.  Upstream has no counterpart to either gate: ABORT_ESCAPE
            // goes straight to `run_blackhole_interp_to_cancel_tracing`
            // (`pyjitpl.py` → `blackhole.py convert_and_run_from_pyjitpl`),
            // which converts the framestack and runs FORWARD, never replays.
            //
            // The withdraw above only MARKS the frame restore pending, so the
            // image is built over the forced frame it describes;
            // `run_perfn_walk`'s epilogue runs the restore later and only when
            // this image did not claim the continuation.
            if !ctx.fbw_mode.snapshot_sym.is_null()
                && let Some(escape) = assembler_continuation_escape
            {
                // `W_TypeObject.descr_call` / `_send_ex` is still on the
                // framestack when `vable_after_residual_call` raises
                // `ABORT_ESCAPE`. Resume in that tail with the portal result
                // already written, then let `_setup_return_value_r` fill the
                // caller's dest.
                let boxed = escape.live_box();
                let (live_box, _live_pin) = if let Some(pin) = assembler_tail_pin.as_ref() {
                    (Some(OpRef::const_ptr(pin.get())), None)
                } else {
                    match boxed.and_then(|boxed| ctx.trace_ctx.concrete_of_opref(boxed)) {
                        Some(majit_ir::Value::Ref(gc)) if gc != majit_ir::GcRef::NO_CONCRETE => {
                            let pin = owner_root_if_gc(gc.0);
                            let live = pin.as_ref().map_or(gc, |p| p.get());
                            (Some(OpRef::const_ptr(live)), pin)
                        }
                        _ => (None, None),
                    }
                };
                if live_box.is_some() || boxed.is_none() {
                    let (portal_result, _result_pin, last_exc_value, raising_exception) =
                        match exec_result {
                            Ok(value) => {
                                let pin = owner_root_if_gc(value as usize);
                                let live = pin.as_ref().map_or(value as usize, |p| p.get().0);
                                (OpRef::const_ptr(majit_ir::GcRef(live)), pin, 0, false)
                            }
                            Err(exc) => (
                                OpRef::const_ptr(majit_ir::GcRef::NULL),
                                None,
                                published_residual_exc(ctx, exc),
                                true,
                            ),
                        };
                    match (escape, live_box) {
                        (
                            AssemblerContinuationEscape::Constructor { call_pc, .. },
                            Some(live_box),
                        ) => {
                            let _ = latch_constructor_assembler_escape(
                                ctx,
                                call_pc,
                                live_box,
                                portal_result,
                                last_exc_value,
                                raising_exception,
                            );
                        }
                        (AssemblerContinuationEscape::SendEx { call_pc, .. }, Some(live_box)) => {
                            let _ = latch_send_ex_assembler_escape(
                                ctx,
                                call_pc,
                                live_box,
                                portal_result,
                                last_exc_value,
                                raising_exception,
                            );
                        }
                        (
                            AssemblerContinuationEscape::OperatorTail {
                                call_pc,
                                tail,
                                caller,
                                ..
                            },
                            receiver,
                        ) => {
                            let _ = latch_operator_tail_assembler_escape(
                                ctx,
                                call_pc,
                                tail,
                                caller,
                                receiver,
                                portal_result,
                                last_exc_value,
                                raising_exception,
                            );
                        }
                        (_, None) => unreachable!("these tails always read a box"),
                    }
                } else if fbw_debug_abort_enabled() {
                    let origin = match escape {
                        AssemblerContinuationEscape::Constructor { .. } => {
                            "ctor-assembler-escape instance-concrete"
                        }
                        AssemblerContinuationEscape::SendEx { .. } => {
                            "send-ex-assembler-escape generator-concrete"
                        }
                        AssemblerContinuationEscape::OperatorTail { .. } => {
                            "operator-tail-assembler-escape receiver-concrete"
                        }
                    };
                    eprintln!("[latch-decline] origin={origin}");
                }
            } else if let Some((resume_pc, result_bank, result_color)) = blackhole_result
                && !ctx.fbw_mode.snapshot_sym.is_null()
            {
                let (lastop_result, last_exc_value, raising_exception) = match exec_result {
                    Ok(value) => (
                        (result_bank != 'v').then_some((result_bank, result_color, value)),
                        0,
                        false,
                    ),
                    Err(exc) => (None, published_residual_exc(ctx, exc), true),
                };
                // Same portal latch as the escape-flush commit above.
                // `run_perfn_walk`'s VableEscape epilogue adopts this image
                // for root and bridge walks alike (`pyjitpl.py`
                // `SwitchToBlackhole(ABORT_ESCAPE)` then
                // `run_blackhole_interp_to_cancel_tracing`).
                if ctx.session.borrow().at_portal() && !ctx.fbw_mode.inline_subwalk {
                    let jitcode = unsafe {
                        let sym = &*ctx.fbw_mode.snapshot_sym;
                        (!sym.jitcode().is_null())
                            .then(|| (&(*sym.jitcode()).payload).jitcode.clone())
                    };
                    if let Some(handoff) = jitcode.and_then(|jitcode| {
                        build_single_frame_miframe(ctx, jitcode, resume_pc, lastop_result)
                            .map(abort_handoff_from_minted)
                    }) {
                        // `ctx` is the root walk on this arm
                        // (`framestack.is_empty() && !inline_subwalk`).  It
                        // stops inside the residual call, and the resumed
                        // blackhole can reach a `getarrayitem_vable_r` that
                        // reloads an operand from the virtualizable array, so
                        // publish the root stack from the virtualizable's
                        // boxes (`synchronize_virtualizable` /
                        // `write_box_at`).
                        let vable_frame = i32::try_from(handoff.miframe.jitcode.index())
                            .ok()
                            .and_then(|idx| {
                                portal_vable_frame_from_banks(ctx, idx, &handoff.banks)
                            });
                        let mirror_stack = vable_frame.and_then(|frame| {
                            capture_vable_shadow_stack_image(ctx, frame, "escape-flush")
                        });
                        if fbw_debug_abort_enabled() {
                            eprintln!(
                                "[latch-accept] origin=escape-flush single-frame pc={} \
                                 jitcode={:?} index={:?}",
                                handoff.miframe.pc,
                                handoff.miframe.jitcode.name(),
                                handoff.miframe.jitcode.try_index(),
                            );
                        }
                        FBW_SINGLE_FRAME_BLACKHOLE.with(|slot| {
                            *slot.borrow_mut() = Some(LatchedSingleFrameBlackhole {
                                miframe: handoff.miframe,
                                banks: handoff.banks,
                                last_exc_value,
                                raising_exception,
                                mirror_stack,
                                root_brackets: ctx.session.borrow().open_root_brackets(),
                                origin: "escape-flush",
                            });
                        });
                    }
                // An inlined sub-walk adopts the multi-frame blackhole image.
                // The build side (`build_multi_frame_miframe`, the input-arg
                // `_resref` seed, and the getfield-chain `recover_ref_value`)
                // reconstructs the frame stack; the resume side
                // (`drive_multi_frame_blackhole` →
                // `convert_and_run_from_pyjitpl`) publishes each level as the
                // chain reaches it. The blast radius is exactly
                // `inline_subwalk` at a vable escape: this is an `if`/`else
                // if`, and the single-frame arm requires
                // `framestack.is_empty() && !inline_subwalk`.
                //
                // This path was once gated because the walker executes
                // residuals concretely while an inline push does not run the
                // interpreter's call sequence. `ec.topframeref` therefore
                // named the CALLER while an inlined callee body ran, so a
                // `sys._getframe` that was itself the escaping residual read
                // the wrong frame at walk time. Adopting committed that answer
                // where legacy escape/replay discarded it. A `sys._getframe`
                // executed later, inside the blackhole, was always correct.
                // `walker_ec_enter` / `walker_ec_leave` (the port of
                // `executioncontext.py enter`) publish the callee frame at
                // the inlined-call push, which closed the gap.
                // `synth/getframe_while_escaping_read_frame_identity` is the
                // regression guard.
                } else if ctx.fbw_mode.inline_subwalk
                    && let Some((framestack, banks)) = build_multi_frame_miframe(
                        ctx,
                        resume_pc,
                        InnermostMiframeBuild::LiveMarker(lastop_result),
                        "escape-flush",
                    )
                {
                    // Frame 0's operand stack needs the same publication the
                    // single-frame arm above gives its own, and for the same
                    // reason: a root walk keeps its virtualizable symbolic, so
                    // nothing the walk pushed or popped reached the live
                    // frame's slot array and it still holds the stack from
                    // before the walk began.  Frame 0's stack is the portal
                    // virtualizable's boxes (`synchronize_virtualizable`),
                    // which is why `ctx` (the innermost callee) does not
                    // matter.
                    //
                    // Leaving the stack alone resumes the blackhole on the
                    // stale one.  The witness is a nested `for` whose walk
                    // crossed the inner loop's exhaust: the fresh inner
                    // iterator the outer FOR_ITER built exists only in the
                    // walk, the resumed frame finds the previous pass's
                    // exhausted iterator on TOS, and the inner loop ends one
                    // iteration in — leaving every later `i` one pass ahead of
                    // the values the body reads.
                    FBW_MULTI_FRAME_BLACKHOLE.with(|slot| {
                        *slot.borrow_mut() = Some(LatchedMultiFrameBlackhole {
                            framestack,
                            banks,
                            last_exc_value,
                            raising_exception,
                            mirror_stack: capture_root_vable_stack_image(ctx, "escape-flush"),
                            root_brackets: ctx.session.borrow().open_root_brackets(),
                            origin: "escape-flush",
                        });
                    });
                }
            }
            // On a kept commit the undo stays armed: the abort epilogue
            // consumes it — discard on adoption, restore when the flush is
            // not adopted.  On the cancel arm the restore is only MARKED
            // pending, so no restore has run by the time this refresh does.
            // The reload is `load_fields_from_virtualizable()` on the live
            // virtualizable whose token the callee cleared. That object
            // holds the callee's writes.
            if let Some(info) = ctx.trace_ctx.virtualizable_info().cloned() {
                if forced && let Some(ptr) = ctx.trace_ctx.standard_virtualizable_ptr() {
                    ctx.trace_ctx
                        .load_fields_from_virtualizable(&info, ptr as *const u8);
                }
            }
            // Read the pre-call image back out of the root slots: a collection
            // inside the residual forwarded them alongside the frame's array,
            // so these words and `locals_w!` name the same objects.
            let residual_locals_before = residual_locals_roots.take().map(|(roots, base, len)| {
                (0..len)
                    .map(|k| roots.get(base + k))
                    .collect::<Vec<pyre_object::PyObjectRef>>()
            });
            report_post_residual_shadow(
                ctx,
                live_frame_root.current(live_frame),
                live_frame_root.root.as_ref(),
                residual_locals_before.as_deref(),
            );
            if fbw_debug_abort_enabled() {
                // `vable_after_residual_call`'s
                // `debug_print('vable escaped during a call in %s')`: name the
                // callee through `get_name_from_address`, falling back to the
                // raw address.  Which helper forced the virtualizable is the
                // only thing that distinguishes one ABORT_ESCAPE from another,
                // and the trace is gone by the time the abort surfaces.
                let addr = match ctx.trace_ctx.box_value(allboxes[0]) {
                    Some(majit_ir::Value::Int(a)) => a,
                    _ => 0,
                };
                match pyre_interpreter::jit_trace_fnaddr_rows()
                    .iter()
                    .find(|(_, a)| *a == addr)
                {
                    Some((name, _)) => eprintln!(
                        "[fbw-escape] pc={op_pc} vable escaped during a call in ConstClass({name})"
                    ),
                    None => {
                        eprintln!(
                            "[fbw-escape] pc={op_pc} vable escaped during a call in {addr:#x}"
                        )
                    }
                }
            }
            // `pyjitpl.py:3389-3392`: ABORT_ESCAPE is raised with
            // `raising_exception=True` "because we must still have the eventual
            // exception raised (this is normally done after the call to
            // `vable_after_residual_call()`)" — the post-call `execute_raised`
            // bookkeeping still owes its work even though the walk is over.
            // Returning here skips the `Err(bh_exc)` arm below, and with it the
            // half of that bookkeeping that has no upstream counterpart: the
            // shared `bh_*` helper published this raise into the backend
            // `_store_exception` cells as well as `BH_LAST_EXC_VALUE`
            // (`publish_residual_call_exception`), and those cells belong to
            // compiled / blackhole execution, which RPython tracing never
            // touches.  A survivor is read by the next compiled trace's
            // `must_save_exception` guard and delivered as that frame's own
            // raise — an exception surfacing out of a frame that raised
            // nothing.  `BH_LAST_EXC_VALUE` stays as `execute_residual_call`
            // left it (cleared on read): the escape's consumers take the
            // forwarded value published by `execute_raised`, so restoring it
            // would only outlive the walk.
            if exec_result.is_err()
                && let Some(cb) = crate::callbacks::try_get()
            {
                (cb.drain_backend_jit_exc)();
            }
            crate::state::note_vable_escape_abort();
            return Err(DispatchError::VableEscapedDuringResidualCall { pc: op_pc });
        }
    }
    // Not forced, so nothing above consumed the pre-call image.  The reachable
    // shape is an `f_locals` write-through that did not clear either token:
    // `framelocalsproxy_setitem`'s own force is gated on the live frame's
    // `vable_token`, and a store that finds TOKEN_NONE lands on the array
    // with no escape raised and no shadow reload.  The walk would otherwise
    // carry the box it held before the call all the way into the jump
    // arguments the loop closes on.
    //
    // This runs BEFORE the restore below: the residual's write is still in the
    // live frame here, and the restore keeps it anyway (it holds back exactly
    // the slots the flush did not write).
    if let Some((roots, base, len)) = residual_locals_roots.take() {
        let before: Vec<pyre_object::PyObjectRef> = (0..len).map(|k| roots.get(base + k)).collect();
        report_post_residual_shadow(
            ctx,
            live_frame_root.current(live_frame),
            live_frame_root.root.as_ref(),
            Some(&before),
        );
    }
    // A flush that ran without a forced abort (an unarmed token or a missing
    // vable root) must not leak the moved frame into the continuing walk.
    restore_escape_flush_undo();
    // #57 Option C (Finding #1, R1): a residual that is not provably
    // side-effect-free has now EXECUTED AFTER the in-flight FOR_ITER consume —
    // whether it returned a value (Ok) or raised (Err).  The store/append
    // journals roll their entries back on abort (so a body re-run re-applies
    // them once), but a mutation outside those journals (a dict
    // `store_subscr_fn`, an `obj.attr = …` `store_attr_fn`, a `list.extend`,
    // a `del o[k]`, a name/global/deref store …) cannot be undone — delivering
    // the in-flight item and re-running the body would double it.  Flag it so
    // `fbw_foriter_inflight_take` refuses delivery (the legacy drop-on-abort
    // fallback) instead of doubling.
    // The user-frame signal: the residual's concrete execution entered a user
    // Python frame (the odometer advanced), so a value-returning
    // getter/dunder/module body may have mutated live heap outside the
    // journals — a body effect the Void/helper-tag discriminator misses.
    // `for_mutate`'s `seen.append` resolves its bound method at the C level (no
    // user frame), so its snapshot is unchanged and it still DELIVERS.
    //
    // The marking runs on BOTH arms.  A getter that mutates and THEN raises
    // (`for_prop_raise_abort`: `Obj.hits += 1; raise`, caught locally, walk
    // continues, later abort) takes the Err arm but still committed the
    // irreversible effect and still bumped the eval-loop entry odometer; if it
    // marked only on Ok, `fbw_foriter_inflight_take` would see no signal and
    // DELIVER, re-running the getter and DOUBLING `Obj.hits`.  The
    // `for_iter_next` consume itself is exempt (`provably_side_effect_free`
    // leaves both `body_effect_candidate` false and `user_frame_snapshot`
    // None), so a raising `__next__` never self-flags.
    //
    // The odometer bumps at frame ENTRY, so `entered_user_frame` cannot tell a
    // user frame that raised AFTER mutating from one that raised BEFORE: a
    // getter that raises before committing anything is also refused here.  That
    // is a harmless conservative DROP (the legacy bypass still runs the
    // iteration once), never a double — refusing a non-mutating raise costs
    // nothing but the never-double guarantee.
    let entered_user_frame = user_frame_snapshot
        .is_some_and(|before| pyre_interpreter::call::frame_entry_count() != before);
    // The consume itself is not a body effect.  Marking it would make
    // `fbw_foriter_inflight_take` take the `REFUSED_EFFECT` arm and keep a
    // journaled cursor advanced, dropping that item.  The fresh capture below
    // still starts with a clear body-effect flag.
    if helper != majit_ir::RuntimeHelperKind::ForIterNext
        && (body_effect_candidate || entered_user_frame)
    {
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[fbw-foriter] body effect committed since consume (helper={helper:?} \
                 extraeffect={:?} result_type={:?} write_discriminator={body_effect_candidate} \
                 entered_user_frame={entered_user_frame})",
                ei.extraeffect,
                call_descr.result_type(),
            );
        }
        fbw_mark_foriter_body_effect_since_consume();
    }
    // gh#467: bump the concrete-heap-write odometer for any residual that is not
    // provably side-effect-free and either writes live heap (a Void / mutator-
    // tagged store the store/append journals do not cover) or entered a user
    // Python frame (a value-returning getter/dunder body that may have mutated).
    // The inline abort-forward-flush gate snapshots this at the CALL and refuses
    // the forward flush if a callee sub-walk moved it — re-executing the CALL
    // would double the effect.
    // `writes_gc_liveness_root_only` (defined with the R1 discriminator above,
    // which reads the same binding): an uncommitted walk has nothing to undo
    // for the exception carrier's clear, so the region it hands back is not
    // irreversible.
    let entered_frame = heap_write_odometer_before
        .is_some_and(|before| pyre_interpreter::call::frame_entry_count() != before);
    if !provably_side_effect_free
        && !is_idempotent_gc_barrier
        && !writes_gc_liveness_root_only
        && (writes_live_heap || entered_frame)
    {
        // `committed=false effects>0` is the double-apply signature, but the
        // odometer alone does not say WHICH residual made the region
        // irreversible.  Name the bumping call the way the escape diagnostic
        // names a forcing one.
        if fbw_debug_abort_enabled() {
            let name = pyre_interpreter::jit_trace_fnaddr_rows()
                .iter()
                .find(|(_, a)| *a == func_ptr as i64)
                .map(|(n, _)| *n);
            eprintln!(
                "[fbw-effect] pc={op_pc} helper={helper:?} rtype={:?} extraeffect={:?} \
                 writes_live={writes_live_heap} entered_frame={entered_frame} fn={:?}/{:#x}",
                call_descr.result_type(),
                ei.extraeffect,
                name,
                func_ptr as usize,
            );
        }
        // A residual that writes only objects allocated after the innermost
        // subwalk's rewind point is re-run against fresh allocations when that
        // subwalk declines, so it is not an effect the cut leaves behind.
        let rerun_safe_in_subwalk = !entered_frame
            && ctx.fbw_mode.subwalk_floor.is_some_and(|floor| {
                residual_rerun_safe_after_floor(ctx, call_descr, func_ptr, allboxes, floor._box_id)
            });
        if !rerun_safe_in_subwalk {
            fbw_bump_executed_effect("residual");
            if !entered_frame
                && residual_frees_raw_buffer_allocated_after(ctx, func_ptr, allboxes, None)
            {
                ctx.session
                    .borrow_mut()
                    .raw_frees_below_floor
                    .push(allboxes[1]);
            }
        }
        // CALL-entry re-runs this residual. Bump unless the call is proven
        // not to write an object that existed before it. Journaled stores
        // are refused through `journal_delta`, not this counter.
        if entered_frame
            || !residual_skips_heap_writing_odometer(
                ctx,
                call_descr,
                func_ptr,
                allboxes,
                outermost_helper_entry_trace_index(ctx),
            )
        {
            fbw_bump_heap_writing_effect("residual");
        }
    } else if helper == majit_ir::RuntimeHelperKind::ForIterNext && !for_iter_journaled {
        // Unjournaled `__next__` does not write through `writes_live_heap` and
        // a dict/set/itertools iterator enters no user frame, so the arm above
        // would not see it.  The odometer is what `fbw_decline_inline_callee`
        // and the bridge drain consult before `try_adopt_blackhole`.
        fbw_bump_executed_effect("residual");
        fbw_bump_heap_writing_effect("residual");
    } else if helper != majit_ir::RuntimeHelperKind::ForIterNext
        && !provably_side_effect_free
        && !is_idempotent_gc_barrier
        && !writes_gc_liveness_root_only
        && may_force_needs_helper_frame_resume(ctx, call_opcode, call_descr, func_ptr as i64)
    {
        // `residual_call_refused_up_front` admits these only when the post-call
        // guards resume in the helper, because the call may have run arbitrary
        // code. A native `next` (`W_Map.next_w` over a builtin) returns a value
        // and enters no user frame, so neither signal above sees it; uncounted,
        // a later guard of the helper resumed at the CALL and ran `next` again.
        // This is the guard-resume odometer alone. The opaque call may equally
        // be a read (`w_array_bytes`), and the executed-effect odometer makes a
        // declined sub-walk abandon the walk instead of residualizing its own
        // CALL, which replays every effect applied before that CALL.
        fbw_bump_heap_writing_effect("may_force_in_helper");
    }
    match exec_result {
        Ok(mut result_i64) => {
            fbw_count_executed_residual(is_void, is_may_force);
            // `residual_locals_roots` is already closed. Re-read the slot
            // reserved above that bracket. The `i64` taken at `set` is
            // not a root across a minor inside that close. The in-place
            // list identity check below compares this live word to the
            // receiver re-read from `inplace_list_root`.
            if call_descr.result_type() == majit_ir::Type::Ref
                && let (Some(scope), Some(index)) =
                    (residual_result_scope.as_ref(), residual_result_index)
            {
                result_i64 = scope.get(index) as i64;
            }
            // #57 (Finding #1): the in-place int-list extend committed; journal
            // its pre-extend length so an aborting walk's rollback rewinds it and
            // the deliver re-applies it exactly once.  `result_i64 == lhs`
            // confirms the in-place mutation (list `__iadd__`/`__imul__` return
            // self) rather than a fresh-object op that merely shared the slot.
            if let Some((lhs, len_before)) = inplace_list_journal {
                let lhs = fbw_list_journal_live_receiver(lhs, &inplace_list_root);
                if result_i64 as usize == lhs as usize {
                    fbw_list_journal_push_append(lhs, len_before);
                }
            }
            // A folded-decline `jit_list_append` fall-through (realloc-boundary
            // append) mutated `list` in place; journal its pre-append length so
            // the abort rollback rewinds it and the deliver re-applies exactly
            // once.  The append always mutates its receiver (void `0` result),
            // so no in-place `result == lhs` re-check is needed.
            // Re-read the receiver from the owner root taken at capture:
            // `execute_residual_call` is the realloc that can collect, and
            // the copy is from-space (`gctransform/shadowstack.py`
            // `push_roots` / `pop_roots`).
            if let Some((list, len_before)) = list_append_journal {
                fbw_list_journal_push_append_from_root(list, len_before, &list_append_root);
            }
            // `result_box.value = result`. The hook births the op with this
            // value (`history.record_nospec` / `execute_and_record_varargs`).
            // The stamp refreshes it after a later minor. An inline const
            // (`record_result_of_call_pure`'s all-const arm) has no slot.
            // `OpRef::NONE` (a void assembler call, or a caller that recorded
            // nothing) skips the stamp.
            if !recorded.is_none() && recorded.inline_const_to_value().is_none() {
                match call_descr.result_type() {
                    majit_ir::Type::Int => {
                        ctx.trace_ctx
                            .set_opref_concrete(recorded, majit_ir::Value::Int(result_i64));
                    }
                    majit_ir::Type::Ref => {
                        ctx.trace_ctx.set_opref_concrete(
                            recorded,
                            majit_ir::Value::Ref(majit_ir::GcRef(result_i64 as usize)),
                        );
                    }
                    majit_ir::Type::Float => {
                        ctx.trace_ctx.set_opref_concrete(
                            recorded,
                            majit_ir::Value::Float(f64::from_bits(result_i64 as u64)),
                        );
                    }
                    majit_ir::Type::Void => {}
                }
            }
            // #57 Option C (capture): this residual is the FOR_ITER advance
            // (`for_iter_next`) — it just advanced the real shared heap
            // iterator (an irreversible side effect with no journal undo).
            // Stash the consumed item + the FOR_ITER body pc (the continue
            // arm's `py_pc + 1` fallthrough) so an aborting walk can DELIVER
            // the in-flight iteration to the live frame instead of dropping
            // it.  A null result is the exhaustion arm (no item, no body
            // runs) — nothing to deliver, leave the stash empty.
            if call_descr.get_extra_info().runtime_helper
                == majit_ir::RuntimeHelperKind::ForIterNext
                && result_i64 != 0
            {
                // The body pc is the FOR_ITER continue-arm fallthrough — the
                // Python bytecode pc of the FOR_ITER opcode plus one (matching
                // `opcode_for_iter`'s `next_instr() == opcode_pc + 1`).
                //
                // Finding #2: derive it from the residual op's OWN JitCode pc
                // (`op_pc`) mapped to its containing Python opcode, NOT the
                // walk-ENTRY coordinate (`entry_py_pc + 1`).  The entry
                // coordinate equals the FOR_ITER fallthrough only when FOR_ITER
                // is the loop-header / walk-entry opcode; a second/nested
                // FOR_ITER reached deeper in a traced body has its own
                // `op_pc`, so the entry coordinate would point at the WRONG
                // body and deliver to the wrong pc.  The fallback (no outer
                // full-body sym / metadata) keeps the entry coordinate, which
                // is correct for the loop-header FOR_ITER.
                let body = fbw_foriter_body_from_op_pc(ctx, op_pc)
                    .unwrap_or_else(|| InflightForiterBody::Py(ctx.entry_py_pc() as usize + 1));
                if let (Some(scope), Some(index)) =
                    (residual_result_scope.as_ref(), residual_result_index)
                {
                    result_i64 = scope.get(index) as i64;
                }
                fbw_foriter_inflight_capture(
                    InflightForiterOwner::current(ctx.session),
                    result_i64 as usize as pyre_object::PyObjectRef,
                    body,
                    for_iter_journaled,
                );
                if fbw_debug_abort_enabled() {
                    let item = result_i64 as usize as pyre_object::PyObjectRef;
                    let intval = if unsafe { pyre_object::pyobject::is_int(item) } {
                        Some(unsafe { pyre_object::w_int_get_value(item) })
                    } else {
                        None
                    };
                    eprintln!(
                        "[fbw-foriter] capture item=0x{:x} intval={intval:?} foriter_pc={} body={body:?} \
                         store_journal_len={} append_journal_len={} unjournaled={}",
                        result_i64 as usize,
                        ctx.entry_py_pc(),
                        fbw_store_journal_len(),
                        FBW_LIST_EFFECT_JOURNAL.with(|j| j.borrow().len()),
                        fbw_has_unjournaled_effect(),
                    );
                }
            }
        }
        Err(_) => {
            fbw_count_executed_residual(is_void, is_may_force);
            // The value was handed to `last_exc_value` at execute time
            // (`executor.py _do_call` → `metainterp.execute_raised(e)`), before
            // `pyjitpl.py execute_and_record_varargs` records. This arm does
            // only the `constant=False` flag and the backend-cell drain.
            debug_assert!(
                matches!(ctx.last_exc_value_concrete(), ConcreteValue::Ref(p) if !p.is_null()),
                "execute_raised published last_exc_value before recording"
            );
            // `execute_raised(..., constant=False)`:
            // a residual exception has not had its class proven by a guard yet.
            ctx.fbw_mode.class_of_last_exc_is_const = false;
            // `execute_raised` records the raise into `last_exc_value`
            // (above) only.  The shared `bh_*` residual helper also
            // published into the backend `_store_exception` cells
            // (`publish_residual_call_exception`), but RPython tracing never
            // touches them — they belong to compiled / blackhole execution.
            // Drain them so an aborted trace's snapshot-side raise cannot
            // leak into the live frame's re-run, where compiled
            // `GUARD_NO_EXCEPTION` would read it as a spurious pending
            // exception (the standing exception lives in `last_exc_value`
            // for the walk's `reraise` / `catch_exception` consumers).
            if let Some(cb) = crate::callbacks::try_get() {
                (cb.drain_backend_jit_exc)();
            }
        }
    }
    Ok(ResidualExecOutcome::Executed(exec_result))
}

/// The forwarded exception `execute_raised` published (step 1).
fn published_residual_exc<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>, stale: i64) -> i64 {
    match ctx.last_exc_value_concrete() {
        ConcreteValue::Ref(p) if !p.is_null() => p as usize as i64,
        _ => stale,
    }
}

/// `pyjitpl.py MetaInterp.direct_call_release_gil` port.
/// Sub-case of the forces-virtual-or-virtualizable branch
/// (`pyjitpl.py` `if effectinfo.is_call_release_gil()`): when the
/// descr's `call_release_gil_target` is a non-NULL `(realfuncaddr,
/// saveerr)` pair, the recorded trace op is `CALL_RELEASE_GIL_*`
/// with a re-shaped arglist:
///
/// ```text
///     realfuncaddr, saveerr = effectinfo.call_release_gil_target
///     funcbox = ConstInt(adr2int(realfuncaddr))
///     savebox = ConstInt(saveerr)
///     opnum   = rop.call_release_gil_for_descr(calldescr)
///     return self.history.record_nospec(
///         opnum, [savebox, funcbox] + argboxes[1:], ..., calldescr)
/// ```
///
/// `argboxes[0]` (the original funcbox) is replaced by the descr's real
/// target address, with `savebox` (`saveerr`) prepended.  The pyre-jit-
/// trace `allboxes` from [`build_allboxes`] starts with `funcptr` at
/// index 0 and the user-side arguments from index 1 onwards, matching
/// upstream's `argboxes[0] = funcbox` convention, so the slice rebuild
/// is `[savebox, funcbox_real] + allboxes[1..]`.
///
/// Mirror of `majit-metainterp/src/pyjitpl.rs
/// direct_call_release_gil` for the pyre-jit-trace dispatcher layer.
/// The two-frame-layer parity (majit `do_residual_call` and
/// pyre-jit-trace `dispatch_residual_call_*`) both implement the same
/// `pyjitpl.py` sub-case independently because the layers
/// receive different argument shapes.  `descr` is consumed (move) into
/// `record_op_with_descr` so the caller must `clone()` it before
/// calling if it needs the original after this returns.
///
/// Also emits the two guards the outer forces branch demands
/// (`pyjitpl.py GUARD_NOT_FORCED` unconditionally,
/// `pyjitpl.py GUARD_NO_EXCEPTION` when
/// `check_can_raise(False)` is true) — keeping guard emission inside
/// this helper means the dispatcher early-returns after a single call.
///
/// **`'r'` bank not supported.**  RPython
/// `resoperation.py call_release_gil_for_descr` has no
/// `CALL_RELEASE_GIL_R` arm (commented out as `# no such thing`),
/// and `:1462 is_call_release_gil` excludes `CALL_RELEASE_GIL_R`
/// from the predicate.  This helper panics on `dst_bank == 'r'` —
/// the closest behaviour to upstream's missing branch is fail-fast,
/// since silently routing to a non-existent OpCode would record an
/// IR op the optimizer / backend cannot consume.  Generic codewriter
/// `emit_residual_call` sites do not manufacture release-gil EIs via
/// `effect_info_for_call_flavor`; release-gil support is limited to
/// explicit via-target lowering that resolves the real call target
/// before materializing the final calldescr.  The panic is defensive
/// against a future producer that introduces a `'r'`-result release-gil
/// callee without first wiring an upstream `CALL_RELEASE_GIL_R` opcode.
///
/// `'i'` / `'f'` / `'v'` are the three result kinds upstream's
/// `call_release_gil_for_descr` accepts (`resoperation.py`).
/// All three are decoded here so the **opcode selection** matches
/// upstream's three-way result-kind table even though only
/// `dispatch_residual_call_iRd_kind` / `_iIRd_kind` currently route
/// `'i'` and `'r'` (the latter rejected per the panic above).
///
/// **Float / Void coverage is opcode-only, not full reuse.**  A
/// future float / void residual-call dispatcher would still have
/// to extend its own callsite to (a) widen `dst_bank` validation,
/// (b) add the corresponding writeback path to
/// `registers_f` / no-writeback, and (c) thread Float-typed
/// `argbox_types` through `build_allboxes` for the `'f'` arg-list
/// case.  This helper produces the right `OpCode::CallReleaseGil*`
/// once those landed; it does not by itself complete the dispatcher.
/// `pyjitpl.py do_residual_call` parity:
///
/// ```python
/// if effectinfo.oopspecindex == effectinfo.OS_NOT_IN_TRACE:
///     return self.metainterp.do_not_in_trace_call(allboxes, descr)
/// ```
///
/// ```python
/// def do_not_in_trace_call(self, allboxes, descr):
///     self.clear_exception()
///     executor.execute_varargs(self.cpu, self, rop.CALL_N, allboxes, descr)
///     if self.last_exc_value:
///         raise SwitchToBlackhole(Counters.ABORT_ESCAPE,
///                                 raising_exception=True)
///     return None
/// ```
///
/// The check sits at the TOP of `do_residual_call`, ahead of the
/// forces-virtual branch, so `vable_and_vrefs_before_residual_call` and
/// the vref bracket never run for this callee: the trace does not contain
/// the call at all, and there is nothing for a force to have escaped
/// through.  `rop.CALL_N` is a void call and the `return None` gives the
/// caller no result box, so no destination register is written either.
///
/// Concrete execution is [`walker_execute_may_force_boxed_outcome`],
/// which resolves each argbox to its recorded concrete and calls through
/// `majit_metainterp::executor::execute_residual_call` without recording
/// IR — `execute_varargs` off the history, exactly what this arm needs.
/// It answers `None` when some argbox has no concrete to resolve (the
/// funcbox is not a constant, or a Ref argbox carries `NO_CONCRETE`);
/// there is no faithful outcome to invent there, so the typed
/// [`DispatchError::NotInTraceRequiresConcreteExecution`] still surfaces.
/// The same error covers a `>X` destination bank. That is upstream's own
/// invariant, not a pyre restriction: `jtransform.py`'s
/// `jit.not_in_trace` arm refuses to emit the call at all unless
/// `op.result.concretetype is lltype.Void` -- *"jit.not_in_trace()
/// function must return None"* -- so only the `residual_call_*_v`
/// spellings can carry this oopspec, and a destination reaching here
/// names a codewriter invariant violation rather than a shape to guess
/// at.
///
/// `effect_info_for_call_flavor` (`flatten.rs` audit table) still never
/// sets `oopspecindex`, so no production residual call reaches this arm
/// today; the tests drive it directly.
#[inline]
pub(crate) fn do_not_in_trace_call_result<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    ei: &majit_ir::EffectInfo,
    allboxes: &[OpRef],
    call_descr: &dyn majit_ir::descr::CallDescr,
    dst_bank: char,
    pc: usize,
) -> Result<Option<DispatchOutcome>, DispatchError> {
    if ei.oopspecindex != OopSpecIndex::NotInTrace {
        return Ok(None);
    }
    if dst_bank != 'v' {
        return Err(DispatchError::NotInTraceRequiresConcreteExecution { pc });
    }
    // `do_not_in_trace_call`: `self.clear_exception()` before the call, so a
    // raise the callee leaves behind is unambiguously its own.
    ctx.clear_last_exc_value();
    let Some(outcome) = walker_execute_may_force_boxed_outcome(ctx, allboxes, call_descr) else {
        return Err(DispatchError::NotInTraceRequiresConcreteExecution { pc });
    };
    match outcome {
        // Normal completion records nothing: upstream returns `None` from
        // `do_not_in_trace_call` and `do_residual_call` passes that straight
        // out, so no ResOperation joins the history.
        Ok(_) => Ok(Some(DispatchOutcome::Continue)),
        // "cannot trace this! it raises, so we have to follow the
        // exception-catching path, but the trace doesn't contain the call at
        // all."
        Err(_) => Ok(Some(DispatchOutcome::SwitchToBlackhole {
            reason: majit_metainterp::counters::ABORT_ESCAPE,
            raising_exception: true,
        })),
    }
}

/// `pyjitpl.py MIFrame._do_jit_force_virtual`.
///
/// `do_residual_call` runs this when `oopspecindex == OS_JIT_FORCE_VIRTUAL`
/// and `resbox is not None` skips the `CALL_MAY_FORCE_*`. `None` falls
/// through to the may-force residual, which is the non-standard vref path
/// `optimize_jit_force_virtual` later folds when the box is a trace Virtual.
///
/// A NULL / `vref_None` argument is not a recording-time fold:
/// `_do_jit_force_virtual` still `PTR_EQ`s against `standard_box` and
/// `implement_guard_value`s that result. `virtualref.py`
/// `force_virtual_if_necessary` tests `if not inst: return inst` at
/// execution of the residual helper.
///
/// Missing concrete pointers for the `PTR_EQ` still fail loud: recording
/// `CALL_MAY_FORCE_*` while PyPy would have returned `standard_box` is
/// silent divergence.
pub(crate) fn walker_do_jit_force_virtual<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    ei: &majit_ir::EffectInfo,
    allboxes: &[OpRef],
    dst: usize,
    dst_bank: char,
    pc: usize,
) -> Result<Option<DispatchOutcome>, DispatchError> {
    if ei.oopspecindex != OopSpecIndex::JitForceVirtual {
        return Ok(None);
    }
    // pyjitpl.py `_do_jit_force_virtual`: `assert len(allboxes) == 2`
    // before the vinfo/ginfo gate. Arity is an invariant, not a residual.
    debug_assert_eq!(
        allboxes.len(),
        2,
        "pyjitpl.py _do_jit_force_virtual expects exactly 2 args"
    );
    if allboxes.len() != 2 {
        return Err(DispatchError::JitForceVirtualRequiresConcreteResolver { pc });
    }
    // pyjitpl.py `_do_jit_force_virtual`: no virtualizable_info and no
    // greenfield_info → None, then the may-force residual.
    if ctx.trace_ctx.virtualizable_info().is_none() && ctx.trace_ctx.greenfield_info().is_none() {
        return Ok(None);
    }
    let vref_box = allboxes[1];
    let standard_box = ctx.trace_ctx.standard_virtualizable_box();
    debug_assert!(
        standard_box.is_some(),
        "pyjitpl.py _do_jit_force_virtual: virtualizable_boxes[-1]"
    );
    let Some(standard_box) = standard_box else {
        return Err(DispatchError::JitForceVirtualRequiresConcreteResolver { pc });
    };
    if vref_box == standard_box {
        write_residual_call_result_to_dst(ctx, pc, dst, dst_bank, vref_box)?;
        return Ok(Some(DispatchOutcome::Continue));
    }
    if ctx
        .trace_ctx
        .heap_cache()
        .is_known_nonstandard_virtualizable(vref_box)
    {
        ctx.trace_ctx
            .profiler()
            .count_ops(OpCode::PtrEq, majit_metainterp::counters::HEAPCACHED_OPS);
        return Ok(None);
    }
    let unresolved = |bits: i64| bits as usize == majit_ir::GcRef::NO_CONCRETE.as_usize();
    let vref_concrete = ctx
        .trace_ctx
        .box_bits(vref_box)
        .filter(|&bits| !unresolved(bits));
    let standard_concrete = ctx
        .trace_ctx
        .box_bits(standard_box)
        .filter(|&bits| !unresolved(bits))
        .or_else(|| {
            ctx.trace_ctx
                .standard_virtualizable_ptr()
                .map(|ptr| ptr as i64)
                .filter(|&bits| !unresolved(bits))
        });
    let (Some(vref_bits), Some(standard_bits)) = (vref_concrete, standard_concrete) else {
        return Err(DispatchError::JitForceVirtualRequiresConcreteResolver { pc });
    };
    let isstandard_int = i64::from(vref_bits == standard_bits);
    let cpu = crate::pyre_cpu::shared();
    let eqbox = ctx.trace_ctx.execute_and_record(
        Some(cpu.as_ref()),
        OpCode::PtrEq,
        None,
        &[vref_box, standard_box],
        Some(majit_ir::Value::Int(isstandard_int)),
        0,
    );
    let _eqbox = walker_implement_guard_value(ctx, pc, eqbox, isstandard_int)?;
    if isstandard_int != 0 {
        write_residual_call_result_to_dst(ctx, pc, dst, dst_bank, standard_box)?;
        return Ok(Some(DispatchOutcome::Continue));
    }
    Ok(None)
}

/// Publish an inlined callee's locals region before a residual that may
/// run Python.
///
/// The standard virtualizable is already the live object:
/// `_opimpl_setfield_vable` / `_opimpl_setarrayitem_vable` call
/// `synchronize_virtualizable_at` (`virtualizable.py write_box_at`).
/// `virtualizable.py force_now` on `TOKEN_TRACING_RESCALL` only clears
/// the token. An inlined callee frame is not that object; it is built
/// with `vable_token: 0` and its locals live in `CalleeLocalsShadow`
/// until this write (`write_boxes` of that frame).
///
/// Returns `false` when the shadow cannot reproduce every locals slot.
/// The caller declines (`ResidualDecline::ValueUnavailable`).
pub(crate) fn flush_live_virtualizable_before_residual_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    live_frame: usize,
) -> bool {
    let callee_frame = {
        let state = ctx.frame_state.borrow();
        match state.callee_shadow.as_ref() {
            Some(shadow)
                if shadow.concrete_frame != 0
                    && shadow.concrete_frame != live_frame
                    && shadow.fold_frame_reg != u16::MAX =>
            {
                shadow.concrete_frame
            }
            _ => return true,
        }
    };
    // `virtualizable.py write_boxes` unwraps every box; there is no
    // partial-success branch. The escape path already declines when
    // `flush_callee_locals_region` returns false; the residual preflight
    // must do the same so a residual never proceeds with a stale callee
    // locals region (`ResidualDecline::ValueUnavailable`).
    super::flush_callee_locals_region(
        &ctx.frame_state,
        callee_frame as *mut pyre_interpreter::PyFrame,
    )
}

/// IR-recording portion of `pyjitpl.py
/// vable_and_vrefs_before_residual_call`.  Records
/// `FORCE_TOKEN + SETFIELD_GC(vable_token_descr)` whenever the
/// jitdriver has a standard virtualizable registered for the current
/// frame.  RPython structure:
///
/// ```text
/// def vable_and_vrefs_before_residual_call(self):
///     self.vrefs_before_residual_call()                # heap mutation
///     vinfo = self.jitdriver_sd.virtualizable_info
///     if vinfo is not None:
///         virtualizable_box = self.virtualizable_boxes[-1]
///         virtualizable = vinfo.unwrap_virtualizable_box(virtualizable_box)
///         vinfo.tracing_before_residual_call(virtualizable) # heap mutation
///         force_token = self.history.record0(rop.FORCE_TOKEN, ...)  # IR
///         self.history.record2(rop.SETFIELD_GC, ..., descr=...)     # IR
/// ```
///
/// In pyre, the IR-recording role and the runtime heap-mutation role
/// are split.  This helper carries the IR portion only; the heap
/// halves of the vable token protocol
/// (`vinfo.tracing_before_residual_call(virtualizable)` /
/// `vinfo.tracing_after_residual_call(virtualizable)`) live with
/// the walk that executes the callee:
/// [`try_execute_residual_call_via_executor_inner`] brackets the concrete
/// `execute_residual_call` with both halves of
/// `vable_and_vrefs_before_residual_call` /
/// `vable_after_residual_call` and surfaces
/// [`DispatchError::VableEscapedDuringResidualCall`] on a detected
/// force (pyjitpl.py ABORT_ESCAPE parity).
///
/// This helper records ONLY the IR portion here and never
/// touches the token; the heap-half token protocol is bracketed by
/// [`try_execute_residual_call_via_executor_inner`], keeping the
/// `*token_ptr == 0` assertion in `tracing_before_residual_call`
/// intact.
///
/// The vref halves are bracketed by that same executor:
/// `TraceCtx::vrefs_before_residual_call` stamps every live vref before the
/// call and `vrefs_after_residual_call` turns any the callee forced into a
/// `VIRTUAL_REF_FINISH` + ConstPtr(NULL) box before the CALL op is recorded.
/// They iterate over the vrefs an inlined call's `enter` pushed
/// (`inline_call.rs::walker_ec_enter`), so a residual that hands an inlined
/// callee's frame to Python stops the trace from claiming it is still virtual.
pub(crate) fn walker_vable_and_vrefs_before_residual_call(ctx: &mut TraceCtx) {
    // pyjitpl.py: vinfo = self.jitdriver_sd.virtualizable_info;
    //                       if vinfo is not None:
    let Some(vable_ref) = ctx.standard_virtualizable_box() else {
        return;
    };
    let info = crate::frame_layout::build_pyframe_virtualizable_info();
    // pyjitpl.py: force_token + SETFIELD_GC vable_token_descr
    let force_token = ctx.force_token();
    ctx.vable_setfield_descr(vable_ref, force_token, info.token_field_descr());
}

/// The python pc `jit_pc` names in the inline callee's OWN code, or `None`
/// when this walk is not inside an inline callee.  A callee `jit_pc` has no
/// meaning in the outer jitcode's py_pc tables, so every consumer that writes
/// a pc onto the callee's frame has to go through the callee's own metadata.
pub(super) fn inline_callee_py_pc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    jit_pc: usize,
) -> Option<u32> {
    let consts = ctx.inline_callee_consts?;
    let pjc = crate::state::pyjitcode_for_jitcode_index(consts.jitcode_index)?;
    // Same dispatch-loop head rule as [`live_py_pc_from_snapshot`].
    if !ctx.fbw_mode.transparent_helper_subwalk
        && let Some(py_pc) = super::dispatch_head_py_pc(ctx, &pjc, jit_pc)
    {
        return Some(py_pc);
    }
    Some(executing_py_pc(&pjc, jit_pc))
}

fn live_py_pc_from_snapshot<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    jit_pc: usize,
) -> Option<u32> {
    let sym_ptr = ctx.fbw_mode.snapshot_sym;
    if sym_ptr.is_null() {
        return None;
    }
    let sym = unsafe { &*sym_ptr };
    if sym.jitcode().is_null() {
        return None;
    }
    let jc = unsafe { &*sym.jitcode() };
    // The shared dispatch-loop head (`interp_jit.py PyFrame.dispatch`) runs
    // `bytecode_only_trace` for the instruction the `next_instr` green names
    // (`pyopcode.py dispatch_bytecode` stores it into `last_instr` first); a
    // static table only knows where flatten laid the head out. A transparent
    // helper sub-walk's registers are the helper's, not this jitcode's.
    if !ctx.fbw_mode.transparent_helper_subwalk
        && let Some(py_pc) = super::dispatch_head_py_pc(ctx, &jc.payload, jit_pc)
    {
        return Some(py_pc);
    }
    Some(executing_py_pc(&jc.payload, jit_pc))
}

/// Python pc of the opcode this walk's current MIFrame is executing at
/// `jit_pc`. An inlined Python callee uses that body's metadata
/// (`inline_callee_py_pc`); the portal uses the snapshot symbol. A helper
/// jitcode has no Python pc. `inline_subwalk` is not the discriminator:
/// `run_orthodox_helper_subwalk` sets it on the parent before the child
/// helper context is built.
pub(super) fn walk_executing_py_pc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    jit_pc: usize,
) -> Option<u32> {
    if ctx.inline_callee_consts.is_some() {
        return inline_callee_py_pc(ctx, jit_pc);
    }
    if ctx.fbw_mode.transparent_helper_subwalk {
        return None;
    }
    live_py_pc_from_snapshot(ctx, jit_pc)
}

/// Python pc published onto the portal virtualizable for a residual that
/// hands that frame to Python (`current_inline_concrete_frame()==0`).
/// A sub-walk's executing pc is in the callee; the portal stays at the
/// CALL that entered this level (`inline_caller_py_pc`) or the vable
/// `last_instr` `dispatch_bytecode` already wrote.
fn portal_residual_last_instr_py_pc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    jit_pc: usize,
) -> Option<u32> {
    if ctx.fbw_mode.inline_subwalk {
        ctx.fbw_mode
            .inline_caller_py_pc
            .or_else(|| portal_vable_last_instr_py_pc(ctx))
    } else {
        live_py_pc_from_snapshot(ctx, jit_pc)
    }
}

fn executing_py_pc(payload: &crate::pyjitcode::PyJitCodePayload, jit_pc: usize) -> u32 {
    // `pyopcode.py dispatch_bytecode` sets `self.last_instr` to the opcode
    // whose jitted arm runs `ec.bytecode_only_trace(self)`.  That arm can be
    // laid out past the last opcode start, where the floor mapping names a
    // later instruction; the exact table names the owning opcode.
    let py_pc =
        crate::pyjitcode::exact_py_pc_for_jitcode_pc(&payload.metadata.py_exact_by_jit_pc, jit_pc)
            .unwrap_or_else(|| {
                crate::py_coord::containing_py_pc_for_jitcode_pc(&payload.metadata, jit_pc)
            });
    let Some(code) = (unsafe { payload.code_ptr.as_ref() }) else {
        return py_pc;
    };
    dispatched_py_pc(code, py_pc)
}

/// The `last_instr` that `dispatch_bytecode` stores for the opcode dispatched
/// at `next_instr`: past inline cache units, at the opcode an EXTENDED_ARG
/// prefix belongs to.
///
/// NOT_TAKEN, NOP and RESUME are dispatched like any other opcode, and
/// `run_trace_func` reports them. This is an executing coordinate; a guard
/// resume coordinate skips them (`skip_python_trivia_forward`).
pub(super) fn dispatched_py_pc(code: &pyre_interpreter::CodeObject, next_instr: u32) -> u32 {
    let start = pyre_interpreter::dispatch_pc_past_caches(code, next_instr as usize);
    match pyre_interpreter::decode_instruction_forward_pc(code, start) {
        usize::MAX => next_instr,
        opcode_pc => opcode_pc as u32,
    }
}

#[test]
fn dispatched_coordinate_names_the_no_op_opcodes() {
    use pyre_interpreter::Instruction;
    let _test_gil = crate::TestGilGuard::acquire();
    let code = pyre_interpreter::compile_exec(
        "def f(n, m):\n    s = 0\n    for i in range(n):\n        s += i\n        if i == m:\n            g()\n    return s\n",
    )
    .expect("test code should compile");
    let code = code
        .constants
        .iter()
        .find_map(|constant| match constant {
            pyre_interpreter::ConstantData::Code { code } => Some(&**code),
            _ => None,
        })
        .expect("function code constant");
    let mut not_taken = 0;
    let mut cached = 0;
    for pc in 0..code.instructions.len() {
        let Some((instruction, _)) = pyre_interpreter::decode_instruction_at(code, pc) else {
            continue;
        };
        let got = dispatched_py_pc(code, pc as u32) as usize;
        match instruction {
            Instruction::Cache => {
                cached += 1;
                assert_eq!(got, pyre_interpreter::dispatch_pc_past_caches(code, pc));
                assert!(got > pc);
            }
            Instruction::ExtendedArg => assert!(got > pc),
            _ => assert_eq!(got, pc, "{instruction:?} is dispatched at its own pc"),
        }
        if matches!(instruction, Instruction::NotTaken) {
            not_taken += 1;
            assert_ne!(super::skip_python_trivia_forward(code, pc), pc);
        }
    }
    assert!(not_taken > 0 && cached > 0);
}

#[test]
fn executing_coordinate_preserves_a_reopened_opcode_region() {
    let _test_gil = crate::TestGilGuard::acquire();
    let mut code = crate::PyJitCode::skeleton(std::ptr::null());
    code.metadata.py_floor_by_jit_pc = vec![(0, 1), (4, 9)];
    code.metadata.py_exact_by_jit_pc = vec![(0, 1), (4, 9), (8, 1)];
    // Flattening drains the trace-callback arm out of source order. The
    // first-offset floor belongs to opcode 9 here; the callback still
    // executes opcode 1, which reopened its own emission region.
    assert_eq!(executing_py_pc(&code, 10), 1);
    assert_eq!(executing_py_pc(&code, 5), 9);
}

/// Convenience wrapper for [`walker_vable_and_vrefs_before_residual_call`].
/// Kept as a thin pass-through so the dispatcher call sites stay
/// readable; collapses to direct `walker_*` once the dispatchers
/// inline.
pub(crate) fn maybe_record_inline_callee_last_instr<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    jit_pc: usize,
) {
    let Some(consts) = ctx.inline_callee_consts else {
        return;
    };
    let Some(pjc) = crate::state::pyjitcode_for_jitcode_index(consts.jitcode_index) else {
        return;
    };
    let frame_reg = pjc.metadata.portal_frame_reg as usize;
    let Some(callee_frame) = ctx.registers_r.get(frame_reg) else {
        return;
    };
    if callee_frame == OpRef::NONE {
        return;
    }

    let callee_py_pc = crate::py_coord::containing_py_pc_for_jitcode_pc(&pjc.metadata, jit_pc);
    let last_instr = ctx.trace_ctx.const_int(callee_py_pc as i64);
    let last_instr_descr = crate::descr::pyframe_next_instr_descr();
    let last_instr_idx = last_instr_descr.index();
    ctx.trace_ctx.record_op_with_descr(
        OpCode::SetfieldGc,
        &[callee_frame, last_instr],
        last_instr_descr,
    );
    ctx.trace_ctx
        .heapcache_setfield_cached(callee_frame, last_instr_idx, last_instr);
}

pub(super) fn maybe_publish_inline_callee_last_instr_concrete<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    jit_pc: usize,
) {
    let Some(consts) = ctx.inline_callee_consts else {
        return;
    };
    let Some(pjc) = crate::state::pyjitcode_for_jitcode_index(consts.jitcode_index) else {
        return;
    };
    let frame_reg = pjc.metadata.portal_frame_reg as usize;
    let callee_py_pc = crate::py_coord::containing_py_pc_for_jitcode_pc(&pjc.metadata, jit_pc);
    // The walker is the recording-time interpreter.  Keep the concrete
    // MIFrame in step with the emitted store just as
    // `fbw_publish_exit_last_instr` does for the portal frame; otherwise a
    // residual observer during this walk records the constructor's `-1`
    // sentinel and bakes that answer into the compiled trace.  Inline frames
    // are owned by this walk (and may already have escaped), so this write is
    // not speculative — unlike the portal frame's, it is never rolled back for
    // replay.
    //
    // It is still only half a coordinate.  A reader takes its next opcode from
    // `last_instr + 1` and its operand stack from `valuestackdepth`; the walk
    // keeps the operand stack symbolic, so `valuestackdepth` stays at whatever
    // the frame was built with while `last_instr` advances per opcode.
    // `capture_frame_scalars` moves the two words together; this site
    // moves one, and nothing downstream re-pairs them.
    // Pairing it here with the forward analysis's depth at `callee_py_pc + 1`
    // was measured and does not fix
    // `bench/synth/_pending/loop_callee_for_header_resume.py`; it does not fix
    // gh#1444 either, whose wrong answer is a multi-frame blackhole adopt.
    // So the split is a recorded gap rather than either one's cause.
    if let Some(ConcreteValue::Ref(frame_ptr)) = ctx
        .frame_state
        .borrow()
        .concrete_registers_r
        .get(frame_reg)
        .copied()
    {
        if !frame_ptr.is_null() {
            unsafe {
                (*(frame_ptr as *mut pyre_interpreter::PyFrame)).last_instr = callee_py_pc as isize;
            }
        }
    }
}

pub(super) fn record_and_publish_inline_callee_last_instr<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    jit_pc: usize,
) {
    maybe_record_inline_callee_last_instr(ctx, jit_pc);
    maybe_publish_inline_callee_last_instr_concrete(ctx, jit_pc);
}

/// Live walk plus every paused inline caller that holds a `CalleeLocalsShadow`.
///
/// `vrefs_after_residual_call` walks every open vref, not only the published
/// frame. The caller's shadow sits on `InlineParentFrame` (`attach_live_caller`)
/// and, while a descendant runs, on that level's paused `LiveFrameRegs`.
/// One `Rc` is kept once: the paused image is the caller's own state.
fn inline_callee_shadow_states<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Vec<WalkFrameState> {
    let mut out = Vec::new();
    push_unique_frame_state(&mut out, &ctx.frame_state);
    let session = ctx.session.borrow();
    for frame in &session.framestack {
        for parent in &frame.parents {
            if let Some(state) = parent.frame_state.as_ref() {
                push_unique_frame_state(&mut out, state);
            }
        }
        if let HelperCallEntry::Frame(entry) = &frame.helper_call_entry {
            if let Some(state) = entry.frame_state.as_ref() {
                push_unique_frame_state(&mut out, state);
            }
        }
        if let Some(live) = frame.live.as_ref() {
            push_unique_frame_state(&mut out, live.frame_state());
        }
    }
    if let Some(level) = session.pending_helper_level.as_ref() {
        for parent in &level.parents {
            if let Some(state) = parent.frame_state.as_ref() {
                push_unique_frame_state(&mut out, state);
            }
        }
        if let HelperCallEntry::Frame(entry) = &level.call_entry {
            if let Some(state) = entry.frame_state.as_ref() {
                push_unique_frame_state(&mut out, state);
            }
        }
    }
    if let Some(level) = session.pending_portal_level.as_ref() {
        for parent in &level.parents {
            if let Some(state) = parent.frame_state.as_ref() {
                push_unique_frame_state(&mut out, state);
            }
        }
    }
    for live in &session.helper_live {
        push_unique_frame_state(&mut out, live.frame_state());
    }
    out
}

fn push_unique_frame_state(out: &mut Vec<WalkFrameState>, state: &WalkFrameState) {
    if out.iter().any(|existing| existing.ptr_eq(state)) {
        return;
    }
    out.push(state.clone());
}

/// Virtual boxes `stop_tracking_virtualref` just finished: the vref pointer
/// was live in `vrefs_before` and is 0 after `vrefs_after_residual_call`.
/// The paired virtual is `virtualref_boxes[i]`, the same box
/// `walker_ec_enter` seeded into `CalleeLocalsShadow::frame_box`.
fn forced_virtual_frames(
    ctx: &TraceCtx,
    vrefs_before: &[(OpRef, usize)],
    vrefs_after: &[(OpRef, usize)],
) -> Vec<(OpRef, usize)> {
    let n = (vrefs_before.len() / 2).min(vrefs_after.len() / 2);
    let mut forced = Vec::new();
    for pair in 0..n {
        let vref_before = vrefs_before[pair * 2 + 1].1;
        let vref_after = vrefs_after[pair * 2 + 1].1;
        if vref_before == 0 || vref_after != 0 {
            continue;
        }
        let virtual_box = vrefs_before[pair * 2];
        let object_ptr = ctx.virtualref_entry_ptr(virtual_box);
        forced.push((virtual_box.0, object_ptr));
    }
    forced
}

/// `tracing_after_residual_call` saw a cleared `virtual_token` on this vref.
/// Set `CalleeLocalsShadow::locals_forced` on every still-folded inline frame
/// that virtual names. OpRef identity first (`frame_box`); a concrete frame
/// pointer only when no shadow holds that box. The portal standard
/// virtualizable is not an ancestor callee: marking it would make step 3
/// spill the portal (`begin_nonstandard_virtualizable` is false for that box).
fn mark_inline_shadows_forced_by_vrefs<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    vrefs_before: &[(OpRef, usize)],
) {
    let vrefs_after = ctx.trace_ctx.snapshot_virtualref_boxes();
    let forced = forced_virtual_frames(ctx.trace_ctx, vrefs_before, &vrefs_after);
    if forced.is_empty() {
        return;
    }
    let standard = ctx.trace_ctx.standard_virtualizable_box();
    let states = inline_callee_shadow_states(ctx);
    struct View {
        index: usize,
        frame_box: OpRef,
        concrete_frame: usize,
        fold_active: bool,
        is_current: bool,
    }
    let views: Vec<View> = states
        .iter()
        .enumerate()
        .filter_map(|(index, state)| {
            let data = state.borrow();
            let shadow = data.callee_shadow.as_ref()?;
            Some(View {
                index,
                frame_box: shadow.frame_box,
                concrete_frame: shadow.concrete_frame,
                fold_active: shadow.fold_frame_reg != u16::MAX,
                is_current: state.ptr_eq(&ctx.frame_state),
            })
        })
        .collect();
    let mut mark_at = Vec::new();
    for (virtual_box, object_ptr) in forced {
        let mut matched = false;
        for view in &views {
            if view.frame_box != virtual_box {
                continue;
            }
            matched = true;
            let portal = !view.is_current && standard == Some(view.frame_box);
            if view.fold_active && !portal {
                mark_at.push(view.index);
            }
        }
        if matched || object_ptr == 0 {
            continue;
        }
        for view in &views {
            if view.concrete_frame != object_ptr {
                continue;
            }
            let portal = !view.is_current && standard == Some(view.frame_box);
            if view.fold_active && !portal {
                mark_at.push(view.index);
            }
        }
    }
    for index in mark_at {
        if let Some(shadow) = states[index].borrow_mut().callee_shadow.as_mut() {
            shadow.locals_forced = true;
        }
    }
}

/// Frame register of the folded inline callee, when this walk's shadow still
/// names it. `None` when the fold is already off (`fold_frame_reg == u16::MAX`).
fn matched_folded_callee_frame<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) -> Option<OpRef> {
    let consts = ctx.inline_callee_consts?;
    let pjc = crate::state::pyjitcode_for_jitcode_index(consts.jitcode_index)?;
    let state = ctx.frame_state.borrow();
    let shadow = state.callee_shadow.as_ref()?;
    if shadow.fold_frame_reg == u16::MAX || shadow.frame_box == OpRef::NONE {
        return None;
    }
    let frame_reg = pjc.metadata.portal_frame_reg as usize;
    let callee_frame = ctx.registers_r.get(frame_reg)?;
    if callee_frame != shadow.frame_box {
        return None;
    }
    Some(callee_frame)
}

/// `SETARRAYITEM_GC` per shadow slot, the trace half of
/// `disarm_folded_inline_callee_after_escape`.
///
/// `record_only` is step 3 of `do_residual_call`: `optimize_VIRTUAL_REF_FINISH`
/// forces the virtual before `direct_call_may_force` without writing the
/// concrete array again (`vable_setarrayitem_record_only`). The portal
/// `vable_after_residual_call` arm passes `false` and may write the heap.
/// Returns whether the shadow still named this callee, which is when
/// `fold_frame_reg` is cleared.
fn emit_folded_inline_callee_array_stores<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pc: usize,
    record_only: bool,
) -> Result<bool, DispatchError> {
    let Some(callee_frame) = matched_folded_callee_frame(ctx) else {
        return Ok(false);
    };
    let state = ctx.frame_state.clone();
    emit_shadow_slot_stores(ctx, pc, &state, callee_frame, record_only)
}

/// `SETARRAYITEM_GC` for one folded inline frame, before `direct_call_may_force`.
///
/// `frame_box` is that level's seeded virtual (`CalleeLocalsShadow::frame_box`),
/// not the live walk's register file: an ancestor paused on `InlineParentFrame`
/// is not `registers_r[portal_frame_reg]`. `record_only` skips the concrete
/// heap write (`vable_setarrayitem_record_only`); the portal arm passes false.
/// Missing vable descrs leave the fold in place and return false.
pub(super) fn emit_shadow_slot_stores<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pc: usize,
    state: &WalkFrameState,
    frame_box: OpRef,
    record_only: bool,
) -> Result<bool, DispatchError> {
    if frame_box == OpRef::NONE {
        return Ok(false);
    }
    let Some(info) = ctx.trace_ctx.virtualizable_info() else {
        return Ok(false);
    };
    let Some(fdescr) = info.array_field_descrs().first().cloned() else {
        return Ok(false);
    };
    let Some(adescr) = info.array_descrs.first().cloned() else {
        return Ok(false);
    };
    let slots = {
        let data = state.borrow();
        let Some(shadow) = data.callee_shadow.as_ref() else {
            return Ok(false);
        };
        if shadow.frame_box != frame_box || shadow.fold_frame_reg == u16::MAX {
            return Ok(false);
        }
        let mut slots: Vec<(i64, OpRef, Value)> = shadow
            .opref
            .iter()
            .filter_map(|(&slot, &value)| {
                (slot >= 0).then(|| {
                    let concrete = shadow
                        .concrete
                        .get(&slot)
                        .filter(|entry| {
                            shadow.concrete_frame == 0 || entry.frame == shadow.concrete_frame
                        })
                        .map(|entry| entry.value)
                        .or_else(|| ctx.trace_ctx.concrete_of_opref(value))
                        .unwrap_or(Value::Void);
                    (slot, value, concrete)
                })
            })
            .collect();
        slots.sort_by_key(|(slot, _, _)| *slot);
        slots
    };

    // `stop_tracking_virtualref` records VIRTUAL_REF_FINISH alone, and
    // `optimize_VIRTUAL_REF_FINISH` forces the virtual without
    // `_nonstandard_virtualizable`: an inlined callee's frame is another object
    // than the portal's, so its box decides and no PTR_EQ guard is recorded.
    let nonstandard = ctx.trace_ctx.standard_virtualizable_box() != Some(frame_box);
    for (slot, value, concrete) in slots {
        let index = ctx.trace_ctx.const_int(slot);
        let store = if record_only {
            ctx.trace_ctx.vable_setarrayitem_record_only(
                nonstandard,
                pc,
                frame_box,
                index,
                slot,
                fdescr.clone(),
                adescr.clone(),
                value,
                concrete,
                false,
            )
        } else {
            ctx.trace_ctx.vable_setarrayitem_checked(
                nonstandard,
                pc,
                frame_box,
                index,
                slot,
                fdescr.clone(),
                adescr.clone(),
                value,
                concrete,
                false,
            )
        };
        match store {
            VableArrayStore::Stored(_) => {}
            VableArrayStore::OutOfVable => {}
        }
    }
    if let Some(shadow) = state.borrow_mut().callee_shadow.as_mut()
        && shadow.frame_box == frame_box
    {
        shadow.fold_frame_reg = u16::MAX;
    }
    Ok(true)
}

/// After `vrefs_after_residual_call`: mark every inline frame whose vref
/// `stop_tracking_virtualref` just finished, then record that frame's
/// forcing stores before `direct_call_may_force` (and
/// `direct_call_release_gil`, `direct_libffi_call`, `direct_assembler_call`).
///
/// `try_walker_specialize_sys_getframe` records its own `CALL_MAY_FORCE`
/// (`jit_force_vref`) around the same `vrefs_before` / `vrefs_after` pair,
/// so it calls this between those two and the call.
pub(crate) fn record_forced_inline_locals_before_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pc: usize,
    vrefs_before: &[(OpRef, usize)],
) -> Result<(), DispatchError> {
    mark_inline_shadows_forced_by_vrefs(ctx, vrefs_before);
    retire_forced_inline_callee_before_call(ctx, pc)
}

/// Step 3 for every inline callee whose locals this residual forced
/// (`CalleeLocalsShadow::locals_forced`).
///
/// The live walk still requires `matched_folded_callee_frame`: its register
/// file has to name `frame_box`. Ancestors are retired off the paused state
/// `vrefs_after_residual_call` marked, before `direct_call_may_force`.
/// The stores are `vable_setarrayitem_record_only` (no second heap write).
fn retire_forced_inline_callee_before_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pc: usize,
) -> Result<(), DispatchError> {
    let states = inline_callee_shadow_states(ctx);
    for state in &states {
        if state.ptr_eq(&ctx.frame_state) {
            retire_current_forced_inline_callee(ctx, pc)?;
        } else {
            retire_ancestor_forced_inline_callee(ctx, state, pc)?;
        }
    }
    Ok(())
}

fn retire_current_forced_inline_callee<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pc: usize,
) -> Result<(), DispatchError> {
    let marked = ctx
        .frame_state
        .borrow()
        .callee_shadow
        .as_ref()
        .is_some_and(|shadow| shadow.locals_forced);
    if !marked {
        return Ok(());
    }
    if emit_folded_inline_callee_array_stores(ctx, pc, true)? {
        if let Some(shadow) = ctx.frame_state.borrow_mut().callee_shadow.as_mut() {
            shadow.locals_forced = false;
        }
    }
    Ok(())
}

/// Ancestor of the live walk. No register-file match: the paused shadow's
/// `frame_box` is the virtual `stop_tracking_virtualref` finished. The portal
/// standard virtualizable is left folded; only the mark is cleared.
fn retire_ancestor_forced_inline_callee<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    state: &WalkFrameState,
    pc: usize,
) -> Result<(), DispatchError> {
    let (frame_box, fold_active, portal) = {
        let data = state.borrow();
        let Some(shadow) = data.callee_shadow.as_ref() else {
            return Ok(());
        };
        if !shadow.locals_forced {
            return Ok(());
        }
        let standard = ctx.trace_ctx.standard_virtualizable_box();
        (
            shadow.frame_box,
            shadow.fold_frame_reg != u16::MAX,
            standard == Some(shadow.frame_box),
        )
    };
    if portal || !fold_active || frame_box == OpRef::NONE {
        if let Some(shadow) = state.borrow_mut().callee_shadow.as_mut() {
            shadow.locals_forced = false;
        }
        return Ok(());
    }
    if emit_shadow_slot_stores(ctx, pc, state, frame_box, true)? {
        if let Some(shadow) = state.borrow_mut().callee_shadow.as_mut() {
            shadow.locals_forced = false;
        }
    }
    Ok(())
}

pub(crate) fn disarm_folded_inline_callee_after_escape<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pc: usize,
) -> Result<(), DispatchError> {
    let _emitted = emit_folded_inline_callee_array_stores(ctx, pc, false)?;
    Ok(())
}

/// Publish the opcode this walk is inside onto the portal frame before a
/// residual that hands that frame to Python.
///
/// `pyopcode.py dispatch_bytecode` writes `self.last_instr = intmask(next_instr)`
/// before every opcode; `pyjitpl.py _opimpl_setfield_vable` records that
/// store. The residual that hands the frame to Python (`f_lineno` from an
/// audit hook) reads the heap, so this republishes the virtualizable
/// `last_instr` static onto the live frame and records the matching
/// `vable_setfield_descr` for compiled execution. The heap cache flushes
/// the lazy store before the call. The published coordinate is the executing
/// opcode at `jit_pc` (`portal_residual_last_instr_py_pc`), not the shadow
/// `last_instr` box, which still holds the previous opcode's value
/// (`pyopcode.py dispatch_bytecode`).
///
/// Returns `None` when this walk is inside an inline callee — that frame's
/// coordinate is [`record_and_publish_inline_callee_last_instr`].
pub(crate) fn publish_portal_executing_last_instr<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    jit_pc: usize,
    frame_op: OpRef,
    frame_ptr: *mut pyre_interpreter::PyFrame,
) -> Option<u32> {
    if current_inline_concrete_frame() != 0 {
        return None;
    }
    let vable_ref = ctx.trace_ctx.standard_virtualizable_box()?;
    if frame_op != vable_ref {
        return None;
    }
    let py_pc = if ctx.fbw_mode.transparent_helper_subwalk {
        ctx.fbw_mode
            .inline_caller_py_pc
            .or_else(|| portal_vable_last_instr_py_pc(ctx))?
    } else {
        portal_residual_last_instr_py_pc(ctx, jit_pc)?
    };
    if ctx.fbw_mode.transparent_helper_subwalk && py_pc == 0 {
        return None;
    }
    let last_instr = ctx.trace_ctx.const_int(i64::from(py_pc));
    crate::trace_opcode::mirror_vable_static_to_boxes(
        ctx.trace_ctx,
        "last_instr",
        last_instr,
        majit_ir::Value::Int(i64::from(py_pc)),
    );
    let info = crate::frame_layout::build_pyframe_virtualizable_info();
    let idx = info.static_field_index_by_name("last_instr")?;
    // Listed `cpu.fielddescrof(VTYPE, name)` row that
    // `VirtualizableInfo.__init__` stores in `static_field_descrs`, the same
    // descr an ordinary `setfield_gc` of this field carries.
    let descr = info.static_field_struct_descr(idx);
    let frame_pin = owner_root_if_gc(frame_ptr as usize);
    ctx.trace_ctx
        .vable_setfield_descr(vable_ref, last_instr, descr);
    let frame_ptr = pinned_obj(&frame_pin, frame_ptr.cast()).cast::<pyre_interpreter::PyFrame>();
    if !frame_ptr.is_null() {
        crate::jitcode_dispatch::fbw_note_last_instr_undo(frame_ptr as usize);
        unsafe { (*frame_ptr).last_instr = py_pc as isize };
    }
    Some(py_pc)
}

/// Record `last_instr = executing pc` on the portal virtualizable before a
/// may-force residual CALL.
///
/// `dispatch_bytecode` writes `last_instr` before every opcode. The portal
/// loop only carries the merge-point coordinate in its virtualizable, so a
/// residual that hands the frame to Python (`f_lineno`) otherwise reports
/// that line. The store has to join the history *before* the CALL:
/// `direct_call_release_gil` records CALL_RELEASE_GIL, then executes, then
/// GUARD_NOT_FORCED, and `assembler.py _store_force_index` /
/// `_find_nearby_operation(+1)` requires that guard at +1. The matching
/// shadow write stays in `try_execute_residual_call_via_executor` so the
/// pre-residual merge-point box can still be restored after the call.
fn record_portal_last_instr_before_residual_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    jit_pc: usize,
) {
    if current_inline_concrete_frame() != 0 {
        return;
    }
    let Some(vable_ref) = ctx.trace_ctx.standard_virtualizable_box() else {
        return;
    };
    let Some(py_pc) = portal_residual_last_instr_py_pc(ctx, jit_pc) else {
        return;
    };
    if ctx.fbw_mode.transparent_helper_subwalk && py_pc == 0 {
        return;
    }
    let last_instr = ctx.trace_ctx.const_int(i64::from(py_pc));
    let info = crate::frame_layout::build_pyframe_virtualizable_info();
    let Some(idx) = info.static_field_index_by_name("last_instr") else {
        return;
    };
    let descr = info.static_field_struct_descr(idx);
    ctx.trace_ctx
        .vable_setfield_descr(vable_ref, last_instr, descr);
}

pub(crate) fn maybe_walker_vable_and_vrefs_before_residual_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    jit_pc: usize,
) {
    record_and_publish_inline_callee_last_instr(ctx, jit_pc);
    record_portal_last_instr_before_residual_call(ctx, jit_pc);
    walker_vable_and_vrefs_before_residual_call(ctx.trace_ctx);
}

/// `MIFrame.make_result_of_lastop` (`pyjitpl.py`).
///
/// `execute_varargs` writes the residual result into the destination
/// register before `handle_possible_exception()`:
///
/// ```text
/// if op is not None:
///     self.make_result_of_lastop(op)
///     # ^^^ this is done before handle_possible_exception() because we
///     # need the box to show up in get_list_of_active_boxes()
/// self.metainterp.handle_possible_exception()
/// ```
///
/// `do_residual_call` does the same for may-force calls:
/// `make_result_of_lastop(resbox)` before `generate_guard(GUARD_NOT_FORCED)`
/// and `handle_possible_exception()`. `generate_guard` captures those
/// guards with `after_residual_call=True`.
pub(crate) fn make_result_of_lastop<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pc: usize,
    dst: usize,
    dst_bank: char,
    result: OpRef,
) -> Result<(), DispatchError> {
    write_residual_call_result_to_dst(ctx, pc, dst, dst_bank, result)
}

/// Write a residual_call's recorded result OpRef into the dst register
/// chosen by `dst_bank`. Centralizes the result writeback so the
/// dispatchers can perform it BEFORE recording the
/// `GUARD_NOT_FORCED` / `GUARD_NO_EXCEPTION` guards, matching
/// `pyjitpl.py _opimpl_residual_call*` ordering: the result
/// must populate `registers_*[dst]` before
/// `handle_possible_exception()` captures the guard's `fail_args`,
/// otherwise a raising call surfaces NONE in the slot the resume
/// snapshot reads.
pub(crate) fn write_residual_call_result_to_dst<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pc: usize,
    dst: usize,
    dst_bank: char,
    result: OpRef,
) -> Result<(), DispatchError> {
    // pyjitpl.py make_result_of_lastop: the bank follows resultbox.type.
    super::ensure_resultbox_type_for_bank(ctx, pc, dst_bank, result)?;
    // concrete_of_opref shadow write: route the shadow write through `concrete_of_opref`
    // so a CallPure* descr whose argboxes are all constant (do_residual_call
    // path that lands a constant result via the executor.execute_varargs
    // stamp) propagates concrete to the dst slot.  Falls back to Null when
    // the result has no recorded concrete (matches the pre-#75.F shape for
    // every recorded call without an executed concrete result).
    let concrete_for_shadow = concrete_from_recorded_opref(ctx, result);
    write_call_result_to_dst_with_concrete(ctx, pc, dst, dst_bank, result, concrete_for_shadow)
}

/// Write a call result whose concrete shadow was carried with the result box.
pub(crate) fn write_call_result_to_dst_with_concrete<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    pc: usize,
    dst: usize,
    dst_bank: char,
    result: OpRef,
    concrete_for_shadow: ConcreteValue,
) -> Result<(), DispatchError> {
    match dst_bank {
        'r' => {
            write_ref_reg(ctx, pc, dst, result, concrete_for_shadow)?;
        }
        'i' => {
            write_int_reg(ctx, pc, dst, result, concrete_for_shadow)?;
        }
        'f' => {
            let len = ctx.registers_f.len();
            let _ = ctx
                .registers_f
                .get(dst)
                .ok_or(DispatchError::RegisterOutOfRange {
                    pc,
                    reg: dst,
                    len,
                    bank: "f",
                })?;
            ctx.registers_f.set(dst, result);
            if let ConcreteValue::Float(value) = concrete_for_shadow {
                ctx.trace_ctx
                    .set_opref_concrete(result, majit_ir::Value::Float(value));
            }
        }
        // Void variants (`pyjitpl.py opimpl_residual_call_*_v`):
        // the operand layout has no `>X` dst byte and no register slot to
        // populate. The cached / recorded OpRef is dropped on the floor
        // upstream too (the `_call*` body discards the call result for
        // void).
        'v' => {}
        _ => unreachable!("dst_bank validated by caller"),
    }
    note_residual_dest_populated(
        ctx,
        dst_bank == 'v' || dest_concrete_is_reconstructable(concrete_for_shadow),
    );
    Ok(())
}

/// `make_result_of_lastop` (`pyjitpl.py`) after `_get_opimpl_method`
/// advanced `MIFrame.pc`. Abort convert (`blackhole.py`
/// `_copy_data_from_miframe`) copies that pc only once dest is populated.
///
/// A route stamps here itself when the rest of its own step can still
/// abort: that abort resumes after the CALL. A step that is over is stamped
/// by [`note_residual_call_finished`].
pub(crate) fn note_residual_dest_populated<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    dest_reconstructable: bool,
) {
    note_residual_dest_populated_in_state(&mut ctx.frame_state.borrow_mut(), dest_reconstructable);
}

pub(crate) fn note_residual_dest_populated_in_state(
    state: &mut WalkFrameStateData,
    dest_reconstructable: bool,
) {
    if state.residual_call_next_pc.is_some() {
        state.residual_dest_written = true;
    }
    // `_copy_data_from_miframe` copies `getref_base()` / `getint()`, which
    // may be NULL: `jit_next` (`runtime_ops.rs`) returns `PY_NULL` for
    // StopIteration, and that dest is populated. `ConcreteValue::Null` is
    // the walker's unknown sentinel, not that executed NULL. Keep
    // `residual_call_pc` only then so the next opcode's missing-value
    // abort re-runs a CALL that did not produce a reconstructable dest.
    if dest_reconstructable {
        state.residual_call_pc = None;
        state.unpopulated_residual_call_pc = None;
    }
}

/// The walk goes on at `next_pc`. If that is the end of the residual CALL in
/// flight, the CALL is finished: its step returned `Continue` there, or the
/// `SubWalkDriver` completed a step that had suspended for a callee.
///
/// `_get_opimpl_method` (`pyjitpl.py`) moved `MIFrame.pc` past the CALL and
/// `make_result_of_lastop` stored the result, so no later abort may resume at
/// the CALL. A descent or an inlined callee writes dest through
/// `write_ref_reg`, so this is the one stamp every route passes. Without it
/// the next opcode's [`clear_residual_pc_advanced`] parks the finished CALL
/// as unpopulated, and a later abort runs it again over operands it has
/// already popped.
///
/// A dest whose value the walk does not know stays parked: an image cannot
/// carry it, so the abort has to run the CALL again.
pub(crate) fn note_residual_call_finished<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    code: &[u8],
    next_pc: usize,
) {
    // `None` for any other op, and after an exception edge
    // ([`discard_residual_pc_advanced`]).
    let Some(call_pc) = ctx.frame_state.borrow().residual_call_pc else {
        return;
    };
    let Some(op) = decode_op_at(code, call_pc).filter(|op| op.next_pc == next_pc) else {
        return;
    };
    let dest_reconstructable = match op.result_argcode() {
        'v' => true,
        bank => {
            dest_concrete_is_reconstructable(register_concrete(ctx, bank, code[next_pc - 1].into()))
        }
    };
    note_residual_dest_populated(ctx, dest_reconstructable);
}

/// The value of a register's box, as `fill_abort_miframe_register_banks`
/// finds it: the register shadow, else the box's own concrete.
fn register_concrete<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    bank: char,
    color: usize,
) -> ConcreteValue {
    let (value, shadow) = match bank {
        'r' => (
            ctx.registers_r.get(color),
            ctx.frame_state
                .borrow()
                .concrete_registers_r
                .get(color)
                .copied(),
        ),
        'i' => (
            ctx.registers_i.get(color),
            ctx.concrete_registers_i.get(color).copied(),
        ),
        'f' => (ctx.registers_f.get(color), None),
        _ => unreachable!("a result register is in the i, r or f bank"),
    };
    let shadow = shadow.unwrap_or(ConcreteValue::Null);
    value.map_or(shadow, |value| {
        super::subreturn_result_concrete(ctx, value, shadow)
    })
}

/// Whether dest holds a value `_copy_data_from_miframe` can copy.
/// `ConcreteValue::Ref` includes executed `PY_NULL` (`jit_next`
/// StopIteration). `ConcreteValue::Null` is "no concrete known".
pub(crate) fn dest_concrete_is_reconstructable(value: ConcreteValue) -> bool {
    !matches!(value, ConcreteValue::Null)
}

/// What [`record_operator_tail_residual`] recorded.
pub(crate) enum OperatorTailResidual {
    /// The tail raised: `GUARD_EXCEPTION` recorded, the frame unwinds.
    Raised((DispatchOutcome, usize)),
    /// The tail returned: the call result, already written to `dst`
    /// and followed by `GUARD_NO_EXCEPTION`.
    Returned(OpRef),
    /// The executor refuses the call up front, so it never ran; the caller latches the tail.
    NotRun,
}

/// Record the tail's helper ([`crate::operator_continuation::OperatorTail::tail_call`])
/// on `(value, receiver)` through [`finish_dispatch_residual_call`]
/// (`pyjitpl.py do_residual_call`), then `GUARD_NOT_FORCED` for a may-force
/// call and `handle_possible_exception`'s `GUARD_EXCEPTION` /
/// `GUARD_NO_EXCEPTION`. Users: `descroperation.py binop_impl` (BinopLast,
/// raises the unsupported-operand TypeError) and `typeobject.py descr_call`
/// (TypeCallNew, runs `__init__`, so its descr has `EffectInfo::MOST_GENERAL`).
pub(crate) fn record_operator_tail_residual<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op: &DecodedOp,
    dst: usize,
    dst_bank: char,
    tail: crate::operator_continuation::OperatorTail,
    value: OpRef,
    receiver: OpRef,
) -> Result<OperatorTailResidual, DispatchError> {
    let call = (
        tail.tail_call().expect("the tail has a helper"),
        tail.effect_info(),
    );
    record_operator_tail_residual_inner(ctx, op, dst, dst_bank, call, &[value, receiver], None)
}

/// The FuncRun level's handler
/// ([`crate::operator_continuation::OperatorTail::except_call`]) on
/// `(w_func, exc)`, for an exception that leaves the binder. The helper always
/// raises, so the call is void and the CALL's destination stays as it is.
pub(crate) fn record_operator_tail_except_residual<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op: &DecodedOp,
    tail: crate::operator_continuation::OperatorTail,
    w_func: OpRef,
    exc: OpRef,
) -> Result<OperatorTailResidual, DispatchError> {
    let call = tail.except_call().expect("the level catches exceptions");
    record_operator_tail_residual_inner(ctx, op, 0, 'v', call, &[w_func, exc], None)
}

/// Returning sibling of [`record_operator_tail_except_residual`]: the
/// handler ([`crate::operator_continuation::OperatorTail::except_call`]) on
/// `(receiver, exc)` writes `dst`. Getattr's helper may return the answer of
/// `__getattr__`. Exception guards resume at the handler's own after-call
/// `-live-`.
pub(crate) fn record_operator_tail_except_residual_r<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op: &DecodedOp,
    dst: usize,
    dst_bank: char,
    tail: crate::operator_continuation::OperatorTail,
    receiver: OpRef,
    exc: OpRef,
    caller: &InlineParentFrame,
) -> Result<OperatorTailResidual, DispatchError> {
    let call = tail.except_call().expect("the level catches exceptions");
    let after_call = Some((tail, caller));
    record_operator_tail_residual_inner(ctx, op, dst, dst_bank, call, &[receiver, exc], after_call)
}

/// One-arg sibling of [`record_operator_tail_residual`]: `bh_len_tail` on the
/// dunder result (`descroperation.py` `len` after `_len`: `index` then
/// `_check_len_result`). Exception guards resume at the tail's after-call
/// `-live-`.
pub(crate) fn record_operator_tail_residual_r<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op: &DecodedOp,
    dst: usize,
    dst_bank: char,
    tail: crate::operator_continuation::OperatorTail,
    value: OpRef,
    caller: &InlineParentFrame,
) -> Result<OperatorTailResidual, DispatchError> {
    let call = (
        tail.tail_call().expect("the tail has a helper"),
        tail.effect_info(),
    );
    let after_call = Some((tail, caller));
    record_operator_tail_residual_inner(ctx, op, dst, dst_bank, call, &[value], after_call)
}

fn record_operator_tail_residual_inner<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op: &DecodedOp,
    dst: usize,
    dst_bank: char,
    (helper, ei): (i64, majit_ir::EffectInfo),
    args: &[OpRef],
    after_call: Option<(
        crate::operator_continuation::OperatorTail,
        &InlineParentFrame,
    )>,
) -> Result<OperatorTailResidual, DispatchError> {
    let _pins: Vec<_> = args
        .iter()
        .filter_map(|&arg| match ctx.trace_ctx.concrete_of_opref(arg) {
            Some(Value::Ref(gc)) if gc != majit_ir::GcRef::NO_CONCRETE => owner_root_if_gc(gc.0),
            _ => None,
        })
        .collect();
    let funcptr = ctx.trace_ctx.const_int(helper);
    let arg_types: Vec<Type> = vec![Type::Ref; args.len()];
    let result_type = if dst_bank == 'v' {
        Type::Void
    } else {
        Type::Ref
    };
    let descr = majit_metainterp::make_call_descr_with_effect(&arg_types, result_type, ei.clone());
    let call_descr = descr
        .as_call_descr()
        .expect("make_call_descr_with_effect returns a CallDescr");
    let mut allboxes = Vec::with_capacity(1 + args.len());
    allboxes.push(funcptr);
    allboxes.extend_from_slice(args);
    let (call_opcode, can_raise, emit_guard_not_forced) =
        select_residual_call_opcode(&ei, dst_bank, "record_operator_tail_residual");
    // A call the executor refuses up front never runs; leave the tail to the
    // caller's latch (`blackhole.py convert_and_run_from_pyjitpl` resumes
    // past `__new__`). Any later error comes after the call ran and
    // propagates.
    if residual_call_refused_up_front(
        ctx,
        call_opcode,
        &allboxes,
        call_descr,
        op.pc,
        op.next_pc,
        (dst_bank != 'v').then_some((dst_bank, dst)),
    )
    .is_some()
    {
        return Ok(OperatorTailResidual::NotRun);
    }
    // `execute_varargs` starts with `metainterp.clear_exception()`. A handler
    // runs with the exception it caught still standing, and
    // `walker_record_guard_exception` would read that one off its box instead
    // of the one the helper raises. `_pins` keeps the caught one alive.
    ctx.clear_last_exc_value();
    // `do_residual_call`: preparation, the concrete call, then
    // `vrefs_after_residual_call`, then `direct_call_may_force`.
    let recorded_residual = finish_dispatch_residual_call(
        ctx,
        op.pc,
        op.next_pc,
        "record_operator_tail_residual",
        call_opcode,
        can_raise,
        emit_guard_not_forced,
        funcptr,
        &allboxes,
        call_descr,
        descr.clone(),
        &ei,
        dst,
        dst_bank,
        args,
        false,
    )?;
    ctx.live_after_jit_pc = op.next_pc;
    if emit_guard_not_forced {
        ctx.trace_ctx.record_guard(OpCode::GuardNotForced, &[]);
        walker_capture_snapshot_for_last_guard(ctx, op.pc)?;
    }
    let after_call_scope = after_call.map(|(tail, caller)| GuardCaptureScope {
        operator_tail_after_call: Some((tail, caller.clone(), recorded_residual.recorded)),
        ..GuardCaptureScope::default()
    });
    if recorded_residual.raised {
        if let Some(scope) = after_call_scope {
            walker_record_guard_exception_scoped(ctx, op.pc, scope)?;
        } else {
            walker_record_guard_exception(ctx, op.pc)?;
        }
        let exc = ctx
            .last_exc_value()
            .expect("resid_raised implies last_exc_value seeded by the Err branch");
        let exc_concrete = ctx.last_exc_value_concrete();
        return Ok(OperatorTailResidual::Raised((
            DispatchOutcome::SubRaise { exc, exc_concrete },
            op.next_pc,
        )));
    }
    if recorded_residual.can_raise {
        ctx.trace_ctx.record_guard(OpCode::GuardNoException, &[]);
        walker_capture_snapshot_for_last_guard_scoped(
            ctx,
            op.pc,
            after_call_scope.unwrap_or(GuardCaptureScope {
                residual_call_catch_resume: true,
                ..GuardCaptureScope::default()
            }),
        )?;
    }
    Ok(OperatorTailResidual::Returned(recorded_residual.recorded))
}

pub(crate) fn residual_call_helper_kind_in_body(
    body_code: &[u8],
    d: &DecodedOp,
    callee_descr_refs: &[DescrRef],
) -> Option<majit_ir::RuntimeHelperKind> {
    let descr_index = residual_call_descr_index_in_body(body_code, d)?;
    callee_descr_refs
        .get(descr_index)
        .and_then(|descr| descr.as_call_descr())
        .map(|cd| cd.get_extra_info().runtime_helper)
}

/// Return the per-function descriptor-pool index carried by a residual call
/// in a callee jitcode body.  The layouts mirror the residual dispatchers:
/// the descriptor follows the one or two variable-length argument lists.
pub(crate) fn residual_call_descr_index_in_body(body_code: &[u8], d: &DecodedOp) -> Option<usize> {
    let descr_offset = match d.key {
        "residual_call_r_r/iRd>r" | "residual_call_r_i/iRd>i" | "residual_call_r_v/iRd" => {
            let r_len_pc = d.pc + 2;
            let r_len = *body_code.get(r_len_pc)? as usize;
            1 + 1 + r_len
        }
        "residual_call_ir_r/iIRd>r" | "residual_call_ir_i/iIRd>i" | "residual_call_ir_v/iIRd" => {
            let i_len_pc = d.pc + 2;
            let i_width = 1 + *body_code.get(i_len_pc)? as usize;
            let r_len_pc = d.pc + 1 + 1 + i_width;
            let r_width = 1 + *body_code.get(r_len_pc)? as usize;
            1 + i_width + r_width
        }
        _ => return None,
    };
    Some(decode_descr_index(body_code, d, descr_offset))
}

/// Whether this residual is the binding store immediately following the live
/// in-flight `FOR_ITER`.  Both effect accounting and namespace rollback must
/// use this one predicate so their loop-variable classifications cannot drift.
fn is_loop_var_binding_store<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    helper: majit_ir::RuntimeHelperKind,
    op_pc: usize,
) -> bool {
    matches!(
        helper,
        majit_ir::RuntimeHelperKind::StoreName | majit_ir::RuntimeHelperKind::StoreGlobal
    ) && fbw_foriter_inflight_top_body_pc().is_some_and(|body_pc| {
        walk_executing_py_pc(ctx, op_pc).is_some_and(|py| body_pc == py as usize)
    })
}

/// Journal the namespace binding a `STORE_NAME` / `STORE_GLOBAL` /
/// `DELETE_NAME` / `DELETE_GLOBAL` residual is about to overwrite, so a walk
/// that does not commit can put it back before the replay re-runs the region
/// (`FBW_NAMESPACE_STORE_JOURNAL`).  Without it the replay reads the walk's own
/// bindings for every statement ahead of the store.
///
/// The namespace is the one the opcode family writes: `*_NAME` binds the
/// frame's `w_locals`, `*_GLOBAL` its `w_globals`.  Only a real dict is
/// journaled — an `exec(src, mapping)` namespace takes its write through the
/// mapping protocol, which a `setitem`/`delitem` undo would not reverse
/// faithfully — and only for the authoritative executor, the walk whose
/// concrete writes are the ones that land.
fn journal_walker_namespace_write<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    helper: majit_ir::RuntimeHelperKind,
    r_args: &[OpRef],
    op_pc: usize,
) -> Option<()> {
    use majit_ir::RuntimeHelperKind as K;
    if !ctx.is_authoritative_executor {
        return None;
    }
    // `dict[str] = value` that `try_walker_orthodox_store_subscr` declined
    // (exact list + int index only).  The generic residual still writes the
    // live dict.  Snapshot the displaced item on the namespace journal so a
    // non-commit epilogue puts it back and the entry replay applies the store
    // once.  A dict or str subclass may override `__setitem__`, so only the
    // exact builtin pair is reversible through `w_dict_setitem_wtf8_no_proxy`.
    if helper == K::StoreSubscr {
        return journal_walker_dict_store_subscr(ctx, r_args);
    }
    let binds_name = matches!(helper, K::StoreName | K::DeleteName);
    if !binds_name && !matches!(helper, K::StoreGlobal | K::DeleteGlobal) {
        return None;
    }
    let (&frame_opref, &name_opref) = (r_args.first()?, r_args.get(1)?);
    let (
        Some(majit_ir::Value::Ref(majit_ir::GcRef(frame_ptr))),
        Some(majit_ir::Value::Ref(majit_ir::GcRef(w_name_ptr))),
    ) = (
        ctx.trace_ctx.box_value(frame_opref),
        ctx.trace_ctx.box_value(name_opref),
    )
    else {
        return None;
    };
    if frame_ptr == 0 || w_name_ptr == 0 {
        return None;
    }
    let frame = unsafe { &*(frame_ptr as *const pyre_interpreter::pyframe::PyFrame) };
    let namespace = if binds_name {
        frame.get_w_locals()
    } else {
        frame.get_w_globals()
    };
    if namespace.is_null() {
        return None;
    }
    // SAFETY: `namespace` is a live namespace object the frame holds.
    if !unsafe {
        pyre_object::is_module_dict(namespace)
            || pyre_object::py_type_check(namespace, &pyre_object::DICT_TYPE)
    } {
        return None;
    }
    let name = w_name_ptr as pyre_object::PyObjectRef;
    // SAFETY: a namespace opcode's name operand is the code object's interned
    // `co_names` string, and the dict was just type-checked.
    let displaced =
        unsafe { pyre_object::w_dict_lookup(namespace, name) }.unwrap_or(std::ptr::null_mut());
    // The loop-variable binding store is the op at the in-flight FOR_ITER's
    // `body_pc`, recognised the way the R1 in-flight accounting recognises it.
    // An in-flight delivery re-runs the body from that pc, so this one binding
    // is re-applied by the delivery itself and its rollback closes no road.
    let loop_var = is_loop_var_binding_store(ctx, helper, op_pc);
    fbw_namespace_store_journal_push(namespace, name, displaced, loop_var, None);
    Some(())
}

/// Journal an exact-dict `STORE_SUBSCR` whose key is an exact `str`.
///
/// Rollback restores through [`fbw_namespace_store_journal_rollback`], which
/// reads the key with `w_str_get_wtf8`.  A missing item is stored as null so
/// the rollback deletes the binding the residual is about to create.
///
/// The snapshot lookup must not run a stored key's Python `__eq__`.
/// `ObjectDictStrategy` does, and the residual store plus a rollback would
/// then run it again.  Only an empty dict, a `UnicodeDictStrategy` dict, or a
/// module dict still on `ModuleDictStrategy` is snapshotted.  Rollback
/// restores that entry only while it is still the object this walk stored.
fn journal_walker_dict_store_subscr<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    r_args: &[OpRef],
) -> Option<()> {
    let (&dict_op, &key_op) = (r_args.first()?, r_args.get(1)?);
    let (
        Some(majit_ir::Value::Ref(majit_ir::GcRef(dict_ptr))),
        Some(majit_ir::Value::Ref(majit_ir::GcRef(key_ptr))),
    ) = (
        ctx.trace_ctx.box_value(dict_op),
        ctx.trace_ctx.box_value(key_op),
    )
    else {
        return None;
    };
    if dict_ptr == 0 || key_ptr == 0 {
        return None;
    }
    let dict = dict_ptr as pyre_object::PyObjectRef;
    let key = key_ptr as pyre_object::PyObjectRef;
    // SAFETY: both addresses are live trace-box references.
    let reversible = unsafe {
        (pyre_object::is_exact_type(dict, &pyre_object::DICT_TYPE)
            || pyre_object::is_module_dict(dict))
            && pyre_object::is_exact_type(key, &pyre_object::STR_TYPE)
    };
    if !reversible {
        return None;
    }
    let displaced = unsafe {
        if pyre_object::is_module_dict(dict) {
            if pyre_object::w_module_dict_is_object_strategy(dict) {
                return None;
            }
            let key_text = pyre_object::unicodeobject::w_str_get_value_opt(key)?;
            pyre_object::w_module_dict_getitem_str(
                dict,
                pyre_object::unicodeobject::prebuilt_str_storage(key_text),
            )
            .unwrap_or(std::ptr::null_mut())
        } else if pyre_object::w_dict_is_empty_strategy(dict) {
            std::ptr::null_mut()
        } else {
            pyre_object::w_dict_lookup_str_keyed(dict, key, std::ptr::null_mut())?
        }
    };
    let &value_op = r_args.get(2)?;
    let Some(majit_ir::Value::Ref(majit_ir::GcRef(value_ptr))) = ctx.trace_ctx.box_value(value_op)
    else {
        return None;
    };
    if value_ptr == 0 {
        return None;
    }
    fbw_namespace_store_journal_push(
        dict,
        key,
        displaced,
        false,
        Some(value_ptr as pyre_object::PyObjectRef),
    );
    Some(())
}

/// Mirror `opimpl_jit_force_quasi_immutable` for a module namespace's
/// `version?` before an opaque namespace-write residual.
///
/// The walker cannot see the qmut operation inside that residual, so it checks
/// both the installed watcher and the side-effect-free
/// [`pyre_object::celldict::store_would_bump_version`] predicate here.  It
/// forces the watcher and aborts before executing the residual; forward resume
/// then performs the namespace write exactly once.  No `GUARD_ISNULL` is needed
/// because the residual itself calls `notify_version_watchers`.
fn try_walker_force_quasi_immut_namespace_write<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    helper: majit_ir::RuntimeHelperKind,
    r_args: &[OpRef],
) -> Option<()> {
    use majit_ir::RuntimeHelperKind as K;
    let is_store = matches!(helper, K::StoreName | K::StoreGlobal);
    if !is_store && !matches!(helper, K::DeleteName | K::DeleteGlobal) {
        return None;
    }
    let (&frame_opref, &name_opref) = (r_args.first()?, r_args.get(1)?);
    let (
        Some(majit_ir::Value::Ref(majit_ir::GcRef(frame_ptr))),
        Some(majit_ir::Value::Ref(majit_ir::GcRef(w_name_ptr))),
    ) = (
        ctx.trace_ctx.box_value(frame_opref),
        ctx.trace_ctx.box_value(name_opref),
    )
    else {
        return None;
    };
    if frame_ptr == 0 || w_name_ptr == 0 {
        return None;
    }
    let frame = unsafe { &*(frame_ptr as *const pyre_interpreter::pyframe::PyFrame) };
    // A `*_NAME` opcode writes `getorcreatedebug().w_locals`, a `*_GLOBAL` one
    // writes `w_globals`.  Module-level code aliases the two; a class body's
    // locals are the `newdict(module=True)` namespace `build_class` bound, and
    // `celldict.py setitem_str` reaches `version?` through either of them.
    let w_ns = if matches!(helper, K::StoreName | K::DeleteName) {
        frame.get_w_locals()
    } else {
        frame.get_w_globals()
    };
    if w_ns.is_null() {
        return None;
    }
    // A plain `W_DictObject` for globals (`exec(src, {})`,
    // `FunctionType(code, {})`) has no `version?` field at all, so
    // `hook_setfield` (rclass.py) emits no `jit_force_quasi_immutable`
    // for its write and there is nothing to abandon the trace for.
    let strategy = unsafe { pyre_object::dictmultiobject::w_module_dict_strategy_or_null(w_ns) };
    // `mutatebox.nonnull()` — nothing is watching, so there is nothing to
    // abandon the trace for. The write still runs its own invalidation.
    if !unsafe {
        pyre_object::dictmultiobject::module_dict_strategy_version_qmut_installed(strategy)
    } {
        return None;
    }
    let Some(name) = (unsafe {
        pyre_object::unicodeobject::w_str_get_value_opt(w_name_ptr as pyre_object::PyObjectRef)
    }) else {
        return None;
    };
    let slot = crate::state::module_dict_cell_slot_direct(w_ns, name);
    let bumps = if is_store {
        let &value_opref = r_args.get(2)?;
        let Some(majit_ir::Value::Ref(majit_ir::GcRef(value_ptr))) =
            ctx.trace_ctx.box_value(value_opref)
        else {
            return None;
        };
        if value_ptr == 0 {
            return None;
        }
        let cell = slot.and_then(|s| crate::state::module_dict_cell_value_direct(w_ns, s));
        unsafe {
            pyre_object::celldict::store_would_bump_version(
                cell,
                value_ptr as pyre_object::PyObjectRef,
            )
        }
    } else {
        // `celldict.py delitem` reaches `mutated()` only after a
        // successful removal — `delitem_str` returns early on a missing key.
        slot.is_some()
    };
    if !bumps {
        return None;
    }
    // Match `do_force_quasi_immutable`: invalidate before raising.  Invalidation
    // removes the installed watcher, so the resumed residual cannot force it
    // a second time.
    unsafe { pyre_object::dictmultiobject::module_dict_strategy_force_version_qmut(strategy) };
    Some(())
}

pub(crate) fn walker_pin_plain_ever_mutated<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    plain: *const pyre_interpreter::objspace::std::mapdict::PlainAttribute,
) -> Result<(), DispatchError> {
    if plain.is_null() {
        return Ok(());
    }
    super::walker_pin_mapdict_quasi_field(
        ctx,
        op_pc,
        plain as i64,
        crate::descr::plain_attribute_ever_mutated_descr(),
    )
}

/// Mirror `opimpl_jit_force_quasi_immutable` for mapdict writes hidden inside
/// residuals.  Record the target before testing it because
/// `opimpl_record_quasiimmut_field` creates the watcher.  No `GUARD_ISNULL` is
/// needed: these writes remain residual and perform their own invalidation.
fn try_walker_force_quasi_immut_mapdict_write<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    helper: majit_ir::RuntimeHelperKind,
    i_args: &[OpRef],
    r_args: &[OpRef],
) -> Option<()> {
    use majit_ir::RuntimeHelperKind as K;
    let is_store = matches!(helper, K::StoreAttr);
    if !is_store && !matches!(helper, K::DeleteAttr) {
        return None;
    }
    // This helper only raises where the root flush can adopt its operand stack.
    // Otherwise the optimizer's `is_still_valid_for` check discards a loop
    // whose recorded qmut value changed. `opimpl_jit_force_quasi_immutable`
    // has no operand-stack condition; `inline_subwalk` / `is_bridge_trace`
    // stay because flush adoption is a root-walk property.
    if ctx.fbw_mode.inline_subwalk || ctx.trace_ctx.is_bridge_trace {
        return None;
    }

    let &obj_opref = r_args.first()?;
    let &code_opref = r_args.get(if is_store { 2 } else { 1 })?;
    let &name_opref = i_args.first()?;
    let (
        Some(majit_ir::Value::Ref(majit_ir::GcRef(w_obj_ptr))),
        Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
        Some(majit_ir::Value::Int(name_idx)),
    ) = (
        ctx.trace_ctx.box_value(obj_opref),
        ctx.trace_ctx.box_value(code_opref),
        ctx.trace_ctx.box_value(name_opref),
    )
    else {
        return None;
    };
    if w_obj_ptr == 0 || w_code_ptr == 0 {
        return None;
    }
    let code = unsafe {
        let code_ptr = pyre_interpreter::w_code_get_ptr(w_code_ptr as pyre_object::PyObjectRef);
        if code_ptr.is_null() {
            return None;
        }
        &*code_ptr
    };
    let name = pyre_interpreter::pyframe::load_name_from_code(code, name_idx as usize)?;
    // `descr_set__name__` stores `name?`. The residual setattr hides
    // `rclass.py hook_setfield`, so the walker asks `mutatebox.nonnull()`
    // here, the way mapdict writes name `setattr_would_force_quasi_immut`.
    if is_store && name == "__name__" {
        let &value_opref = r_args.get(1)?;
        let Some(majit_ir::Value::Ref(majit_ir::GcRef(w_value_ptr))) =
            ctx.trace_ctx.box_value(value_opref)
        else {
            return None;
        };
        if w_value_ptr == 0 {
            return None;
        }
        let w_obj = w_obj_ptr as pyre_object::PyObjectRef;
        let w_value = w_value_ptr as pyre_object::PyObjectRef;
        if unsafe { pyre_object::typeobject::is_type(w_obj) } {
            if unsafe { pyre_interpreter::type_set_name_would_store(w_obj, w_value) }
                && unsafe { pyre_object::typeobject::w_type_w_name_qmut_installed(w_obj) }
            {
                unsafe { pyre_object::typeobject::w_type_force_w_name_qmut(w_obj) };
                return Some(());
            }
            return None;
        }
    }
    let (attrkind, is_slot) = unsafe {
        pyre_interpreter::objspace::std::mapdict::classify_mapdict_write_attr(
            w_obj_ptr as pyre_object::PyObjectRef,
            name,
        )
    }?;
    if attrkind == pyre_interpreter::objspace::std::mapdict::INVALID {
        return None;
    }
    let attrname = rustpython_wtf8::Wtf8::new(if is_slot { "slot" } else { name });
    let target = if is_store {
        let &value_opref = r_args.get(1)?;
        let Some(majit_ir::Value::Ref(majit_ir::GcRef(w_value_ptr))) =
            ctx.trace_ctx.box_value(value_opref)
        else {
            return None;
        };
        if w_value_ptr == 0 {
            return None;
        }
        unsafe {
            pyre_interpreter::objspace::std::mapdict::setattr_would_force_quasi_immut(
                w_obj_ptr as pyre_object::PyObjectRef,
                attrname,
                attrkind,
                w_value_ptr as pyre_object::PyObjectRef,
            )
        }
    } else {
        unsafe {
            pyre_interpreter::objspace::std::mapdict::delattr_would_force_quasi_immut(
                w_obj_ptr as pyre_object::PyObjectRef,
                attrname,
                attrkind,
            )
        }
    }?;

    use pyre_interpreter::objspace::std::mapdict::MapdictQmutTarget as T;
    // `op_pc` is the walker's jit pc — the resume coordinate
    // `walker_capture_snapshot_for_last_guard` stamps on the drained
    // `GUARD_NOT_INVALIDATED`, the same one every other fold guard uses. It is
    // not the Python pc the operand-stack latch below carries.
    // Intern the mapdict owner before `record_quasiimmut_field` (`history.py`
    // `ConstPtr`; `rewrite.py` `_gcref_index`). Same intern-then-reload as
    // `intern_apparent_super_class` / `live_apparent_super_class`.
    let interned = match target {
        T::PlainEverMutated(plain) => ctx.trace_ctx.const_ref(plain as i64),
        T::TerminatorAllowUnboxing(term) => ctx.trace_ctx.const_ref(term as i64),
        T::HolderTyp(holder) => ctx.trace_ctx.const_ref(holder as i64),
        T::HolderAttr(holder) => ctx.trace_ctx.const_ref(holder as i64),
    };
    match target {
        T::PlainEverMutated(plain) => walker_pin_plain_ever_mutated(ctx, op_pc, plain).ok()?,
        T::TerminatorAllowUnboxing(term) => {
            crate::jitcode_dispatch::walker_pin_terminator_allow_unboxing(ctx, op_pc, term).ok()?
        }
        T::HolderTyp(holder) => {
            crate::jitcode_dispatch::walker_pin_holder_typ(ctx, op_pc, holder).ok()?
        }
        T::HolderAttr(holder) => {
            crate::jitcode_dispatch::walker_pin_holder_attr(ctx, op_pc, holder).ok()?
        }
    }
    let live = live_box_ref(
        ctx,
        interned,
        match target {
            T::PlainEverMutated(plain) => plain as pyre_object::PyObjectRef,
            T::TerminatorAllowUnboxing(term) => term as pyre_object::PyObjectRef,
            T::HolderTyp(holder) => holder as pyre_object::PyObjectRef,
            T::HolderAttr(holder) => holder as pyre_object::PyObjectRef,
        },
    );
    let target = match target {
        T::PlainEverMutated(_) => T::PlainEverMutated(
            live as *const pyre_interpreter::objspace::std::mapdict::PlainAttribute,
        ),
        T::TerminatorAllowUnboxing(_) => T::TerminatorAllowUnboxing(
            live as *const pyre_interpreter::objspace::std::mapdict::Terminator,
        ),
        T::HolderTyp(_) => T::HolderTyp(
            live as *const pyre_interpreter::objspace::std::mapdict::CachedAttributeHolder,
        ),
        T::HolderAttr(_) => T::HolderAttr(
            live as *const pyre_interpreter::objspace::std::mapdict::CachedAttributeHolder,
        ),
    };
    let installed = unsafe {
        match target {
            T::PlainEverMutated(plain) => pyre_interpreter::objspace::std::mapdict::plain_attribute_ever_mutated_qmut_installed(plain),
            T::TerminatorAllowUnboxing(term) => pyre_interpreter::objspace::std::mapdict::terminator_allow_unboxing_qmut_installed(term),
            T::HolderTyp(holder) => pyre_interpreter::objspace::std::mapdict::holder_typ_qmut_installed(holder),
            T::HolderAttr(holder) => pyre_interpreter::objspace::std::mapdict::holder_attr_qmut_installed(holder),
        }
    };
    if !installed {
        return None;
    }
    unsafe {
        match target {
            T::PlainEverMutated(plain) => {
                pyre_interpreter::objspace::std::mapdict::plain_attribute_force_ever_mutated_qmut(
                    plain,
                )
            }
            T::TerminatorAllowUnboxing(term) => {
                pyre_interpreter::objspace::std::mapdict::terminator_force_allow_unboxing_qmut(term)
            }
            T::HolderTyp(holder) => {
                pyre_interpreter::objspace::std::mapdict::holder_force_typ_qmut(holder)
            }
            T::HolderAttr(holder) => {
                pyre_interpreter::objspace::std::mapdict::holder_force_attr_qmut(holder)
            }
        }
    }
    Some(())
}

/// The `RuntimeHelperKind` a residual's fold ladder may recognise, which is
/// its own except while a profile function is installed.
///
/// A profiled frame owes `c_call` / `c_return` around every builtin call its
/// bytecode makes — `baseobjspace.py call_valuestack`, `pyopcode.py`
/// CALL_FUNCTION_KW / CALL_FUNCTION_EX and `callmethod.py CALL_METHOD_KW` hand
/// `call_args_and_c_profile` the executing frame.  Upstream's compiled loop
/// carries that reporting because its tracer traced THROUGH `call_args`, and
/// its own `test_cprofile_builtin` unpacks exactly ONE loop out of a profiled
/// `lst.append` / `lst.pop` pair: the answer there is to record the reporting,
/// never to decline the trace.
///
/// The residual helpers take that same diversion
/// (`call_jit.rs residual_call_c_profile_frame`), so the reporting rides in the
/// trace as a `CALL_MAY_FORCE` to a helper that runs it — for exactly the three
/// call helpers, which are the whole population that owes an event.  Every
/// other kind reaching a residual dispatcher erases an operator dispatch, which
/// reports nothing on cpython, pypy3 or pyre alike.
///
/// What the walker owes in return is to leave those three ALONE.  A fold, a
/// descent into the builtin's own jitcode, or a `CALL_ASSEMBLER` replaces the
/// residual with something that reaches no call door, and none of them can
/// report: measured 2026-08-26, admitting a profiled trace while the folds
/// stayed live stopped `len`'s `c_call` at the entry threshold, 1041, however
/// long the tail.  Answering `None` is how they are left alone — no fold arm
/// tests for it, so each declines exactly as it does for a shape it cannot
/// handle, and the uniform decline path is the generic residual.
///
/// The two doors into a PYTHON callee owe `call` / `return` from `pyframe.py
/// execute_frame` rather than `c_call`, and are closed for a trace function and
/// a profiler alike by [`super::ec_hook_installed`].
fn walker_foldable_runtime_helper<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    ei: &majit_ir::EffectInfo,
) -> majit_ir::RuntimeHelperKind {
    let owes_c_call_events = matches!(
        ei.runtime_helper,
        majit_ir::RuntimeHelperKind::CallFn
            | majit_ir::RuntimeHelperKind::CallKw
            | majit_ir::RuntimeHelperKind::CallFunctionEx
    );
    if owes_c_call_events && live_frame_is_being_profiled(ctx) {
        majit_ir::RuntimeHelperKind::None
    } else {
        ei.runtime_helper
    }
}

/// `residual_call` shape `iRd>X` dispatcher. Reads `funcptr (i)`,
/// R-list args, and `descr`, runs `_build_allboxes` to produce the
/// callee's ABI-ordered arglist, classifies the call by `EffectInfo`
/// via [`select_residual_call_opcode`]. `Call*` / `CallPure*` /
/// `CallLoopinvariant*` execute first and record in the hook
/// (`execute_varargs` → `execute_and_record_varargs`).
/// `CallMayForce*` is recorded after the call (`do_residual_call` /
/// `direct_call_may_force`), once `vrefs_after_residual_call` has run.
/// Emits `GUARD_NOT_FORCED` on the forces branch, emits
/// `GUARD_NO_EXCEPTION` if the classification says `can_raise`, and
/// writes the recorded result OpRef into the dst register chosen by
/// `dst_bank`.
///
/// RPython parity: `pyjitpl.py _opimpl_residual_call1` →
/// `do_residual_or_indirect_call` → `do_residual_call`
/// (pyjitpl.py). `pyjitpl.py opimpl_residual_call_r_i =
/// _opimpl_residual_call1` and `:1347 opimpl_residual_call_r_r =
/// _opimpl_residual_call1` confirm both kind variants share the
/// `_call1` body. The `_X` suffix is the *call's return kind* — mapping
/// comes from `do_residual_call`'s `descr.get_normalized_result_type()`
/// dispatch (pyjitpl.py) and `select_residual_call_opcode`'s
/// kind-keyed opcode tables.
///
/// `dst_bank` selects where the call's result lands:
/// * `'r'`: caller's `registers_r[dst]` — Ref-typed `Call*` family
///   (`_r_r/iRd>r`, `pyjitpl.py opimpl_residual_call_r_r`).
/// * `'i'`: caller's `registers_i[dst]` — Int-typed `Call*` family
///   (`_r_i/iRd>i`, `pyjitpl.py opimpl_residual_call_r_i`).
/// * `'v'`: void return — operand layout drops the trailing `>X` byte and
///   the writeback no-ops (`_r_v/iRd`, `pyjitpl.py
///   opimpl_residual_call_r_v`, `blackhole.py bhimpl_residual_call_r_v`).
/// (`'f'` is intentionally absent: RPython does not exec-generate
/// `opimpl_residual_call_r_f`. The only float-result residual_call
/// shape is `_irf_f/iIRFd>f`, dispatched by
/// [`dispatch_residual_call_iIRFd_kind`].)
///
/// TODO: walker selects the IR opcode by EffectInfo
/// branch (`CallMayForce*` for forces, `CallLoopinvariant*` for
/// loop-invariant, `CallPure*` for elidable, otherwise `Call*`) via
/// [`select_residual_call_opcode`]. Three sub-cases route through
/// dedicated helpers before the selector:
///   - **libffi** ([`direct_libffi_call`], `pyjitpl.py`) — checked ahead
///     of release-gil when `ei.oopspecindex` is
///     `OopSpecIndex::LibffiCall`, parses the `CIF_DESCRIPTION_P` the
///     call's second argument points at, records one `GETARRAYITEM_RAW`
///     per argument slot and then the `CALL_RELEASE_GIL_*`.  An
///     unsupported argument or result kind declines to the same
///     `resbox is None` fallthrough the two helpers below take.
///   - **release-gil** ([`direct_call_release_gil`], `pyjitpl.py-
///     3681`) — early-return when `ei.is_call_release_gil()`,
///     reshapes the arglist to `[savebox, funcbox] + argboxes[1:]`
///     and records `CALL_RELEASE_GIL_*` instead of `CALL_MAY_FORCE_*`.
///   - **loop-invariant heapcache** ([`loopinvariant_lookup`] /
///     [`loopinvariant_now_known`], `pyjitpl.py`) —
///     short-circuits the record on a heapcache hit and populates
///     the cache after a fresh record.
///
/// Emits `GUARD_NOT_FORCED` on the forces path plus
/// `GUARD_NO_EXCEPTION` whenever `check_can_raise(False)` is true,
/// matching `pyjitpl.py`. After every recorded call op — for
/// `CallMayForce*` that record is `direct_call_may_force`, after the
/// call returns — invalidates the heapcache via
/// `heap_cache.invalidate_caches_varargs(call_opcode, ei, allboxes)`
/// matching `pyjitpl.py _record_helper_varargs` parity (forces
/// branch's `pyjitpl.py` redundantly invalidates with
/// `CALL_MAY_FORCE_*`, equivalent because `select_residual_call_opcode`
/// returns `CallMayForce*` for the forces classification).  Release-gil
/// helper invalidates with `CALL_MAY_FORCE_*` matching
/// `pyjitpl.py`'s `opnum1`. The pre-call vable IR bookkeeping
/// (`pyjitpl.py vable_and_vrefs_before_residual_call`, IR-only
/// portion: FORCE_TOKEN + SETFIELD_GC) is wired via
/// [`maybe_walker_vable_and_vrefs_before_residual_call`].  The
/// after-call helpers (`pyjitpl.py
/// vrefs_after_residual_call` / `vable_after_residual_call`) and the
/// runtime heap mutations on `tracing_before_residual_call` run in the
/// residual-call execution path — see
/// [`walker_vable_and_vrefs_before_residual_call`] for the IR-vs-heap
/// split rationale.  The `OS_NOT_IN_TRACE` check fires up front via
/// [`do_not_in_trace_call_result`] — fail-loud guard against future
/// silent TODOs once the `majit-translate` analyzer trio
/// populates `oopspecindex`.
///
/// `OS_JIT_FORCE_VIRTUAL` is [`walker_do_jit_force_virtual`]
/// (`pyjitpl.py _do_jit_force_virtual`). `force_vref` carries
/// `#[oopspec("jit.force_virtual(inst)")]`; a missing concrete for the
/// `PTR_EQ` still fail-louds. Optimizer pass
/// `OptVirtualize::optimize_jit_force_virtual` (`virtualize.rs`) folds
/// the residual after a known-nonstandard fall-through when the box is
/// a trace Virtual.
///
/// Still missing relative to upstream `do_residual_call`:
///   - `vrefs_before_residual_call` / `vrefs_after_residual_call` ARE called
///     by the walker, under the `is_may_force` gate that mirrors
///     `do_residual_call`'s `assembler_call or effectinfo.check_forces_...`
///     (`pyjitpl.py`). Their loops are NOT empty: [`walker_ec_enter`]
///     takes a vref of every seeded callee frame via
///     `TraceCtx::opimpl_virtual_ref` — `ExecutionContext.enter`'s vref — and
///     pairs it with `opimpl_virtual_ref_finish` when the frame leaves, so
///     `virtualref_boxes` carries real entries whenever an inlined callee is
///     live across a may-force call. Measured over 431 synth + 93 parity
///     fixtures via the `[vref-bracket] pairs=` report: 5487 bracket entries,
///     686 of them (12.5%) with at least one pair, 66 of the 316 emitting
///     fixtures reaching a nonzero count, maximum 7 pairs. Vable forces are
///     detected separately, by the residual-call execution path's heap-token
///     bracket.
///   - `direct_assembler_call` (`pyjitpl.py`) + KEEPALIVE
///     (`pyjitpl.py`) — only fire when `assembler_call=True`
///     in `do_residual_call`. Walker's residual_call dispatchers are
///     never called with `assembler_call=True`; the parallel
///     `inline_call_*/dR>X` family routes through
///     [`dispatch_inline_call_dr_kind`] instead. Adding the path would
///     require the codewriter to emit a new `assembler_call` shape, not
///     a walker-side change.
///   - Per-PC liveness narrowing for the snapshot that
///     `walker_capture_snapshot_for_last_guard` attaches
///     (`pyjitpl.py _get_list_of_active_boxes`). Walker's
///     helper today snapshots every non-`OpRef::NONE` register across
///     all three banks; RPython narrows the box list via
///     `jitcode.get_live_vars_info(pc, op_live)` so dead registers are
///     pruned before the snapshot.  The walker has no `op_live` byte
///     reader plumbed through `SubJitCodeBody` yet — follow-up
///     once the codewriter exposes the per-PC liveness table on the
///     callee body slice.  Over-capture is correctness-preserving:
///     `store_final_boxes_in_guard` filters dead boxes from the
///     snapshot via the optimizer's liveness pass.
fn try_walker_lower_getexecutioncontext<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    funcptr: OpRef,
    r_args: &[OpRef],
    dst_bank: char,
    dst: usize,
) -> Result<Option<()>, DispatchError> {
    if dst_bank != 'r' || !r_args.is_empty() {
        return Ok(None);
    }
    let Some(majit_ir::Value::Int(funcaddr)) = ctx.trace_ctx.box_value(funcptr) else {
        return Ok(None);
    };
    if funcaddr != *TAKE_LAST_EXEC_CTX_FNADDR {
        return Ok(None);
    }

    // `ObjSpace.getexecutioncontext` returns `threadlocals.get_ec()` in the
    // translated arm (`pypy/interpreter/baseobjspace.py`). Inside the portal
    // that object is already the second red (`interp_jit.py
    // PyPyJitDriver.reds = ['frame', 'ec']`), so the meta-trace carries the
    // red itself; it does not retain a TLS call before every EC field access.
    //
    // Charon cannot extract Rust's `thread_local!` body, which leaves
    // `take_last_exec_ctx` as a residual leaf inside otherwise translated
    // helpers such as `get_sys_exception`. Connect that leaf to the same live
    // red here. Do not fold to the recording pointer: a compiled loop may run
    // on another OS thread, and the red is what gives that entry its own EC.
    let Some(ec) = walker_ensure_execution_context(ctx) else {
        return Ok(None);
    };
    let concrete_ec = pyre_interpreter::call::getexecutioncontext();
    if concrete_ec.is_null() {
        return Ok(None);
    }
    write_call_result_to_dst_with_concrete(
        ctx,
        op_pc,
        dst,
        'r',
        ec,
        ConcreteValue::Ref(concrete_ec as usize as pyre_object::PyObjectRef),
    )?;
    Ok(Some(()))
}

/// Seed one register bank's concrete shadows from the live boxes.
///
/// `MIFrame.setup_call` (`pyjitpl.py`) copies each `argbox` into the
/// matching bank; a Const box keeps its recording-time value, which the
/// callee body then folds. A jitcode Ref register holds any GCREF, so
/// every Ref-bank word stays `ConcreteValue::Ref` — `from_pyobj` would
/// probe a non-PyObject address (`is_bool` / `is_trace_plain_int` /
/// `is_trace_plain_float`) and unbox a live PyObject that the callee
/// still expects as a Ref.
pub(crate) fn residual_arg_concretes<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    args: &[OpRef],
) -> Vec<ConcreteValue> {
    args.iter()
        .map(|&b| opref_concrete(ctx.trace_ctx.box_value(b)))
        .collect()
}

/// `pyjitpl.py` `MIFrame.do_residual_or_indirect_call` ICT half:
/// Const `funcbox` → `bytecode_for_address` → `perform_call`.
///
/// The residual opcode's int/ref/float lists are the `argboxes` that
/// `setup_call` splits by type into the callee banks. A miss, a symbolic
/// hash, a recursive helper, or an un-lowered callee body with nothing
/// applied falls through to `do_residual_call`.
///
/// `policy.py _reject_function` keeps `_elidable_function_` graphs out of
/// `indirectcalltargets`, and `call.py getcalldescr` forbids them in an
/// indirect-call family, so upstream never `perform_call`s an elidable.
/// A pyre fnaddr collision that still maps one onto a jitcode must
/// residualize as `CALL_PURE_*` (`do_residual_call` `check_is_elidable`).
fn try_do_residual_or_indirect_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    next_pc: usize,
    funcptr: OpRef,
    i_args: &[OpRef],
    r_args: &[OpRef],
    f_args: &[OpRef],
    dst: usize,
    dst_bank: char,
    ei: &majit_ir::EffectInfo,
) -> Result<Option<(DispatchOutcome, usize)>, DispatchError> {
    // `MIFrame.do_residual_or_indirect_call`: Const funcbox +
    // `bytecode_for_address` hit => `perform_call`. Remaining
    // `Ok(None)` arms are capability/structural, not a target filter.
    if !ctx.is_authoritative_executor || !funcptr.is_constant() {
        // Tracing only: this method lives on `MIFrame`. The blackhole
        // interpreter (`BlackholeInterpreter`) residualizes.
        return Ok(None);
    }
    if ei.check_is_elidable() {
        return Ok(None);
    }
    let Some(majit_ir::Value::Int(addr)) = ctx.trace_ctx.box_value(funcptr) else {
        // `Const.getaddr()` needs an address word (`history.getkind`
        // of a funcptr is `'int'`).
        return Ok(None);
    };
    if addr == 0 {
        // Null funcbox. Same `bytecode_for_address` miss as a null key.
        return Ok(None);
    }
    // `pyjitpl.py do_residual_or_indirect_call`: Const funcbox →
    // `bytecode_for_address` (ICT only). A translator symbolic hash is
    // that graph's `getfunctionptr` when the graph is an indirect-call
    // target; skipping it residualizes a body PyPy would `perform_call`.
    let Some(jitcode) = crate::state::bytecode_for_address(addr as usize) else {
        return Ok(None);
    };
    if fbw_debug_abort_enabled() {
        eprintln!(
            "[residual-indirect-call] pc={op_pc} addr={addr:#x} jitcode={} name={}",
            jitcode.index(),
            jitcode.name
        );
    }
    try_perform_call(
        ctx,
        op_pc,
        next_pc,
        jitcode.as_ref(),
        i_args,
        r_args,
        f_args,
        dst,
        dst_bank,
    )
}

/// `descr.py CallDescr.create_call_stub`: after a `bytecode_for_address` miss
/// the call runs `stub(funcbox, args...)` when the funcptr's native ABI is not
/// the calldescr's words. The recorded op names the stub, so compiled code
/// calls a word function. `funcptr` is the function's own entry.
fn fn_ptr_stub_subst<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    descr_index: usize,
    funcptr: OpRef,
    allboxes: &[OpRef],
) -> Option<DirectResidualSubst> {
    let (stub, descr) = ctx.raw_descrs.fn_ptr_stub_at(descr_index)?;
    let stub = ctx.trace_ctx.const_int(stub);
    let mut through = Vec::with_capacity(allboxes.len() + 1);
    through.push(stub);
    through.push(funcptr);
    through.extend_from_slice(&allboxes[1..]);
    Some(DirectResidualSubst {
        funcptr: stub,
        descr,
        allboxes: through,
    })
}

/// `pyopcode.py PyFrame._load_global` is an ordinary interpreter call.
/// The legacy opcode lowering carries code/name-index operands instead of
/// its `varname` STR. Bind those immutable operands to the generated
/// `NamespaceOpcodeHandler::load_global_value` body, then use `perform_call`;
/// no dictionary lookup or result is emitted here by hand.
fn try_load_global_descent<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    next_pc: usize,
    i_args: &[OpRef],
    r_args: &[OpRef],
    dst: usize,
    dst_bank: char,
) -> Result<Option<(DispatchOutcome, usize)>, DispatchError> {
    let Some(jitcode) = crate::jitcode_runtime::pathed_runtime_jitcode_cached(
        "pyframe::PyFrame::<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>::load_global_value",
    ) else {
        return Ok(None);
    };
    let (Some(&namei), Some(&w_code), Some(&frame)) =
        (i_args.first(), r_args.get(1), r_args.get(2))
    else {
        return Ok(None);
    };
    if !matches!(ctx.trace_ctx.box_value(frame), Some(Value::Ref(p))
        if !p.is_null() && p != majit_ir::GcRef::NO_CONCRETE)
    {
        return Ok(None);
    }
    // `pyopcode.py getname_w` is a plain read of the green code's immutable
    // `co_names_w` slot. A concrete observation of a red operand does not
    // establish that identity, so it cannot supply a constant name to the
    // source body.
    if !namei.is_constant() || !w_code.is_constant() {
        return Ok(None);
    }
    let (Some(Value::Int(raw)), Some(Value::Ref(code))) = (
        ctx.trace_ctx.box_value(namei),
        ctx.trace_ctx.box_value(w_code),
    ) else {
        return Ok(None);
    };
    if raw < 0 || code.is_null() || code == majit_ir::GcRef::NO_CONCRETE {
        return Ok(None);
    }
    let code = code.as_usize() as pyre_object::PyObjectRef;
    if !unsafe { pyre_interpreter::is_code(code) } {
        return Ok(None);
    }
    let name_index = (raw as usize) >> 1;
    // `is_code` is a type check, not a collecting call. Re-read the
    // ConstPtr box so a later `w_code_getname_w` sees the live operand.
    let Some(majit_ir::Value::Ref(code)) = ctx.trace_ctx.box_value(w_code) else {
        return Ok(None);
    };
    if code.is_null() || code == majit_ir::GcRef::NO_CONCRETE {
        return Ok(None);
    }
    let code = code.as_usize() as pyre_object::PyObjectRef;
    if !unsafe { pyre_interpreter::pycode::w_code_name_index_covered(code, name_index) } {
        return Ok(None);
    }
    let name = unsafe { pyre_interpreter::pycode::w_code_getname_w(code, name_index) };
    if name.is_null() {
        return Ok(None);
    }
    // The translated &str parameter is an rstr STR, the same storage the
    // source getname_w/text_w pair supplies. co_names_w roots its wrapper;
    // const_ref gives the payload a moving-GC-aware operand of its own.
    let storage = unsafe { pyre_object::unicodeobject::w_str_storage(name) };
    let name = ctx.trace_ctx.const_ref(storage as i64);
    let index = ctx.trace_ctx.const_int(name_index as i64);
    try_perform_call(
        ctx,
        op_pc,
        next_pc,
        jitcode.as_ref(),
        &[index],
        &[frame, name],
        &[],
        dst,
        dst_bank,
    )
}

/// Write a finished `perform_call` outcome into the residual dest.
/// `finishframe` / `make_result_of_lastop` deliver the value before
/// `_interpret` checks the trace limit.
fn deliver_perform_call_result<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    next_pc: usize,
    dst: usize,
    dst_bank: char,
    outcome: DispatchOutcome,
) -> Result<Option<(DispatchOutcome, usize)>, DispatchError> {
    let delivered = match outcome {
        DispatchOutcome::SubReturn { result: None, .. } if dst_bank == 'v' => {
            let _ = finish_inline_callee_return(ctx, None);
            Some((DispatchOutcome::Continue, next_pc))
        }
        DispatchOutcome::SubReturn {
            result,
            result_concrete,
        } => {
            let result = finish_inline_callee_return(ctx, result)
                .ok_or(DispatchError::UnexpectedVoidSubReturn { pc: op_pc })?;
            write_call_result_to_dst_with_concrete(
                ctx,
                op_pc,
                dst,
                dst_bank,
                result,
                result_concrete,
            )?;
            Some((DispatchOutcome::Continue, next_pc))
        }
        DispatchOutcome::Continue => {
            return Err(DispatchError::UnexpectedVoidSubReturn { pc: op_pc });
        }
        other => Some((other, next_pc)),
    };
    if matches!(delivered, Some((DispatchOutcome::Continue, _))) {
        super::helper_blackhole_after_no_driver_finishframe(ctx, next_pc, op_pc)?;
    }
    Ok(delivered)
}

/// `pyjitpl.py MIFrame.perform_call`: enter one generated helper body with
/// its own typed register banks. Shared by address-resolved calls and the
/// interpreter-source body selected by an opcode lowering.
fn try_perform_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    next_pc: usize,
    jitcode: &majit_metainterp::jitcode::JitCode,
    i_args: &[OpRef],
    r_args: &[OpRef],
    f_args: &[OpRef],
    dst: usize,
    dst_bank: char,
) -> Result<Option<(DispatchOutcome, usize)>, DispatchError> {
    if ctx.fbw_mode.transparent_helper_jitcode_index == Some(jitcode.index()) {
        // Already walking this jitcode. `perform_call` would push
        // another `MIFrame`; the walker is one walk with a reentry flag.
        return Ok(None);
    }
    if ctx
        .fbw_mode
        .transparent_helper_jitcode_index
        .is_some_and(|current| {
            crate::jitcode_runtime::jitcodes_share_fnaddr(current, jitcode.index())
        })
    {
        // Identical-code folding mapped two graphs onto one runtime address
        // (`jitcode_runtime` ICT insert), so this address names the helper
        // already on the framestack. A trait dispatcher and the override it
        // selects share a method name, not an address: `perform_call` enters
        // the override.
        return Ok(None);
    }
    if jitcode.jitdriver_sd().is_some() {
        // Portal jitcode. `pyjitpl.py` `newframe` increments
        // `portal_call_depth`; this helper walk cannot host that frame.
        // `recursive_call_*` rebuilds greens/reds through
        // `_opimpl_recursive_call`.
        return Ok(None);
    }
    let Some(sub_body) = crate::jitcode_dispatch::sub_jitcode_body_by_index(jitcode.index()) else {
        // A jitcode with no body cannot `perform_call`.
        return Ok(None);
    };
    if crate::state::ensure_build_time_jitcode_at(jitcode.index()).is_none() {
        // `perform_call` needs the assembled body.
        return Ok(None);
    }
    if i_args.len() > sub_body.num_regs_i
        || r_args.len() > sub_body.num_regs_r
        || f_args.len() > sub_body.num_regs_f
    {
        // `JitCode.num_regs_*` is the frame `perform_call` allocates.
        // Extra args cannot be stored. Capability bound, not a callee filter.
        return Ok(None);
    }
    // Same pre-walk residualize as `run_inline_call_subwalk`. A numbered
    // helper chain that already has an unrewindable effect cannot finish a
    // callee whose body reaches a resume blocker (`helper_resume_reaches_blocker`);
    // the blackhole native-calls that callee (`bhimpl_inline_call_*`).
    // `Ok(None)` lets `do_residual_or_indirect_call` take `do_residual_call`,
    // which runs `residual_call_refused_up_front` before `execute_varargs`.
    let operator_residual_decline = take_operator_residual_decline::<Sym>(op_pc);
    let blocker_residual_decline =
        numbered_helper_callee_must_residualize(&ctx.session.borrow(), jitcode.index());
    if operator_residual_decline || blocker_residual_decline {
        return Ok(None);
    }
    let int_concretes = residual_arg_concretes(ctx, i_args);
    let ref_concretes = residual_arg_concretes(ctx, r_args);
    // `pyjitpl.py MIFrame.perform_call` leaves the caller's jitcode intact
    // while `newframe` creates the callee. The boundary captures that
    // caller at op_pc; run_sub_jitcode_walk installs the callee's index on
    // its own frame. Installing it here made nested residual descents save
    // the caller's pc against the callee's unrelated bytecode.
    let exc_before = ctx.last_exc_value();
    // `perform_call` raises `ChangeFrame`; `finishframe` /
    // `make_result_of_lastop` write the dest (or skip it for `_v`) and
    // `_interpret` continues the caller after the call. An unlowered op
    // in that body aborts tracing (`pyjitpl.py MIFrame.perform_call`); it
    // does not become a residual of the native function. Void
    // `residual_call_*_v` is the same pair: `w_dict_store_checked_inner`
    // `strategy.setitem` has no result register.
    keep_residual_recordings_across_suspend::<Sym>();
    resume_perform_call_caller_by_dest_write::<Sym>();
    let rewind = SubWalkRewind::new(
        ctx.trace_ctx.get_trace_position(),
        fbw_executed_effect_count(),
        fbw_unjournaled_counts(),
        ctx.session.borrow().crossed_inline_subwalk,
    );
    let walk = run_codewriter_helper_inline_call(
        ctx,
        op_pc,
        &sub_body,
        i_args,
        &int_concretes,
        r_args,
        &ref_concretes,
        f_args,
    );
    let walk_outcome = match walk {
        Ok(outcome) => outcome,
        Err(error) if abort_blackhole_latched() => return Err(error),
        Err(error @ DispatchError::GuardResumeCoordinateUnavailable { .. }) => {
            // `run_inline_call_subwalk` residualizes this CALL through
            // `do_residual_call` when resume cannot stamp the helper frame
            // and nothing unrewindable has run. `AccessDirect` cannot pass
            // an unforced virtualizable through a plain fnaddr residual.
            if sub_body.jitcode_index
                == crate::jitcode_runtime::operation_error_attach_tb_access_directly_jitcode_index()
            {
                return Err(error);
            }
            if !rewind.nothing_unrewindable_applied() {
                return Err(error);
            }
            rewind.cut(ctx);
            resume_residual_caller_by_dest_write::<Sym>();
            return Ok(None);
        }
        Err(DispatchError::OrthodoxSubWalkTraceUnsupported { symbolic, .. }) => {
            // `perform_call` has entered this generated body. An unlowered
            // operation aborts tracing; it does not change this call into a
            // residual of the Rust function. In particular, a dyn method's
            // native fat-argument ABI need not be the JitCode's word ABI.
            return Err(DispatchError::OrthodoxSubWalkTraceUnsupported {
                pc: op_pc,
                symbolic,
            });
        }
        Err(error) => return Err(error),
    };
    let walk_outcome = promote_published_null_return_since(ctx, walk_outcome, op_pc, exc_before)?;
    let delivered = deliver_perform_call_result(ctx, op_pc, next_pc, dst, dst_bank, walk_outcome)?;
    Ok(delivered)
}

struct RecordedResidual {
    recorded: OpRef,
    is_list_wb: bool,
    raised: bool,
    can_raise: bool,
}

struct ResidualHookState {
    ran: bool,
    recorded: OpRef,
    is_list_wb: bool,
}

/// Record the residual. `list_write_barrier` is the iRd / iIRd stand-in
/// for the GC write barrier; iIRFd passes false and records the call op.
/// `value` is the concrete result (`execute_and_record_varargs` /
/// `history.record_nospec`); `None` records a symbolic op.
fn record_residual_call_op<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    funcptr: OpRef,
    allboxes: &[OpRef],
    call_opcode: OpCode,
    descr: DescrRef,
    value: Option<Value>,
    list_write_barrier: bool,
) -> (OpRef, bool) {
    if list_write_barrier {
        record_list_write_barrier_residual(ctx, funcptr, allboxes, call_opcode, descr, value)
    } else {
        (
            ctx.trace_ctx
                .record_op_with_descr_value(call_opcode, allboxes, descr, value),
            false,
        )
    }
}

/// Invalidate around one record.
///
/// A list-write-barrier candidate emits `GetfieldGc` while it decides the
/// rewrite, and those reads consult the heapcache, so it records first and
/// invalidates afterwards only when the call was not replaced
/// (`_record_helper_varargs` skips `COND_CALL_GC_WB`). Every other residual
/// invalidates first, then records.
#[allow(clippy::too_many_arguments)]
fn record_residual_with_invalidate<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_opcode: OpCode,
    funcptr: OpRef,
    allboxes: &[OpRef],
    descr: DescrRef,
    ei: &majit_ir::EffectInfo,
    value: Option<Value>,
    list_write_barrier: bool,
    rewrite_first: bool,
) -> (OpRef, bool) {
    if rewrite_first {
        let (rec, wb) =
            record_residual_call_op(ctx, funcptr, allboxes, call_opcode, descr, value, true);
        if !wb {
            ctx.trace_ctx
                .heapcache_invalidate_caches_varargs(call_opcode, Some(ei), allboxes);
        }
        (rec, wb)
    } else {
        ctx.trace_ctx
            .heapcache_invalidate_caches_varargs(call_opcode, Some(ei), allboxes);
        record_residual_call_op(
            ctx,
            funcptr,
            allboxes,
            call_opcode,
            descr,
            value,
            list_write_barrier,
        )
    }
}

fn count_recorded_residual<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_opcode: OpCode,
    profiled_call: bool,
    recorded: OpRef,
) {
    // An all-const pure fold, or a write-barrier rewrite that handed back an
    // inline const, is not a recorded op.
    if profiled_call && recorded.inline_const_to_value().is_none() {
        ctx.trace_ctx
            .profiler()
            .count_ops(call_opcode, majit_metainterp::counters::RECORDED_OPS);
    }
}

/// `execute_and_record_varargs` after `executor.execute_varargs` returns.
///
/// `CALL_*` and `CALL_LOOPINVARIANT_*` follow `_record_helper_varargs`:
/// invalidate, then `history.record` with the concrete result. A raised
/// call and a void result take that same record (`execute_varargs` still
/// records when `last_exc_value` is set) and do not continue into
/// `record_result_of_call_pure`.
///
/// A `CALL_PURE_*` that returned a value follows `MIFrame.execute_varargs`:
/// the same record, then `record_result_of_call_pure`. All-`Const` arguments
/// cut the call back out; any other argument list leaves one `CALL_PURE_*`
/// and stores `call_pure_results`. `RECORDED_OPS` counts the temporary op
/// before a can-raise fold cuts it, and the folded result when the call
/// cannot raise. `record_op_with_descr_value` does not count by itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_ordinary_residual_after_execute<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_opcode: OpCode,
    funcptr: OpRef,
    allboxes: &[OpRef],
    descr: DescrRef,
    ei: &majit_ir::EffectInfo,
    patch_pos: majit_metainterp::recorder::TracePosition,
    value: Option<Value>,
    list_write_barrier: bool,
    profiled_call: bool,
) -> (OpRef, bool) {
    let mut value = value;
    let rewrite_first = list_write_barrier && list_wb_records_before_invalidate(ctx, funcptr);
    // `box_value` temporaries end with the predicate. A `Value::Ref` copied
    // here would not be a root across the record below.
    // `MIFrame.execute_varargs`: `if pure and not last_exc_value and op`.
    // A raising `bh_call_*` still boxes a dummy word (`executor.py _do_call`),
    // so `value` is `Some`; `record_result_of_call_pure` must not fold it.
    let last_exc_set = ctx.last_exc_value().is_some()
        || matches!(
            ctx.last_exc_value_concrete(),
            ConcreteValue::Ref(p) if !p.is_null()
        );
    let pure = call_opcode.is_call_pure() && value.is_some() && !last_exc_set;
    let args_known = pure
        && allboxes
            .iter()
            .all(|arg| ctx.trace_ctx.box_value(*arg).is_some());
    if args_known {
        // `record_result_of_call_pure` reads constants from the live result op
        // and argument boxes after the call is recorded; a pre-record `Value` is not a root.
        let (rec, wb) = record_residual_with_invalidate(
            ctx,
            call_opcode,
            funcptr,
            allboxes,
            descr.clone(),
            ei,
            value.take(),
            list_write_barrier,
            rewrite_first,
        );
        let can_raise = ei.check_can_raise(false);
        if can_raise {
            count_recorded_residual(ctx, call_opcode, profiled_call, rec);
        }
        let folded =
            record_executed_pure_call_result(ctx, call_opcode, allboxes, descr, patch_pos, rec);
        if !can_raise {
            count_recorded_residual(ctx, call_opcode, profiled_call, folded);
        }
        // `wb` still skips a second invalidate and `GUARD_NO_EXCEPTION`.
        // The pure cut does not read the heapcache, so invalidating again
        // after it would not change the op stream and must not happen.
        return (folded, wb);
    }
    let (rec, wb) = record_residual_with_invalidate(
        ctx,
        call_opcode,
        funcptr,
        allboxes,
        descr,
        ei,
        value,
        list_write_barrier,
        rewrite_first,
    );
    count_recorded_residual(ctx, call_opcode, profiled_call, rec);
    (rec, wb)
}

/// `heapcache.invalidate_caches_varargs` then `make_result_of_lastop`.
/// `COND_CALL_GC_WB` is not a call, so a rewritten barrier skips the
/// invalidate (`_record_helper_varargs`).
#[allow(clippy::too_many_arguments)]
fn post_recorded_residual_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    call_opcode: OpCode,
    ei: &majit_ir::EffectInfo,
    allboxes: &[OpRef],
    dst: usize,
    dst_bank: char,
    recorded: OpRef,
    is_list_wb: bool,
) -> Result<(), DispatchError> {
    if !is_list_wb {
        ctx.trace_ctx
            .heapcache_invalidate_caches_varargs(call_opcode, Some(ei), allboxes);
    }
    write_residual_call_result_to_dst(ctx, op_pc, dst, dst_bank, recorded)
}

/// Shared tail of the three residual dispatchers, in `do_residual_call`
/// order.
///
/// Forces (`CallMayForce*`): `vable_and_vrefs_before_residual_call` and
/// [`write_back_locals_for_proxy_reader`] run before the concrete call.
/// The call itself records nothing.
/// [`try_execute_residual_call_via_executor_inner`] then runs
/// `vrefs_after_residual_call` / `stop_tracking_virtualref` and the
/// published-callee forcing stores, and only then the hook records
/// `CALL_MAY_FORCE_*` with the result already in hand
/// (`direct_call_may_force` / `history.record_nospec`). Heapcache
/// invalidation follows that record (`do_residual_call` step 5) and
/// precedes `vable_after_residual_call`. A decline before the hook
/// records the symbolic op afterwards.
///
/// `CALL_*`, `CALL_LOOPINVARIANT_*` and `CALL_PURE_*` follow
/// `execute_varargs` → `execute_and_record_varargs`: the helper runs
/// first, then [`record_ordinary_residual_after_execute`]
/// (`_record_helper_varargs`, and `record_result_of_call_pure` when an
/// elidable call returned normally). The hook runs as soon as the helper
/// returns. A non-forces call has no
/// `vrefs_after_residual_call`, so the executor records no op between the
/// call and that hook. An error before that hook (the inline-subwalk
/// symbolic-funcptr gate, an unbound void argument) still records the
/// symbolic op and returns the error: the refusal replaces execution and
/// keeps the call. A forces abort before its hook records nothing.
/// The namespace journal records no op and stays before the concrete
/// call. Guards stay in the dispatcher, after this returns
/// (`generate_guard(GUARD_NOT_FORCED)`, `handle_possible_exception`).
#[allow(clippy::too_many_arguments)]
fn finish_dispatch_residual_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    next_pc: usize,
    caller: &'static str,
    call_opcode: OpCode,
    can_raise: bool,
    emit_guard_not_forced: bool,
    funcptr: OpRef,
    allboxes: &[OpRef],
    call_descr: &dyn majit_ir::descr::CallDescr,
    descr: DescrRef,
    ei: &majit_ir::EffectInfo,
    dst: usize,
    dst_bank: char,
    r_args: &[OpRef],
    list_write_barrier: bool,
) -> Result<RecordedResidual, DispatchError> {
    // After-pop extra and remaining CALL slots must sit on the
    // virtualizable before flush/capture. Header extra in the vsd box
    // would overwrite the live after-pop depth.
    restore_call_stack_before_residual(ctx, r_args, op_pc);
    // Step 1. Token stores and the proxy write-back the callee must see.
    if emit_guard_not_forced {
        maybe_walker_vable_and_vrefs_before_residual_call(ctx, op_pc);
        write_back_locals_for_proxy_reader(ctx, allboxes);
    }

    // `execute_and_record_varargs` counts; `history.record_nospec` does not,
    // and `CallMayForce*` is absent from this set.
    let profiled_call = matches!(
        call_opcode,
        OpCode::CallI
            | OpCode::CallR
            | OpCode::CallF
            | OpCode::CallN
            | OpCode::CallPureI
            | OpCode::CallPureR
            | OpCode::CallPureF
            | OpCode::CallPureN
            | OpCode::CallLoopinvariantI
            | OpCode::CallLoopinvariantR
            | OpCode::CallLoopinvariantF
            | OpCode::CallLoopinvariantN
    );
    if profiled_call {
        ctx.trace_ctx
            .profiler()
            .count_ops(call_opcode, majit_metainterp::counters::OPS);
    }
    // Taken after the token stores so a symbolic cut keeps them and drops
    // only the call (`record_result_of_call_pure`).
    let patch_pos = ctx.trace_ctx.get_trace_position();
    let defer = call_opcode.is_call_may_force();

    // No IR. The displaced binding is journaled while the write is still
    // entirely ahead of the walk, before the concrete call.
    let namespace_write_journaled =
        journal_walker_namespace_write(ctx, ei.runtime_helper, r_args, op_pc).is_some();

    // `posted`: the hook already invalidated and wrote the dst
    // (`execute_varargs` `make_result_of_lastop` before
    // `handle_possible_exception`). The Ok arm refreshes that box after
    // `vable_after_residual_call`, so the success path writes the dst once
    // more from that refresh. A raising call still has a result box
    // (`_do_call` 0/NULL/ZEROF); dest is that box, not a pre-call color.
    let mut hook_state = ResidualHookState {
        ran: false,
        recorded: OpRef::NONE,
        is_list_wb: false,
    };
    let descr_for_record = descr.clone();
    let ei_for_record = ei.clone();
    let resid_exec = {
        let mut record_call = |ctx: &mut WalkContext<'_, '_, Sym>, value: Option<Value>| {
            let (rec, wb) = if defer {
                // `direct_call_may_force`: record, then
                // `heapcache.invalidate_caches_varargs` (step 5).
                let (rec, wb) = record_residual_call_op(
                    ctx,
                    funcptr,
                    allboxes,
                    call_opcode,
                    descr_for_record.clone(),
                    value,
                    list_write_barrier,
                );
                if !wb {
                    ctx.trace_ctx.heapcache_invalidate_caches_varargs(
                        call_opcode,
                        Some(&ei_for_record),
                        allboxes,
                    );
                }
                (rec, wb)
            } else {
                // `execute_and_record_varargs` / `_record_helper_varargs`.
                record_ordinary_residual_after_execute(
                    ctx,
                    call_opcode,
                    funcptr,
                    allboxes,
                    descr_for_record.clone(),
                    &ei_for_record,
                    patch_pos,
                    value,
                    list_write_barrier,
                    profiled_call,
                )
            };
            // The record has happened. A later `?` must not look like a
            // decline that still owes a symbolic call.
            hook_state.ran = true;
            hook_state.recorded = rec;
            hook_state.is_list_wb = wb;
            write_residual_call_result_to_dst(ctx, op_pc, dst, dst_bank, rec)?;
            Ok(rec)
        };
        match try_execute_residual_call_via_executor_inner(
            ctx,
            call_opcode,
            allboxes,
            call_descr,
            op_pc,
            Some((next_pc, dst_bank, dst)),
            None,
            namespace_write_journaled,
            Some(&mut record_call),
        ) {
            Ok(exec) => exec,
            Err(error @ DispatchError::SubWalkSuspended { .. }) => {
                // `MetaInterp.perform_call` from a helper residual yields a
                // portal Python `MIFrame` onto the explicit driver. Recording
                // a symbolic CALL here would bake a fnaddr into the cut
                // preamble the driver rewinds.
                return Err(error);
            }
            Err(error) => {
                // The hook did not run. A non-forces refusal still owes the
                // symbolic call (`execute_varargs` records, and this gate
                // fires before `executor.execute_varargs`). Forces leave the
                // abort with no `CALL_MAY_FORCE_*`.
                if !hook_state.ran && !defer {
                    let (rec, _wb) = record_residual_call_op(
                        ctx,
                        funcptr,
                        allboxes,
                        call_opcode,
                        descr.clone(),
                        None,
                        list_write_barrier,
                    );
                    count_recorded_residual(ctx, call_opcode, profiled_call, rec);
                }
                // The concrete call already ran. Leave the next-instruction
                // pc on this context through the walk Err arm
                // (`helper_capability_gap_resume_pc`).
                if hook_state.ran {
                    ctx.live_after_jit_pc = next_pc;
                }
                return Err(error);
            }
        }
    };
    let (recorded, is_list_wb, posted) = if hook_state.ran {
        (hook_state.recorded, hook_state.is_list_wb, true)
    } else {
        // Decline before the hook. Record the symbolic op, then the
        // existing decline handling. Invalidation stays in
        // `post_recorded_residual_call` (`posted` is false).
        let (rec, wb) = record_residual_call_op(
            ctx,
            funcptr,
            allboxes,
            call_opcode,
            descr.clone(),
            None,
            list_write_barrier,
        );
        count_recorded_residual(ctx, call_opcode, profiled_call, rec);
        (rec, wb, false)
    };
    // `_get_opimpl_method` has already set `self.pc` past this residual.
    // Record it before dest-write / snapshot so a later `?` still resumes
    // past the executed call (`helper_capability_gap_resume_pc`).
    if hook_state.ran || matches!(resid_exec, ResidualExecOutcome::Executed(_)) {
        ctx.live_after_jit_pc = next_pc;
    }
    let can_raise = can_raise && recorded.inline_const_to_value().is_none();
    let raised = match resid_exec {
        ResidualExecOutcome::Executed(result) => result.is_err(),
        ResidualExecOutcome::Declined(cause) => {
            // The call op is recorded. A symbolic fnaddr must not stay in
            // it: the backend would emit a call to the hash. Cut back to
            // the position taken before the record.
            if let Some(addr) = recorded_symbolic_funcptr(ctx, allboxes) {
                ctx.trace_ctx.cut_trace_with_snapshots(patch_pos);
                return Err(DispatchError::OrthodoxSubWalkTraceUnsupported {
                    pc: op_pc,
                    symbolic: addr,
                });
            }
            // `do_residual_call` records after `execute_varargs`.
            // A Const funcbox uses the address allowlists; a red
            // funcbox cannot run (`ConstInt.getint`) and is the same
            // CALL_MAY_FORCE in this helper.
            if ctx.fbw_mode.inline_subwalk && call_opcode.is_call_may_force() {
                let const_addr =
                    allboxes.first().filter(|b| b.is_constant()).and_then(|b| {
                        match ctx.trace_ctx.box_value(*b) {
                            Some(majit_ir::Value::Int(addr)) => Some(addr),
                            _ => None,
                        }
                    });
                let abort_helper = match const_addr {
                    Some(addr) => {
                        may_force_needs_helper_frame_resume(ctx, call_opcode, call_descr, addr)
                    }
                    None => {
                        ctx.fbw_mode.transparent_helper_subwalk
                            && !allow_numbered_may_force_record(ctx)
                    }
                };
                if abort_helper {
                    ctx.trace_ctx.cut_trace_with_snapshots(patch_pos);
                    return Err(DispatchError::OrthodoxSubWalkTraceUnsupported {
                        pc: op_pc,
                        symbolic: 0,
                    });
                }
            }
            fbw_abort_nested_unjournaled_residual(ctx, op_pc, Some(cause))?;
            fbw_mark_unjournaled_effect(cause);
            false
        }
    };
    debug_assert!(
        !raised || can_raise,
        "{caller}: helper raised on a `!can_raise` EI — EffectInfo claim/reality mismatch"
    );

    if posted {
        make_result_of_lastop(ctx, op_pc, dst, dst_bank, recorded)?;
    } else {
        post_recorded_residual_call(
            ctx,
            op_pc,
            call_opcode,
            ei,
            allboxes,
            dst,
            dst_bank,
            recorded,
            is_list_wb,
        )?;
    }

    // After dest write and `invalidate_caches_varargs`: residual
    // `malloc_fixedsize` is this walk's allocation (`heapcache.py new`).
    // Stamp past the invalidate so `HF_SEEN_ALLOCATION` is what
    // `setfield_gc_via_heapcache` `local_allocation` reads.
    if !raised
        && dst_bank == 'r'
        && residual_result_is_gc_malloc(ctx, call_descr, allboxes, recorded)
    {
        ctx.trace_ctx.heap_cache_mut().new_object(recorded);
    }

    // Trailing `-live-` after this residual (`pyjitpl.py` residual-call
    // resume at `self.pc`). Leave it on the context until the step ends so
    // a later `handle_possible_exception` snapshot failure can still resume
    // past the executed call (`helper_capability_gap_resume_pc`).
    ctx.live_after_jit_pc = next_pc;

    Ok(RecordedResidual {
        recorded,
        is_list_wb,
        raised,
        can_raise,
    })
}

/// Snapshot a residual-call guard.  The shared `dispatch_bytecode`
/// residual sits out of line: `snapshot_pc` is the `goto L_shared`.
/// `containing_py_pc` of the shared call is the last opcode, so a
/// capture at that call would publish RETURN's `last_instr`.  Capture at
/// the goto with `after_residual_call=false` so `resume_marker(goto)` is
/// a can_decode startpoint, and keep the `setfield_vable` last_instr
/// (this opcode) instead of `py_pc - 1`.
fn capture_residual_guard_at<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    snapshot_pc: usize,
    residual_call_catch_resume: bool,
) -> Result<(), DispatchError> {
    if residual_call_catch_resume {
        walker_capture_snapshot_for_last_guard_scoped(
            ctx,
            snapshot_pc,
            GuardCaptureScope {
                residual_call_catch_resume: true,
                ..GuardCaptureScope::default()
            },
        )
    } else {
        walker_capture_snapshot_for_last_guard(ctx, snapshot_pc)
    }
}

pub(crate) fn dispatch_residual_call_iRd_kind<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
    dst_bank: char,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    dispatch_residual_call_iRd_kind_at(code, op, ctx, dst_bank, op.pc, op.next_pc)
}

/// Same as [`dispatch_residual_call_iRd_kind`], with the instruction's
/// jitcode pc named separately from the residual's own bytes.
///
/// Flatten facts `dispatch_bytecode`'s one `if self.debugdata` copy
/// out of line (`goto L_shared` + residual + `switch last_instr`).
/// `containing_py_pc` of the residual would name whichever opcode's
/// floor owns that shared block, so `LiveLastInstrGuard`, the
/// ABORT_ESCAPE blackhole, and GuardNotForced / GuardNoException
/// snapshots must take the `goto`'s pc — the in-loop copy's
/// coordinate (`pyopcode.py dispatch_bytecode`).  A per-instruction
/// trailing `-live-` after that goto overflows
/// `exception_metadata_jitstress.run` (`u16` `code_len`), so the
/// shared-waj capture uses `after_residual_call=false` and keeps the
/// `setfield_vable` last_instr instead of `py_pc - 1`.
pub(crate) fn dispatch_residual_call_iRd_kind_at<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
    dst_bank: char,
    snapshot_pc: usize,
    resume_after: usize,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    // execute_varargs (pyjitpl.py) opens every residual call
    // with metainterp.clear_exception(), so a caught exception's
    // last_exc_value never survives past the next call — the
    // opimpl_catch_exception assert (pyjitpl.py) relies on it.
    // Clear at the arm entry so declined/folded paths uphold the same
    // invariant as the concrete-execution success arm.
    ctx.clear_last_exc_value();
    let native_funcptr = read_int_reg(code, op, 0, ctx)?;
    let (mut r_args, arg_width) = read_ref_var_list(code, op, 1, ctx)?;
    let descr_offset = 1 + arg_width;
    let descr_index = decode_descr_index(code, op, descr_offset);
    let descr = read_descr(code, op, descr_offset, ctx)?;
    let funcptr = word_funcptr(ctx, descr_index, native_funcptr);
    // RPython `do_residual_or_indirect_call` always receives a
    // CallDescr (pyjitpl.py). Codewriter emits only CallDescrs
    // for residual_call slots; surface a typed error if a test fixture
    // (or future deviation) routes a non-CallDescr here.
    let call_descr = descr
        .as_call_descr()
        .ok_or(DispatchError::ResidualCallDescrNotCallDescr {
            pc: op.pc,
            descr_index,
        })?;
    // Void shape `_r_v/iRd` (`pyjitpl.py opimpl_residual_call_r_v =
    // _opimpl_residual_call1`) has no trailing `>X` dst byte. The
    // result OpRef is discarded by `write_residual_call_result_to_dst`'s
    // `'v'` arm, so `dst` is irrelevant on the void path; reading the
    // byte would walk past the operand list.
    let dst = if dst_bank == 'v' {
        0
    } else {
        code[op.pc + 1 + descr_offset + 2] as usize
    };
    // `_get_opimpl_method` has already advanced `MIFrame.pc` past dest.
    note_residual_pc_advanced(ctx, op.pc, op.next_pc);

    let ei = call_descr.get_extra_info();
    // Resolve LOAD_GLOBAL's semantic namespace before any specialization reads
    // the ref args and before `_build_allboxes` copies them.  PyPy's
    // `LOAD_GLOBAL` asks the live MIFrame for `get_w_globals()`; keeping that
    // one OpRef in both representations prevents the cell fold from seeing the
    // codewriter's null trace-time placeholder while the surviving residual
    // sees the later replacement.
    replace_movable_load_global_namespace_with_frame_globals(
        ctx,
        op.pc,
        ei.runtime_helper,
        &mut r_args,
    )?;

    // The identity the fold ladder below is allowed to recognise, which under
    // a profile function is not this call's own — see
    // [`walker_foldable_runtime_helper`].
    let foldable_runtime_helper = walker_foldable_runtime_helper(ctx, ei);
    // Residual-call entry mirrors `execute_varargs`: even when the walker
    // folds the call or leaves it recorded symbolically, stale handled
    // exceptions from earlier opcodes are not visible to the following
    // linear `catch_exception/L`.
    clear_walk_exception(ctx);

    // `pyopcode.py IMPORT_NAME` traces `get_builtin`, `getdebug`, and
    // `get_w_globals` as reads of the live red frame. Non-null debugdata
    // globals stay in the fold. Null debugdata globals descend
    // `pyframe::PyFrame::get_w_globals`.
    if ctx.is_authoritative_executor
        && matches!(
            foldable_runtime_helper,
            majit_ir::RuntimeHelperKind::LoadImport
                | majit_ir::RuntimeHelperKind::LoadImportLocals
                | majit_ir::RuntimeHelperKind::LoadImportGlobals
        )
        && let Some(&frame_op) = r_args.first()
        && try_walker_import_frame_read_fold(
            ctx,
            op.pc,
            foldable_runtime_helper,
            frame_op,
            dst,
            dst_bank,
        )?
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadImportGlobals
        && let Some(&frame_op) = r_args.first()
        && let Some(outcome) =
            try_walker_descend_frame_get_w_globals(ctx, op.pc, frame_op, dst, dst_bank)?
    {
        // `Continue` dest-writes; `SubRaise` is `finishframe_exception`
        // (`try_walker_orthodox_range_new`, `walk` catch scan at `op.next_pc`).
        return Ok((outcome, op.next_pc));
    }

    // `space.getexecutioncontext()` in an inlined translated helper is the
    // portal's already-live EC red. Rust's opaque TLS accessor otherwise
    // survives as a residual call and separates the handler's EC store from
    // the helper's read, preventing both heap forwarding and exception
    // virtualization.
    if try_walker_lower_getexecutioncontext(ctx, op.pc, funcptr, &r_args, dst_bank, dst)?.is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    // `listobject.py W_ListObject.descr_pop` owns the empty check and
    // IndexError before `pop_end`. Enter its generated builtin gateway below:
    // the inner pop helper's Option return is not the Python CALL result.

    // `ABCMeta.__instancecheck__` is Python.  Enter it before the wrapper
    // descent: an `Err` from that descent aborts the trace.  Ordinary
    // `type.__instancecheck__` declines here and the wrapper descent records
    // `W_TypeObject.issubtype` (`_pure_issubtype`).
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && ei.runtime_helper == majit_ir::RuntimeHelperKind::CallFn
    {
        if let Some(inlined) =
            try_walker_inline_isinstance_dunder(ctx, op, code, &r_args, dst, dst_bank)?
        {
            return Ok(inlined);
        }
    }

    // `function.py funccall_valuestack`'s `_code_of_sys_exc_info` test
    // precedes `code.fast_natural_arity` dispatch, so this `exc_info_direct`
    // fold sits immediately before the `fastcall_0`-equivalent
    // `try_walker_inline_builtin_call` descent below.  The generated CALL has
    // already become a CallFn residual at this seam, so reproduce the source
    // fast path here with this inline level's own red frame and the shared
    // EC red.  When the look-ahead declines, the descent is the `fastcall_0`
    // fallback onto the regular builtin wrapper.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && spec_gate(SpecFold::SysExcInfo, || {
            try_walker_specialize_sys_exc_info(ctx, code, op, &r_args, dst)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    // The zero-argument `super()` re-route is a substitution of this CallFn
    // residual (`try_walker_specialize_bare_super_call`), not a builtin-wrapper
    // descent. It sits immediately before `try_walker_inline_builtin_call`
    // the way `_code_of_sys_exc_info` does: `Method.__call__` is a
    // look-inside-able `BuiltinCode.func`, so a later consult never sees
    // the bound-method CALL. A decline leaves `direct_subst` empty and the
    // descent runs.
    //
    // The leaf can run a `__class__` property, so it needs the concrete
    // execution, the raise transcription and the force bracket that only the
    // generic path performs.
    let mut direct_subst = None;
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
    {
        direct_subst = spec_gate(SpecFold::BareSuperCall, || {
            try_walker_specialize_bare_super_call(ctx, code, op, &r_args)
        })?;
    }

    // Containment until the descended locals body reads the live frame through
    // `fast2locals`: keep the existing locals gate ahead of generic builtin
    // descent so wrapper admission cannot bypass it.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && spec_gate(SpecFold::BuiltinLocals, || {
            try_walker_specialize_builtin_locals(ctx, code, op, &r_args, dst)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    // BuiltinCode.func is an indirect PBC target exactly like RPython's
    // gateway wrappers.  Enter its generated JitCode before considering the
    // user-function-only full-body walk below. A substitution already
    // matched above skips this descent so `Method.__call__` cannot swallow
    // the bound-method CALL.
    if direct_subst.is_none()
        && let Some(inlined) = try_walker_inline_builtin_call(
            ctx,
            op,
            code,
            1,
            &r_args,
            foldable_runtime_helper,
            dst_bank,
            dst,
        )?
    {
        apply_inlined_call_stack_effect_after_success(
            ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
        );
        return Ok(inlined);
    }

    // Float slot wrappers have no `__majit_wrap_*` jitcode, so the builtin
    // descent above declines them. Descend `_float_*` before the user-function
    // walk.
    if foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn {
        if let Some(inlined) = try_walker_inline_float_slot(ctx, op, &r_args, dst_bank, dst)? {
            apply_inlined_call_stack_effect_after_success(
                ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
            );
            return Ok(inlined);
        }
        if let Some(inlined) = try_walker_inline_int_slot(ctx, op, &r_args, dst_bank, dst)? {
            apply_inlined_call_stack_effect_after_success(
                ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
            );
            return Ok(inlined);
        }
    }

    // #62 slice (3c): attempt full-body-walk inline of a user-function call
    // unconditionally. Eligible exact-positional closure-free
    // calls sub-walk the callee body in place of the residual; ineligible
    // calls (including every non-`call_fn` helper, gated on `runtime_helper`)
    // fall through with no IR emitted.
    //
    // A nested self-rec (`plain` closing over `best`) cannot take
    // CALL_ASSEMBLER (that fold is Branch A: no cells). Inlining it
    // instead compiles a function-entry call that skips
    // `execute_frame`'s depth charge, so a JIT-hot run rides the
    // native stack budget (~8000) past `sys.getrecursionlimit()`.
    // Leave those on the residual so `execute_frame` still charges.
    // Module-level self-rec (`fib`) has no cells and still unrolls.
    let skip_cell_self_rec = r_args.first().is_some_and(|&callable| {
        residual_callee_is_walk_self_recursive(ctx, &[funcptr, callable], foldable_runtime_helper)
            && residual_callable_has_closure_or_cells(ctx, callable)
    });
    if direct_subst.is_none() && !skip_cell_self_rec {
        if let Some(inlined) = try_walker_inline_user_call(
            ctx,
            op,
            code,
            1,
            &r_args,
            portal_user_call_helper(ctx, funcptr, foldable_runtime_helper),
            dst_bank,
            dst,
        )? {
            apply_inlined_call_stack_effect_after_success(
                ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
            );
            return Ok(inlined);
        }
    }

    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
    {
        if let Some(inlined) =
            try_walker_inline_exception_string_override(ctx, op, code, &r_args, dst)?
        {
            return Ok(inlined);
        }
        // hash(x) over a user instance: inline __hash__ plus normalization.
        if let Some(inlined) = try_walker_inline_hash_builtin(ctx, op, code, &r_args, dst)? {
            return Ok(inlined);
        }
    }
    // A class is not a `Function`, so the user-call route above declined it.
    if let Some(inlined) = try_walker_inline_type_call(
        ctx,
        op,
        code,
        &r_args,
        foldable_runtime_helper,
        dst_bank,
        dst,
    )? {
        apply_inlined_call_stack_effect_after_success(
            ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
        );
        return Ok(inlined);
    }
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
    {
        // `float` subclass construction: `w_float_subclass_new` +
        // `tag_subclass_instance`. `try_walker_inline_type_call` takes
        // `object.__new__` and a Python `__new__` whose `__init__` is
        // `object.__init__`; every other `__new__` stays residual.
        if let Some(inlined) =
            try_walker_inline_float_subclass_new(ctx, op, &r_args, dst_bank, dst)?
        {
            return Ok(inlined);
        }
        if let Some(inlined) = try_walker_inline_int_subclass_new(ctx, op, &r_args, dst_bank, dst)?
        {
            return Ok(inlined);
        }
        // `object.__new__(cls)`, which a Python `__new__` ends in.
        if let Some(inlined) = try_walker_inline_object_new(ctx, op, &r_args, dst_bank, dst)? {
            return Ok(inlined);
        }
    }

    // FORMAT_WITH_SPEC: an exact `int` plus a constant decimal spec
    // descends `format_int_decimal` (`format_int_or_long` /
    // `_fill_number`).  A width-less spec with no forced sign descends
    // `descr_str` instead.  Tried before the Python `__format__`
    // inline so a builtin `int.__format__` never takes that route.
    if foldable_runtime_helper == majit_ir::RuntimeHelperKind::FormatWithSpec
        && ctx.is_authoritative_executor
        && dst_bank == 'r'
        && spec_gate(SpecFold::FormatWithSpecInt, || {
            try_walker_specialize_format_with_spec_int(ctx, op, &r_args, dst)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    // FORMAT_WITH_SPEC over a receiver whose `__format__` is Python: inline
    // the resolved body in place of the opaque format residual.  Keyed off
    // the helper tag, so every other `residual_call_r_r` falls straight
    // through.
    if foldable_runtime_helper == majit_ir::RuntimeHelperKind::FormatWithSpec {
        if let Some(inlined) = try_walker_inline_format(ctx, op, code, &r_args, dst, dst_bank)? {
            return Ok(inlined);
        }
    }

    // #62: a self-recursive call the inline path declined (e.g. the
    // branchy `fib`) gets a direct `CALL_ASSEMBLER` to its own loop token
    // instead of the heavyweight func-entry
    // residency residual. Emits CALL_ASSEMBLER only where
    // `_opimpl_recursive_call` sets `assembler_call`.
    if let Some(ca) = try_walker_call_assembler_self_recursive(
        ctx,
        op,
        code,
        funcptr,
        &r_args,
        call_descr,
        foldable_runtime_helper,
        dst_bank,
        dst,
    )? {
        return Ok(ca);
    }

    // `_r_*` shape: argboxes = R-list only; argbox_types = [Ref; n].
    let argbox_types: Vec<Type> = vec![Type::Ref; r_args.len()];
    let allboxes = build_allboxes(
        funcptr,
        &r_args,
        &argbox_types,
        call_descr.arg_types(),
        None,
    );
    if let Err(e) = ensure_residual_call_args_bound(&allboxes, op.pc) {
        if fbw_debug_abort_enabled() {
            let len_pc = op.pc + 1 + 1;
            let n = code[len_pc] as usize;
            let regs: Vec<u8> = code[len_pc + 1..len_pc + 1 + n].to_vec();
            let funcaddr = ctx.trace_ctx.box_value(funcptr).and_then(|v| match v {
                majit_ir::Value::Int(n) => Some(n as u64),
                _ => None,
            });
            eprintln!(
                "[fbw-unbound] pc={} regs={:?} r_args={:?} func={:?} runtime_helper={:?}",
                op.pc,
                regs,
                r_args,
                funcaddr.map(|a| format!("{a:#x}")),
                ei.runtime_helper,
            );
        }
        return Err(e);
    }

    // Optional diagnostic for iRd-shape residual calls.  The STORE_SUBSCR
    // specialization keys on a fn-pointer match against `bh_store_subscr_fn`
    // plus `r_args.len() == 3` with `dst_bank == 'v'`; logging raw addresses
    // here makes mismatches visible without affecting production when the
    // env var is unset.
    if crate::probe_subscr_enabled() {
        let funcptr_addr = ctx.trace_ctx.box_value(funcptr).and_then(|v| match v {
            majit_ir::Value::Int(n) => Some(n as u64),
            _ => None,
        });
        let arg_addrs: Vec<Option<u64>> = r_args
            .iter()
            .map(|&op| {
                ctx.trace_ctx.box_value(op).and_then(|v| match v {
                    majit_ir::Value::Ref(r) => Some(r.as_usize() as u64),
                    _ => None,
                })
            })
            .collect();
        eprintln!(
            "[MAJIT_PROBE_SUBSCR] dispatch_residual_call_iRd_kind pc={} dst_bank={} r_args.len={} funcptr_addr={:?} arg_addrs={:?}",
            op.pc,
            dst_bank,
            r_args.len(),
            funcptr_addr.map(|a| format!("{:#x}", a)),
            arg_addrs
                .iter()
                .map(|o| o.map(|a| format!("{:#x}", a)))
                .collect::<Vec<_>>(),
        );
    }

    // Drain the snapshot-capture failure the `WalkerFrameOps`
    // `generate_guard` impl latched (its `()` trait signature has no error
    // channel): a guard recorded without a resume snapshot must abort the
    // walk.
    if let Some(e) = ctx.pending_guard_snapshot_error.take() {
        return Err(e);
    }

    // StoreName/StoreGlobal: descend `typeobject.py write_cell` for an
    // in-place cell.  A replacing write still forces `version?` below.
    //
    // Two staleness bugs were fixed before enabling this unconditionally:
    // (1) the fold now eagerly applies the concrete
    // `cell.intvalue` write (journaled in [`FBW_CELL_STORE_JOURNAL`]) —
    // without it the walk's remaining concrete execution read the pre-store
    // global and the next LOAD fold's cache-hit sanity check tripped;
    // (2) `int_mutable_cell_value_descr` is a singleton `Arc` so the
    // optimizer's `cached_fields` (keyed by `descr_identity`) connects the
    // store's lazy `setfield_gc_i` to the LOAD's `getfield_gc_i` —
    // per-call fresh Arcs let `force_lazy_sets_for_guard` flush the store
    // BELOW an emitted load of the same cell (the nested module-loop
    // `i = i + 1; while i < n` read the pre-increment value and ran one
    // extra iteration).
    //
    // An exception table is a reason to skip: folding the residual drops
    // `GUARD_NOT_FORCED` / `GUARD_NO_EXCEPTION`, whose kept-stack snapshot
    // is what blackhole/peel resume uses for the live FOR_ITER iterator.
    // Without it, `ABORT_TOO_LONG` inside an inlined callee leaves a NULL
    // TOS on the portal frame (`trace_too_long_inline_multiframe`).
    if ctx.is_authoritative_executor
        && dst_bank == 'v'
        && r_args.len() == 3
        && matches!(
            ei.runtime_helper,
            majit_ir::RuntimeHelperKind::StoreName | majit_ir::RuntimeHelperKind::StoreGlobal
        )
    {
        if let (Some(&frame_opref), Some(&name_opref), Some(&value_opref)) =
            (r_args.first(), r_args.get(1), r_args.get(2))
        {
            if let (
                Some(majit_ir::Value::Ref(majit_ir::GcRef(frame_ptr))),
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_name_ptr))),
            ) = (
                ctx.trace_ctx.box_value(frame_opref),
                ctx.trace_ctx.box_value(name_opref),
            ) {
                if try_walker_store_name_cell_fold(
                    ctx,
                    op.pc,
                    ei.runtime_helper,
                    frame_ptr,
                    w_name_ptr,
                    value_opref,
                )? {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
            }
        }
    }

    // pyjitpl.py `opimpl_jit_force_quasi_immutable`, asked at the
    // residual boundary because pyre's namespace write lives inside one.
    //
    // Ordered AFTER the cell fold above (a successful in-place fold IS the
    // no-bump case) and BEFORE `try_execute_residual_call_via_executor_inner`, so
    // nothing has been applied when the abort fires and the resume re-runs the
    // whole opcode cleanly. Executing first — the order `do_not_in_trace_call`
    // uses for its own contract — would double-apply the store or the delete.
    if ctx.is_authoritative_executor
        && dst_bank == 'v'
        && try_walker_force_quasi_immut_namespace_write(ctx, ei.runtime_helper, &r_args).is_some()
    {
        crate::state::note_force_quasi_immut_abort();
        prepare_force_quasi_immutable_abort(ctx, op.pc);
        return Err(DispatchError::ForceQuasiImmutable { pc: op.pc });
    }

    // pyjitpl.py OS_NOT_IN_TRACE guard — see helper docstring
    // for the convergence rationale.
    if let Some(outcome) =
        do_not_in_trace_call_result(ctx, ei, &allboxes, call_descr, dst_bank, op.pc)?
    {
        return Ok((outcome, op.next_pc));
    }
    // pyjitpl.py OS_JIT_FORCE_VIRTUAL — `_do_jit_force_virtual`.
    if let Some(outcome) = walker_do_jit_force_virtual(ctx, ei, &allboxes, dst, dst_bank, op.pc)? {
        return Ok((outcome, op.next_pc));
    }

    if ctx.is_authoritative_executor
        && r_args.len() == 1
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::Truth
    {
        // A TO_BOOL / POP_JUMP truth residual walks
        // `opcode_ops::truth_value` (`is_true`). That elides the may-force
        // call whose force/exc guards mis-resume the kept short-circuit
        // stack (`(i % 7) and ...`, and the boxed bool a COMPARE_OP leaves
        // for `if a == b:`). TO_BOOL's `newbool` half is
        // `residual_call_ir_r` (`try_walker_newbool_from_truth_int`).
        if let Some(outcome) = try_walker_orthodox_truth(ctx, op.pc, r_args[0], dst, dst_bank)? {
            return Ok((outcome, op.next_pc));
        }
        // `is_true_lookup` is `dont_look_inside`. An overriding Python
        // `__bool__` is inlined here, the way `len` inlines `__len__`,
        // instead of recording the lookup as RandomEffects. The inline
        // writes the raw truth int, so only the POP_JUMP (`'i'`) residual.
        if dst_bank == 'i'
            && let Some(routed) = try_walker_inline_truth_bool(ctx, op, code, &r_args, dst)?
        {
            return Ok(routed);
        }
    }

    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && r_args.len() == 1
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::UnaryInvert
    {
        if let Some(outcome) = try_walker_orthodox_unary_invert(ctx, op.pc, &r_args, dst, dst_bank)?
        {
            return Ok((outcome, op.next_pc));
        }
    }

    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && r_args.len() == 1
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::UnaryPositive
    {
        if let Some(outcome) = try_walker_orthodox_unary_pos(ctx, op.pc, &r_args, dst, dst_bank)? {
            return Ok((outcome, op.next_pc));
        }
    }

    // BINARY_SLICE walks `runtime_ops::binary_slice_values_inner` so
    // `is_list` / `is_str` / `is_tuple` are recorded guards and a custom
    // `__index__` is the body's `eval_slice_index`. Bytes / bytearray /
    // user `__getitem__` stay in `binary_slice_getitem_fallback`. Not a
    // spec-fold row.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && r_args.len() == 3
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::BinarySlice
    {
        if let Some(outcome) = try_walker_orthodox_binary_slice(ctx, op, &r_args, dst, dst_bank)? {
            return Ok((outcome, op.next_pc));
        }
    }

    // STORE_SUBSCR `list[int] = value` walks `w_list_setitem_inner`,
    // eliding the `CALL_MAY_FORCE` that would force the virtualizable every
    // iteration.  Falls through to the generic residual otherwise (SAFE).
    // Full-body walks only: the eager store rides `FBW_STORE_JOURNAL`,
    // whose commit/rollback epilogues run on FBW walk ends.
    if ctx.is_authoritative_executor
        && dst_bank == 'v'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::StoreSubscr
    {
        if try_walker_orthodox_store_subscr(ctx, op.pc, &r_args)?.is_some() {
            return continue_after_no_driver_finishframe(ctx, op.next_pc, op.pc);
        }
        if let Some(outcome) = try_walker_orthodox_setslice(ctx, op.pc, &r_args, dst, dst_bank)? {
            fbw_mark_foriter_body_effect_since_consume();
            fbw_bump_executed_effect("setslice_descent");
            return Ok((outcome, op.next_pc));
        }
        if ctx.trace_ctx.is_bridge_trace && fbw_debug_abort_enabled() {
            eprintln!(
                "[fbw-store-fallthrough] bridge STORE_SUBSCR fell to GENERIC residual at pc={} \
                 (specialization declined — unjournaled concrete store)",
                op.pc
            );
        }
    }

    // STORE_SLICE walks `runtime_ops::store_slice_values`: the slice object
    // and `space.setitem` down to the strategy's `setslice`.
    if ctx.is_authoritative_executor
        && dst_bank == 'v'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::StoreSlice
        && let Some(outcome) = try_walker_orthodox_store_slice(ctx, op.pc, &r_args, dst, dst_bank)?
    {
        fbw_mark_foriter_body_effect_since_consume();
        fbw_bump_executed_effect("store_slice_descent");
        return Ok((outcome, op.next_pc));
    }

    // GET_ITER records `W_Range.descr_iter` (`RANGE_ITER_DESCENT`) for
    // exact `range`, `iter_w` for exact `zip` / `map` / `filter`,
    // `descr_iter` for exact sequence iterators,
    // `W_AbstractRangeIterator.descr_iter` for exact range iterators,
    // and `GeneratorIterator.descr__iter` for exact generators.
    // Not a spec-fold row — HelperDescent, the `newdict` twin.
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::GetIter
    {
        if let Some(outcome) = try_walker_orthodox_get_iter(ctx, op.pc, &r_args, dst, dst_bank)? {
            return Ok((outcome, op.next_pc));
        }
        // The instance arm of `iter`: a user class's `__iter__` is Python, and
        // left residual it costs an interpreter frame and the virtualref
        // bracket that forces the caller's, once per `for` statement.
        if let Some(outcome) = spec_gate(SpecFold::InstanceIter, || {
            try_walker_specialize_instance_iter(ctx, op, code, &r_args, dst, dst_bank)
        })? {
            return Ok(outcome);
        }
    }

    // Range, list and zip FOR_ITER descend the iterator's own `next`.
    // The user-instance route below separately enters a Python `__next__`;
    // remaining iterator families retain the residual and its Python semantics.
    // In particular, a generic W_SeqIterObject must stay residual: its PyPy
    // `W_SeqIterObject.descr_next` frame catches IndexError from `__getitem__`
    // and turns it into iterator exhaustion.  Inlining only `__getitem__`
    // drops that catch frame, so GUARD_NO_EXCEPTION leaks IndexError on deopt.
    // The specialization supplies the same Ref result that the residual would,
    // including NULL for exhaustion, so the codewriter's trailing
    // GuardNonnull remains the only loop-exit guard.
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::ForIterNext
    {
        // `next` moves the cursor of a sequence or range iterator, and the
        // routes below keep that move out of the journals a rewind region
        // rolls back (`fbw_gc_store_journal_keep_since`). Generators and
        // instances refuse inside their own routes.
        if let Some(&iter_op) = r_args.first()
            && walker_concrete_ref_object(ctx, iter_op).is_some_and(|iter| {
                fbw_bridge_iter_journalable(iter)
                    || unsafe { pyre_object::functional::is_range_iter(iter) }
            })
        {
            fbw_binop_rewind_refuse_commit(ctx, op.pc, Some(iter_op))?;
        }
        // A machine-int range iterator records its class's `next`.
        // Not a spec-fold row.
        if let Some(item_op) = try_walker_orthodox_range_iter_next(ctx, op.pc, &r_args, dst_bank)? {
            return continue_after_helper_result_dest(
                ctx, op.pc, op.next_pc, dst, dst_bank, item_op,
            );
        }
        // Every list iterator records `W_FastListIterObject.descr_next`
        // (`list_iter_descr_next`) by sub-walking the interpreter body.
        // Not a spec-fold row.
        if let Some(item_op) =
            try_walker_orthodox_list_iter_next(ctx, op.pc, op.next_pc, &r_args, dst, dst_bank)?
        {
            return continue_after_helper_result_dest(
                ctx, op.pc, op.next_pc, dst, dst_bank, item_op,
            );
        }
        // Exact `zip` records `W_Zip.next_w` (`zip_two_tuple_next` /
        // `zip_next_method`). Inner `space.next` (`descroperation.py next`)
        // is the type dispatch; a raising `__next__` is CALL-level `SubRaise`
        // (`try_walker_orthodox_zip_new`). Not a spec-fold row.
        if let Some(item_op) = try_walker_orthodox_zip_next(ctx, op.pc, &r_args, dst, dst_bank)? {
            write_residual_call_result_to_dst(ctx, op.pc, dst, dst_bank, item_op)?;
            return Ok((DispatchOutcome::Continue, op.next_pc));
        }
        if let Some(inlined) = spec_gate(SpecFold::InstanceNext, || {
            try_walker_specialize_instance_next(ctx, op, code, &r_args, dst, dst_bank)
        })? {
            return Ok(inlined);
        }
        // A suspended generator is neither a C-level iterator nor a user-class
        // instance, so neither route above sees it and the residual advances
        // it by calling back into the interpreter.
        if let Some(resumed) = spec_gate(SpecFold::GeneratorNext, || {
            try_walker_specialize_generator_next(
                ctx, op, funcptr, &r_args, call_descr, dst, dst_bank,
            )
        })? {
            return Ok(resumed);
        }
    }

    // Emit MAKE_FUNCTION's `Function.__init__` as New + SetField so a `def` in a
    // loop body virtualizes away instead of allocating through the opaque
    // residual.  Falls through to the residual for every shape the emit cannot
    // reproduce constant-for-constant (SAFE — never declined).
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::MakeFunction
        && spec_gate(SpecFold::MakeFunction, || {
            try_walker_specialize_make_function(ctx, op.pc, &r_args, dst, dst_bank)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    // #195 / #73: virtualize an arity-2 plain-int BUILD_TUPLE
    // (`newtuple_from_array`) by descending `w_specialised_tuple_ii_new`
    // (`makespecialisedtuple2` `Cls_ii`). `fuse_boxing_alloc` records
    // `new_with_vtable` + `value0` / `value1`, so the backing array and the
    // partner UNPACK_SEQUENCE reads DCE to a pure-int loop. Falls through
    // to the opaque residual for any other shape (SAFE — never declined).
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::NewtupleFromArray
        && spec_gate(SpecFold::Newtuple, || {
            try_walker_specialize_newtuple(ctx, op.pc, &r_args, dst, dst_bank)
        })?
        .is_some()
    {
        // Dest is the boxed `makespecialisedtuple2` result; `_interpret`
        // checks after that write (`finishframe` / `make_result_of_lastop`).
        return continue_after_no_driver_finishframe(ctx, op.next_pc, op.pc);
    }

    // The arities `makespecialisedtuple2` does not claim take the canonical
    // array-backed `W_TupleObject` shape instead, so a non-escaping BUILD_TUPLE
    // of any width folds away rather than allocating through the opaque
    // residual.  Reached only after the `spec_ii` fold above declines; falls
    // through to the residual for any shape it cannot reproduce (SAFE — never
    // declined).
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::NewtupleFromArray
        && spec_gate(SpecFold::NewtupleObject, || {
            try_walker_specialize_newtuple_object(ctx, op.pc, &r_args, dst, dst_bank)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    // #171: virtualize a non-escaping BUILD_LIST (`newlist_from_array`) by
    // decomposing it into the `opimpl_newlist` shape (`pyjitpl.py`) —
    // `new_with_vtable` + `new_array` + `setarrayitem_gc` + `setfield_gc` —
    // choosing the storage strategy from the concrete element shadows exactly
    // like `w_list_new` / `list_strategy_for`, so the traced object matches what
    // the blackhole rebuilds on deopt.  Falls through to the opaque residual
    // for any shape it cannot reproduce faithfully (empty list, non-const
    // array length, an element without a concrete Ref shadow) — SAFE, never
    // declined.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::NewlistFromArray
        && spec_gate(SpecFold::Newlist, || {
            try_walker_specialize_newlist(ctx, op.pc, &r_args, dst, dst_bank)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    // `make_empty_list`. The hand fold above declines length 0; this walks
    // the interpreter body instead. Not a spec-fold row.
    if foldable_runtime_helper == majit_ir::RuntimeHelperKind::NewlistFromArray {
        match try_walker_orthodox_empty_newlist(ctx, op.pc, &r_args, dst, dst_bank) {
            Ok(Some(outcome)) => return Ok((outcome, op.next_pc)),
            Ok(None) => {}
            Err(error) => return Err(error),
        }
    }

    // BUILD_MAP 0 (`{}`) is `space.newdict()` (`pyopcode.py BUILD_MAP`).
    // Descend `newdict_empty` (`allocate_and_init_instance` empty-dict arm)
    // so the trace records `new_with_vtable` + dstorage/dstrategy, matching
    // PyPy.  Not a spec-fold row — HelperDescent, the `newfloat` twin.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::NewEmptyDict
    {
        if let Some(outcome) = try_walker_orthodox_newdict(ctx, op, dst, dst_bank)? {
            return Ok((outcome, op.next_pc));
        }
    }

    // #171: specialize `lst.append(x)` so its array ops reach the trace,
    // replacing the opaque `bh_call_fn` residual (orthodox descent of the
    // real `w_list_append` body; see `try_walker_orthodox_list_append`).  The
    // call arrives as `CallFn` with `dst_bank == 'r'` (the None result is a
    // Ref, not void) and `r_args = [bound-method, PY_NULL, value]`.  Falls
    // through to the residual for any non-matching shape (SAFE).  The eager append rides
    // `FBW_LIST_EFFECT_JOURNAL`, whose commit/rollback epilogues run on FBW walk
    // ends (same lifecycle as the STORE_SUBSCR store journal).
    //
    // Both loop and function-entry (no-loop) traces are eligible.  A
    // no-loop helper compiled from entry (e.g. `def push(a, v): a.append(v)`
    // called in a hot loop) traces with `header_pc == 0`; its spare-capacity
    // guard's resume reconstructs the receiver from the call-site coordinate
    // published below (`collect_outer_active_boxes` at the CALL py_pc), which
    // preserves the receiver local across the fold's mid-statement guards in
    // both trace kinds.  The earlier loop-only restriction was a carryover
    // from the retired hand-rolled fold (#227), whose function-entry exit
    // layout dropped the receiver; the orthodox descent's resume coordinate
    // does not, verified by a two-list alternating-receiver append stress
    // (any wrong receiver box corrupts the cross-checked lists) and the
    // parity suite folding function-entry helper appends on both backends.
    // Inside an inlined callee the same descent runs only when
    // `walker_inline_guard_resumes_in_callee` holds.  `w_list_append_inner`
    // is a transparent helper: `walker_capture_transparent_helper_snapshot`
    // appends a helper section and the paused Python CALL sits at `next_pc`
    // dest-cleared (`compute_inline_caller_frame`). A shorter parent chain
    // still collapses onto `entry_py_pc` / `outer_active_boxes` and stays on
    // the residual, whose resume is past the call.
    // #171 ORTHODOX descent: descend the real `w_list_append` body,
    // recording its array ops native.
    // A recognition or body-sub-walk decline falls through to the generic
    // residual below.
    let list_append_inline_ok =
        !ctx.fbw_mode.inline_subwalk || walker_inline_guard_resumes_in_callee(ctx);
    if ctx.is_authoritative_executor
        && list_append_inline_ok
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && try_walker_orthodox_list_append(ctx, code, op, &r_args, dst)?.is_some()
    {
        apply_inlined_call_stack_effect_after_success(
            ctx,
            &r_args,
            dst_bank,
            dst,
            &DispatchOutcome::Continue,
            op.pc,
        );
        return continue_after_no_driver_finishframe(ctx, op.next_pc, op.pc);
    }

    // #171 ORTHODOX descent for the LIST_APPEND opcode (comprehension append,
    // e.g. `[f(x) for x in xs]`).  The codewriter lowers LIST_APPEND to a void
    // `jit_list_append(list, value)` residual tagged `ListAppendValue` (the
    // list is the peeked receiver, the value the popped operand — no
    // bound-method callable), so it arrives with `dst_bank == 'v'`.  Fold it
    // through the same `w_list_append` descent as the CallFn method-call form.
    // Same inline resume gate as the CallFn form (`list_append_inline_ok`).
    if ctx.is_authoritative_executor
        && list_append_inline_ok
        && dst_bank == 'v'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::ListAppendValue
    {
        // Descend `w_list_append_inner` (`ll_append` / `_ll_list_resize_ge`)
        // so the walk records `conditional_call` + `setarrayitem`. Fall
        // through to the generic `jit_list_append` residual when recognition
        // or the body walk declines. The commit journals the append
        // (`fbw_list_journal_push_append`) so `fbw_store_journal_rollback`
        // rewinds it on abort; the generic executor records the same
        // pre-append length before running `jit_list_append`. The decline
        // point is side-effect-free — it declines BEFORE emitting any IR.
        if try_walker_orthodox_list_append_opcode(ctx, code, op, &r_args, dst)?.is_some() {
            return continue_after_no_driver_finishframe(ctx, op.next_pc, op.pc);
        }
    }

    // `frame_locals_proxy::proxy_list_append(list, item)` returns the list.
    // The wrapper stays `dont_look_inside` so the slot scan does not follow
    // `w_list_lock` into `list.__init__`. Descend `w_list_append_inner` for
    // that one append and write the list back. A decline keeps the wrapper.
    if ctx.is_authoritative_executor
        && list_append_inline_ok
        && dst_bank == 'r'
        && try_walker_orthodox_proxy_list_append(ctx, code, op, funcptr, &r_args, dst)?.is_some()
    {
        return continue_after_no_driver_finishframe(ctx, op.next_pc, op.pc);
    }

    // PyPy traces through builtin `getattr` into a property's Python getter.
    // The ordinary LOAD_ATTR spelling has the same inline route above; keep
    // the builtin spelling on it too, including lone-surrogate names carried
    // by PyPy's RPython-string representation.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && let Some(inlined) =
            try_walker_inline_builtin_getattr_property(ctx, op, code, &r_args, dst)?
    {
        return Ok(inlined);
    }

    // `getattr(type, name)` whose class-MRO value is returned unchanged:
    // pin receiver, name, and the receiver version, then use the green value.
    // Non-matching shapes fall through to the generic residual.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && spec_gate(SpecFold::BuiltinTypeGetattr, || {
            try_walker_specialize_builtin_type_getattr(ctx, code, op, &r_args, dst)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    // The same call on an ordinary instance: `getattr(obj, "name")` reaches the
    // one `space.getattr` that `obj.name` does, so it folds to the instance
    // read instead of an opaque MRO-walk residual.  Runs after the type form,
    // which answers the receiver the instance-shape read declines.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && let Some(outcome) = spec_gate(SpecFold::BuiltinGetattr, || {
            try_walker_specialize_builtin_getattr(ctx, code, op, &r_args, dst)
        })?
    {
        return Ok((outcome, op.next_pc));
    }

    // An exact `range(...)` records `W_Range.descr_new` (`RANGE_NEW_*_DESCENT`)
    // with the raw bound boxes. The leaf applies `space.index` and the
    // zero-step `ValueError`. Not a spec-fold row — HelperDescent, the
    // `newfloat` twin. `HelperReturn::CallResult` like GET_ITER: a
    // raising `__index__` is `finishframe_exception`, not a residualized
    // CALL whose dest was never written.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && let Some(outcome) = try_walker_orthodox_range_new(ctx, code, op, &r_args, dst)?
    {
        return Ok((outcome, op.next_pc));
    }

    // An exact `zip(...)` with a constant nargs <= 2 records
    // `W_Zip___new__` / `build_iterators_from_args` (`ZIP_NEW_DESCENT`).
    // The leaf is the generic `space.iter` loop; `w_zip_allocate` boxes
    // the instance. Not a spec-fold row — HelperDescent, the RANGE_NEW
    // twin. `HelperReturn::CallResult` like GET_ITER / RANGE_NEW.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && let Some(outcome) = try_walker_orthodox_zip_new(ctx, code, op, &r_args, dst)?
    {
        return Ok((outcome, op.next_pc));
    }

    // `sys._getframe()` / `sys._getframe(depth)` : publish the per-level red
    // frame directly, the shape upstream's
    // `@jit.look_inside_iff(jit.isconstant(depth))` produces by tracing the
    // constant-depth walk through.  Like the `locals()` arm this runs BEFORE
    // `try_execute_residual_call_via_executor_inner` arms the vable token protocol,
    // which is the point: `getframe`'s `mark_as_escaped` / frame forces clear
    // that token from inside the residual and cost the loop.  Armed audit
    // hooks stay on this arm too: the walk is still in the trace and only
    // `trigger_audit_events` is residual.  Any non-matching shape falls
    // through to the generic residual (SAFE).
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && let Some(outcome) = spec_gate(SpecFold::SysGetframe, || {
            try_walker_specialize_sys_getframe(ctx, code, op, &r_args, dst)
        })?
    {
        return Ok((outcome, op.next_pc));
    }

    // Ahead of the `bare_super_call` re-route, which sits with the other
    // substitutions below and is what a decline here falls through to.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && spec_gate(SpecFold::BareSuperVirtual, || {
            try_walker_specialize_bare_super_virtual(ctx, code, op, &r_args, dst)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && spec_gate(SpecFold::TwoArgSuperCall, || {
            try_walker_specialize_two_arg_super_call(ctx, code, op, &r_args, dst)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && try_walker_orthodox_float_call(ctx, code, op, &r_args, dst)?.is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && try_walker_orthodox_complex_call(ctx, code, op, &r_args, dst)?.is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && try_walker_orthodox_str_call(ctx, code, op, &r_args, dst)?.is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    // A `raise Type` / `raise Type(args)` of a canonical builtin exception
    // class arrives as a `CallFn` that constructs the exception, and a
    // `RaiseVarargs` (`bh_normalize_raise_varargs_with_frame`) that publishes
    // it.  The construct fold (`try_walker_trace_exception_new`) emits the
    // inline virtualizable `NewWithVtable` + SetField shape instead of the
    // opaque `bh_call_fn` constructor call (mirrors the retired trait-side
    // constructor fold); the raise fold (`try_walker_trace_raise_builtin`)
    // then skips the residual publish for a freshly-built exception with no
    // `from` cause. Together they drop the two may-force calls (construct +
    // normalize) so the exception virtualizes and DCEs.  Any non-matching
    // shape falls through to the generic residual (SAFE).
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && try_walker_trace_exception_new(ctx, code, op, &r_args, dst)?.is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    // The construct fold declined: an exception class whose `__new__` and
    // `__init__` are both builtin gateways descends `descr_call` like any
    // other class.
    if foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && let Some(inlined) =
            try_walker_inline_exception_type_call(ctx, op, code, 1, &r_args, dst_bank, dst)?
    {
        return Ok(inlined);
    }
    // `BaseException___reduce___impl`: `(cls, args)` when `w_dict` is
    // NULL, `(cls, args, dict)` when the pointer is set. Residual
    // `bh_call_fn(__reduce__)` otherwise forces the virtual exception
    // (`exception_reduce`).
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn
        && spec_gate(SpecFold::ExceptionReduce, || {
            try_walker_specialize_exception_reduce(ctx, code, op, &r_args, dst)
        })?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::RaiseVarargs
        && r_args.is_empty()
        && ctx.frame_state.borrow().current_exception_seed.is_some()
    {
        let seed = ctx.frame_state.borrow().current_exception_seed.unwrap();
        let concrete = ctx.frame_state.borrow().current_exception_seed_concrete;
        if !concrete.is_null() && unsafe { pyre_object::is_exception(concrete) } {
            // `RAISE_VARARGS 0` may use the normalizing nullary helper rather
            // than the raw current-exception helper.  A bridge seed is already
            // a live BaseException, so the helper's successful result is the
            // pending fieldbox itself; retaining that OpRef keeps the value
            // loop-variant in the bridge namespace.
            ctx.trace_ctx.set_opref_concrete(
                seed,
                majit_ir::Value::Ref(majit_ir::GcRef(concrete as usize)),
            );
            write_residual_call_result_to_dst(ctx, op.pc, dst, 'r', seed)?;
            return Ok((DispatchOutcome::Continue, op.next_pc));
        }
    }
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::RaiseVarargs
        && try_walker_trace_raise_builtin(ctx, code, op, &r_args, dst)?.is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    // Lower the PUSH_EXC_INFO / POP_EXCEPT
    // exc-info-stack residuals to GETFIELD_GC_R / SETFIELD_GC on the EC's
    // `sys_exc_value` slot, and consume the interpreter-only propagation-root
    // clear without recording a runtime CallN. Recognised by the
    // codewriter-stamped `runtime_helper` tag (not a funcptr address — the
    // residual calls the cross-crate
    // `cpu.{get,set}_current_exception_fn` / `cpu.restore_exc_info_fn`
    // wrappers).  A balanced PUSH save + POP restore on the same descr-
    // identity field is dead-store-eliminated by the heap optimizer, so a
    // non-escaping exception (built + raised + caught in one trace) stays
    // virtual and DCEs — eliding the per-iteration `set_current_exception`
    // CALL that otherwise forces the exception to materialize.
    if ctx.is_authoritative_executor
        && matches!(
            ei.runtime_helper,
            majit_ir::RuntimeHelperKind::GetCurrentException
                | majit_ir::RuntimeHelperKind::CurrentExceptionOrNone
                | majit_ir::RuntimeHelperKind::SetCurrentException
                | majit_ir::RuntimeHelperKind::RestoreExcInfo
                | majit_ir::RuntimeHelperKind::ClearInFlightException
        )
        && try_walker_lower_exc_info_residual(
            ctx,
            code,
            op,
            ei.runtime_helper,
            &r_args,
            dst_bank,
            dst,
        )?
        .is_some()
    {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    if try_fold_registered_symbolic_residual(ctx, &allboxes, op.pc, dst, dst_bank)? {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }

    // Reuse the `super()` substitution consulted before the
    // builtin-wrapper descent. A second `spec_gate` would double the
    // consulted count.
    let skip_indirect = direct_subst.is_some();
    let (funcptr, descr, allboxes) = match direct_subst {
        Some(subst) => (subst.funcptr, subst.descr, subst.allboxes),
        None => (funcptr, descr, allboxes),
    };
    let ei = descr
        .as_call_descr()
        .ok_or(DispatchError::ResidualCallDescrNotCallDescr {
            pc: op.pc,
            descr_index,
        })?
        .get_extra_info();
    // `do_residual_or_indirect_call` (`pyjitpl.py`) before `do_residual_call`.
    if !skip_indirect
        && let Some(outcome) = try_do_residual_or_indirect_call(
            ctx,
            op.pc,
            op.next_pc,
            funcptr,
            &[],
            &r_args,
            &[],
            dst,
            dst_bank,
            ei,
        )?
    {
        return Ok(outcome);
    }

    // `descr.py CallDescr.create_call_stub`: `do_residual_call` runs the
    // stub of the funcptr's type, not the raw pointer. A substituted funcptr
    // is a word function already, called with its own descr.
    let through_stub = if skip_indirect {
        None
    } else {
        fn_ptr_stub_subst(ctx, descr_index, native_funcptr, &allboxes)
    };
    let (funcptr, descr, allboxes) = match through_stub {
        Some(subst) => (subst.funcptr, subst.descr, subst.allboxes),
        None => (funcptr, descr, allboxes),
    };
    let call_descr = descr
        .as_call_descr()
        .ok_or(DispatchError::ResidualCallDescrNotCallDescr {
            pc: op.pc,
            descr_index,
        })?;
    let descr_key = descr.index();
    let ei = call_descr.get_extra_info();

    // pyjitpl.py forces-branch sub-case: when the descr's
    // `call_release_gil_target` is a non-NULL `(realfuncaddr, saveerr)`
    // pair, route through `direct_call_release_gil` which records
    // `CALL_RELEASE_GIL_*` with the upstream-shape arglist
    // `[savebox, funcbox] + argboxes[1:]` (pyjitpl.py).  All
    // other forces-branch paths (CALL_MAY_FORCE_*, the loopinvariant
    // sub-case below, the elidable branch, the default branch) come
    // out of `select_residual_call_opcode`.
    // pyjitpl.py forces-branch sub-case, ahead of the release-gil one:
    //     if effectinfo.oopspecindex == effectinfo.OS_LIBFFI_CALL:
    //         resbox = self.metainterp.direct_libffi_call(allboxes, c_result, descr)
    //     if resbox is None: ...release_gil / may_force...
    // A decline lands on exactly that fallthrough.
    let libffi_recorded = if ei.oopspecindex == majit_ir::OopSpecIndex::LibffiCall {
        match direct_libffi_call(
            ctx,
            ei,
            &allboxes,
            call_descr,
            dst_bank,
            dst,
            op.pc,
            op.next_pc,
            "dispatch_residual_call_iRd_kind",
        )? {
            LibffiCallOutcome::Raised(outcome) => return Ok((outcome, op.next_pc)),
            LibffiCallOutcome::Recorded => true,
            LibffiCallOutcome::Declined => false,
        }
    } else {
        false
    };
    if libffi_recorded {
        // `direct_libffi_call` recorded the specialized call and both of the
        // forces branch's guards.
    } else if ei.is_call_release_gil() {
        if let Some(outcome) = direct_call_release_gil(
            ctx,
            ei,
            &allboxes,
            descr.clone(),
            call_descr,
            dst_bank,
            dst,
            op.pc,
            op.next_pc,
            "dispatch_residual_call_iRd_kind",
        )? {
            return Ok((outcome, op.next_pc));
        }
    } else if let Some(cached) = loopinvariant_lookup(ctx, ei, descr_key, funcptr) {
        // pyjitpl.py EF_LOOPINVARIANT short-circuit. The
        // cached path emits no IR op and no guard, so result-before-
        // guard ordering is moot — write the dst eagerly.
        write_residual_call_result_to_dst(ctx, op.pc, dst, dst_bank, cached)?;
    } else {
        let (call_opcode, can_raise, emit_guard_not_forced) =
            select_residual_call_opcode(ei, dst_bank, "dispatch_residual_call_iRd_kind");
        // `do_residual_call`: preparation, the concrete call, then
        // `vrefs_after_residual_call`, then `direct_call_may_force`.
        let recorded_residual = finish_dispatch_residual_call(
            ctx,
            snapshot_pc,
            resume_after,
            "dispatch_residual_call_iRd_kind",
            call_opcode,
            can_raise,
            emit_guard_not_forced,
            funcptr,
            &allboxes,
            call_descr,
            descr.clone(),
            ei,
            dst,
            dst_bank,
            &r_args,
            true,
        )?;
        let recorded = recorded_residual.recorded;
        let is_list_wb = recorded_residual.is_list_wb;
        let resid_raised = recorded_residual.raised;
        let can_raise = recorded_residual.can_raise;
        // pyjitpl.py `metainterp.generate_guard(rop.GUARD_NOT_FORCED)`
        // — unconditionally on the forces-virtual-or-virtualizable branch.
        // The walker omits the `vable_after_residual_call(funcbox)`
        // short-circuit (`pyjitpl.py`): the residual-call execution
        // path's heap-token bracket already detects a vable escape and
        // surfaces `VableEscapedDuringResidualCall` before this guard is
        // emitted.
        // #73: maintain the `-live-` AFTER anchor.  A
        // residual-call guard reads its resume point at `self.pc` (the
        // `-live-` trailing the call, `pyjitpl.py`).  `resume_after` is the
        // first byte after the residual_call opcode, which the
        // `[funcptr, Call, -live-]` layout (jitcode.rs) makes the trailing
        // `-live-` byte; for the shared `dispatch_bytecode` residual, which is
        // out of line, it is the in-loop coordinate after `goto L_shared`
        // (a capture at `op.pc` would publish `last_instr` from the last
        // opcode's floor).  Set it for the rest of this step, including
        // `GUARD_NO_EXCEPTION` when `!emit_guard_not_forced`.
        ctx.live_after_jit_pc = resume_after;
        if emit_guard_not_forced {
            ctx.trace_ctx.record_guard(OpCode::GuardNotForced, &[]);
            walker_capture_snapshot_for_last_guard(ctx, op.pc)?;
        }
        // `metainterp.handle_possible_exception()` —
        // emits `GUARD_EXCEPTION(exc_type)` when the recording-time
        // helper raised (pinning the class for guard recovery), else
        // `GUARD_NO_EXCEPTION`.  The capture ports
        // `capture_resumedata(after_residual_call=True)`
        // (keyed on the guard opcode) so the
        // optimizer's `store_final_boxes_in_guard` finds a
        // `rd_resume_position` advanced *past* the call.
        // `COND_CALL_GC_WB` cannot raise (`resoperation.py`).
        if can_raise && !is_list_wb {
            if resid_raised {
                walker_record_guard_exception_scoped(
                    ctx,
                    snapshot_pc,
                    GuardCaptureScope {
                        residual_call_catch_resume: true,
                        ..GuardCaptureScope::default()
                    },
                )?;
                // `handle_possible_exception` routes
                // the raising branch through `finishframe_exception()`
                // immediately after emitting `GUARD_EXCEPTION`, so the
                // remaining bytes of the arm never run.  Surface the
                // outcome to `walk_loop` as `SubRaise`: at top-level it
                // emits the outer `FINISH(exc)` and Terminates the trace;
                // at sub-walk depth it propagates up to the caller's
                // `inline_call_*` handler.  Continuing past this point
                // would record dead arm IR (e.g. the arm's tail
                // `*_return`) onto an exception path and confuse the
                // optimizer's guard-fail snapshot.
                let exc = ctx
                    .last_exc_value()
                    .expect("resid_raised implies last_exc_value seeded by the Err branch");
                let exc_concrete = ctx.last_exc_value_concrete();
                return Ok((DispatchOutcome::SubRaise { exc, exc_concrete }, op.next_pc));
            } else {
                ctx.trace_ctx.record_guard(OpCode::GuardNoException, &[]);
                // Request that this residual call's no-exception-guard resume
                // route through the call's OWN post-call catch
                // (`GuardCaptureScope::residual_call_catch_resume`).  The
                // snapshot helper carries the call's jitcode offset only when
                // the CALL pc is actually covered by the code's exception table
                // (checked in `walker_capture_snapshot_for_last_guard_impl`);
                // an uncovered residual keeps the generic fallthrough resume.
                // See the scope field's doc.  Shared waj captures at the
                // `goto`, whose py_pc is this opcode, not the residual.
                capture_residual_guard_at(ctx, snapshot_pc, true)?;
            }
        }

        // pyjitpl.py `heapcache.call_loopinvariant_now_known`:
        // populate the cache so a subsequent matching call short-
        // circuits via the lookup above.  No-op for non-loopinvariant
        // EI per `loopinvariant_now_known`'s extraeffect check.
        //
        // Skip on `resid_raised`: caching a `recorded` OpRef with no
        // stamped concrete would propagate the un-stamped value into a
        // subsequent loop iteration's `loopinvariant_lookup` hit,
        // bypassing the actual helper call.
        if !resid_raised {
            loopinvariant_now_known(ctx, ei, descr_key, funcptr, recorded);
        }
    }

    apply_inlined_call_stack_effect_after_success(
        ctx,
        &r_args,
        dst_bank,
        dst,
        &DispatchOutcome::Continue,
        op.pc,
    );
    Ok((DispatchOutcome::Continue, op.next_pc))
}

#[allow(non_snake_case)]
pub(crate) fn dispatch_residual_call_iIRd_kind<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
    dst_bank: char,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    // execute_varargs (pyjitpl.py) clear_exception at every
    // residual-call entry; see dispatch_residual_call_iRd_kind.
    let saved_last_exc_value = ctx.last_exc_value();
    let saved_last_exc_value_concrete = ctx.last_exc_value_concrete();
    let preserve_last_exc_for_handler =
        saved_last_exc_value.is_some() && reads_last_exc_before_next_catch(code, op.next_pc);
    if !preserve_last_exc_for_handler {
        clear_walk_exception(ctx);
    }
    let native_funcptr = read_int_reg(code, op, 0, ctx)?;
    let (i_args, i_width) = read_int_var_list(code, op, 1, ctx)?;
    let (mut r_args, r_width) = read_ref_var_list(code, op, 1 + i_width, ctx)?;
    let descr_offset = 1 + i_width + r_width;
    let descr_index = decode_descr_index(code, op, descr_offset);
    let descr = read_descr(code, op, descr_offset, ctx)?;
    let funcptr = word_funcptr(ctx, descr_index, native_funcptr);
    let original_call_descr =
        descr
            .as_call_descr()
            .ok_or(DispatchError::ResidualCallDescrNotCallDescr {
                pc: op.pc,
                descr_index,
            })?;
    // Copy the recognition tag out of the descr borrow now: the DELETE_ATTR
    // fold gate below runs after the StoreAttr arm's `descr = specialized_
    // descr` reassignment, which the live `original_call_descr` borrow would
    // otherwise forbid (E0506).
    let runtime_helper_kind = original_call_descr.get_extra_info().runtime_helper;
    // Do this before the fold block below and before `_build_allboxes`: both
    // consumers must observe the same per-MIFrame namespace.  In particular,
    // the portal codewriter deliberately supplies NULL as a hint placeholder;
    // delaying replacement until the generic residual path makes the
    // LoadGlobal cell fold decline on that stale value.
    replace_movable_load_global_namespace_with_frame_globals(
        ctx,
        op.pc,
        runtime_helper_kind,
        &mut r_args,
    )?;
    // Void shape `_ir_v/iIRd` (`pyjitpl.py opimpl_residual_call_ir_v =
    // _opimpl_residual_call2`) has no `>X` dst byte; see
    // `dispatch_residual_call_iRd_kind` for the void operand-layout note.
    let dst = if dst_bank == 'v' {
        0
    } else {
        code[op.pc + 1 + descr_offset + 2] as usize
    };
    note_residual_pc_advanced(ctx, op.pc, op.next_pc);

    // RootScope::get remains a residual unless the translator proves its
    // slot/value pairing. `shadowcolor.expand_one_pop_roots` reconstructs a
    // specific live value from its root slot; equality of an input-dependent
    // index with a slot observed while tracing is not that proof.

    // Flat argboxes = i_args ++ r_args (`boxes2` argcode order).
    // Parallel argbox_types stamps each entry with its source bank so
    // `_build_allboxes`'s type-filter loops can permute correctly.
    let mut argboxes: Vec<OpRef> = Vec::with_capacity(i_args.len() + r_args.len());
    let mut argbox_types: Vec<Type> = Vec::with_capacity(i_args.len() + r_args.len());
    argboxes.extend_from_slice(&i_args);
    argbox_types.extend(std::iter::repeat(Type::Int).take(i_args.len()));
    argboxes.extend_from_slice(&r_args);
    argbox_types.extend(std::iter::repeat(Type::Ref).take(r_args.len()));
    let allboxes = build_allboxes(
        funcptr,
        &argboxes,
        &argbox_types,
        original_call_descr.arg_types(),
        None,
    );

    // TO_BOOL `newbool` (`bh_to_bool_fn` / `baseobjspace.py newbool`):
    // `residual_call_ir_r` of a raw truth Int. The preceding `truth_fn`
    // residual is `residual_call_r_i` (`try_walker_orthodox_truth`).
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && i_args.len() == 1
        && r_args.is_empty()
        && runtime_helper_kind == majit_ir::RuntimeHelperKind::Truth
    {
        if let Some(outcome) = try_walker_newbool_from_truth_int(ctx, op.pc, i_args[0], dst)? {
            return Ok((outcome, op.next_pc));
        }
    }

    if ctx.is_authoritative_executor && dst_bank == 'r' && i_args.len() == 1 && r_args.len() == 1 {
        let func_addr = match ctx.trace_ctx.box_value(funcptr) {
            Some(majit_ir::Value::Int(n)) => n,
            _ => 0,
        };
        if func_addr != 0 && NEWUTF8_FNADDRS.contains(&func_addr) {
            if let (Some(majit_ir::Value::Int(len)), Some(storage_obj)) = (
                ctx.trace_ctx.box_value(i_args[0]),
                walker_concrete_ref_object(ctx, r_args[0]),
            ) {
                if len >= 0 {
                    let boxed = pyre_object::unicodeobject::w_str_from_storage_and_length(
                        storage_obj as *mut pyre_object::unicodeobject::UnicodeValueStorage,
                        len as usize,
                    );
                    if let Some(result) =
                        try_walker_orthodox_newutf8(ctx, op.pc, r_args[0], i_args[0], boxed)?
                    {
                        // Void-bank boxed_out: dest is this write
                        // (`finishframe` / `make_result_of_lastop`).
                        write_no_driver_finishframe_dest(ctx, op.pc, op.next_pc, dst, 'r', result)?;
                        return Ok((DispatchOutcome::Continue, op.next_pc));
                    }
                }
            }
        }
    }

    // pyjitpl.py `opimpl_jit_force_quasi_immutable` must run before
    // any fold or residual applies the opcode. In particular,
    // `try_walker_specialize_store_attr` mutates `?` fields while resolving,
    // so moving this below the STORE_ATTR fold would hide the force. The abort
    // resumes by re-running the whole opcode, so no part of its write may have
    // happened yet.
    if ctx.is_authoritative_executor
        && dst_bank == 'v'
        && try_walker_force_quasi_immut_mapdict_write(
            ctx,
            op.pc,
            runtime_helper_kind,
            &i_args,
            &r_args,
        )
        .is_some()
    {
        crate::state::note_force_quasi_immut_abort();
        prepare_force_quasi_immutable_abort(ctx, op.pc);
        return Err(DispatchError::ForceQuasiImmutable { pc: op.pc });
    }

    // STORE_ATTR fold (mapdict.py): recognize an existing unboxed
    // integer slot and replace only the generic setattr residual's helper,
    // arguments, and effect.  The transformed CallN continues through the
    // ordinary record + concrete-execute path below; unsupported receivers,
    // descriptors, custom hooks, absent/boxed/float slots, and type-changing
    // values retain the original CallMayForceN unchanged.
    if ctx.is_authoritative_executor
        && original_call_descr.get_extra_info().runtime_helper
            == majit_ir::RuntimeHelperKind::StoreAttr
    {
        if let (Some(&obj_opref), Some(&value_opref), Some(&code_opref), Some(&namei_opref)) =
            (r_args.first(), r_args.get(1), r_args.get(2), i_args.first())
        {
            if let (
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
                Some(majit_ir::Value::Int(namei)),
            ) = (
                ctx.trace_ctx.box_value(code_opref),
                ctx.trace_ctx.box_value(namei_opref),
            ) {
                // Deterministic immutable-type raise (`int.x = v`) folds to a
                // traced inline exception construction the optimizer can
                // virtualize — tried before the unboxed-slot store fold; the
                // two shapes are disjoint (type receiver vs instance receiver).
                if let Some(outcome) = try_walker_trace_immutable_type_attr_raise(
                    ctx,
                    op,
                    obj_opref,
                    Some(value_opref),
                    w_code_ptr,
                    namei as usize,
                )? {
                    return Ok(outcome);
                }
                if let Some(outcome) = try_walker_trace_readonly_descr_attr_raise(
                    ctx,
                    op,
                    obj_opref,
                    value_opref,
                    w_code_ptr,
                    namei as usize,
                )? {
                    return Ok(outcome);
                }
                // The resolver below COMMITS before it answers: it performs
                // the write and returns, reaching no hook that could refuse
                // it afterwards.  A `BINARY_OP` /
                // `COMPARE_OP` rewind region has to be asked first, then,
                // rather than at the generic residual arm it would
                // eventually take.
                //
                // Reached from a `for` body since `store_attr` joined the
                // deferred-helper list in `fbw_state.rs`: a callee that stores
                // an attribute now descends there as it always did from a
                // `while` body, and the fold below is what erases its
                // residual.
                //
                // The receiver tells the rewind guard whether this store is
                // on an instance the region's own `type` call allocated
                // (`return Nested(self.n + o.n).n`) or on an object that
                // already existed, so it is passed rather than the region
                // being asked about the write alone.
                fbw_binop_rewind_refuse_commit(ctx, op.pc, Some(obj_opref))?;
                if spec_gate(SpecFold::StoreAttrDirect, || {
                    try_walker_specialize_store_attr(
                        ctx,
                        op.pc,
                        obj_opref,
                        value_opref,
                        w_code_ptr,
                        namei as usize,
                    )
                })?
                .is_some()
                {
                    fbw_mark_foriter_body_effect_since_consume();
                    fbw_bump_executed_effect("store_attr_direct");
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
            }
        }
    }

    // DELETE_ATTR immutable-type raise fold — the deletion twin of the
    // STORE_ATTR fold above.  `bh_delete_attr_fn(obj, code, name_idx)`
    // carries no value operand: r_args = [obj, code], i_args = [name_idx].
    if ctx.is_authoritative_executor
        && runtime_helper_kind == majit_ir::RuntimeHelperKind::DeleteAttr
    {
        if let (Some(&obj_opref), Some(&code_opref), Some(&namei_opref)) =
            (r_args.first(), r_args.get(1), i_args.first())
        {
            if let (
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
                Some(majit_ir::Value::Int(namei)),
            ) = (
                ctx.trace_ctx.box_value(code_opref),
                ctx.trace_ctx.box_value(namei_opref),
            ) {
                if let Some(outcome) = try_walker_trace_immutable_type_attr_raise(
                    ctx,
                    op,
                    obj_opref,
                    None,
                    w_code_ptr,
                    namei as usize,
                )? {
                    return Ok(outcome);
                }
            }
        }
    }

    let call_descr = descr
        .as_call_descr()
        .ok_or(DispatchError::ResidualCallDescrNotCallDescr {
            pc: op.pc,
            descr_index,
        })?;

    let ei = call_descr.get_extra_info();
    // The identity the fold ladder below is allowed to recognise, which under
    // a profile function is not this call's own — see
    // [`walker_foldable_runtime_helper`].
    let foldable_runtime_helper = walker_foldable_runtime_helper(ctx, ei);
    // pyjitpl.py OS_NOT_IN_TRACE guard — see helper docstring
    // for the convergence rationale.
    if let Some(outcome) =
        do_not_in_trace_call_result(ctx, ei, &allboxes, call_descr, dst_bank, op.pc)?
    {
        return Ok((outcome, op.next_pc));
    }
    // pyjitpl.py OS_JIT_FORCE_VIRTUAL — `_do_jit_force_virtual`.
    if let Some(outcome) = walker_do_jit_force_virtual(ctx, ei, &allboxes, dst, dst_bank, op.pc)? {
        return Ok((outcome, op.next_pc));
    }

    // Method-form `CALL` helpers lower through the mixed int/ref residual
    // shape (`bh_call_fn_N(callable, null_or_self, args...)` carries the call
    // arity in the Int list).  Share the same user-function inline gate as the
    // plain Ref-only residual, but read the concrete Ref shadows from the
    // shifted R-list offset.
    if let Some(inlined) = try_walker_inline_builtin_call(
        ctx,
        op,
        code,
        1 + i_width,
        &r_args,
        foldable_runtime_helper,
        dst_bank,
        dst,
    )? {
        apply_inlined_call_stack_effect_after_success(
            ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
        );
        return Ok(inlined);
    }

    // Float slot wrappers have no `__majit_wrap_*` jitcode, so the builtin
    // descent above declines them. Descend `_float_*` before the user-function
    // walk.
    if foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn {
        if let Some(inlined) = try_walker_inline_float_slot(ctx, op, &r_args, dst_bank, dst)? {
            apply_inlined_call_stack_effect_after_success(
                ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
            );
            return Ok(inlined);
        }
        if let Some(inlined) = try_walker_inline_int_slot(ctx, op, &r_args, dst_bank, dst)? {
            apply_inlined_call_stack_effect_after_success(
                ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
            );
            return Ok(inlined);
        }
    }

    if let Some(inlined) = try_walker_inline_user_call(
        ctx,
        op,
        code,
        1 + i_width,
        &r_args,
        portal_user_call_helper(ctx, funcptr, foldable_runtime_helper),
        dst_bank,
        dst,
    )? {
        apply_inlined_call_stack_effect_after_success(
            ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
        );
        return Ok(inlined);
    }

    // A class is not a `Function`, so the user-call route above declined it.
    if let Some(inlined) = try_walker_inline_type_call(
        ctx,
        op,
        code,
        &r_args,
        foldable_runtime_helper,
        dst_bank,
        dst,
    )? {
        apply_inlined_call_stack_effect_after_success(
            ctx, &r_args, dst_bank, dst, &inlined.0, op.pc,
        );
        return Ok(inlined);
    }
    if foldable_runtime_helper == majit_ir::RuntimeHelperKind::CallFn {
        // `float` subclass construction: `w_float_subclass_new` +
        // `tag_subclass_instance`. `try_walker_inline_type_call` takes
        // `object.__new__` and a Python `__new__` whose `__init__` is
        // `object.__init__`; every other `__new__` stays residual.
        if let Some(inlined) =
            try_walker_inline_float_subclass_new(ctx, op, &r_args, dst_bank, dst)?
        {
            return Ok(inlined);
        }
        if let Some(inlined) = try_walker_inline_int_subclass_new(ctx, op, &r_args, dst_bank, dst)?
        {
            return Ok(inlined);
        }
        // `object.__new__(cls)`, which a Python `__new__` ends in.
        if let Some(inlined) = try_walker_inline_object_new(ctx, op, &r_args, dst_bank, dst)? {
            return Ok(inlined);
        }
    }

    // LoadConst fold: the LOAD_CONST helper (oopspec `LoadConst`, set
    // codewriter-side at flatten.rs
    // `build_residual_call_ir_r_single_ref_plain_insn_from_operands`)
    // re-materializes `co_consts[idx]` on every call.  When both the const
    // index (`i_args[0]`) and the code pointer (`r_args[0]`, the promoted
    // `frame.pycode`) are concrete, fold to the constant ref the call would
    // have produced — the indexed entry is loop-invariant — and suppress the
    // residual.  Falls through to the generic record when either operand is
    // not concrete (the residual stays correct in that case).
    if foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadConst {
        if let (Some(&idx_opref), Some(&code_opref)) = (i_args.first(), r_args.first()) {
            if let (
                Some(majit_ir::Value::Int(consti)),
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
            ) = (
                ctx.trace_ctx.box_value(idx_opref),
                ctx.trace_ctx.box_value(code_opref),
            ) {
                // Read the constant identically to the runtime
                // `bh_load_const_fn`: every constant is the shared
                // `pycode.co_consts_w[index]` object.
                let w_const = unsafe {
                    pyre_interpreter::pycode::w_code_const(
                        w_code_ptr as pyre_object::PyObjectRef,
                        consti as usize,
                    )
                };
                let const_box = ctx.trace_ctx.const_ref(w_const as i64);
                write_residual_call_result_to_dst(ctx, op.pc, dst, dst_bank, const_box)?;
                return Ok((DispatchOutcome::Continue, op.next_pc));
            }
        }
    }

    // LoadGlobal fold (#62): mirror the trait LOAD_GLOBAL cell fast-path so
    // the optimizer hoists the module-global lookup out of the loop instead of
    // keeping the opaque CanRaise residual every iteration.  Requires namei
    // (i_args[0]), namespace (r_args[0]), promoted pycode (r_args[1]) and the
    // live frame (r_args[2]) concrete; the cell-strategy module-dict fast path
    // (name present in the executing frame's globals) and the builtins-cell
    // fast path (name absent from globals, resolved via `frame.get_builtin()`)
    // are both foldable.
    //
    // Handler-bearing bodies: `load_global_fn` is `CallFlavor::Plain` (can
    // raise NameError), so a residual lowering keeps a `GUARD_NO_EXCEPTION`
    // that a `catch_exception/L` in the same body may resume into.  The fold
    // emits the lookup as `ElidableCannotRaise` (the name resolves at trace
    // time and the version watchers fail the loop on any rebind/shadow), so a
    // SUCCESSFUL fold provably can't raise NameError and dropping that guard
    // for this load is sound — the handler can never be entered from it.  We
    // therefore attempt the fold even in handler-bearing bodies and keep the
    // residual (with its guard) only when the fold DECLINES.  The builtin
    // raise+catch path needs this so the
    // `raise ValueError`/`except ValueError` class loads fold to const.
    //
    // The fold resolves the `co_names` index the same way
    // `bh_load_global_fn` does and reaches production parity for
    // global-function-call loops when combined with the user-call inlining
    // path. Handler-bearing reachability also includes the builtins fallback.
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadGlobal
    {
        if let (Some(&namei_opref), Some(&ns_opref), Some(&code_opref)) =
            (i_args.first(), r_args.first(), r_args.get(1))
        {
            if let (
                Some(majit_ir::Value::Int(namei)),
                Some(majit_ir::Value::Ref(majit_ir::GcRef(ns_ptr))),
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
            ) = (
                ctx.trace_ctx.box_value(namei_opref),
                ctx.trace_ctx.box_value(ns_opref),
                ctx.trace_ctx.box_value(code_opref),
            ) {
                let name_idx = (namei as usize) >> 1;
                if !mark_trace_reads_module_global_from_code(
                    ctx.trace_ctx,
                    ns_ptr as pyre_object::PyObjectRef,
                    w_code_ptr,
                    name_idx,
                ) {
                    ctx.trace_ctx.reads_module_global = true;
                }
            } else {
                ctx.trace_ctx.reads_module_global = true;
            }
        } else {
            ctx.trace_ctx.reads_module_global = true;
        }
    }
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadGlobal
    {
        if let (Some(&namei_opref), Some(&ns_opref), Some(&code_opref)) =
            (i_args.first(), r_args.first(), r_args.get(1))
        {
            // The live frame operand (r_args[2]) is needed for the builtins
            // fallback (`frame.get_builtin()`). Admitted inline callees carry
            // their own seeded portal frame; synthetic walkers may still omit
            // it, in which case only the module-dict cell path is attempted.
            let frame_ptr = r_args
                .get(2)
                .and_then(|&f| ctx.trace_ctx.box_value(f))
                .and_then(|v| match v {
                    majit_ir::Value::Ref(majit_ir::GcRef(p)) => Some(p),
                    _ => None,
                })
                .unwrap_or(0);
            if let (
                Some(majit_ir::Value::Int(namei)),
                Some(majit_ir::Value::Ref(majit_ir::GcRef(ns_ptr))),
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
            ) = (
                ctx.trace_ctx.box_value(namei_opref),
                ctx.trace_ctx.box_value(ns_opref),
                ctx.trace_ctx.box_value(code_opref),
            ) {
                let folded = try_walker_load_global_cell_fold(
                    ctx, op.pc, dst, dst_bank, ns_ptr, w_code_ptr, frame_ptr, namei,
                )?;
                if folded {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
            }
        }
    }

    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadGlobal
        && let Some(outcome) =
            try_load_global_descent(ctx, op.pc, op.next_pc, &i_args, &r_args, dst, dst_bank)?
    {
        return Ok(outcome);
    }

    // LoadName fold: module-scope LOAD_NAME mirror of the LoadGlobal fold
    // above.  The residual is `bh_load_name_fn(frame, w_name, namei)`, so
    // r_args = [frame, w_name].  `try_walker_load_name_cell_fold` gates module
    // scope at runtime and routes non-module frames back to this residual.
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadName
    {
        if let (Some(&frame_opref), Some(&name_opref)) = (r_args.first(), r_args.get(1)) {
            if let (
                Some(majit_ir::Value::Ref(majit_ir::GcRef(frame_ptr))),
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_name_ptr))),
            ) = (
                ctx.trace_ctx.box_value(frame_opref),
                ctx.trace_ctx.box_value(name_opref),
            ) {
                if !mark_trace_reads_module_global_from_frame_name(
                    ctx.trace_ctx,
                    frame_ptr,
                    w_name_ptr,
                ) {
                    ctx.trace_ctx.reads_module_global = true;
                }
            } else {
                ctx.trace_ctx.reads_module_global = true;
            }
        } else {
            ctx.trace_ctx.reads_module_global = true;
        }
    }

    // LoadName: descend `getitem_str` = `getdictvalue_no_unwrapping` +
    // `unwrap_cell`.  No handler gate: `except as` is a different
    // `next_instr` green from the inner while (`interp_jit.py
    // pypyjitdriver.greens`).
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadName
    {
        if let (Some(&frame_opref), Some(&name_opref)) = (r_args.first(), r_args.get(1)) {
            if let (
                Some(majit_ir::Value::Ref(majit_ir::GcRef(frame_ptr))),
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_name_ptr))),
            ) = (
                ctx.trace_ctx.box_value(frame_opref),
                ctx.trace_ctx.box_value(name_opref),
            ) {
                if try_walker_load_name_cell_fold(ctx, op.pc, dst, dst_bank, frame_ptr, w_name_ptr)?
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
            }
        }
    }

    // LoadSpecial fold: replace the `__enter__` / `__exit__` type lookup with
    // the constant descriptor plus an inline `Method` construction the
    // following CALL virtualizes away.  The residual is
    // `load_special_fn(obj, method_kind)`, so `r_args = [obj]` and
    // `i_args = [method_kind]`.
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadSpecial
    {
        if let (Some(&obj_opref), Some(&kind_opref)) = (r_args.first(), i_args.first()) {
            if let Some(majit_ir::Value::Int(method_kind)) = ctx.trace_ctx.box_value(kind_opref) {
                if spec_gate(SpecFold::LoadSpecialMethod, || {
                    try_walker_specialize_load_special_method(
                        ctx,
                        op.pc,
                        obj_opref,
                        method_kind,
                        dst,
                        dst_bank,
                    )
                })?
                .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
            }
        }
    }

    // IMPORT_FROM (`pyopcode.py import_from`): `space.getattr`, then the
    // `sys.modules` lookup and the ImportError when that raises
    // AttributeError.  A module-cell or mapdict-slot read cannot raise, so it
    // stands for the whole call; every other shape keeps the residual.
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::ImportFrom
        && let (Some(&obj_opref), Some(&code_opref), Some(&namei_opref)) =
            (r_args.first(), r_args.get(1), i_args.first())
        && let (
            Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
            Some(majit_ir::Value::Int(namei)),
        ) = (
            ctx.trace_ctx.box_value(code_opref),
            ctx.trace_ctx.box_value(namei_opref),
        )
        && let Some(attr_name) = walker_load_name_from_code(w_code_ptr, namei as usize)
        && let Some(outcome) = spec_gate(SpecFold::LoadAttr, || {
            try_walker_specialize_load_attr(ctx, op.pc, obj_opref, &attr_name, dst, dst_bank)
        })?
    {
        return Ok((outcome, op.next_pc));
    }

    // LoadAttr fold (`mapdict.py LOAD_ATTR_caching`): fold a
    // monomorphic plain instance-attribute read to `guard_class` +
    // `guard_value(map)` + `getfield(storage)` + `getarrayitem(C_index)`,
    // eliding the opaque `getattr_fn` MRO-walk residual.  The residual is
    // `load_attr_fn(obj, code, name_idx)`, so `r_args = [obj, code]` and
    // `i_args = [name_idx]`.  A successful fold provably cannot raise (the map
    // guard proves the attribute is present on this shape), so it is attempted
    // even in handler-bearing bodies; every unfoldable shape falls through to
    // the residual (which keeps its exception guard).
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadAttr
    {
        if let (Some(&obj_opref), Some(&code_opref), Some(&namei_opref)) =
            (r_args.first(), r_args.get(1), i_args.first())
        {
            if let (
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
                Some(majit_ir::Value::Int(namei)),
            ) = (
                ctx.trace_ctx.box_value(code_opref),
                ctx.trace_ctx.box_value(namei_opref),
            ) {
                // Resolve the name out of the jitcode's own `co_names` here
                // rather than inside the fold (mirrors `bh_load_attr_fn`; the
                // codewriter passes the raw index).  The fold's body is shared
                // with the `getattr(obj, "name")` builtin, which spells the
                // same `space.getattr` but carries its name as a constant
                // operand, so the lookup has to reach it already resolved.
                let attr_name = walker_load_name_from_code(w_code_ptr, namei as usize);
                // `descroperation.py getattr` selects a custom
                // `__getattribute__` before it runs the ordinary descriptor
                // protocol.  PyPy traces into that Python frame; do the same
                // before every default-attribute fold below (all of which
                // correctly decline the override but would otherwise leave
                // it in the opaque residual).
                if let Some(inlined) = try_walker_inline_getattribute_hook(
                    ctx,
                    op,
                    code,
                    obj_opref,
                    w_code_ptr,
                    namei as usize,
                    dst,
                    dst_bank,
                )? {
                    return Ok(inlined);
                }
                if let Some(attr_name) = attr_name.as_deref()
                    && let Some(outcome) = spec_gate(SpecFold::LoadAttr, || {
                        try_walker_specialize_load_attr(
                            ctx, op.pc, obj_opref, attr_name, dst, dst_bank,
                        )
                    })?
                {
                    return Ok((outcome, op.next_pc));
                }
                // `complexobject.py complexwprop`: `real` / `imag` box the
                // lane with `space.newfloat`. Descend that getter here.
                if let Some(attr_name) = attr_name.as_deref()
                    && try_walker_orthodox_complex_member(
                        ctx, op.pc, obj_opref, attr_name, dst, dst_bank,
                    )?
                    .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                // `pytraceback.py descr_get_tb_lineno`: getfield + residual
                // `offset2lineno`. Descend that getter here.
                if let Some(attr_name) = attr_name.as_deref()
                    && try_walker_orthodox_traceback_lineno(
                        ctx, op.pc, obj_opref, attr_name, dst, dst_bank,
                    )?
                    .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                // `pyframe.py fget_f_back` → `getnextframe_nohidden`.
                // Descend that getter here.
                if let Some(attr_name) = attr_name.as_deref()
                    && try_walker_orthodox_frame_f_back(
                        ctx, op.pc, obj_opref, attr_name, dst, dst_bank,
                    )?
                    .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                // `pyframe.py fget_code` → `getcode()` → `hint(self.pycode,
                // promote=True)`. Descend that getter so the promote records
                // GUARD_VALUE (`PyFrame.getcode`).
                if let Some(attr_name) = attr_name.as_deref()
                    && try_walker_orthodox_frame_f_code(
                        ctx, op.pc, obj_opref, attr_name, dst, dst_bank,
                    )?
                    .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                // A name binding splits `super()` from the later LOAD_ATTR,
                // but PyPy still traces through the selected property's
                // getter.  Give that Python descriptor its inline path before
                // the Python-free super binding fold below declines it.
                if let Some(attr_name) = attr_name.as_deref()
                    && let Some(inlined) = try_walker_inline_super_proxy_property_get(
                        ctx, op, code, obj_opref, attr_name, dst, dst_bank,
                    )?
                {
                    return Ok(inlined);
                }
                // The plain-slot fold declines a `super` proxy: nothing on
                // it is a mapdict slot, and the MRO suffix `getattribute`
                // walks starts somewhere else entirely.
                if let Some(attr_name) = attr_name.as_deref()
                    && spec_gate(SpecFold::LoadAttrOnSuper, || {
                        try_walker_specialize_load_attr_on_super(
                            ctx, op.pc, obj_opref, attr_name, dst, dst_bank,
                        )
                    })?
                    .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                // The plain-slot fold declines a `property` (data descriptor);
                // inline its Python getter instead of the opaque residual.
                if let Some(inlined) = try_walker_inline_property_get(
                    ctx,
                    op,
                    code,
                    obj_opref,
                    w_code_ptr,
                    namei as usize,
                    dst,
                    dst_bank,
                )? {
                    return Ok(inlined);
                }
                // `Object.descr__getattribute__` gives any other user data
                // descriptor the same traced call shape, with the descriptor,
                // receiver and owner type as explicit arguments.
                if let Some(inlined) = try_walker_inline_data_descriptor_get(
                    ctx,
                    op,
                    code,
                    obj_opref,
                    w_code_ptr,
                    namei as usize,
                    dst,
                    dst_bank,
                )? {
                    return Ok(inlined);
                }
                // `DescrOperation.get` on a non-data descriptor. Exact wrappers
                // unwrap on their own folds; a subclass `__get__` is recorded
                // here so the override runs.
                if let Some(inlined) = try_walker_inline_nondatadescr_get(
                    ctx,
                    op,
                    code,
                    obj_opref,
                    w_code_ptr,
                    namei as usize,
                    dst,
                    dst_bank,
                )? {
                    return Ok(inlined);
                }
                // The name resolves nowhere and the type defines `__getattr__`:
                // inline the hook in place of the miss walk plus its frame.
                if let Some(inlined) = try_walker_inline_getattr_hook(
                    ctx,
                    op,
                    code,
                    obj_opref,
                    w_code_ptr,
                    namei as usize,
                    dst,
                    dst_bank,
                )? {
                    return Ok(inlined);
                }
                // A type receiver whose class-MRO value needs no descriptor
                // binding folds to that value under receiver + version pins.
                if spec_gate(SpecFold::LoadTypeAttr, || {
                    try_walker_specialize_load_type_attr(
                        ctx,
                        op.pc,
                        obj_opref,
                        w_code_ptr,
                        namei as usize,
                        dst,
                        dst_bank,
                    )
                })?
                .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                // A bare `g = o.m` read, which `space.getattr` answers with a
                // `Method` exactly as the fused method-call shape does.  That
                // shape is left to the block below, where `load_method_attr`
                // reaches the same receiver by pushing `[w_descr, w_obj]`
                // without allocating at all; only a read with no
                // `load_method_self` after it is answered here.
                if !next_op_is_load_method_self_for_attr(code, op, ctx, dst)
                    && spec_gate(SpecFold::LoadBoundMethodAttr, || {
                        try_walker_specialize_load_bound_method_attr(
                            ctx,
                            op.pc,
                            obj_opref,
                            w_code_ptr,
                            namei as usize,
                            dst,
                            dst_bank,
                        )
                    })?
                    .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                // Every other receiver: walk `space.getattr` itself.
                if !next_op_is_load_method_self_for_attr(code, op, ctx, dst)
                    && let Some(outcome) =
                        try_walker_orthodox_getattr(ctx, op.pc, &r_args, &i_args, dst, dst_bank)?
                {
                    return Ok((outcome, op.next_pc));
                }
            }
        }
    }
    // STORE_ATTR: `descroperation.py setattr` selects a custom
    // `__setattr__` before the ordinary descriptor protocol.  Builtin
    // interp2app (`W_LibObject.descr_setattr`) descends the same way
    // LOAD_ATTR's `__getattribute__` hook does; `property_set_fast_path`
    // declines whenever `setattr_if_not_from_object` is Some.
    // `store_attr_fn` r_args = [obj, value, code].
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::StoreAttr
    {
        if let (Some(&obj_opref), Some(&value_opref), Some(&code_opref), Some(&namei_opref)) =
            (r_args.first(), r_args.get(1), r_args.get(2), i_args.first())
        {
            if let (
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
                Some(majit_ir::Value::Int(namei)),
            ) = (
                ctx.trace_ctx.box_value(code_opref),
                ctx.trace_ctx.box_value(namei_opref),
            ) {
                if let Some(inlined) = try_walker_inline_setattr_hook(
                    ctx,
                    op,
                    code,
                    obj_opref,
                    value_opref,
                    w_code_ptr,
                    namei as usize,
                    dst,
                    dst_bank,
                )? {
                    return Ok(inlined);
                }
                if let Some(inlined) = try_walker_inline_property_set(
                    ctx,
                    op,
                    code,
                    obj_opref,
                    value_opref,
                    w_code_ptr,
                    namei as usize,
                    dst,
                    dst_bank,
                )? {
                    return Ok(inlined);
                }
                // Full-body walks only: the eager store rides `FBW_STORE_JOURNAL`,
                // whose commit/rollback epilogues run on FBW walk ends.
                fbw_binop_rewind_refuse_commit(ctx, op.pc, Some(obj_opref))?;
                if let Some(outcome) =
                    try_walker_orthodox_setattr(ctx, op.pc, &r_args, &i_args, dst, dst_bank)?
                {
                    fbw_mark_foriter_body_effect_since_consume();
                    fbw_bump_executed_effect("store_attr_descent");
                    return Ok((outcome, op.next_pc));
                }
            }
        }
    }
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadAttr
        && next_op_is_load_method_self_for_attr(code, op, ctx, dst)
    {
        if let (Some(&obj_opref), Some(&code_opref), Some(&namei_opref)) =
            (r_args.first(), r_args.get(1), i_args.first())
        {
            if let (
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
                Some(majit_ir::Value::Int(namei)),
            ) = (
                ctx.trace_ctx.box_value(code_opref),
                ctx.trace_ctx.box_value(namei_opref),
            ) {
                if spec_gate(SpecFold::LoadMethodAttr, || {
                    try_walker_specialize_load_method_attr(
                        ctx,
                        op.pc,
                        obj_opref,
                        w_code_ptr,
                        namei as usize,
                        dst,
                        dst_bank,
                    )
                })?
                .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                // `Type.cmethod(...)`: the receiver is a class and the name
                // resolves to a `classmethod`, which `load_method_fast_path`
                // declines (non-instance receiver, non-method descriptor).
                // Write the classmethod's `__func__` so the paired
                // `load_method_self` binds the class and the CALL inlines it.
                if spec_gate(SpecFold::LoadClassmethodAttr, || {
                    try_walker_specialize_load_classmethod_attr(
                        ctx,
                        op.pc,
                        obj_opref,
                        w_code_ptr,
                        namei as usize,
                        dst,
                        dst_bank,
                    )
                })?
                .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                // The `[w_descr, w_obj]` push above is restricted to
                // `flag_method_descriptor` types, so a builtin method on a
                // builtin receiver (`lst.append`) leaves `getattr` to build a
                // `Method`.  Emit that construction instead of the opaque
                // residual so it virtualizes into the following CALL.
                if spec_gate(SpecFold::LoadBoundMethodAttr, || {
                    try_walker_specialize_load_bound_method_attr(
                        ctx,
                        op.pc,
                        obj_opref,
                        w_code_ptr,
                        namei as usize,
                        dst,
                        dst_bank,
                    )
                })?
                .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
            }
        }
    }
    // `super(C, self).name` / `super().name`: emit the `Method`
    // `W_Super.getattribute` builds instead of the opaque residual that
    // rebuilds the proxy, re-walks the MRO suffix and re-binds the descriptor
    // every iteration.  Any non-matching shape falls through to the generic
    // residual (SAFE).
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadSuperAttr
    {
        if let (
            Some(&global_super_opref),
            Some(&self_opref),
            Some(&cls_opref),
            Some(&code_opref),
            Some(&namei_opref),
        ) = (
            r_args.first(),
            r_args.get(1),
            r_args.get(2),
            r_args.get(4),
            i_args.first(),
        ) {
            if let (
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
                Some(majit_ir::Value::Int(namei)),
            ) = (
                ctx.trace_ctx.box_value(code_opref),
                ctx.trace_ctx.box_value(namei_opref),
            ) {
                if let Some(name) = walker_load_name_from_code(w_code_ptr, namei as usize)
                    && let Some(inlined) = try_walker_inline_super_property_get(
                        ctx,
                        op,
                        code,
                        global_super_opref,
                        self_opref,
                        cls_opref,
                        &name,
                        dst,
                        dst_bank,
                    )?
                {
                    return Ok(inlined);
                }
                if spec_gate(SpecFold::LoadSuperAttr, || {
                    try_walker_specialize_load_super_attr(
                        ctx,
                        op.pc,
                        global_super_opref,
                        self_opref,
                        cls_opref,
                        w_code_ptr,
                        namei as usize,
                        dst,
                        dst_bank,
                    )
                })?
                .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
            }
        }
    }
    // The method form's `[func, self_or_null]` split.  Paired with the fold
    // above: without it the two residuals FORCE the still-virtual `Method`,
    // which costs a real allocation the fold alone would not pay.
    if ctx.is_authoritative_executor
        && dst_bank == 'r'
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::SuperAttrUnwrap
    {
        if let (Some(&raw_opref), Some(&which_opref)) = (r_args.first(), i_args.first()) {
            if let Some(majit_ir::Value::Int(which)) = ctx.trace_ctx.box_value(which_opref) {
                if spec_gate(SpecFold::SuperAttrUnwrap, || {
                    try_walker_fold_super_attr_unwrap(ctx, op.pc, raw_opref, which, dst, dst_bank)
                })?
                .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
            }
        }
    }
    if ctx.is_authoritative_executor
        && foldable_runtime_helper == majit_ir::RuntimeHelperKind::LoadMethodSelf
    {
        if let (Some(&namei_opref), Some(&obj_opref), Some(&attr_opref), Some(&code_opref)) =
            (i_args.first(), r_args.first(), r_args.get(1), r_args.get(2))
        {
            let r_len_pc = op.pc + 1 + 1 + i_width;
            let attr_reg = code
                .get(r_len_pc + 1 + 1)
                .copied()
                .map(usize::from)
                .unwrap_or(usize::MAX);
            if let (
                Some(majit_ir::Value::Int(namei)),
                Some(majit_ir::Value::Ref(majit_ir::GcRef(w_code_ptr))),
            ) = (
                ctx.trace_ctx.box_value(namei_opref),
                ctx.trace_ctx.box_value(code_opref),
            ) {
                if try_walker_fold_load_method_self(
                    ctx,
                    op.pc,
                    obj_opref,
                    attr_opref,
                    attr_reg,
                    w_code_ptr,
                    namei as usize,
                    dst,
                    dst_bank,
                )?
                .is_some()
                {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
            }
        }
    }

    // Defer the arg-bound check past the short-circuiting LoadConst /
    // LoadGlobal folds above: each resolves the call to a constant from
    // `i_args`/`r_args` without recording it, so an unbound *trailing* arg
    // is irrelevant when the call folds away. Synthetic walkers can still
    // present an unbound trailing frame operand; the fold elides that call,
    // so the frame box never needs binding. Only a call that survives to a genuine record
    // (BoxInt exec, generic residual below) requires every box bound.
    ensure_residual_call_args_bound(&allboxes, op.pc)?;

    // BoxInt fold (#62): `box_int_fn(raw)` allocates a fresh `PyLong`.  The
    // opaque CanRaise residual the generic leg would record blocks the
    // optimizer (no DCE of an unused/round-tripped box).  Emit the
    // virtualizable `new_with_vtable` + `setfield_gc` form (`wrapint`,
    // identical to the BINARY_OP result box) so a following unbox
    // (`getfield_gc_pure`) forwards through the setfield and the box DCEs
    // when it never escapes.  The concrete shadow carries the authentic
    // boxed pointer so downstream specializations still see a concrete int.
    if foldable_runtime_helper == majit_ir::RuntimeHelperKind::BoxInt && dst_bank == 'r' {
        if let Some(&raw_arg) = i_args.first() {
            if let Some(boxed_ptr) = walker_execute_may_force_boxed(ctx, &allboxes, call_descr) {
                let intval =
                    unsafe { pyre_object::w_int_get_value(boxed_ptr as pyre_object::PyObjectRef) };
                // `walker_box_int` records `wrapint` and can minor-collect.
                // Pin the executed box across that append; stamp the
                // forwarded address (`history.py` `*FrontendOp.value`).
                let boxed_pin = owner_root_if_gc(boxed_ptr as usize);
                let boxed = walker_box_int(ctx, op.pc, raw_arg, intval)?;
                let boxed_ptr = boxed_pin
                    .as_ref()
                    .map(|pin| pin.get().0 as i64)
                    .unwrap_or(boxed_ptr);
                ctx.trace_ctx
                    .set_opref_concrete(boxed, box_int_concrete(intval, boxed_ptr));
                write_residual_call_result_to_dst(ctx, op.pc, dst, dst_bank, boxed)?;
                return Ok((DispatchOutcome::Continue, op.next_pc));
            }
        }
    }

    // #57: speculative int specialization for the BINARY_OP / COMPARE_OP
    // helper (oopspec `BinaryOp` / `CompareOp`, set codewriter-side at
    // flatten.rs `build_residual_call_ir_r_insn_from_operands`).  When both
    // operands are concrete `W_IntObject`, re-emit the guard_class + unbox
    // + int_OP (+ rebox / bool-box) sequence instead of an opaque
    // CALL_MAY_FORCE, matching the retired trait-side int binop / compare
    // paths.  Falls through to the generic record for
    // non-int operands / deferred operators.
    //
    // The eval-loop codewriter residual can arrive with
    // `RuntimeHelperKind::None`; identify the helper by fnaddr.
    let func_addr = match ctx.trace_ctx.box_value(funcptr) {
        Some(majit_ir::Value::Int(n)) => n,
        _ => 0,
    };
    let opcode_binary_fnaddr = func_addr != 0 && BINARY_VALUE_FROM_TAG_FNADDRS.contains(&func_addr);
    let opcode_compare_fnaddr =
        func_addr != 0 && COMPARE_VALUE_FROM_TAG_FNADDRS.contains(&func_addr);
    let is_binary_op =
        foldable_runtime_helper == majit_ir::RuntimeHelperKind::BinaryOp || opcode_binary_fnaddr;
    let is_compare_op =
        foldable_runtime_helper == majit_ir::RuntimeHelperKind::CompareOp || opcode_compare_fnaddr;
    if is_binary_op || is_compare_op {
        if let Some(&tag_opref) = i_args.first() {
            if let Some(majit_ir::Value::Int(op_tag)) = ctx.trace_ctx.box_value(tag_opref) {
                let specialized = if is_binary_op {
                    let is_subscr = matches!(
                        pyre_interpreter::runtime_ops::binary_op_from_tag(op_tag),
                        Some(pyre_interpreter::bytecode::BinaryOperator::Subscr)
                    );
                    if is_subscr {
                        // The operation's callee (`binary_value_from_tag`) is
                        // entered from its entry
                        // (`pyjitpl.py MIFrame.do_residual_or_indirect_call`
                        // reaches `perform_call`); its body's own calls reach
                        // the receiver's getitem.
                        if let Some(outcome) = try_do_residual_or_indirect_call(
                            ctx,
                            op.pc,
                            op.next_pc,
                            funcptr,
                            &i_args,
                            &r_args,
                            &[],
                            dst,
                            dst_bank,
                            ei,
                        )? {
                            return Ok(outcome);
                        }
                        None
                    } else {
                        None
                    }
                } else if op_tag == 10 && ctx.is_authoritative_executor {
                    // `op_tag == 10` is CHECK_EXC_MATCH
                    // (`compare_value_from_tag(exc, match_type, 10)`,
                    // `call_jit.rs`).  Fold the match concretely to a
                    // const bool (the immortal TRUE/FALSE singleton) so the
                    // exception stays virtual and DCEs, eliding the may-force
                    // compare + its truth-extract residual.  Declines (falls
                    // through to the remaining compare attempts, which also
                    // decline for Ref operands → generic residual) when an
                    // operand has no concrete shadow or the match target is
                    // not a valid exception class.
                    let keep_last_exc_for_handler =
                        reads_last_exc_before_next_catch(code, op.next_pc);
                    let folded =
                        try_walker_fold_check_exc_match(ctx, op.pc, &r_args, dst, dst_bank)?;
                    if folded.is_some() && keep_last_exc_for_handler {
                        ctx.restore_last_exc_value(
                            saved_last_exc_value,
                            saved_last_exc_value_concrete,
                        );
                    }
                    folded
                } else {
                    None
                };
                if specialized.is_some() {
                    return Ok((DispatchOutcome::Continue, op.next_pc));
                }
                if is_binary_op {
                    if let Some(inlined) =
                        try_walker_inline_user_binop(ctx, op, code, op_tag, &r_args, dst, dst_bank)?
                    {
                        return Ok(inlined);
                    }
                }
                if is_compare_op {
                    if let Some(inlined) = try_walker_inline_user_compareop(
                        ctx, op, code, op_tag, &r_args, dst, dst_bank,
                    )? {
                        return Ok(inlined);
                    }
                    // CONTAINS_OP is outside `compare_op_from_tag`, so the
                    // rich-compare inline above declines it.
                    if pyre_interpreter::runtime_ops::compare_op_tag_is_contains(op_tag) {
                        if let Some(inlined) = try_walker_inline_contains_dunder(
                            ctx, op, code, op_tag, &r_args, dst, dst_bank,
                        )? {
                            return Ok(inlined);
                        }
                    }
                }
            }
        }
    }

    if try_fold_registered_symbolic_residual(ctx, &allboxes, op.pc, dst, dst_bank)? {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    // `do_residual_or_indirect_call` (`pyjitpl.py`) before `do_residual_call`.
    if let Some(outcome) = try_do_residual_or_indirect_call(
        ctx,
        op.pc,
        op.next_pc,
        funcptr,
        &i_args,
        &r_args,
        &[],
        dst,
        dst_bank,
        ei,
    )? {
        return Ok(outcome);
    }

    // `descr.py CallDescr.create_call_stub`: `do_residual_call` runs the
    // stub of the funcptr's type, not the raw pointer.
    let (funcptr, descr, allboxes) =
        match fn_ptr_stub_subst(ctx, descr_index, native_funcptr, &allboxes) {
            Some(subst) => (subst.funcptr, subst.descr, subst.allboxes),
            None => (funcptr, descr, allboxes),
        };
    let call_descr = descr
        .as_call_descr()
        .ok_or(DispatchError::ResidualCallDescrNotCallDescr {
            pc: op.pc,
            descr_index,
        })?;
    let descr_key = descr.index();
    let ei = call_descr.get_extra_info();

    // pyjitpl.py forces-branch sub-case: route release-gil through
    // `direct_call_release_gil`.  Mirrors `dispatch_residual_call_iRd_kind`.
    // pyjitpl.py forces-branch sub-case, ahead of the release-gil one:
    //     if effectinfo.oopspecindex == effectinfo.OS_LIBFFI_CALL:
    //         resbox = self.metainterp.direct_libffi_call(allboxes, c_result, descr)
    //     if resbox is None: ...release_gil / may_force...
    // A decline lands on exactly that fallthrough.
    let libffi_recorded = if ei.oopspecindex == majit_ir::OopSpecIndex::LibffiCall {
        match direct_libffi_call(
            ctx,
            ei,
            &allboxes,
            call_descr,
            dst_bank,
            dst,
            op.pc,
            op.next_pc,
            "dispatch_residual_call_iIRd_kind",
        )? {
            LibffiCallOutcome::Raised(outcome) => return Ok((outcome, op.next_pc)),
            LibffiCallOutcome::Recorded => true,
            LibffiCallOutcome::Declined => false,
        }
    } else {
        false
    };
    if libffi_recorded {
        // `direct_libffi_call` recorded the specialized call and both of the
        // forces branch's guards.
    } else if ei.is_call_release_gil() {
        if let Some(outcome) = direct_call_release_gil(
            ctx,
            ei,
            &allboxes,
            descr.clone(),
            call_descr,
            dst_bank,
            dst,
            op.pc,
            op.next_pc,
            "dispatch_residual_call_iIRd_kind",
        )? {
            return Ok((outcome, op.next_pc));
        }
    } else if let Some(cached) = loopinvariant_lookup(ctx, ei, descr_key, funcptr) {
        // pyjitpl.py EF_LOOPINVARIANT short-circuit; no IR
        // op, no guard, ordering moot.
        write_residual_call_result_to_dst(ctx, op.pc, dst, dst_bank, cached)?;
    } else {
        let (call_opcode, can_raise, emit_guard_not_forced) =
            select_residual_call_opcode(ei, dst_bank, "dispatch_residual_call_iIRd_kind");
        // `do_residual_call`: preparation, the concrete call, then
        // `vrefs_after_residual_call`, then `direct_call_may_force`.
        let recorded_residual = finish_dispatch_residual_call(
            ctx,
            op.pc,
            op.next_pc,
            "dispatch_residual_call_iIRd_kind",
            call_opcode,
            can_raise,
            emit_guard_not_forced,
            funcptr,
            &allboxes,
            call_descr,
            descr.clone(),
            ei,
            dst,
            dst_bank,
            &r_args,
            true,
        )?;
        let recorded = recorded_residual.recorded;
        let is_list_wb = recorded_residual.is_list_wb;
        let resid_raised = recorded_residual.raised;
        let can_raise = recorded_residual.can_raise;
        if emit_guard_not_forced {
            // pyjitpl.py `capture_resumedata(after_residual_call=True)`:
            // trailing `-live-` after the residual call (`op.next_pc`).
            ctx.live_after_jit_pc = op.next_pc;
            ctx.trace_ctx.record_guard(OpCode::GuardNotForced, &[]);
            walker_capture_snapshot_for_last_guard(ctx, op.pc)?;
        }
        if can_raise && !is_list_wb {
            if resid_raised {
                walker_record_guard_exception(ctx, op.pc)?;
                // pyjitpl.py `handle_possible_exception`
                // routes the raising branch through
                // `finishframe_exception()` immediately after emitting
                // GUARD_EXCEPTION — see iRd_kind for the full rationale.
                let exc = ctx
                    .last_exc_value()
                    .expect("resid_raised implies last_exc_value seeded by the Err branch");
                let exc_concrete = ctx.last_exc_value_concrete();
                return Ok((DispatchOutcome::SubRaise { exc, exc_concrete }, op.next_pc));
            } else {
                ctx.trace_ctx.record_guard(OpCode::GuardNoException, &[]);
                // The mixed int/ref residual-call shape must use the same
                // exception-region resume as the one-ref shape above.  In
                // particular, UNPACK_SEQUENCE and UNPACK_EX pass their arity
                // as Int arguments and the sequence as a Ref argument.  If
                // their validation raises after a guard failure, resume at the
                // call's own catch so the enclosing handler sees the error;
                // the generic fallthrough may already be outside the covered
                // exception-table range.
                walker_capture_snapshot_for_last_guard_scoped(
                    ctx,
                    op.pc,
                    GuardCaptureScope {
                        residual_call_catch_resume: true,
                        ..GuardCaptureScope::default()
                    },
                )?;
            }
        }

        if !resid_raised {
            loopinvariant_now_known(ctx, ei, descr_key, funcptr, recorded);
        }
    }

    apply_inlined_call_stack_effect_after_success(
        ctx,
        &r_args,
        dst_bank,
        dst,
        &DispatchOutcome::Continue,
        op.pc,
    );
    Ok((DispatchOutcome::Continue, op.next_pc))
}

/// `residual_call` shape `iIRFd>X` dispatcher — `_irf_*` arglist with
/// int + ref + float lists before the descr. RPython parity:
/// `pyjitpl.py _opimpl_residual_call3` (`@arguments` argspec
/// `"box", "boxes3", "descr", "orgpc"`) → same
/// `do_residual_or_indirect_call` body as `_call1` / `_call2`. The
/// `boxes3` argcode (`pyjitpl.py`) decodes three adjacent
/// count-prefixed lists into one concatenated `argboxes` array
/// `[i_args..., r_args..., f_args...]`. `_build_allboxes`
/// (`pyjitpl.py`, ported to [`build_allboxes`]) permutes
/// those to match `descr.get_arg_types()` ABI ordering.
///
/// Operand layout `iIRFd>X`:
///   1B funcptr (i) + 1B i-list count + N×1B i-regs + 1B r-list count
///   + M×1B r-regs + 1B f-list count + K×1B f-regs + 2B descr + 1B
///   `>X` dst.
///
/// EffectInfo classification + guard emission match
/// `dispatch_residual_call_iIRd_kind`; all sub-cases (release-gil,
/// loop-invariant, default) route through the same helpers
/// ([`select_residual_call_opcode`], [`direct_call_release_gil`],
/// [`loopinvariant_lookup`] / [`loopinvariant_now_known`]).
#[allow(non_snake_case)]
pub(crate) fn dispatch_residual_call_iIRFd_kind<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
    dst_bank: char,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    // execute_varargs (pyjitpl.py) clear_exception at every
    // residual-call entry; see dispatch_residual_call_iRd_kind.
    ctx.clear_last_exc_value();
    let native_funcptr = read_int_reg(code, op, 0, ctx)?;
    let (i_args, i_width) = read_int_var_list(code, op, 1, ctx)?;
    let (r_args, r_width) = read_ref_var_list(code, op, 1 + i_width, ctx)?;
    let (f_args, f_width) = read_float_var_list(code, op, 1 + i_width + r_width, ctx)?;
    let descr_offset = 1 + i_width + r_width + f_width;
    let descr_index = decode_descr_index(code, op, descr_offset);
    let descr = read_descr(code, op, descr_offset, ctx)?;
    let funcptr = word_funcptr(ctx, descr_index, native_funcptr);
    let call_descr = descr
        .as_call_descr()
        .ok_or(DispatchError::ResidualCallDescrNotCallDescr {
            pc: op.pc,
            descr_index,
        })?;
    // Void shape `_irf_v/iIRFd` (`pyjitpl.py opimpl_residual_call_irf_v =
    // _opimpl_residual_call3`) has no `>X` dst byte; see
    // `dispatch_residual_call_iRd_kind` for the void operand-layout note.
    let dst = if dst_bank == 'v' {
        0
    } else {
        code[op.pc + 1 + descr_offset + 2] as usize
    };
    note_residual_pc_advanced(ctx, op.pc, op.next_pc);

    // Flat argboxes = i_args ++ r_args ++ f_args (`boxes3` argcode order).
    let mut argboxes: Vec<OpRef> = Vec::with_capacity(i_args.len() + r_args.len() + f_args.len());
    let mut argbox_types: Vec<Type> =
        Vec::with_capacity(i_args.len() + r_args.len() + f_args.len());
    argboxes.extend_from_slice(&i_args);
    argbox_types.extend(std::iter::repeat(Type::Int).take(i_args.len()));
    argboxes.extend_from_slice(&r_args);
    argbox_types.extend(std::iter::repeat(Type::Ref).take(r_args.len()));
    argboxes.extend_from_slice(&f_args);
    argbox_types.extend(std::iter::repeat(Type::Float).take(f_args.len()));
    let allboxes = build_allboxes(
        funcptr,
        &argboxes,
        &argbox_types,
        call_descr.arg_types(),
        None,
    );
    ensure_residual_call_args_bound(&allboxes, op.pc)?;

    let ei = call_descr.get_extra_info();
    clear_walk_exception(ctx);
    if let Some(outcome) =
        do_not_in_trace_call_result(ctx, ei, &allboxes, call_descr, dst_bank, op.pc)?
    {
        return Ok((outcome, op.next_pc));
    }
    // pyjitpl.py OS_JIT_FORCE_VIRTUAL — `_do_jit_force_virtual`.
    if let Some(outcome) = walker_do_jit_force_virtual(ctx, ei, &allboxes, dst, dst_bank, op.pc)? {
        return Ok((outcome, op.next_pc));
    }

    if try_fold_registered_symbolic_residual(ctx, &allboxes, op.pc, dst, dst_bank)? {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    // `do_residual_or_indirect_call` (`pyjitpl.py`) before `do_residual_call`.
    if let Some(outcome) = try_do_residual_or_indirect_call(
        ctx, op.pc, op.next_pc, funcptr, &i_args, &r_args, &f_args, dst, dst_bank, ei,
    )? {
        return Ok(outcome);
    }

    // `descr.py CallDescr.create_call_stub`: `do_residual_call` runs the
    // stub of the funcptr's type, not the raw pointer.
    let (funcptr, descr, allboxes) =
        match fn_ptr_stub_subst(ctx, descr_index, native_funcptr, &allboxes) {
            Some(subst) => (subst.funcptr, subst.descr, subst.allboxes),
            None => (funcptr, descr, allboxes),
        };
    let call_descr = descr
        .as_call_descr()
        .ok_or(DispatchError::ResidualCallDescrNotCallDescr {
            pc: op.pc,
            descr_index,
        })?;
    let descr_key = descr.index();
    let ei = call_descr.get_extra_info();

    // pyjitpl.py forces-branch sub-case, ahead of the release-gil one:
    //     if effectinfo.oopspecindex == effectinfo.OS_LIBFFI_CALL:
    //         resbox = self.metainterp.direct_libffi_call(allboxes, c_result, descr)
    //     if resbox is None: ...release_gil / may_force...
    // A decline lands on exactly that fallthrough.
    let libffi_recorded = if ei.oopspecindex == majit_ir::OopSpecIndex::LibffiCall {
        match direct_libffi_call(
            ctx,
            ei,
            &allboxes,
            call_descr,
            dst_bank,
            dst,
            op.pc,
            op.next_pc,
            "dispatch_residual_call_iIRFd_kind",
        )? {
            LibffiCallOutcome::Raised(outcome) => return Ok((outcome, op.next_pc)),
            LibffiCallOutcome::Recorded => true,
            LibffiCallOutcome::Declined => false,
        }
    } else {
        false
    };
    if libffi_recorded {
        // `direct_libffi_call` recorded the specialized call and both of the
        // forces branch's guards.
    } else if ei.is_call_release_gil() {
        if let Some(outcome) = direct_call_release_gil(
            ctx,
            ei,
            &allboxes,
            descr.clone(),
            call_descr,
            dst_bank,
            dst,
            op.pc,
            op.next_pc,
            "dispatch_residual_call_iIRFd_kind",
        )? {
            return Ok((outcome, op.next_pc));
        }
    } else if let Some(cached) = loopinvariant_lookup(ctx, ei, descr_key, funcptr) {
        write_residual_call_result_to_dst(ctx, op.pc, dst, dst_bank, cached)?;
    } else {
        let (call_opcode, can_raise, emit_guard_not_forced) =
            select_residual_call_opcode(ei, dst_bank, "dispatch_residual_call_iIRFd_kind");
        // `do_residual_call`: preparation, the concrete call, then
        // `vrefs_after_residual_call`, then `direct_call_may_force`.
        let recorded_residual = finish_dispatch_residual_call(
            ctx,
            op.pc,
            op.next_pc,
            "dispatch_residual_call_iIRFd_kind",
            call_opcode,
            can_raise,
            emit_guard_not_forced,
            funcptr,
            &allboxes,
            call_descr,
            descr.clone(),
            ei,
            dst,
            dst_bank,
            &r_args,
            false,
        )?;
        let recorded = recorded_residual.recorded;
        let is_list_wb = recorded_residual.is_list_wb;
        let resid_raised = recorded_residual.raised;
        let can_raise = recorded_residual.can_raise;
        if emit_guard_not_forced {
            // pyjitpl.py `capture_resumedata(after_residual_call=True)`:
            // trailing `-live-` after the residual call (`op.next_pc`).
            ctx.live_after_jit_pc = op.next_pc;
            ctx.trace_ctx.record_guard(OpCode::GuardNotForced, &[]);
            walker_capture_snapshot_for_last_guard(ctx, op.pc)?;
        }
        if can_raise && !is_list_wb {
            if resid_raised {
                walker_record_guard_exception(ctx, op.pc)?;
                // pyjitpl.py `handle_possible_exception`
                // routes the raising branch through
                // `finishframe_exception()` immediately after emitting
                // GUARD_EXCEPTION — see iRd_kind for the full rationale.
                let exc = ctx
                    .last_exc_value()
                    .expect("resid_raised implies last_exc_value seeded by the Err branch");
                let exc_concrete = ctx.last_exc_value_concrete();
                return Ok((DispatchOutcome::SubRaise { exc, exc_concrete }, op.next_pc));
            } else {
                ctx.trace_ctx.record_guard(OpCode::GuardNoException, &[]);
                walker_capture_snapshot_for_last_guard(ctx, op.pc)?;
            }
        }

        if !resid_raised {
            loopinvariant_now_known(ctx, ei, descr_key, funcptr, recorded);
        }
    }

    apply_inlined_call_stack_effect_after_success(
        ctx,
        &r_args,
        dst_bank,
        dst,
        &DispatchOutcome::Continue,
        op.pc,
    );
    Ok((DispatchOutcome::Continue, op.next_pc))
}

/// Shared `I`/`R`/`d` tail of the canonical cond/record layouts
/// (`iiIRd` / `riIRd` after the leading value + funcptr registers).
fn read_cond_record_ir_tail<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &WalkContext<'_, '_, Sym>,
) -> Result<(Vec<OpRef>, Vec<Type>, DescrRef, usize), DispatchError> {
    let (i_args, i_width) = read_int_var_list(code, op, 2, ctx)?;
    let (r_args, r_width) = read_ref_var_list(code, op, 2 + i_width, ctx)?;
    let descr_offset = 2 + i_width + r_width;
    let descr = read_descr(code, op, descr_offset, ctx)?;
    let mut argboxes: Vec<OpRef> = Vec::with_capacity(i_args.len() + r_args.len());
    let mut argbox_types: Vec<Type> = Vec::with_capacity(i_args.len() + r_args.len());
    argboxes.extend_from_slice(&i_args);
    argbox_types.extend(std::iter::repeat(Type::Int).take(i_args.len()));
    argboxes.extend_from_slice(&r_args);
    argbox_types.extend(std::iter::repeat(Type::Ref).take(r_args.len()));
    Ok((argboxes, argbox_types, descr, descr_offset))
}

fn cond_record_call_descr<'a>(
    descr: &'a DescrRef,
    code: &[u8],
    op: &DecodedOp,
    descr_offset: usize,
) -> Result<&'a dyn majit_ir::CallDescr, DispatchError> {
    descr
        .as_call_descr()
        .ok_or(DispatchError::ResidualCallDescrNotCallDescr {
            pc: op.pc,
            descr_index: decode_descr_index(code, op, descr_offset),
        })
}

fn cond_record_concrete_args<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    allboxes: &[OpRef],
) -> Option<Vec<i64>> {
    let mut concrete_args = Vec::with_capacity(allboxes.len().saturating_sub(2));
    for boxref in allboxes.iter().skip(2) {
        match ctx.trace_ctx.box_value(*boxref) {
            Some(majit_ir::Value::Int(n)) => concrete_args.push(n),
            Some(majit_ir::Value::Ref(majit_ir::GcRef(p))) => concrete_args.push(p as i64),
            _ => return None,
        }
    }
    Some(concrete_args)
}

fn cond_record_arg_values<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    allboxes: &[OpRef],
) -> Option<Vec<majit_ir::Value>> {
    let mut values = Vec::with_capacity(allboxes.len());
    for &boxref in allboxes {
        values.push(ctx.trace_ctx.box_value(boxref)?);
    }
    Some(values)
}

fn cond_record_pure_result(concrete: ConcreteValue) -> Option<majit_ir::Value> {
    match concrete {
        ConcreteValue::Int(n) => Some(majit_ir::Value::Int(n)),
        ConcreteValue::Ref(p) => Some(majit_ir::Value::Ref(majit_ir::GcRef(p as usize))),
        ConcreteValue::Null => None,
        _ => None,
    }
}

/// `MIFrame.execute_varargs` exception bookkeeping after a recorded
/// `COND_CALL` / `COND_CALL_VALUE`. Consumes `BH_LAST_EXC_VALUE` the way
/// `try_execute_residual_call_via_executor_inner` does, then emits
/// `GUARD_EXCEPTION` + `SubRaise` or `GUARD_NO_EXCEPTION`.
fn cond_record_handle_exception<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op: &DecodedOp,
    ei: &majit_ir::descr::EffectInfo,
) -> Result<Option<(DispatchOutcome, usize)>, DispatchError> {
    let can_raise = ei.check_can_raise(false);
    let bh_exc = majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| {
        let v = c.get();
        c.set(0);
        v
    });
    if bh_exc != 0 {
        // `execute_ll_raised(..., constant=False)`: concrete + flag only.
        // `handle_possible_exception` then sets `last_exc_box` to the
        // `GUARD_EXCEPTION` result.
        ctx.set_last_exc_value_concrete(ConcreteValue::Ref(
            bh_exc as usize as pyre_object::PyObjectRef,
        ));
        ctx.fbw_mode.class_of_last_exc_is_const = false;
        if let Some(cb) = crate::callbacks::try_get() {
            (cb.drain_backend_jit_exc)();
        }
        debug_assert!(
            can_raise,
            "conditional_call helper raised on a !can_raise EffectInfo"
        );
        if can_raise {
            walker_record_guard_exception(ctx, op.pc)?;
            let exc = ctx
                .last_exc_value()
                .expect("cond_record_handle_exception seeded last_exc_value");
            let exc_concrete = ctx.last_exc_value_concrete();
            return Ok(Some((
                DispatchOutcome::SubRaise { exc, exc_concrete },
                op.next_pc,
            )));
        }
    } else if can_raise {
        ctx.trace_ctx.record_guard(OpCode::GuardNoException, &[]);
        walker_capture_snapshot_for_last_guard(ctx, op.pc)?;
    }
    Ok(None)
}

fn concrete_from_box_value(value: Option<majit_ir::Value>) -> ConcreteValue {
    match value {
        Some(majit_ir::Value::Int(n)) => ConcreteValue::Int(n),
        Some(majit_ir::Value::Ref(majit_ir::GcRef(p))) => {
            ConcreteValue::Ref(p as pyre_object::PyObjectRef)
        }
        _ => ConcreteValue::Null,
    }
}

fn concrete_ref_is_null(value: ConcreteValue) -> bool {
    match value {
        ConcreteValue::Null => true,
        ConcreteValue::Ref(p) => p.is_null() || p == pyre_object::PY_NULL,
        _ => false,
    }
}

/// After a typed `conditional_call` helper returns: publish this opcode's
/// `next_pc`, then bump the executed-effect odometer the way
/// `try_execute_residual_call_via_executor_inner` does for an executed
/// residual. That path skips the bump when `reentrant_residual` holds
/// (`EffectInfo::check_is_elidable` or `EF_LOOPINVARIANT`).
fn publish_executed_conditional_call<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    next_pc: usize,
    ei: &majit_ir::descr::EffectInfo,
) {
    ctx.live_after_jit_pc = next_pc;
    majit_metainterp::note_residual_committed_for_effect(ei);
    if !ei.check_is_elidable() && ei.extraeffect != majit_ir::ExtraEffect::LoopInvariant {
        fbw_bump_executed_effect("conditional_call");
    }
}

/// `pyjitpl.py opimpl_conditional_call_ir_v` / `do_conditional_call`.
///
/// Operand layout `iiIRd`: condition, funcptr, I-list, R-list, descr.
/// A constant-false condition records nothing so the heapcache can keep
/// the arguments virtual.
pub(crate) fn dispatch_conditional_call_ir_v<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    let cond = read_int_reg(code, op, 0, ctx)?;
    let funcptr = read_int_reg(code, op, 1, ctx)?;
    let (argboxes, argbox_types, descr, descr_offset) = read_cond_record_ir_tail(code, op, ctx)?;
    let funcptr = word_funcptr(ctx, decode_descr_index(code, op, descr_offset), funcptr);
    let call_descr = cond_record_call_descr(&descr, code, op, descr_offset)?;
    // pyjitpl.py `opimpl_conditional_call_ir_v`: ConstInt(0) returns without recording.
    if cond.is_constant() {
        let zero = matches!(ctx.trace_ctx.box_value(cond), Some(majit_ir::Value::Int(0)));
        if zero {
            return Ok((DispatchOutcome::Continue, op.next_pc));
        }
    }
    let allboxes = build_allboxes(
        funcptr,
        &argboxes,
        &argbox_types,
        call_descr.arg_types(),
        Some(cond),
    );
    let ei = call_descr.get_extra_info().clone();
    let arg_types = call_descr.arg_types().to_vec();
    assert!(
        !ei.check_forces_virtual_or_virtualizable(),
        "conditional_call target must not force virtualizable"
    );
    let cond_concrete: Option<bool> = match ctx.trace_ctx.box_value(cond) {
        Some(majit_ir::Value::Int(n)) => Some(n != 0),
        _ => match read_int_reg_concrete(code, op, 0, ctx) {
            ConcreteValue::Int(n) => Some(n != 0),
            ConcreteValue::Bool(b) => Some(b),
            _ => None,
        },
    };
    // `_ll_list_resize_hint_really` (`rlist.py`) replaces the item block of
    // the list it is given and drops the items past the new size. No journal
    // undoes that, so a rewind region admits it only for a list the region
    // allocated.
    if cond_concrete == Some(true)
        && ctx.is_authoritative_executor
        && !ei.check_is_elidable()
        && ei.extraeffect != majit_ir::ExtraEffect::LoopInvariant
    {
        let mut written = argboxes
            .iter()
            .zip(&argbox_types)
            .filter(|(_, ty)| **ty == Type::Ref)
            .map(|(arg, _)| *arg);
        let receiver = match (written.next(), written.next()) {
            (Some(only), None) => Some(only),
            _ => None,
        };
        fbw_binop_rewind_refuse_commit(ctx, op.pc, receiver)?;
    }
    ctx.trace_ctx
        .profiler()
        .count_ops(OpCode::CondCallN, majit_metainterp::counters::OPS);
    ctx.trace_ctx
        .profiler()
        .count_ops(OpCode::CondCallN, majit_metainterp::counters::RECORDED_OPS);
    let _recorded = ctx
        .trace_ctx
        .record_op_with_descr(OpCode::CondCallN, &allboxes, descr);
    // `_record_helper_varargs` runs `heapcache.invalidate_caches_varargs`
    // before it appends. `record_op_with_descr` does not, so do it here
    // the same way residual_call does.
    ctx.trace_ctx
        .heapcache_invalidate_caches_varargs(OpCode::CondCallN, Some(&ei), &allboxes);
    ctx.clear_last_exc_value();
    majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
    // `do_conditional_call` always has a concrete BoxInt (`execute_varargs`).
    if cond_concrete.is_none() && ctx.is_authoritative_executor {
        walker_gc_store_not_executed(ctx, op.pc)?;
    }
    let cond_true = cond_concrete.unwrap_or(false);
    if cond_true && ctx.is_authoritative_executor {
        if let Some(majit_ir::Value::Int(func_addr)) = ctx.trace_ctx.box_value(funcptr)
            && func_addr != 0
            && !majit_jitcode::codewriter::call::is_symbolic_fnaddr(func_addr)
            && let Some(concrete_args) = cond_record_concrete_args(ctx, &allboxes)
        {
            majit_metainterp::call_void_function_typed(
                func_addr as *const (),
                &concrete_args,
                &arg_types,
            );
            publish_executed_conditional_call(ctx, op.next_pc, &ei);
        } else {
            // `do_conditional_call` runs `executor.execute_varargs` whenever
            // the condition holds; the body after this op reads what the
            // callee wrote.
            if fbw_debug_abort_enabled() {
                eprintln!(
                    "[fbw-cond-call] not executed pc={} funcptr={:?} args={:?}",
                    op.pc,
                    ctx.trace_ctx.box_value(funcptr),
                    allboxes
                        .iter()
                        .map(|&b| (b, ctx.trace_ctx.box_value(b)))
                        .collect::<Vec<_>>(),
                );
            }
            walker_gc_store_not_executed(ctx, op.pc)?;
        }
    }
    if let Some(out) = cond_record_handle_exception(ctx, op, &ei)? {
        return Ok(out);
    }
    Ok((DispatchOutcome::Continue, op.next_pc))
}

/// `pyjitpl.py _opimpl_conditional_call_value` / `do_conditional_call(is_value=True)`.
///
/// `iiIRd>i`: value, funcptr, I-list, R-list, descr, dst.
fn dispatch_conditional_call_value_ir<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
    first: OpRef,
    opcode: OpCode,
    dst_bank: char,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    let funcptr = read_int_reg(code, op, 1, ctx)?;
    let (argboxes, argbox_types, descr, descr_offset) = read_cond_record_ir_tail(code, op, ctx)?;
    let funcptr = word_funcptr(ctx, decode_descr_index(code, op, descr_offset), funcptr);
    let call_descr = cond_record_call_descr(&descr, code, op, descr_offset)?;
    let dst = code[op.pc + 1 + descr_offset + 2] as usize;
    // `_opimpl_conditional_call_value`: Const nonnull returns the value
    // box without recording, so the heapcache can keep args virtual.
    if first.is_constant() {
        let nonnull = match ctx.trace_ctx.box_value(first) {
            Some(majit_ir::Value::Int(n)) => n != 0,
            Some(majit_ir::Value::Ref(majit_ir::GcRef(p))) => p != 0,
            _ => false,
        };
        if nonnull {
            let concrete = concrete_from_box_value(ctx.trace_ctx.box_value(first));
            match dst_bank {
                'i' => write_int_reg(ctx, op.pc, dst, first, concrete)?,
                'r' => {
                    write_ref_reg(ctx, op.pc, dst, first, concrete)?;
                }
                _ => unreachable!("cond_call_value dst bank is i or r"),
            }
            return Ok((DispatchOutcome::Continue, op.next_pc));
        }
    }
    let allboxes = build_allboxes(
        funcptr,
        &argboxes,
        &argbox_types,
        call_descr.arg_types(),
        Some(first),
    );
    let ei = call_descr.get_extra_info().clone();
    let arg_types = call_descr.arg_types().to_vec();
    assert!(
        !ei.check_forces_virtual_or_virtualizable(),
        "conditional_call_value target must not force virtualizable"
    );
    ctx.trace_ctx
        .profiler()
        .count_ops(opcode, majit_metainterp::counters::OPS);
    ctx.trace_ctx
        .profiler()
        .count_ops(opcode, majit_metainterp::counters::RECORDED_OPS);
    // `do_conditional_call(is_value=True)` → `execute_varargs(..., pure=True)`:
    // snapshot the recorder so `record_result_of_call_pure` can cut an
    // all-constant COND_CALL_VALUE back out.
    let patch_pos = ctx.trace_ctx.get_trace_position();
    let descr_for_pure = descr.clone();
    let recorded = ctx.trace_ctx.record_op_with_descr(opcode, &allboxes, descr);
    ctx.trace_ctx
        .heapcache_invalidate_caches_varargs(opcode, Some(&ei), &allboxes);
    let should_call = match ctx.trace_ctx.box_value(first) {
        Some(majit_ir::Value::Int(n)) => n == 0,
        Some(majit_ir::Value::Ref(majit_ir::GcRef(p))) => p == 0,
        _ => match dst_bank {
            'i' => matches!(
                read_int_reg_concrete(code, op, 0, ctx),
                ConcreteValue::Int(0)
            ),
            'r' => concrete_ref_is_null(read_ref_reg_concrete(code, op, 0, ctx)),
            _ => false,
        },
    };
    ctx.clear_last_exc_value();
    majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.set(0));
    let (result, concrete) = if should_call && ctx.is_authoritative_executor {
        if let Some(majit_ir::Value::Int(func_addr)) = ctx.trace_ctx.box_value(funcptr)
            && func_addr != 0
            && !majit_jitcode::codewriter::call::is_symbolic_fnaddr(func_addr)
            && let Some(concrete_args) = cond_record_concrete_args(ctx, &allboxes)
        {
            let (result, concrete) = match dst_bank {
                'i' => {
                    let n = majit_metainterp::executor::do_call_positional(
                        descr_for_pure
                            .as_call_descr()
                            .expect("conditional_call_value descr is a CallDescr"),
                        func_addr,
                        &concrete_args,
                    );
                    (recorded, ConcreteValue::Int(n))
                }
                'r' => {
                    let p = majit_metainterp::call_ref_function_typed(
                        func_addr as *const (),
                        &concrete_args,
                        &arg_types,
                    );
                    (
                        recorded,
                        ConcreteValue::Ref(p as usize as pyre_object::PyObjectRef),
                    )
                }
                _ => (recorded, ConcreteValue::Null),
            };
            publish_executed_conditional_call(ctx, op.next_pc, &ei);
            (result, concrete)
        } else {
            (recorded, ConcreteValue::Null)
        }
    } else if should_call {
        (recorded, ConcreteValue::Null)
    } else {
        (
            first,
            concrete_from_box_value(ctx.trace_ctx.box_value(first)),
        )
    };
    let concrete_pin = match concrete {
        ConcreteValue::Ref(obj) => owner_root_if_gc(obj as usize),
        _ => None,
    };
    // `execute_varargs(..., pure=True)` then `record_result_of_call_pure`.
    // Skip when the walk had no concrete result (non-authoritative /
    // symbolic target): folding a Null would invent a constant.
    // Also skip when the helper raised (`not last_exc_value`).
    let raised = majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|c| c.get()) != 0;
    let result = if raised {
        result
    } else {
        match cond_record_pure_result(concrete) {
            Some(result_value) => {
                if let Some(arg_values) = cond_record_arg_values(ctx, &allboxes) {
                    ctx.trace_ctx.record_result_of_call_pure(
                        recorded,
                        &allboxes,
                        &arg_values,
                        descr_for_pure,
                        patch_pos,
                        opcode,
                        result_value,
                    )
                } else {
                    result
                }
            }
            None => result,
        }
    };
    let concrete = match concrete {
        ConcreteValue::Ref(obj) => ConcreteValue::Ref(pinned_obj(&concrete_pin, obj)),
        other => other,
    };
    // `history.record`: the result box carries the executed value.
    if let Some(value) = cond_record_pure_result(concrete) {
        ctx.trace_ctx.try_set_opref_concrete(result, value);
    }
    match dst_bank {
        'i' => write_int_reg(ctx, op.pc, dst, result, concrete)?,
        'r' => {
            write_ref_reg(ctx, op.pc, dst, result, concrete)?;
        }
        _ => unreachable!("cond_call_value dst bank is i or r"),
    }
    // `execute_varargs`: `exc = exc and not isinstance(op, Const)`.
    if result.is_constant() && !raised {
        return Ok((DispatchOutcome::Continue, op.next_pc));
    }
    if let Some(out) = cond_record_handle_exception(ctx, op, &ei)? {
        return Ok(out);
    }
    Ok((DispatchOutcome::Continue, op.next_pc))
}

pub(crate) fn dispatch_conditional_call_value_ir_i<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    let first = read_int_reg(code, op, 0, ctx)?;
    dispatch_conditional_call_value_ir(code, op, ctx, first, OpCode::CondCallValueI, 'i')
}

pub(crate) fn dispatch_conditional_call_value_ir_r<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    let first = read_ref_reg(code, op, 0, ctx)?;
    dispatch_conditional_call_value_ir(code, op, ctx, first, OpCode::CondCallValueR, 'r')
}

/// `pyjitpl.py opimpl_record_known_result_i_ir_v` / `blackhole.py
/// bhimpl_record_known_result_{i,r}_ir_v`. Record only; the body is `pass`.
fn dispatch_record_known_result_ir<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
    first: OpRef,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    let funcptr = read_int_reg(code, op, 1, ctx)?;
    let (argboxes, argbox_types, descr, descr_offset) = read_cond_record_ir_tail(code, op, ctx)?;
    let funcptr = word_funcptr(ctx, decode_descr_index(code, op, descr_offset), funcptr);
    let call_descr = cond_record_call_descr(&descr, code, op, descr_offset)?;
    let allboxes = build_allboxes(
        funcptr,
        &argboxes,
        &argbox_types,
        call_descr.arg_types(),
        Some(first),
    );
    let ei = call_descr.get_extra_info().clone();
    // `opimpl_record_known_result_i_ir_v` records via
    // `_record_helper_varargs` and increments only RECORDED_OPS.
    ctx.trace_ctx.profiler().count_ops(
        OpCode::RecordKnownResult,
        majit_metainterp::counters::RECORDED_OPS,
    );
    let _recorded = ctx
        .trace_ctx
        .record_op_with_descr(OpCode::RecordKnownResult, &allboxes, descr);
    ctx.trace_ctx.heapcache_invalidate_caches_varargs(
        OpCode::RecordKnownResult,
        Some(&ei),
        &allboxes,
    );
    Ok((DispatchOutcome::Continue, op.next_pc))
}

pub(crate) fn dispatch_record_known_result_i_ir_v<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    let first = read_int_reg(code, op, 0, ctx)?;
    dispatch_record_known_result_ir(code, op, ctx, first)
}

pub(crate) fn dispatch_record_known_result_r_ir_v<Sym: WalkSym>(
    code: &[u8],
    op: &DecodedOp,
    ctx: &mut WalkContext<'_, '_, Sym>,
) -> Result<(DispatchOutcome, usize), DispatchError> {
    let first = read_ref_reg(code, op, 0, ctx)?;
    dispatch_record_known_result_ir(code, op, ctx, first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_arg_roots_forward_refs_without_rewinding_published_slots() {
        let _test_gil = crate::TestGilGuard::acquire();
        let roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::shadow_stack_len();
        const WORD: usize = 0x9e_0000_1000;
        let mut args = [WORD as i64, WORD as i64, 0];
        let pins = ResidualArgPins::capture(&args, &[true, false, true]);
        // `publish_roots` is itself a residual. Its slots belong to the
        // translated caller and survive the native argument owner's drop.
        assert_eq!(roots.publish(&[pyre_object::PY_NULL]), base);
        {
            let _stw = majit_gc::gc_sync::quiesce_mutators();
            majit_gc::shadow_stack::walk_my_extra_areas(|root| {
                if root.0 == WORD {
                    root.0 += 0x80;
                }
            });
        }
        pins.refresh(&mut args);
        assert_eq!(args, [(WORD + 0x80) as i64, WORD as i64, 0]);
        drop(pins);
        assert_eq!(pyre_object::gc_roots::shadow_stack_len(), base + 1);
        assert!(roots.get(base).is_null());

        // Root-stack index/length helpers have no Ref arguments but still
        // publish slots that their next translated instruction consumes.
        let pins = ResidualArgPins::capture(&[base as i64, 1], &[false, false]);
        roots.publish(&[pyre_object::PY_NULL]);
        drop(pins);
        assert_eq!(pyre_object::gc_roots::shadow_stack_len(), base + 2);
    }
    use majit_ir::{GcRef, Type, Value};
    use majit_metainterp::TraceCtx;

    fn no_sub_jitcodes(_idx: usize) -> Option<SubJitCodeBody> {
        None
    }

    fn build_from_parent(
        parent: &InlineParentFrame,
        tc: &mut TraceCtx,
    ) -> Option<AbortHandoffFrame> {
        let pjc = crate::state::pyjitcode_for_jitcode_index(parent.jitcode_index as i32)
            .expect("codeless tail pyjitcode");
        let session = std::cell::RefCell::new(WalkSession::default());
        let regs_r = RegisterBank::default();
        let regs_i = RegisterBank::default();
        let regs_f = RegisterBank::default();
        let mut concrete_i = [];
        let ctx: WalkContext<'_, '_, crate::state::PyreSym> = WalkContext {
            frame_state: WalkFrameState::new(WalkFrameStateData::default()),
            inline_callee_consts: None,
            fbw_mode: FbwWalkMode::default(),
            session: &session,
            registers_r: &regs_r,
            registers_i: &regs_i,
            registers_f: &regs_f,
            concrete_registers_i: &mut concrete_i,
            descr_refs: &[],
            raw_descrs: RawDescrPool::Global,
            is_authoritative_executor: false,
            trace_ctx: tc,
            metainterp: None,
            is_top_level: true,
            sub_jitcode_lookup: &no_sub_jitcodes,
            entry_py_pc: EntryPyPc::Py(0),
            outer_resume_marker_jit_pc: None,
            outer_jitcode_index: 0,
            pending_guard_snapshot_error: None,
            live_before_jit_pc: usize::MAX,
            live_after_jit_pc: usize::MAX,
        };
        build_codeless_continuation_parent(&ctx, parent, &pjc, "test", 0)
    }

    /// A required live operand (the constructor instance) with no concrete
    /// value is an incomplete image. `_copy_data_from_miframe` does not
    /// invent one.
    #[test]
    fn codeless_continuation_declines_a_no_concrete_instance() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut tc = TraceCtx::for_test_types(&[Type::Ref, Type::Ref]);
        let instance = OpRef::input_arg_ref(0);
        tc.set_opref_concrete(instance, Value::Ref(GcRef::NO_CONCRETE));
        let parent = ctor_continuation_parent_frame(instance).expect("descr_call tail installs");
        assert!(
            build_from_parent(&parent, &mut tc).is_none(),
            "a NO_CONCRETE instance must decline the whole image",
        );
    }

    /// The pending `__init__` result is the one slot `_setup_return_value_r`
    /// has not written yet. An empty `INIT_RESULT_REG` still yields an image,
    /// with that register left unset.
    #[test]
    fn codeless_continuation_accepts_an_empty_init_result_reg() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::module::thread::ensure_runtime_thread();
        let mut tc = TraceCtx::for_test_types(&[Type::Ref, Type::Ref]);
        let instance = OpRef::input_arg_ref(0);
        let pending = OpRef::input_arg_ref(1);
        let instance_ptr = pyre_object::w_none() as usize;
        tc.set_opref_concrete(instance, Value::Ref(GcRef(instance_ptr)));
        tc.set_opref_concrete(pending, Value::Ref(GcRef::NO_CONCRETE));
        let mut parent =
            ctor_continuation_parent_frame(instance).expect("descr_call tail installs");
        parent.boxes.resize(
            crate::ctor_continuation::INIT_RESULT_REG as usize + 1,
            pending,
        );
        parent.boxes[crate::ctor_continuation::INIT_RESULT_REG as usize] = pending;
        let handoff = build_from_parent(&parent, &mut tc)
            .expect("only INIT_RESULT_REG empty must still yield an image");
        assert!(
            handoff
                .banks
                .ref_word(crate::ctor_continuation::INIT_RESULT_REG as usize)
                .is_none(),
            "the pending call-result register stays unset",
        );
        let written = handoff
            .banks
            .ref_word(crate::ctor_continuation::INSTANCE_REG as usize)
            .expect("the instance must be in the image");
        assert_eq!(written, instance_ptr as i64);
    }

    /// A leftover concrete on a colour with no box is not a live register.
    /// `_copy_data_from_miframe` copies only colours that hold a box;
    /// `ResumeDataDirectReader.write_a_ref` writes only the live numbering.
    #[test]
    fn fill_abort_miframe_does_not_copy_a_stale_concrete_without_a_box() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::module::thread::ensure_runtime_thread();
        let mut builder = majit_metainterp::JitCodeBuilder::new();
        builder.load_const_r_value(0, 0);
        builder.load_const_r_value(1, 0);
        let jitcode = std::sync::Arc::new(builder.finish());
        assert!(
            jitcode.num_regs_r() >= 2,
            "the fixture needs a live colour and a dead colour"
        );

        let miframe = majit_metainterp::MIFrame::new(jitcode, 0);
        let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&miframe);
        let live_box = OpRef::input_arg_ref(0);
        let live_ptr = pyre_object::w_none() as usize;
        let stale_ptr = 0x1000usize;
        let regs_r = RegisterBank::new([live_box, OpRef::NONE]);
        let regs_i = RegisterBank::default();
        let regs_f = RegisterBank::default();
        let mut tc = TraceCtx::for_test_types(&[Type::Ref]);
        tc.set_opref_concrete(live_box, Value::Ref(GcRef(live_ptr)));
        let mut data = WalkFrameStateData::default();
        data.concrete_registers_r = vec![
            ConcreteValue::Ref(live_ptr as pyre_object::PyObjectRef),
            ConcreteValue::Ref(stale_ptr as pyre_object::PyObjectRef),
        ];
        let frame_state = WalkFrameState::new(data);
        assert!(
            fill_abort_miframe_register_banks(
                &tc,
                &mut banks,
                &regs_i,
                &regs_r,
                &regs_f,
                &[],
                &frame_state,
                None,
            ),
            "a live colour with a box must still yield an image"
        );
        let written = banks
            .ref_word(0)
            .expect("the live colour with a box is copied");
        assert_eq!(written, live_ptr as i64);
        assert!(
            banks.ref_word(1).is_none(),
            "a non-live Ref colour with a stale concrete must stay unset"
        );
    }

    /// An image that still holds the native `Arguments` is refused, and the
    /// same frame without that word is accepted.
    #[test]
    fn abort_image_holding_the_native_arguments_is_refused() {
        pyre_interpreter::module::thread::ensure_runtime_thread();
        let mut builder = majit_metainterp::JitCodeBuilder::new();
        builder.load_const_r_value(0, 0);
        builder.load_const_r_value(1, 0);
        let frame = majit_metainterp::MIFrame::new(std::sync::Arc::new(builder.finish()), 0);
        let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&frame);
        let arguments = 0x2000usize;
        banks.set_ref_word(0, pyre_object::w_none() as i64);
        banks.set_ref_word(1, arguments as i64);
        assert!(frame_holds_native_arguments(&frame, &banks, arguments));

        let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&frame);
        banks.set_ref_word(0, pyre_object::w_none() as i64);
        assert!(!frame_holds_native_arguments(&frame, &banks, arguments));
    }

    /// A live colour whose box has no recoverable concrete refuses the
    /// image. `_copy_data_from_miframe` (`blackhole.py`) copies
    /// `box.getref_base()`; an unstamped FrontendOp reads as NULL.
    #[test]
    fn fill_abort_miframe_refuses_a_virtual_ref_box() {
        pyre_interpreter::module::thread::ensure_runtime_thread();
        let mut builder = majit_metainterp::JitCodeBuilder::new();
        builder.load_const_r_value(0, 0);
        let jitcode = std::sync::Arc::new(builder.finish());
        assert!(jitcode.num_regs_r() >= 1, "the fixture needs a live colour");

        let miframe = majit_metainterp::MIFrame::new(jitcode, 0);
        let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&miframe);
        let live_box = OpRef::input_arg_ref(0);
        let regs_r = RegisterBank::new([live_box]);
        let regs_i = RegisterBank::default();
        let regs_f = RegisterBank::default();
        let tc = TraceCtx::for_test_types(&[Type::Ref]);
        let frame_state = WalkFrameState::new(WalkFrameStateData::default());
        assert!(
            !fill_abort_miframe_register_banks(
                &tc,
                &mut banks,
                &regs_i,
                &regs_r,
                &regs_f,
                &[],
                &frame_state,
                None,
            ),
            "a live colour with no recoverable concrete must refuse the image"
        );
        assert!(
            banks.ref_word(0).is_none(),
            "a refused colour must not leave a zeroed bank word"
        );
    }

    /// `_copy_data_from_miframe` copies every colour that holds a box, not
    /// only the resume marker's live set. A leftover concrete on a colour
    /// with `OpRef::NONE` is not a box and stays unset.
    ///
    /// `build_single_frame_miframe` needs a decoded `-live-` table, which
    /// unit tests cannot install with this module's scaffolding, so this
    /// exercises the remaining walk that function calls after the live pass.
    #[test]
    fn fill_remaining_miframe_copies_a_box_outside_the_live_set() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::module::thread::ensure_runtime_thread();
        let mut builder = majit_metainterp::JitCodeBuilder::new();
        builder.load_const_r_value(0, 0);
        builder.load_const_r_value(1, 0);
        builder.load_const_r_value(2, 0);
        let jitcode = std::sync::Arc::new(builder.finish());
        assert!(
            jitcode.num_regs_r() >= 3,
            "the fixture needs a live colour, a non-live colour, and a dead colour"
        );

        let mut miframe = majit_metainterp::MIFrame::new(jitcode, 0);
        let live_box = OpRef::input_arg_ref(0);
        let nonlive_box = OpRef::input_arg_ref(1);
        let live_ptr = pyre_object::w_none() as usize;
        let nonlive_ptr = 0x2000usize;
        let stale_ptr = 0x1000usize;
        let regs_r = RegisterBank::new([live_box, nonlive_box, OpRef::NONE]);
        let regs_i = RegisterBank::default();
        let regs_f = RegisterBank::default();
        let mut tc = TraceCtx::for_test_types(&[Type::Ref, Type::Ref]);
        tc.set_opref_concrete(live_box, Value::Ref(GcRef(live_ptr)));
        tc.set_opref_concrete(nonlive_box, Value::Ref(GcRef(nonlive_ptr)));
        let mut data = WalkFrameStateData::default();
        data.concrete_registers_r = vec![
            ConcreteValue::Ref(live_ptr as pyre_object::PyObjectRef),
            ConcreteValue::Ref(nonlive_ptr as pyre_object::PyObjectRef),
            ConcreteValue::Ref(stale_ptr as pyre_object::PyObjectRef),
        ];
        let frame_state = WalkFrameState::new(data);
        // Colour 0 is in the live set: the live pass stamps it first.
        miframe.ref_regs[0] = Some(OpRef::const_ptr(GcRef(live_ptr)));
        let session = std::cell::RefCell::new(WalkSession::default());
        let mut concrete_i = [];
        let ctx: WalkContext<'_, '_, crate::state::PyreSym> = WalkContext {
            frame_state,
            inline_callee_consts: None,
            fbw_mode: FbwWalkMode::default(),
            session: &session,
            registers_r: &regs_r,
            registers_i: &regs_i,
            registers_f: &regs_f,
            concrete_registers_i: &mut concrete_i,
            descr_refs: &[],
            raw_descrs: RawDescrPool::Global,
            is_authoritative_executor: false,
            trace_ctx: &mut tc,
            metainterp: None,
            is_top_level: true,
            sub_jitcode_lookup: &no_sub_jitcodes,
            entry_py_pc: EntryPyPc::Py(0),
            outer_resume_marker_jit_pc: None,
            outer_jitcode_index: 0,
            pending_guard_snapshot_error: None,
            live_before_jit_pc: usize::MAX,
            live_after_jit_pc: usize::MAX,
        };
        assert!(
            fill_remaining_miframe_register_banks(&ctx, &mut miframe),
            "a colour with a box must still yield an image"
        );
        let written_live = miframe
            .ref_value_for_blackhole(0)
            .expect("the live colour with a box stays copied");
        assert_eq!(written_live, live_ptr as i64);
        let written_nonlive = miframe
            .ref_value_for_blackhole(1)
            .expect("a non-live colour that holds a box is copied");
        assert_eq!(written_nonlive, nonlive_ptr as i64);
        assert!(
            miframe.ref_regs[2].is_none(),
            "a non-live Ref colour with a stale concrete must stay unset"
        );
    }

    /// `_get_opimpl_method` advances `MIFrame.pc` before dest write; convert
    /// copies that pc only once dest is populated, so a dest-aliased
    /// `newlist_from_array` is not re-run with the list as its array operand.
    #[test]
    fn abort_latch_resume_pc_advances_only_after_dest_write() {
        let _test_gil = crate::TestGilGuard::acquire();
        let state = WalkFrameState::default();
        assert_eq!(state.borrow().residual_call_next_pc, None);
        assert!(!state.borrow().residual_dest_written);
        state.borrow_mut().residual_call_next_pc = Some(460);
        assert!(
            !state.borrow().residual_dest_written,
            "decoding dest does not populate it"
        );
        state.borrow_mut().residual_dest_written = true;
        assert_eq!(abort_latch_resume_pc_from_state(&state.borrow(), 453), 460);
    }

    /// `jit_next` StopIteration is `ConcreteValue::Ref(PY_NULL)`, a populated
    /// dest. `ConcreteValue::Null` is the unknown sentinel.
    #[test]
    fn dest_concrete_executed_null_is_reconstructable() {
        assert!(dest_concrete_is_reconstructable(ConcreteValue::Ref(
            pyre_object::PY_NULL
        )));
        assert!(dest_concrete_is_reconstructable(ConcreteValue::Int(0)));
        assert!(!dest_concrete_is_reconstructable(ConcreteValue::Null));
    }

    /// After dest write of an executed NULL, `residual_call_pc` is cleared
    /// (`write_residual_call_result_to_dst`). The next opcode's abort resumes
    /// past the CALL (`pyjitpl.py` `_get_opimpl_method` already advanced
    /// `MIFrame.pc`).
    #[test]
    fn abort_latch_does_not_rerun_executed_null_residual_on_next_opcode() {
        let state = WalkFrameState::default();
        state.borrow_mut().residual_call_next_pc = Some(1137);
        state.borrow_mut().residual_call_pc = Some(1134);
        state.borrow_mut().residual_dest_written = true;
        assert!(dest_concrete_is_reconstructable(ConcreteValue::Ref(
            pyre_object::PY_NULL
        )));
        {
            let mut data = state.borrow_mut();
            data.residual_call_pc = None;
            data.unpopulated_residual_call_pc = None;
        }
        {
            let mut data = state.borrow_mut();
            if let Some(pc) = data.residual_call_pc.take() {
                data.unpopulated_residual_call_pc = Some(pc);
            }
            data.residual_call_next_pc = None;
            data.residual_dest_written = false;
        }
        assert_eq!(
            abort_latch_resume_pc_from_state(&state.borrow(), 1137),
            1137,
            "executed NULL dest must resume past the CALL"
        );
    }

    /// An inlined residual CALL writes dest through `write_ref_reg`.
    /// `make_result_of_lastop` (`pyjitpl.py`) still populated dest, so the
    /// next opcode's abort must not rewind to the CALL
    /// (`_get_opimpl_method` already advanced `MIFrame.pc`).
    #[test]
    fn abort_latch_does_not_rerun_inlined_residual_after_dest_write() {
        let state = WalkFrameState::default();
        state.borrow_mut().residual_call_next_pc = Some(326);
        state.borrow_mut().residual_call_pc = Some(318);
        note_residual_dest_populated_in_state(&mut state.borrow_mut(), true);
        {
            let mut data = state.borrow_mut();
            if let Some(pc) = data.residual_call_pc.take() {
                data.unpopulated_residual_call_pc = Some(pc);
            }
            data.residual_call_next_pc = None;
            data.residual_dest_written = false;
        }
        assert_eq!(
            abort_latch_resume_pc_from_state(&state.borrow(), 370),
            370,
            "inlined CALL dest populated; later opcode abort must not rewind"
        );
    }

    /// A dest without `getref_base` is not populated. The following opcode's
    /// missing-value abort re-runs the CALL (`_copy_data_from_miframe`).
    #[test]
    fn abort_latch_resume_pc_reruns_unpopulated_residual_on_next_opcode() {
        let state = WalkFrameState::default();
        state.borrow_mut().current_op_pc = Some(CurrentOpPc {
            pc: 1134,
            effects_at_step: 0,
        });
        state.borrow_mut().residual_call_next_pc = Some(1137);
        state.borrow_mut().residual_call_pc = Some(1134);
        state.borrow_mut().residual_dest_written = true;
        assert_eq!(
            abort_latch_resume_pc_from_state(&state.borrow(), 1134),
            1137
        );
        {
            let mut data = state.borrow_mut();
            data.unpopulated_residual_call_pc = data.residual_call_pc.take();
            data.residual_call_next_pc = None;
            data.residual_dest_written = false;
        }
        assert_eq!(
            abort_latch_resume_pc_from_state(&state.borrow(), 1137),
            1134
        );
        {
            let mut data = state.borrow_mut();
            if let Some(pc) = data.residual_call_pc.take() {
                data.unpopulated_residual_call_pc = Some(pc);
            }
            data.residual_call_next_pc = None;
            data.residual_dest_written = false;
        }
        assert_eq!(
            abort_latch_resume_pc_from_state(&state.borrow(), 1137),
            1134,
            "live/ must not drop the unpopulated CALL"
        );
    }

    /// A raising residual CALL leaves via `catch_exception` without writing
    /// its normal-return dest (`pyjitpl.py` `finishframe_exception`).
    /// Discarding its rewind state on catch prevents a later abort inside the
    /// handler or operation-error preamble from rewinding back to the CALL.
    #[test]
    fn abort_latch_does_not_rewind_to_raising_call_after_catch_edge() {
        let state = WalkFrameState::default();
        state.borrow_mut().residual_call_next_pc = Some(1180);
        state.borrow_mut().residual_call_pc = Some(1171);
        discard_residual_pc_advanced_in_state(&mut state.borrow_mut());
        {
            let mut data = state.borrow_mut();
            if let Some(pc) = data.residual_call_pc.take() {
                data.unpopulated_residual_call_pc = Some(pc);
            }
            data.residual_call_next_pc = None;
            data.residual_dest_written = false;
        }
        assert_eq!(
            abort_latch_resume_pc_from_state(&state.borrow(), 1246),
            1246,
            "handler/preamble abort after caught raise must resume at the handler op"
        );
    }

    /// A banks-only latch publishes one raw `AbortedWalkImage` and leaves the
    /// tracing MIFrame unminted.
    #[test]
    fn publish_latched_abort_keeps_raw_bank_words() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::module::thread::ensure_runtime_thread();
        reset_single_frame_blackhole();
        let mut builder = majit_metainterp::JitCodeBuilder::new();
        builder.load_const_i_value(0, 0);
        builder.load_const_i_value(1, 0);
        builder.load_const_r_value(0, 0);
        builder.load_const_f_value(0, 0);
        let jitcode = std::sync::Arc::new(builder.finish());
        let miframe = majit_metainterp::MIFrame::new(jitcode, 0);
        assert!(miframe.int_regs[0].is_none());
        assert!(miframe.ref_regs[0].is_none());
        assert!(miframe.float_regs[0].is_none());

        let int_word = 42_i64;
        let ref_word = pyre_object::w_none() as i64;
        let float_word = 1.5f64.to_bits() as i64;
        let last_exc = 0xABC_i64;
        let mut banks = majit_metainterp::BlackholeAbortBanks::sized_for(&miframe);
        banks.registers_i[0] = Some(int_word);
        banks.set_ref_word(0, ref_word);
        banks.registers_f[0] = Some(float_word);

        relatch_single_frame_blackhole(LatchedSingleFrameBlackhole {
            miframe,
            banks,
            last_exc_value: last_exc,
            raising_exception: true,
            mirror_stack: None,
            root_brackets: Default::default(),
            origin: "test-publish-raw-banks",
        });

        let mut ctx = TraceCtx::for_test(0);
        assert!(publish_latched_abort_framestack(&mut ctx));
        let frame = &ctx
            .aborted_framestack
            .as_ref()
            .expect("published framestack")
            .frames[0];
        assert!(frame.int_regs[0].is_none());
        assert!(frame.ref_regs[0].is_none());
        assert!(frame.float_regs[0].is_none());
        let image = ctx.aborted_walk.as_ref().expect("published raw walk image");
        assert_eq!(image.banks.len(), 1);
        assert_eq!(image.banks[0].registers_i[0], Some(int_word));
        assert_eq!(image.banks[0].ref_word(0), Some(ref_word));
        assert_eq!(image.banks[0].registers_f[0], Some(float_word));
        assert!(image.banks[0].registers_i[1].is_none());
        assert_eq!(image.last_exc_value, last_exc);
        assert!(image.raising_exception);
        reset_single_frame_blackhole();
    }
}
