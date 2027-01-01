use std::cell::{RefCell, RefMut};
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

use majit_ir::operand::Operand;
/// Pure operation optimization (Common Subexpression Elimination).
///
/// Translated from rpython/jit/metainterp/optimizeopt/pure.py.
///
/// When the same pure operation is seen again with the same arguments,
/// the cached result is returned instead of recomputing.
use majit_ir::{CompileArena, Op, OpCode, OpRc, OpRef, Value};

use crate::optimizeopt::info::{PreambleOp, PtrInfoExt};
use crate::optimizeopt::{OptContext, Optimization, OptimizationResult};

/// pure.py: extra_call_pure entry.
/// RPython stores AbstractResOp (or PreambleOp) directly in the list.
/// isinstance(old_op, PreambleOp) check → force_op_from_preamble → replace.
#[derive(Clone, Debug)]
enum ExtraCallPureEntry {
    Direct {
        key: PureOpKey<Operand>,
        result: Operand,
    },
    Preamble {
        key: PureOpKey<Operand>,
        pop: PreambleOp,
    },
}

/// Key for looking up a previously computed pure operation.
///
/// RecentPureOps keeps native argument boxes, as pure.py does, so later
/// forwarding writes are visible without recreating their identities.
/// Imported call-pure keys use the same Operand boxes.
///
/// RPython's optimizeopt/pure.py includes the descriptor in pure-op identity
/// checks for operations like GETFIELD_GC_PURE_*; otherwise distinct immutable
/// fields on the same object can be incorrectly CSE'd together.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PureOpKey<A = OpRef> {
    opcode: OpCode,
    args: smallvec::SmallVec<[A; 2]>,
    descr_identity: Option<usize>,
}

impl PureOpKey<Operand> {
    fn from_operand_op(op: &Op) -> Self {
        Self {
            opcode: op.opcode,
            args: op.with_arglist(|args| args.iter().cloned().collect()),
            descr_identity: op.getdescr().as_ref().map(majit_ir::descr::descr_identity),
        }
    }
}

/// pure.py: known_result_call_pure entry.
/// RPython stores the full RECORD_KNOWN_RESULT op and compares by descr +
/// _same_args(known_op, query_op, 1, start_index). We pre-extract the
/// fields to avoid storing a dummy PureOpKey with an opcode.
#[derive(Clone, Debug)]
struct KnownResultEntry {
    descr_identity: Option<usize>,
    /// args[1..] from the RECORD_KNOWN_RESULT op (the call arguments).
    args: Vec<Operand>,
    /// arg(0) from the RECORD_KNOWN_RESULT op (the known result).
    result: Operand,
}

/// Ring payload. RPython `RecentPureOps.lst` holds the `AbstractResOp`
/// itself, which may be a `PreambleOp`; lookup then `force_preamble_op`
/// replaces that slot in place.
#[derive(Clone, Debug)]
enum PureRingValue {
    Direct(Operand),
    Preamble {
        pop: PreambleOp,
        forced: Option<Operand>,
    },
}

impl PureRingValue {
    fn as_direct(&self) -> Option<&Operand> {
        match self {
            Self::Direct(result) => Some(result),
            Self::Preamble { forced, .. } => forced.as_ref(),
        }
    }
}

/// pure.py RecentPureOps — fixed-size ring buffer with linear scan.
///
/// RPython uses a flat array of Op references, scanned linearly on lookup.
/// At limit=16 (pureop_historylength), linear scan beats HashMap because:
/// - No hashing overhead or `Vec<OpRef>` allocation per lookup
/// - Cache-friendly sequential memory access
/// - Typical hit is within first few entries
pub struct RecentPureOps {
    /// Ring buffer of (key, result) pairs. None = empty slot.
    lst: Vec<Option<(PureOpKey<Operand>, PureRingValue)>>,
    next_index: usize,
}

impl RecentPureOps {
    fn new(limit: usize) -> Self {
        RecentPureOps {
            lst: vec![None; limit],
            next_index: 0,
        }
    }

    /// pure.py — add(op): record a pure operation result.
    fn insert(&mut self, key: PureOpKey<Operand>, result: Operand) {
        self.insert_value(key, PureRingValue::Direct(result));
    }

    /// shortpreamble.py `opt.pure(opnum, PreambleOp(...))` — the same ring
    /// RPython `getrecentops` writes, not a side list.
    fn insert_preamble(&mut self, key: PureOpKey<Operand>, pop: PreambleOp) {
        self.insert_value(key, PureRingValue::Preamble { pop, forced: None });
    }

    fn insert_value(&mut self, key: PureOpKey<Operand>, value: PureRingValue) {
        self.lst[self.next_index] = Some((key, value));
        self.next_index += 1;
        if self.next_index >= self.lst.len() {
            self.next_index = 0;
        }
    }

    fn clear(&mut self) {
        for slot in &mut self.lst {
            *slot = None;
        }
        self.next_index = 0;
    }

    /// pure.py lookup(self, optimizer, op, commutative=False).
    ///
    /// Dispatches to `lookup1` / `lookup2` by arg count; any other
    /// numargs hits the upstream `assert False` because OptPure only
    /// runs against ALWAYS_PURE ops with 1 or 2 args (`LOAD_EFFECTIVE_ADDRESS`
    /// has 4 args but is emitted by `rewrite.py` after OptPure).
    ///
    /// Matching uses producer identity after forwarding, or constant value
    /// equality (`history.py Const.same_box`).
    ///
    /// pure.py `lookup` + `force_preamble_op`: a PreambleOp slot is
    /// replaced in place with the forced body op.
    fn lookup_forcing(
        &mut self,
        op: &Op,
        ctx: &mut OptContext,
        commutative: bool,
    ) -> Option<(OpCode, Operand)> {
        let index = self.find_index(op, ctx, commutative)?;
        self.force_at(index, ctx)
    }

    fn find_index(&self, op: &Op, ctx: &OptContext, commutative: bool) -> Option<usize> {
        let descr_identity = op.getdescr().as_ref().map(majit_ir::descr::descr_identity);
        op.with_arglist(|args| match args.len() {
            1 => ctx.with_resolved_operand(&args[0], |q0| {
                self.lst.iter().position(|entry| {
                    let Some((k, _)) = entry else {
                        return false;
                    };
                    k.args.len() == 1
                        && k.descr_identity == descr_identity
                        && ctx.same_box(q0, &k.args[0])
                })
            }),
            2 => ctx.with_resolved_operand(&args[0], |q0| {
                ctx.with_resolved_operand(&args[1], |q1| {
                    self.lst.iter().position(|entry| {
                        let Some((k, _)) = entry else {
                            return false;
                        };
                        if k.args.len() != 2 || k.descr_identity != descr_identity {
                            return false;
                        }
                        let match_fwd =
                            |query: &Operand, stored: &Operand| ctx.same_box(query, stored);
                        (match_fwd(q0, &k.args[0]) && match_fwd(q1, &k.args[1]))
                            || (commutative
                                && match_fwd(q1, &k.args[0])
                                && match_fwd(q0, &k.args[1]))
                    })
                })
            }),
            _ => panic!(
                "RecentPureOps::find_index: numargs must be 1 or 2, got {}",
                args.len()
            ),
        })
    }

    fn force_at(&mut self, index: usize, ctx: &mut OptContext) -> Option<(OpCode, Operand)> {
        let (opcode, pop) = {
            let (key, value) = self.lst[index].as_ref()?;
            match value {
                PureRingValue::Direct(result) => return Some((key.opcode, result.clone())),
                PureRingValue::Preamble {
                    pop: _,
                    forced: Some(result),
                } => return Some((key.opcode, result.clone())),
                PureRingValue::Preamble { pop, forced: None } => (key.opcode, pop.clone()),
            }
        };
        let forced = ctx.force_op_from_preamble_op(&pop);
        if let Some((_, value)) = self.lst[index].as_mut() {
            *value = PureRingValue::Direct(forced.clone());
        }
        Some((opcode, forced))
    }

    /// pure.py lookup1(opt, box0, descr).
    ///
    /// RPython: `box0.same_box(get_box_replacement(op.getarg(0)))`.
    /// `same_box` is identity for non-constants, value equality for constants.
    fn lookup1(
        &self,
        arg0: &Operand,
        descr_identity: Option<usize>,
        same_box: impl Fn(&Operand, &Operand) -> bool,
    ) -> Option<(OpCode, Operand)> {
        for entry in &self.lst {
            let Some((k, result)) = entry else { break };
            if k.args.len() != 1 {
                continue;
            }
            if k.descr_identity != descr_identity {
                continue;
            }
            // pure.py — box0.same_box(get_box_replacement(op.getarg(0)))
            if same_box(arg0, &k.args[0]) {
                return result.as_direct().map(|r| (k.opcode, r.clone()));
            }
        }
        None
    }

    /// pure.py lookup2(opt, box0, box1, descr, commutative).
    ///
    /// The callback compares a query against a forwarded stored argument.
    fn lookup2(
        &self,
        arg0: &Operand,
        arg1: &Operand,
        descr_identity: Option<usize>,
        commutative: bool,
        resolve: impl Fn(&Operand) -> Operand,
        same_box: impl Fn(&Operand, &Operand) -> bool,
    ) -> Option<(OpCode, Operand)> {
        for entry in &self.lst {
            let Some((k, result)) = entry else { break };
            if k.args.len() != 2 {
                continue;
            }
            if k.descr_identity != descr_identity {
                continue;
            }
            // pure.py RecentPureOps.lookup2 resolves each stored operand once,
            // then compares both orders against those same terminal boxes.
            let stored0 = resolve(&k.args[0]);
            let stored1 = resolve(&k.args[1]);
            if (same_box(arg0, &stored0) && same_box(arg1, &stored1))
                || (commutative && same_box(arg1, &stored0) && same_box(arg0, &stored1))
            {
                return result.as_direct().map(|r| (k.opcode, r.clone()));
            }
        }
        None
    }
}

pub(crate) type SharedPureOps = Rc<RefCell<RecentPureOpTable>>;

pub(crate) fn new_shared_pure_ops() -> SharedPureOps {
    Rc::new(RefCell::new(RecentPureOpTable::new(
        crate::jit::PARAMETERS.pureop_historylength as usize,
    )))
}

/// `Optimizer.passes` slot for OptPure. Interior `RefCell` so `force_box`
/// can reenter this pass through `self.optimizer`.
pub type SharedOptPure = Rc<RefCell<OptPureState>>;

/// `OptPure.get_pure_result` against a ring published into `OptContext`.
///
/// `Optimization.get_pure_result` reads `optimizer.optpure`; the pass list
/// cannot name that pass, so `OptPure` publishes this handle and
/// `OptRewrite` probes it. Lookup is the same `RecentPureOps.lookup` the
/// pass uses for CSE, including the in-place preamble force.
/// `Optimization.pure_from_args1` → `optpure.pure_from_args`. Inserts into
/// the live shared ring immediately.
pub(crate) fn shared_pure_from_args1(
    table: &SharedPureOps,
    opcode: OpCode,
    arg0: &Operand,
    result: &Operand,
    descr: Option<&majit_ir::DescrRef>,
) {
    table
        .borrow_mut()
        .insert_from_args1(opcode, arg0, result, descr);
}

/// `Optimization.pure_from_args2` → `optpure.pure_from_args`.
pub(crate) fn shared_pure_from_args2(
    table: &SharedPureOps,
    opcode: OpCode,
    arg0: &Operand,
    arg1: &Operand,
    result: &Operand,
) {
    table
        .borrow_mut()
        .insert_from_args2(opcode, arg0, arg1, result);
}

pub(crate) fn shared_get_pure_result(
    table: &SharedPureOps,
    op: &Op,
    ctx: &mut OptContext,
) -> Option<Operand> {
    let commutative = OptPure::is_commutative(op.opcode);
    let found = table.borrow_mut().lookup_forcing(op, ctx, commutative);
    found
        .filter(|(_, result)| OptPure::matches_result_type(op, result, ctx))
        .map(|(_, result)| result)
}

pub(crate) struct RecentPureOpTable {
    buckets: Vec<Option<RecentPureOps>>,
    history_length: usize,
}

impl RecentPureOpTable {
    fn new(limit: usize) -> Self {
        let bucket_count = Self::bucket_count();
        let buckets = std::iter::repeat_with(|| None).take(bucket_count).collect();
        RecentPureOpTable {
            buckets,
            history_length: limit,
        }
    }

    fn bucket_count() -> usize {
        OpCode::LoadEffectiveAddress as usize - OpCode::IntAdd as usize + 1
    }

    fn bucket_index(opcode: OpCode) -> Option<usize> {
        if opcode.is_ovf() {
            return Some(opcode as usize - OpCode::IntAddOvf as usize);
        }
        match opcode {
            _ if opcode.is_always_pure() => Some(opcode as usize - OpCode::IntAdd as usize),
            _ => None,
        }
    }

    fn bucket(&self, opcode: OpCode) -> Option<&RecentPureOps> {
        let idx = Self::bucket_index(opcode)?;
        self.buckets.get(idx)?.as_ref()
    }

    fn bucket_mut(&mut self, opcode: OpCode) -> Option<&mut RecentPureOps> {
        self.getrecentops(opcode, true)
    }

    /// `pure.py OptPure.getrecentops(opnum, create)`. Query paths pass
    /// `create = false` so a miss does not allocate an empty ring.
    fn getrecentops(&mut self, opcode: OpCode, create: bool) -> Option<&mut RecentPureOps> {
        let idx = Self::bucket_index(opcode)?;
        let slot = self.buckets.get_mut(idx)?;
        if slot.is_none() && create {
            *slot = Some(RecentPureOps::new(self.history_length));
        }
        slot.as_mut()
    }

    fn lookup_forcing(
        &mut self,
        op: &Op,
        ctx: &mut OptContext,
        commutative: bool,
    ) -> Option<(OpCode, Operand)> {
        self.getrecentops(op.opcode, false)?
            .lookup_forcing(op, ctx, commutative)
    }

    fn insert(&mut self, key: PureOpKey<Operand>, result: Operand) {
        if let Some(bucket) = self.bucket_mut(key.opcode) {
            bucket.insert(key, result);
        }
    }

    fn insert_from_args1(
        &mut self,
        opcode: OpCode,
        arg0: &Operand,
        result: &Operand,
        descr: Option<&majit_ir::DescrRef>,
    ) {
        let key = PureOpKey {
            opcode,
            args: smallvec::smallvec![arg0.get_box_replacement(false)],
            descr_identity: descr.map(majit_ir::descr::descr_identity),
        };
        self.insert(key, result.clone());
    }

    fn insert_from_args2(
        &mut self,
        opcode: OpCode,
        arg0: &Operand,
        arg1: &Operand,
        result: &Operand,
    ) {
        let key = PureOpKey {
            opcode,
            args: smallvec::smallvec![
                arg0.get_box_replacement(false),
                arg1.get_box_replacement(false),
            ],
            descr_identity: None,
        };
        self.insert(key, result.clone());
    }

    fn insert_preamble(&mut self, key: PureOpKey<Operand>, pop: PreambleOp) {
        if let Some(bucket) = self.bucket_mut(key.opcode) {
            bucket.insert_preamble(key, pop);
        }
    }

    fn lookup1(
        &self,
        opcode: OpCode,
        arg0: &Operand,
        descr_identity: Option<usize>,
        same_box: impl Fn(&Operand, &Operand) -> bool,
    ) -> Option<(OpCode, Operand)> {
        self.bucket(opcode)
            .and_then(|bucket| bucket.lookup1(arg0, descr_identity, same_box))
    }

    fn lookup2(
        &self,
        opcode: OpCode,
        arg0: &Operand,
        arg1: &Operand,
        descr_identity: Option<usize>,
        commutative: bool,
        resolve: impl Fn(&Operand) -> Operand,
        same_box: impl Fn(&Operand, &Operand) -> bool,
    ) -> Option<(OpCode, Operand)> {
        self.bucket(opcode).and_then(|bucket| {
            bucket.lookup2(arg0, arg1, descr_identity, commutative, resolve, same_box)
        })
    }

    /// `getrecentops` reads the limit when it creates a ring, so a ring made
    /// under another limit is dropped and created again on its next use.
    /// That loses no operation: the limit is set while an optimizer is being
    /// initialised, before its run records one. Upstream each run has a new
    /// `OptPure`, whose rings `getrecentops` creates under the current limit.
    fn set_history_length(&mut self, limit: usize) {
        if self.history_length == limit {
            return;
        }
        self.history_length = limit;
        for slot in &mut self.buckets {
            *slot = None;
        }
    }

    /// Drop ring entries, keep the bucket `Vec` and each ring's allocation.
    /// `pure.py OptPure.__init__` builds `_pure_operations` once; `setup`
    /// does not reallocate it.
    fn clear(&mut self) {
        for ops in self.buckets.iter_mut().flatten() {
            ops.clear();
        }
    }
}

/// The OptPure optimization pass.
///
/// pure.py: OptPure class.
/// For pure operations (is_always_pure), checks if the same operation was
/// computed before. If yes, replaces the current op with the cached result
/// (CSE). If no, records the operation for future lookups.
///
/// Also handles:
/// - CALL_PURE -> CALL demotion when arguments aren't all constant.
/// - OVF operation postponement (INT_ADD_OVF etc. are deferred until GUARD_NO_OVERFLOW).
/// - GUARD_NO_EXCEPTION removal after eliminated CALL_PURE.
/// - RECORD_KNOWN_RESULT for pre-recorded call_pure results.
pub struct OptPureState {
    /// The per-opnum recent-ops ring. Shared with `OptRewrite` through
    /// `OptContext::pure_ops` (one `Rc`, not a copy). `setup` clears the
    /// ring in place; `set_pureop_historylength` updates the same table.
    cache: SharedPureOps,
    /// Postponed OVF operation: INT_ADD_OVF, INT_SUB_OVF, INT_MUL_OVF.
    /// pure.py: postponed_op — deferred until GUARD_NO_OVERFLOW is seen.
    /// `self.postponed_op = op` keeps the op object itself, so a later
    /// `make_equal_to` / `make_constant` on it and its eventual emission
    /// name the same box.
    postponed_op: Option<OpRc>,
    /// Indices into new_operations of emitted CALL_PURE ops.
    /// pure.py: call_pure_positions — tracked for short preamble generation.
    call_pure_positions: Vec<usize>,
    /// One-shot arm for `CallPureOptimizationResult.callback()`
    /// (pure.py). Set when `optimize_call_pure` demotes a CALL_PURE and
    /// returns `Replace`; consumed in `propagate_postprocess` to append the
    /// op's final `new_operations` index AFTER emission. RPython attaches the
    /// callback to the specific result object; pyre dispatches postprocess
    /// per pass, so a per-op flag stands in for that per-result binding.
    pending_call_pure_position: bool,
    /// Whether the last emitted operation was removed (for GUARD_NO_EXCEPTION elimination).
    /// pure.py: last_emitted_operation is REMOVED check.
    last_emitted_was_removed: bool,
    /// Pre-recorded CALL_PURE results from RECORD_KNOWN_RESULT.
    /// pure.py: known_result_call_pure — stores the full RECORD_KNOWN_RESULT op.
    /// RPython lookup: descr + _same_args(known_op, op, 1, start_index).
    /// We store (descr_identity, args_from_1, result) — no opcode comparison.
    known_result_call_pure: Vec<KnownResultEntry>,
    /// pure.py: extra_call_pure — CALL_PURE results from the previous
    /// loop iteration and preamble import. May contain PreambleOp entries
    /// (RPython isinstance check → force_op_from_preamble → replace in-place).
    extra_call_pure: Vec<ExtraCallPureEntry>,
    /// optimizer.py: call_pure_results passed into propagate_all_forward.
    /// RPython keys are lists of constant boxes (value-based equality).
    /// Keys are the constant Values that _can_optimize_call_pure builds.
    call_pure_results: crate::optimizeopt::util::ArgsDict,
}

impl OptPureState {
    pub fn new() -> Self {
        OptPureState {
            cache: Rc::new(RefCell::new(RecentPureOpTable::new(
                crate::jit::PARAMETERS.pureop_historylength as usize,
            ))),
            postponed_op: None,
            call_pure_positions: Vec::new(),
            pending_call_pure_position: false,
            last_emitted_was_removed: false,
            known_result_call_pure: Vec::new(),
            extra_call_pure: Vec::new(),
            call_pure_results: crate::optimizeopt::util::ArgsDict::default(),
        }
    }

    /// pure.py: inject extra_call_pure from optimizer.call_pure_results.
    /// Called before optimization starts to seed cross-iteration CSE data.
    pub fn set_extra_call_pure(&mut self, results: Vec<(Vec<Operand>, Operand)>) {
        self.extra_call_pure = results
            .into_iter()
            .map(|(args, result)| {
                let key = PureOpKey {
                    opcode: OpCode::CallPureI,
                    args: smallvec::SmallVec::from_vec(args),
                    descr_identity: None,
                };
                ExtraCallPureEntry::Direct { key, result }
            })
            .collect();
    }

    /// Whether this opcode is commutative (order of args doesn't matter).
    fn is_commutative(opcode: OpCode) -> bool {
        matches!(
            opcode,
            OpCode::IntAdd
                | OpCode::IntAddOvf
                | OpCode::IntMul
                | OpCode::IntMulOvf
                | OpCode::IntAnd
                | OpCode::IntOr
                | OpCode::IntXor
        )
    }

    /// PyPy RecentPureOps stores AbstractResOp / Const boxes directly, so a
    /// reused result necessarily carries the same `box.type` as the query op.
    fn matches_result_type(op: &Op, result: &Operand, ctx: &OptContext) -> bool {
        ctx.with_resolved_operand(result, |b| b.type_()) == op.result_type()
    }

    /// Try to find a cached result for this operation, considering commutativity.
    ///
    /// pure.py `RecentPureOps.lookup` dispatches to `lookup1` /
    /// `lookup2` so that arg comparison goes through `box.same_box`.
    /// Resolve forwarding before comparing producer identity or constant value.
    fn lookup_pure(&mut self, op: &Op, ctx: &mut OptContext) -> Option<(OpCode, Operand)> {
        // pure.py — `commutative` is forwarded into `lookup2`,
        // which checks both `(arg0, arg1)` and `(arg1, arg0)` orderings.
        // A PreambleOp hit is forced and the ring slot replaced, as
        // RecentPureOps.force_preamble_op does.
        let commutative = Self::is_commutative(op.opcode);
        let found = self.cache.borrow_mut().lookup_forcing(op, ctx, commutative);
        found.filter(|(_, result)| Self::matches_result_type(op, result, ctx))
    }

    /// Record a pure operation in the CSE cache.
    /// pure.py: pure(opnum, op)
    pub fn pure(&mut self, op: &Op, op_rc: &majit_ir::OpRc) {
        let key = PureOpKey::from_operand_op(op);
        self.cache
            .borrow_mut()
            .insert(key, Operand::from_bound_op(op_rc));
    }

    /// Point `ctx` at this pass's ring. Reverse-pure facts registered before
    /// the first publish land on `ctx.pure_ops`; adopt that ring so they are
    /// not dropped (`Optimization.pure_from_args*`).
    fn publish_pure_ops(&mut self, ctx: &mut OptContext) {
        if let Some(existing) = ctx.pure_ops.as_ref() {
            if !Rc::ptr_eq(existing, &self.cache) {
                self.cache = Rc::clone(existing);
            }
            return;
        }
        ctx.pure_ops = Some(Rc::clone(&self.cache));
    }

    /// Record a pure operation with explicit args.
    /// `pure_from_args(opnum, args, op, descr=None)`: each key arg is
    /// `get_box_replacement(arg)`. The cache still stores the forwarded
    /// box (`op` in the pure ring).
    pub fn pure_from_args(
        &mut self,
        opcode: OpCode,
        args: &[Operand],
        result: &Operand,
        ctx: &mut OptContext,
    ) {
        let key = PureOpKey {
            opcode,
            args: args
                .iter()
                .map(|arg| arg.get_box_replacement(false))
                .collect(),
            descr_identity: None,
        };
        self.publish_pure_ops(ctx);
        self.cache.borrow_mut().insert(key, result.clone());
    }

    /// `pure_from_args1(opnum, arg0, op)`.
    pub fn pure_from_args1(
        &mut self,
        opcode: OpCode,
        arg0: &Operand,
        result: &Operand,
        ctx: &mut OptContext,
    ) {
        self.pure_from_args(opcode, std::slice::from_ref(arg0), result, ctx);
    }

    /// `pure_from_args(opnum, [arg0], op, descr=...)`. `descr_identity`
    /// keeps distinct descrs from colliding on the same (opcode, arg0)
    /// pair (ARRAYLEN_GC across array descrs).
    pub fn pure_from_args1_with_descr(
        &mut self,
        opcode: OpCode,
        arg0: &Operand,
        result: &Operand,
        descr: majit_ir::DescrRef,
        ctx: &mut OptContext,
    ) {
        let replaced = arg0.get_box_replacement(false);
        let key = PureOpKey {
            opcode,
            args: smallvec::smallvec![replaced],
            descr_identity: Some(majit_ir::descr::descr_identity(&descr)),
        };
        self.publish_pure_ops(ctx);
        self.cache.borrow_mut().insert(key, result.clone());
    }

    /// `pure_from_args2(opnum, arg0, arg1, op)`.
    pub fn pure_from_args2(
        &mut self,
        opcode: OpCode,
        arg0: &Operand,
        arg1: &Operand,
        result: &Operand,
        ctx: &mut OptContext,
    ) {
        self.pure_from_args(opcode, &[arg0.clone(), arg1.clone()], result, ctx);
    }

    /// Look up a previously recorded pure operation result.
    /// pure.py: get_pure_result(op)
    pub fn get_pure_result(&mut self, op: &Op, ctx: &mut OptContext) -> Option<Operand> {
        self.lookup_pure(op, ctx).map(|(_, result)| result)
    }

    #[cfg(test)]
    fn recent_ops_has_preamble(&self, op: &Op, ctx: &OptContext) -> bool {
        let commutative = Self::is_commutative(op.opcode);
        let cache = self.cache.borrow();
        let Some(bucket) = cache.bucket(op.opcode) else {
            return false;
        };
        let Some(index) = bucket.find_index(op, ctx, commutative) else {
            return false;
        };
        matches!(
            bucket.lst.get(index).and_then(|entry| entry.as_ref()),
            Some((_, PureRingValue::Preamble { .. }))
        )
    }

    /// pure.py lookup1(opt, box0, descr).
    ///
    /// `same_box` walks `_forwarded` on both sides (`Optimizer.same_box`).
    pub fn lookup1(
        &self,
        opcode: OpCode,
        arg0: &Operand,
        descr_identity: Option<usize>,
        ctx: &OptContext,
    ) -> Option<Operand> {
        self.cache
            .borrow()
            .lookup1(opcode, arg0, descr_identity, |q, s| ctx.same_box(q, s))
            .map(|(_, result)| result)
    }

    /// pure.py lookup2(opt, box0, box1, descr, commutative).
    pub fn lookup2(
        &self,
        opcode: OpCode,
        arg0: &Operand,
        arg1: &Operand,
        descr_identity: Option<usize>,
        commutative: bool,
        ctx: &OptContext,
    ) -> Option<Operand> {
        self.cache
            .borrow()
            .lookup2(
                opcode,
                arg0,
                arg1,
                descr_identity,
                commutative,
                |arg| ctx.resolve_operand_operand(arg),
                |q, s| ctx.same_box(q, s),
            )
            .map(|(_, result)| result)
    }

    /// Get the positions of emitted CALL_PURE ops (for short preamble generation).
    /// pure.py: call_pure_positions
    pub fn call_pure_positions(&self) -> &[usize] {
        &self.call_pure_positions
    }

    /// pure.py — check known_result_call_pure for a matching call.
    ///
    /// RPython iterates known_result_call_pure and compares:
    ///   `op.getdescr() is not known_result_op.getdescr()` → descr check
    ///   `self._same_args(known_result_op, op, 1, start_index)` → args check
    /// No opcode comparison.
    fn lookup_known_result(
        &self,
        op: &Op,
        start_index: usize,
        ctx: &OptContext,
    ) -> Option<Operand> {
        let op_descr_identity = op.getdescr().as_ref().map(majit_ir::descr::descr_identity);
        for entry in &self.known_result_call_pure {
            if entry.descr_identity != op_descr_identity {
                continue;
            }
            // _same_args(known_op, op, 1, start_index):
            // entry.args is already known_op.args[1..], so compare from 0.
            if Self::_same_args(&entry.args, op.args_slice(), 0, start_index, ctx) {
                return Some(entry.result.clone());
            }
        }
        None
    }

    fn demote_call_pure(&self, op: &Op) -> Op {
        let mut new_op = op.clone();
        new_op.opcode = OpCode::call_for_type(op.result_type());
        new_op
    }

    fn call_pure_can_raise(op: &Op) -> bool {
        // SAFETY: op's descr is not set or cleared while this view lives.
        unsafe { op.with_call_descr(|cd| cd.get_extra_info().check_can_raise(true)) }
            .unwrap_or(true)
    }

    /// `pure.py` `opt.pure(opnum, PreambleOp(op, ...))` with `op`'s own
    /// argument boxes. `RecentPureOps.lookup2` applies
    /// `get_box_replacement` when the peeled loop looks the op up.
    fn pure_preamble_boxes(
        &mut self,
        opcode: OpCode,
        args: Vec<Operand>,
        descr_identity: Option<usize>,
        pop: PreambleOp,
    ) {
        let key = PureOpKey {
            opcode,
            args: args.into_iter().collect(),
            descr_identity,
        };
        self.cache.borrow_mut().insert_preamble(key, pop);
    }

    /// Store PreambleOp in OptPure for always-pure ops.
    /// shortpreamble.py `PureOp.produce_op`: `opt.pure(op.getopnum(), PreambleOp(...))`.
    /// Key args are each operand's `get_box_replacement(false)`.
    pub fn pure_preamble(
        &mut self,
        opcode: OpCode,
        args: Vec<Operand>,
        descr_identity: Option<usize>,
        pop: PreambleOp,
        ctx: &mut OptContext,
    ) {
        let key = PureOpKey {
            opcode,
            args: args
                .iter()
                .map(|arg| arg.get_box_replacement(false))
                .collect(),
            descr_identity,
        };
        self.publish_pure_ops(ctx);
        self.cache.borrow_mut().insert_preamble(key, pop);
    }

    /// Store PreambleOp in extra_call_pure for CALL_PURE preamble imports.
    /// RPython shortpreamble.py: optpure.extra_call_pure.append(PreambleOp(...))
    pub fn extra_call_pure_preamble(
        &mut self,
        opcode: OpCode,
        args: Vec<Operand>,
        descr_identity: Option<usize>,
        pop: PreambleOp,
    ) {
        let key = PureOpKey {
            opcode,
            args: smallvec::SmallVec::from_vec(args),
            descr_identity,
        };
        self.extra_call_pure
            .push(ExtraCallPureEntry::Preamble { key, pop });
    }

    /// pure.py _can_reuse_oldop
    ///
    /// OVF guard pairing requires that an overflow-tracking op only reuse
    /// the result of another overflow-tracking op of the same opnum (since
    /// a regular `INT_ADD` may have overflowed). The non-OVF case is
    /// always safe.
    fn _can_reuse_oldop(oldop_opcode: OpCode, op_opcode: OpCode, ovf: bool) -> bool {
        if ovf {
            return oldop_opcode == op_opcode;
        }
        true
    }

    /// pure.py _same_args
    ///
    /// Compare two argument lists with optional skip-prefixes on each side
    /// (used by COND_CALL_VALUE so its leading condition slot is not
    /// matched against a CALL_PURE's first real argument).
    fn _same_args(
        op1_args: &[Operand],
        op2_args: &[Operand],
        start_index1: usize,
        start_index2: usize,
        ctx: &OptContext,
    ) -> bool {
        if op1_args.len() - start_index1 != op2_args.len() - start_index2 {
            return false;
        }
        for (j, i) in (start_index2..).zip(start_index1..op1_args.len()) {
            // pure.py — same_box(op1_args[i], op2_args[j])
            // applies `get_box_replacement` to both sides, then dispatches
            // identity vs Const value equality (`history.py`).
            if !ctx.same_box(&op1_args[i], &op2_args[j]) {
                return false;
            }
        }
        true
    }

    fn call_pure_descrs_match(
        op: &Op,
        old_op_opcode: OpCode,
        old_op_descr_identity: Option<usize>,
        op_descr_identity: Option<usize>,
    ) -> bool {
        // pure.py: descr identity check.
        if op_descr_identity != old_op_descr_identity {
            return false;
        }
        // RPython relies on each CALL_PURE having a unique descriptor that
        // already encodes the return type, so a separate result-type check
        // is unnecessary upstream. majit allows tests with `descr = None`,
        // so we keep the implicit invariant explicit here: never CSE across
        // different return types.
        op.opcode.result_type() == old_op_opcode.result_type()
    }

    /// pure.py optimize_call_pure_old against a previously emitted CALL_PURE
    /// whose argument boxes are still on the op.
    fn optimize_call_pure_old(
        op: &Op,
        old_op_opcode: OpCode,
        old_op_args: &[Operand],
        old_op_descr_identity: Option<usize>,
        op_descr_identity: Option<usize>,
        start_index: usize,
        ctx: &OptContext,
    ) -> bool {
        if !Self::call_pure_descrs_match(
            op,
            old_op_opcode,
            old_op_descr_identity,
            op_descr_identity,
        ) {
            return false;
        }
        // pure.py: old_start_index = OpHelpers.is_cond_call_value(old_op.opnum)
        let old_start_index = if old_op_opcode.is_cond_call_value() {
            1
        } else {
            0
        };
        // pure.py: self._same_args(old_op, op, old_start_index, start_index)
        Self::_same_args(
            old_op_args,
            op.args_slice(),
            old_start_index,
            start_index,
            ctx,
        )
    }
}

impl Default for OptPure {
    fn default() -> Self {
        Self::new()
    }
}

struct PureGate<'a> {
    shared: &'a SharedOptPure,
    guard: Option<RefMut<'a, OptPureState>>,
}

impl<'a> PureGate<'a> {
    fn new(shared: &'a SharedOptPure) -> Self {
        Self {
            guard: Some(shared.borrow_mut()),
            shared,
        }
    }

    /// `optimizer.py` `force_box`, reached from `pure.py` while this pass's
    /// `RefCell` is free. `_force_elements` may reenter OptPure (`_int_add`
    /// → `send_extra_operation` from pass 0), so the guard is dropped first
    /// and taken again after `force_box` returns.
    fn force_box(
        &mut self,
        optimizer: &mut Option<&mut crate::optimizeopt::optimizer::Optimizer>,
        op: &Operand,
        ctx: &mut OptContext,
    ) -> Operand {
        self.guard = None;
        let forced = force_box_arg(optimizer, op, ctx);
        let shared = self.shared;
        self.guard = Some(shared.borrow_mut());
        forced
    }

    /// `Optimization.emit_extra(op)` — `send_extra_operation(op, next_optimization)`.
    ///
    /// pure.py releases the postponed OVF as `DefaultOptimizationResult.op`,
    /// so `send_extra_operation` (optimizer.py) carries it to
    /// `opt.next_optimization` — OptEarlyForce then OptHeap — exactly like
    /// any other op OptPure passes on. The same helper then sends `nextop`
    /// from `_callback`. Emitting either straight into `new_operations`
    /// would skip OptHeap, whose `emit()` override (heap.py) postpones
    /// comparisons and flushes the pending one before the next op. Skipping
    /// it strands a preceding comparison in `OptHeap::postponed_op`, which
    /// then flushes BETWEEN the OVF op and its GUARD_NO_OVERFLOW — breaking
    /// the adjacency `aarch64/assembler.py _walk_operations`
    /// asserts and the backends rely on to read the overflow flags.
    ///
    /// Drop the `RefMut` first: `vstring.py` `optstring.emit_extra` may
    /// re-enter OptPure while this send is on the stack (`Optimizer.emit`
    /// `force_box` of a virtual string), the same re-entry `force_box`
    /// already drops for.
    fn emit_extra(
        &mut self,
        optimizer: &mut Option<&mut crate::optimizeopt::optimizer::Optimizer>,
        extra: OpRc,
        ctx: &mut OptContext,
    ) {
        self.guard = None;
        if let Some(opt) = optimizer.as_deref_mut() {
            if let Err(crate::optimize::InvalidLoop(reason)) =
                opt.send_extra_operation_after(ctx.current_pass_idx, &extra, ctx)
            {
                ctx.signal_invalid_loop(reason);
            }
        } else {
            // no optimizer: a pass run alone has no chain after it; the op ends at `Optimizer.emit`
            ctx.emit_rc(extra);
        }
        let shared = self.shared;
        self.guard = Some(shared.borrow_mut());
    }

    /// `pure.py DefaultOptimizationResult._callback(op, save, nextop)`:
    /// recording (`default_callback`) then `self.opt.emit_extra(nextop)`.
    fn emit_default_callback(
        &mut self,
        optimizer: &mut Option<&mut crate::optimizeopt::optimizer::Optimizer>,
        op: &Op,
        op_rc: &OpRc,
        ctx: &mut OptContext,
        save: bool,
        nextop: Option<OpRc>,
    ) {
        self.default_callback(op, op_rc, ctx, save);
        if let Some(nextop) = nextop {
            self.emit_extra(optimizer, nextop, ctx);
        }
    }
}

impl Deref for PureGate<'_> {
    type Target = OptPureState;
    fn deref(&self) -> &OptPureState {
        self.guard.as_ref().expect("pure guard held")
    }
}

impl DerefMut for PureGate<'_> {
    fn deref_mut(&mut self) -> &mut OptPureState {
        self.guard.as_mut().expect("pure guard held")
    }
}

/// `pure.py` `self.optimizer.force_box(op)`.
///
/// With an optimizer, every argument goes through `Optimizer::force_box`
/// (`potential_extra_ops`, short preamble, virtual materialization). Direct
/// `propagate_forward` tests have no optimizer: only a virtual is forced,
/// via `PtrInfo::force_box`.
fn force_box_arg(
    optimizer: &mut Option<&mut crate::optimizeopt::optimizer::Optimizer>,
    op: &Operand,
    ctx: &mut OptContext,
) -> Operand {
    let Some(resolved) = ctx.resolve_operand_operand_opt(op) else {
        return op.clone();
    };
    if let Some(opt) = optimizer.as_deref_mut() {
        return opt.force_box(&resolved, ctx);
    }
    if ctx.is_virtual(&resolved) {
        let mut info = ctx.take_ptr_info(&resolved).unwrap();
        let forced = info.force_box(&resolved, ctx);
        ctx.resolve_operand_operand(&forced)
    } else {
        resolved
    }
}

/// `pure.py` `optimize_call_pure` Step 1 then `optimizer.py`
/// `_can_optimize_call_pure`.
///
/// Force every argument first (`optimizer.force_box`), virtual or not,
/// with no early exit. Then a separate pass builds the `call_pure_results`
/// key from `get_constant_box`. The PureGate guard stays down across
/// `force_box`.
fn lookup_call_pure_result(
    gate: &mut PureGate<'_>,
    optimizer: &mut Option<&mut crate::optimizeopt::optimizer::Optimizer>,
    op: &Op,
    start_index: usize,
    ctx: &mut OptContext,
) -> Option<Value> {
    for i in start_index..op.num_args() {
        let _ = gate.force_box(optimizer, &op.arg(i), ctx);
    }
    let mut arg_consts = Vec::with_capacity(op.num_args().saturating_sub(start_index));
    for i in start_index..op.num_args() {
        let const_value = ctx.get_constant_box(op.arg_ref(i))?;
        arg_consts.push(const_value);
    }
    gate.call_pure_results.get(&arg_consts)
}

/// `executor::casts_movable_ref` for an op of the trace: a pure opcode whose
/// result a collection can invalidate.
fn casts_movable_ref(op: &Op, ctx: &OptContext) -> bool {
    op.opcode == OpCode::CastPtrToInt
        && crate::executor::casts_movable_ref(op.opcode, ctx.get_constant_box(&op.arg(0)))
}

/// `pure.py OptPure.optimize_default`: `nextop = op` is the op this pass
/// received, including a previous pass's replacement.
///
/// On the unreplaced path `propagate_from_pass_range` borrows `op_rc`
/// (`Cow::Borrowed`), so `op` is that producer. A `Replace` result owns a
/// new `Op`; mint it the way the optimizer does for `Replace`
/// (`replace_op_with` / `link_replaced_producer`).
fn postponed_received_nextop(op: &Op, op_rc: &OpRc, arena: &CompileArena) -> OpRc {
    if std::ptr::eq(op, op_rc.as_ref()) {
        op_rc.clone()
    } else {
        let created = OpRc::new_in(arena, op.clone());
        arena.adopt_op(&created);
        OptContext::link_replaced_producer(op_rc, &created);
        created
    }
}

/// `pure.py` `propagate_forward` with `self.optimizer` (`optforce.optimizer`).
///
/// `force_box` emits the allocation through `emit_extra` and then
/// `_force_elements` forces each field. The `PureGate` drops its
/// `RefMut` before `force_box`, because `_int_add` reenters from pass 0.
fn propagate_shared(
    shared: &SharedOptPure,
    optimizer: &mut Option<&mut crate::optimizeopt::optimizer::Optimizer>,
    op: &Op,
    op_rc: &majit_ir::OpRc,
    ctx: &mut OptContext,
) -> OptimizationResult {
    let mut this = PureGate::new(shared);

    this.publish_pure_ops(ctx);

    // Clear any position arm the previous op left un-consumed, so the
    // one-shot cannot leak onto this op.
    //
    // The arm is armed in `optimize_call_pure` and consumed in
    // `propagate_postprocess`. Every ordinary exit now consumes it: the op
    // is collected under its demoted `CallI`/`CallR` opcode, and emission,
    // a later pass's removal and a restart all run the collected callbacks
    // (`send_extra_operation`, optimizer.py, ends the walk on a
    // removal but not the callbacks). What is left un-consumed is the
    // error exit — a pass reporting `InvalidLoop`, which abandons the
    // trace — so this reset is defensive rather than load-bearing.
    //
    // Consuming it on a removal is what upstream does too: the callback
    // rides on the result object `emit_result` built (pure.py), and
    // that object stays in `opt_results` whatever a later pass decides. It
    // then appends `len(_newoperations) - 1`, which for a removed call
    // names a different op — an exposure both implementations carry.
    // Unreachable today: the only removal of a call below this pass is
    // OptHeap's DICT_LOOKUP dedup, and a dict lookup is registered as a
    // plain residual call, so it never arrives here demoted from a pure one.
    this.pending_call_pure_position = false;

    // pure.py `optimize_default`: an ovf op is stored in `postponed_op` and
    // returns; the next op swaps `op = postponed_op`, `nextop = op`.
    if op.opcode.is_ovf() {
        this.postponed_op = Some(op_rc.clone());
        return OptimizationResult::Remove;
    }

    // After `OptimizationResult::Replace` the previous pass's `op` is the
    // rewritten ResOperation; `op_rc` is still the walked-in producer.
    // Fold, the all-args-const check, `lookup_pure`, and the recorded ring
    // key read `op`. Box identity (`from_bound_op` / `make_constant_box` /
    // `make_equal_to`) stays on `op_rc`. A postponed ovf is both content
    // and identity (`pure.py OptPure.optimize_default`).
    let postponed = this.postponed_op.take();
    let canfold = if postponed.is_some() {
        op.opcode == OpCode::GuardNoOverflow
    } else {
        op.opcode.is_always_pure()
    };
    let ovf = postponed.is_some();
    let nextop = postponed
        .is_some()
        .then(|| postponed_received_nextop(op, op_rc, &ctx.arena));
    let content: &Op = match postponed.as_ref() {
        Some(p) => p,
        None => op,
    };
    let identity_rc: &OpRc = postponed.as_ref().unwrap_or(op_rc);

    let mut save = false;
    if canfold {
        // pure.py — only call `constant_fold` when every
        // arg has resolved to a `Const*` via `get_constant_box`
        // (the `for...else:` gate).  Without this pre-check,
        // `constant_fold` would panic on the now-strict
        // `expect("arg must be Const")` since postponed OVF
        // ops can have non-const args (e.g. `IntMulOvf(p, 1)`
        // where p is an inputarg).
        let all_args_const = (0..content.num_args()).all(|i| {
            ctx.get_constant_box(&content.arg_ref(i).get_box_replacement(false))
                .is_some()
        });
        if all_args_const {
            // Upstream `pure.py for...else:` calls
            // `optimizer.constant_fold(op)` unconditionally and
            // feeds the result straight into `make_constant`.
            // Pyre's `constant_fold` now narrows to two
            // documented `None` paths only:
            //   1. `protect_speculative_operation`'s
            //      `supports_guard_gc_type == false` gate on
            //      memory-reading folds (mod.rs).  Upstream's
            //      comment at `optimizer.py` skips
            //      unrolling in that mode; pyre's
            //      `constant_fold` runs outside unroll too, so
            //      the fold itself must decline.
            //   2. Helper-internal narrow skips on `IntAddOvf` /
            //      `IntSubOvf` / `IntMulOvf` overflow, shift
            //      count outside `0..64`, and CAST_FLOAT_TO_INT
            //      non-finite (`execute_binary_int_const` /
            //      `execute_cast_const` return `Ok(None)`).
            //      Upstream `do_int_add_ovf` would `assert
            //      metainterp is not None` on overflow with
            //      `metainterp=None` (executor.py:287); pyre
            //      prefers the softer skip so the op stays in
            //      the trace and the runtime guard fires.
            // Every caller-invariant violation (missing box,
            // descr, wrong Value variant) panics inside
            // `constant_fold` / `protect_speculative_operation`,
            // matching upstream's `AttributeError`.  A genuine
            // speculative-fold failure (ill-typed heap access) is
            // recorded as a deferred `InvalidLoop` signal on the
            // context; `constant_fold` then returns `None` and the
            // driver aborts the trace at its next barrier per
            // `unroll.py:119-123`.
            if let Some(folded_value) = ctx.constant_fold(content) {
                ctx.make_constant_box(&Operand::from_bound_op(identity_rc), folded_value);
                return OptimizationResult::Remove;
            }
        }

        save = true;
        // pure.py `_can_reuse_oldop`: the lookup may surface a non-OVF
        // op of the same shape (e.g. INT_ADD vs INT_ADD_OVF). The ovf
        // arm accepts it only when the cached opnum matches.
        if !casts_movable_ref(content, ctx)
            && let Some((old_opcode, cached_ref)) = this.lookup_pure(content, ctx)
            && OptPureState::_can_reuse_oldop(old_opcode, content.opcode, ovf)
        {
            let b_old = Operand::from_bound_op(identity_rc);
            let b_cached = ctx.resolve_operand_operand(&cached_ref);
            ctx.make_equal_to(&b_old, &b_cached);
            return OptimizationResult::Remove;
        }
    }

    // otherwise, the operation remains. With `nextop`, return
    // `DefaultOptimizationResult(self, op, save, nextop)`: the postponed
    // op goes downstream, `_callback` saves then `emit_extra(nextop)`,
    // and the current op is not passed on from OptPure.
    if let Some(nextop_rc) = nextop {
        this.last_emitted_was_removed = false;
        for i in 0..identity_rc.num_args() {
            let forced = this.force_box(optimizer, &identity_rc.arg(i), ctx);
            identity_rc.setarg(i, forced);
        }
        this.emit_extra(optimizer, identity_rc.clone(), ctx);
        this.emit_default_callback(
            optimizer,
            identity_rc.as_ref(),
            identity_rc,
            ctx,
            save,
            Some(nextop_rc),
        );
        return OptimizationResult::Remove;
    }

    if canfold {
        this.last_emitted_was_removed = false;
        return OptimizationResult::PassOn;
    }

    // pure.py: GUARD_NO_EXCEPTION — remove if last emitted was removed
    // (CALL_PURE was constant-folded or CSE'd away).
    if op.opcode == OpCode::GuardNoException {
        if this.last_emitted_was_removed {
            return OptimizationResult::Remove;
        }
        this.last_emitted_was_removed = false;
        return OptimizationResult::PassOn;
    }

    // pure.py: RECORD_KNOWN_RESULT — record for later CALL_PURE lookup.
    // pure.py: `self.known_result_call_pure.append(op)`
    // Lookup compares descr + _same_args(known_op, query_op, 1, start_index).
    if op.opcode == OpCode::RecordKnownResult {
        if op.num_args() >= 2 {
            this.known_result_call_pure.push(KnownResultEntry {
                descr_identity: op.getdescr().as_ref().map(majit_ir::descr::descr_identity),
                args: op.args_slice()[1..].to_vec(),
                result: op.arg(0),
            });
        }
        return OptimizationResult::Remove;
    }

    // pure.py optimize_call_pure(op, start_index)
    // pure.py: optimize_CALL_PURE_I/R/F/N → start_index=0
    // pure.py: optimize_COND_CALL_VALUE_I/R → start_index=1
    if op.opcode.is_call_pure() || op.opcode.is_cond_call_value() {
        let start_index: usize = if op.opcode.is_cond_call_value() { 1 } else { 0 };
        let op_descr_identity = op.getdescr().as_ref().map(majit_ir::descr::descr_identity);

        // pure.py: _can_optimize_call_pure(op, start_index=1).
        if let Some(value) = lookup_call_pure_result(&mut this, optimizer, op, start_index, ctx) {
            let b = Operand::from_bound_op(op_rc);
            ctx.make_constant_box(&b, value);
            this.last_emitted_was_removed = true;
            return OptimizationResult::Remove;
        }

        // pure.py: iterate call_pure_positions, try
        // optimize_call_pure_old with adjusted start_index.
        let call_pure_positions = this.call_pure_positions.clone();
        for &pos in &call_pure_positions {
            if let Some(old_op) = ctx.new_operations.get(pos) {
                let old_descr_identity = old_op
                    .getdescr()
                    .as_ref()
                    .map(majit_ir::descr::descr_identity);
                if OptPureState::optimize_call_pure_old(
                    op,
                    old_op.opcode,
                    old_op.args_slice(),
                    old_descr_identity,
                    op_descr_identity,
                    start_index,
                    ctx,
                ) {
                    let b_old = Operand::from_bound_op(op_rc);
                    let b_cached = ctx.resolve_operand_operand(&Operand::from_bound_op(old_op));
                    ctx.make_equal_to(&b_old, &b_cached);
                    this.last_emitted_was_removed = true;
                    return OptimizationResult::Remove;
                }
            }
        }
        // pure.py: iterate extra_call_pure entries.
        //   if isinstance(old_op, PreambleOp):
        //       old_op = self.optimizer.force_op_from_preamble(old_op)
        //       self.extra_call_pure[i] = old_op
        // Force runs after the match so use_box / potential_extra_ops /
        // forwarded-info side effects are tied to the actual fuse, and
        // the entry is rewritten so subsequent matches reuse the forced
        // result without re-forcing.
        let mut matched: Option<(usize, Option<PreambleOp>)> = None;
        // Clone first: `PureGate`'s `DerefMut` must not stay borrowed across
        // the later `extra_call_pure[i] = ...` write.
        let extra_call_pure = this.extra_call_pure.clone();
        for (i, entry) in extra_call_pure.iter().enumerate() {
            let (key, pop) = match entry {
                ExtraCallPureEntry::Direct { key, .. } => (key, None),
                ExtraCallPureEntry::Preamble { key, pop } => (key, Some(pop.clone())),
            };
            if OptPureState::optimize_call_pure_old(
                op,
                key.opcode,
                &key.args,
                key.descr_identity,
                op_descr_identity,
                start_index,
                ctx,
            ) {
                matched = Some((i, pop));
                break;
            }
        }
        if let Some((i, pop)) = matched {
            let entry_result = if let Some(pop) = pop {
                let forced = ctx.force_op_from_preamble_op(&pop);
                let key = match this.extra_call_pure[i].clone() {
                    ExtraCallPureEntry::Preamble { key, .. } => key,
                    _ => unreachable!("matched index must still hold the Preamble entry"),
                };
                this.extra_call_pure[i] = ExtraCallPureEntry::Direct {
                    key,
                    result: forced.clone(),
                };
                forced
            } else {
                match this.extra_call_pure[i].clone() {
                    ExtraCallPureEntry::Direct { result, .. } => result,
                    _ => unreachable!("non-preamble matched index must be Direct"),
                }
            };
            let b_old = Operand::from_bound_op(op_rc);
            ctx.make_equal_to(&b_old, &entry_result);
            this.last_emitted_was_removed = true;
            return OptimizationResult::Remove;
        }
        // pure.py: known_result_call_pure.
        if let Some(result) = this.lookup_known_result(op, start_index, ctx) {
            let b_old = Operand::from_bound_op(op_rc);
            let b_result = ctx.resolve_operand_operand(&result);
            ctx.make_equal_to(&b_old, &b_result);
            this.last_emitted_was_removed = true;
            return OptimizationResult::Remove;
        }

        // pure.py: `CallPureOptimizationResult.callback()` appends
        // `len(_newoperations) - 1` AFTER `emit_result` has routed the op
        // through the remaining optimizations. Recording it here (before
        // the `Replace` routes through earlyforce/heap) is wrong: OptHeap
        // flushes a postponed comparison op ahead of this call, so the
        // pre-emit `len` would index that flushed op, not the call. Arm
        // the one-shot instead and record the true index in
        // `propagate_postprocess`, mirroring the callback's post-emit fire.
        this.pending_call_pure_position = true;
        // pure.py route the emitted op through `self.emit`, i.e.
        // the passes downstream of OptPure (earlyforce, heap). Returning
        // `Replace` continues the op through those remaining passes, so
        // OptHeap.emit() still runs — flushing any postponed comparison op
        // ahead of this call. `Emit` would append the op terminally and
        // skip OptHeap, stranding a postponed comparison whose result this
        // call consumes past its own definition (regalloc def-after-use).
        this.last_emitted_was_removed = false;
        if start_index == 0 {
            // pure.py: replace CALL_PURE with CALL.
            let new_op = this.demote_call_pure(op);
            return OptimizationResult::Replace(new_op);
        } else {
            // pure.py: COND_CALL_VALUE is NOT demoted.
            return OptimizationResult::Replace(op.clone());
        }
    }

    this.last_emitted_was_removed = false;
    OptimizationResult::PassOn
}

impl OptPureState {
    fn set_pureop_historylength(&mut self, limit: usize) {
        self.cache.borrow_mut().set_history_length(limit);
    }

    fn setup(&mut self) {
        self.cache.borrow_mut().clear();
        self.postponed_op = None;
        self.call_pure_positions.clear();
        self.pending_call_pure_position = false;
        self.last_emitted_was_removed = false;
        self.known_result_call_pure.clear();
        // Note: extra_call_pure is NOT cleared on setup — it persists
        // across optimization runs (set by set_extra_call_pure before opt).
    }

    fn set_call_pure_results(&mut self, results: &crate::optimizeopt::util::ArgsDict) {
        self.call_pure_results = results.clone();
    }

    /// pure.py `CallPureOptimizationResult.callback`:
    ///
    /// ```text
    /// self.opt.call_pure_positions.append(
    ///     len(self.opt.optimizer._newoperations) - 1)
    /// ```
    ///
    /// The callback fires after `emit_result` has routed the op through the
    /// remaining optimizations (earlyforce, heap) and it has landed in
    /// `_newoperations`, so `len - 1` is the call's final index — past any
    /// postponed op OptHeap flushed ahead of it. The one-shot armed in
    /// `optimize_call_pure` selects exactly the op this callback belongs to.
    fn propagate_postprocess(&mut self, op: &Op, op_rc: &majit_ir::OpRc, ctx: &mut OptContext) {
        let save = op.opcode.is_always_pure() && !casts_movable_ref(op, ctx);
        self.default_callback(op, op_rc, ctx, save);
    }

    /// `pure.py DefaultOptimizationResult._callback` recording step:
    /// `make_bool` when `returns_bool_result`, `recentops.add(op)` when
    /// `save`, then `CallPureOptimizationResult.callback` positions.
    fn default_callback(
        &mut self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        ctx: &mut OptContext,
        save: bool,
    ) {
        self.publish_pure_ops(ctx);
        // consumers need this fact before a postponed comparison reaches
        // Optimizer.emit.
        if op.opcode.returns_bool() {
            let result = Operand::from_bound_op(op_rc);
            ctx.with_intbound_mut(&result, |bound| bound.make_bool());
        }
        // `recentops.add(op)` records the optimized op itself. Looking it
        // up in `new_operations` missed when emit reminted the result pos,
        // so the ring stayed empty and identical IntEq never CSEd. The
        // postponed-ovf `save` is passed in from `optimize_default`: ovf
        // is not `is_always_pure`, so the callback still inserts after
        // downstream processing.
        if save {
            self.pure(op, op_rc);
        }
        if self.pending_call_pure_position
            && (op.opcode.is_real_call() || op.opcode.is_cond_call_value())
        {
            self.pending_call_pure_position = false;
            self.call_pure_positions
                .push(ctx.new_operations.len().saturating_sub(1));
        }
    }

    /// shortpreamble.py: PureOp.produce_op stores PreambleOp in
    /// optpure. In RPython, produce_op accesses opt.optimizer.optpure directly.
    /// In majit, import_short_preamble_ops stores in ctx.imported_short_pure_ops,
    /// then this method transfers them into OptPure's preamble caches.
    fn install_preamble_pure_ops(&mut self, ctx: &mut OptContext) {
        self.publish_pure_ops(ctx);
        let imported = ctx.imported_short_pure_ops.clone();
        for entry in &imported {
            let descr_identity = entry.descr.as_ref().map(majit_ir::descr::descr_identity);
            let pop = entry.pop.clone();
            if entry.opcode.is_call_pure() || entry.opcode.is_call() {
                // shortpreamble.py `PureOp.produce_op`: extra_call_pure
                // stores the exporting-phase boxes (`PreambleOp(op, ...)`).
                let resolved_args: Vec<Operand> = entry
                    .args
                    .iter()
                    .map(|arg| arg.get_box_replacement(false))
                    .collect();
                self.extra_call_pure_preamble(entry.opcode, resolved_args, descr_identity, pop);
            } else if !entry.cache_args.is_empty() {
                // pure.py RecentPureOps.lookup2 compares
                // get_box_replacement of the cached args at lookup time.
                // Keep the preamble boxes; rematerializing them here drops
                // the guard_value forwarding.
                self.pure_preamble_boxes(
                    entry.opcode,
                    entry.cache_args.clone(),
                    descr_identity,
                    pop,
                );
            } else {
                // shortpreamble.py `PureOp.produce_op`: opt.pure(opnum, PreambleOp)
                self.pure_preamble(entry.opcode, entry.args.clone(), descr_identity, pop, ctx);
            }
        }
    }

    fn produce_potential_short_preamble_ops(
        &self,
        sb: &mut crate::optimizeopt::shortpreamble::ShortBoxes,
        ctx: &mut OptContext,
    ) {
        // pure.py produce_potential_short_preamble_ops: walk
        // optimizer._newoperations, then call_pure_positions.
        let n = ctx.new_operations.len();
        for i in 0..n {
            let opcode = ctx.new_operations[i].opcode;
            let hoist = (opcode.is_always_pure()
                && !casts_movable_ref(&ctx.new_operations[i], ctx))
                || (opcode.is_ovf()
                    && ctx
                        .new_operations
                        .get(i + 1)
                        .is_some_and(|next| next.opcode == OpCode::GuardNoOverflow));
            if hoist {
                let op = ctx.new_operations[i].clone();
                sb.add_pure_op(&op);
            }
        }
        for &i in &self.call_pure_positions {
            let Some(op_rc) = ctx.new_operations.get(i).cloned() else {
                continue;
            };
            // don't move call_pure_with_exception in the short preamble...
            // issue #2015
            //
            // Also, don't move cond_call_value in the short preamble.
            // The issue there is that it's usually pointless to try to
            // because the 'value' argument is typically not a loop
            // invariant, and would really need to be in order to end up
            // in the short preamble.  Maybe the code works anyway in the
            // other rare case, but better safe than sorry and don't try.
            if !Self::call_pure_can_raise(op_rc.as_ref()) {
                debug_assert!(op_rc.opcode.is_call());
                if !op_rc.opcode.is_cond_call_value() {
                    sb.add_pure_op(&op_rc);
                }
            }
        }
    }
}

/// Pass object in `Optimizer.passes`. State is shared so `force_box` can
/// reenter this pass through `self.optimizer`.
pub struct OptPure {
    pub(crate) state: SharedOptPure,
}

impl OptPure {
    pub fn new() -> Self {
        Self {
            state: Rc::new(RefCell::new(OptPureState::new())),
        }
    }

    /// Same fields as `OptPureState::new`, with the pure-op ring capped at
    /// `limit` (`set_pureop_historylength`).
    pub fn with_history_limit(limit: usize) -> Self {
        let pass = Self::new();
        pass.state.borrow_mut().set_pureop_historylength(limit);
        pass
    }

    pub fn set_extra_call_pure(&mut self, results: Vec<(Vec<Operand>, Operand)>) {
        self.state.borrow_mut().set_extra_call_pure(results);
    }

    pub fn pure(&mut self, op: &Op, op_rc: &majit_ir::OpRc) {
        self.state.borrow_mut().pure(op, op_rc);
    }

    pub fn pure_from_args(
        &mut self,
        opcode: OpCode,
        args: &[Operand],
        result: &Operand,
        ctx: &mut OptContext,
    ) {
        self.state
            .borrow_mut()
            .pure_from_args(opcode, args, result, ctx);
    }

    pub fn pure_from_args2(
        &mut self,
        opcode: OpCode,
        arg0: &Operand,
        arg1: &Operand,
        result: &Operand,
        ctx: &mut OptContext,
    ) {
        self.state
            .borrow_mut()
            .pure_from_args2(opcode, arg0, arg1, result, ctx);
    }

    pub fn get_pure_result(&mut self, op: &Op, ctx: &mut OptContext) -> Option<Operand> {
        self.state.borrow_mut().get_pure_result(op, ctx)
    }

    pub fn lookup1(
        &self,
        opcode: OpCode,
        arg0: &Operand,
        descr_identity: Option<usize>,
        ctx: &OptContext,
    ) -> Option<Operand> {
        self.state
            .borrow()
            .lookup1(opcode, arg0, descr_identity, ctx)
    }

    pub fn lookup2(
        &self,
        opcode: OpCode,
        arg0: &Operand,
        arg1: &Operand,
        descr_identity: Option<usize>,
        commutative: bool,
        ctx: &OptContext,
    ) -> Option<Operand> {
        self.state
            .borrow()
            .lookup2(opcode, arg0, arg1, descr_identity, commutative, ctx)
    }

    #[cfg(test)]
    fn lookup_pure(&mut self, op: &Op, ctx: &mut OptContext) -> Option<(OpCode, Operand)> {
        self.state.borrow_mut().lookup_pure(op, ctx)
    }

    #[cfg(test)]
    fn lookup_known_result(
        &self,
        op: &Op,
        start_index: usize,
        ctx: &OptContext,
    ) -> Option<Operand> {
        self.state
            .borrow()
            .lookup_known_result(op, start_index, ctx)
    }

    #[cfg(test)]
    fn recent_ops_has_preamble(&self, op: &Op, ctx: &OptContext) -> bool {
        self.state.borrow().recent_ops_has_preamble(op, ctx)
    }

    fn is_commutative(opcode: OpCode) -> bool {
        OptPureState::is_commutative(opcode)
    }

    fn matches_result_type(op: &Op, result: &Operand, ctx: &OptContext) -> bool {
        OptPureState::matches_result_type(op, result, ctx)
    }
}

impl Optimization for OptPure {
    fn set_pureop_historylength(&self, limit: usize) {
        self.state.borrow_mut().set_pureop_historylength(limit);
    }

    fn propagate_forward(
        &self,
        op: &Op,
        op_rc: &majit_ir::OpRc,
        opt: &mut Option<&mut crate::optimizeopt::optimizer::Optimizer>,
        ctx: &mut OptContext,
    ) -> OptimizationResult {
        propagate_shared(&self.state, opt, op, op_rc, ctx)
    }

    fn setup(&self) {
        self.state.borrow_mut().setup();
    }

    fn flush(
        &self,
        _opt: &mut Option<&mut crate::optimizeopt::optimizer::Optimizer>,
        _ctx: &mut OptContext,
    ) {
        debug_assert!(
            self.state.borrow().postponed_op.is_none(),
            "pure.py OptPure.flush: assert self.postponed_op is None"
        );
    }

    fn set_call_pure_results(&self, results: &crate::optimizeopt::util::ArgsDict) {
        self.state.borrow_mut().set_call_pure_results(results);
    }

    fn name(&self) -> &'static str {
        "pure"
    }

    /// pure.py `CallPureOptimizationResult` — the demoted CALL / un-demoted
    /// COND_CALL_VALUE carry a post-emit callback that records the call's
    /// position. `DefaultOptimizationResult._callback` also publishes boolean
    /// bounds even when OptHeap postpones the operation's final emission.
    fn have_postprocess_op(&self, opcode: OpCode) -> bool {
        opcode.is_real_call()
            || opcode.is_cond_call_value()
            || opcode.returns_bool()
            || opcode.is_always_pure()
    }

    fn propagate_postprocess(&self, op: &Op, op_rc: &majit_ir::OpRc, ctx: &mut OptContext) {
        self.state
            .borrow_mut()
            .propagate_postprocess(op, op_rc, ctx);
    }

    fn install_preamble_pure_ops(&self, ctx: &mut OptContext) {
        self.state.borrow_mut().install_preamble_pure_ops(ctx);
    }

    fn produce_potential_short_preamble_ops(
        &self,
        sb: &mut crate::optimizeopt::shortpreamble::ShortBoxes,
        ctx: &mut OptContext,
    ) {
        self.state
            .borrow()
            .produce_potential_short_preamble_ops(sb, ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::test_support::{
        rooted_inputarg_operand, rooted_resop_operand, trace_inputargs_from_ops,
    };
    use majit_ir::GcRef;
    use std::cell::Cell;
    use std::rc::Rc;

    fn initialize_imported_short_pure_builder(
        ctx: &mut OptContext,
        preamble_op: Op,
        label_arg_idx: Option<usize>,
    ) -> Operand {
        let source = preamble_op.pos().get();
        let short_inputargs: Vec<Operand> = match label_arg_idx {
            Some(idx) => (0..=idx as u32)
                .map(|i| rooted_inputarg_operand(Type::Int, i))
                .collect(),
            None => vec![rooted_inputarg_operand(Type::Int, 0)],
        };
        let op_rc = OpRc::new(preamble_op);
        let res = Operand::from_bound_op(&op_rc);
        ctx.initialize_imported_short_preamble_builder(
            &short_inputargs,
            &short_inputargs,
            &[crate::optimizeopt::shortpreamble::PreambleOp {
                op: op_rc,
                source_op: None,
                res: res.clone(),
                kind: crate::optimizeopt::shortpreamble::PreambleOpKind::Pure,
                label_arg_idx,
                invented_name: false,
                same_as_source: None,
            }],
        );
        // Keep the source result available to use_box() exactly like the
        // imported short preamble path does after unroll import.
        if source != OpRef::NONE {
            // PreambleOp.op carries the Box itself (shortpreamble.py).
            let source_box = res.clone();
            // Production threads the builder's replay Rc into the pop
            // (produce_op family); mirror that here so use_box receives
            // the same object the builder entry carries. The builder keys by
            // its entry res (`from_bound_op` of the preamble OpRc).
            let replay = ctx
                .imported_short_preamble_builder
                .as_ref()
                .and_then(|b| b.produced_short_op(&source_box))
                .map(|p| p.preamble_op)
                .unwrap_or_else(|| {
                    let same_as = Op::new(OpCode::SameAsI, std::slice::from_ref(&source_box));
                    same_as.pos().set(source);
                    OpRc::new(same_as)
                });
            let pop = crate::optimizeopt::info::PreambleOp {
                op: source_box.clone(),
                invented_name: false,
                preamble_op: replay,
                // Non-invented imported pure re-export: no SameAs alias.
                same_as_source: None,
            };
            ctx.set_potential_extra_op(source_box, pop);
        }
        res
    }
    use crate::optimizeopt::optimizer::Optimizer;
    use majit_ir::CompileArena;
    use majit_ir::Descr;
    use majit_ir::OpRc;
    use majit_ir::Type;
    use majit_ir::descr::make_field_descr_full;
    /// Helper: assign sequential positions to ops.
    fn assign_positions(ops: &mut [Op]) {
        for (i, op) in ops.iter_mut().enumerate() {
            // Type-tag op.pos via the result-type-aware factory so the
            // OpRef variant carries `Box.type` (history.py:220 /
            // resoperation.py:1693 parity). Argument OpRefs in these
            // fixtures must use the matching typed factory at the same
            // raw N to satisfy variant-aware Eq against `op.pos`.
            op.pos().set(OpRef::op_typed(i as u32, op.result_type()));
        }
    }

    /// One argument of an [`OpSpec`] in the oparser-faithful bound DAG
    /// (`rpython/jit/tool/oparser.py`). Each variant resolves to a *bound*
    /// `Operand` at [`build_trace`] time so the arg sheds to
    /// `Operand::{InputArg,Op,Const}` — never the position-only
    /// `Operand::Box`.
    #[derive(Clone)]
    enum Arg {
        /// Header input var (oparser `[i0]`): a rooted `InputArg`-bound
        /// operand, sheds to `Operand::InputArg`.
        In(u32),
        /// Earlier producer's result, referenced by the producing op's
        /// index in the spec slice (`from_bound_op`, sheds to `Operand::Op`).
        Prod(usize),
        /// Const literal arg (`const_from_value_in`, sheds to `Operand::Const`).
        Const(Value),
    }

    /// A producer op (oparser `iN = opcode(args)`): its args name earlier
    /// producers / header inputs / literals, never a position-only box.
    #[derive(Clone)]
    struct OpSpec {
        opcode: OpCode,
        args: Vec<Arg>,
        descr: Option<majit_ir::DescrRef>,
    }

    fn op_spec(opcode: OpCode, args: &[Arg]) -> OpSpec {
        OpSpec {
            opcode,
            args: args.to_vec(),
            descr: None,
        }
    }

    fn op_spec_descr(opcode: OpCode, args: &[Arg], descr: majit_ir::DescrRef) -> OpSpec {
        OpSpec {
            opcode,
            args: args.to_vec(),
            descr: Some(descr),
        }
    }

    /// Turn a producer-spec slice into a bound `OpRc` graph plus the header
    /// input types, oparser-faithful (`self.vars[name] = resop;
    /// args.append(self.vars[arg])`): each consumer arg references the
    /// producing op's bound result box (`from_bound_op`) or a rooted
    /// `InputArg` box (`Arg::In`) or a `Const` literal, so every arg sheds to
    /// `Operand::Op` / `Operand::InputArg` / `Operand::Const` at construction.
    /// Inputs are positioned `[0, num_inputs)`; producers get sequential
    /// positions starting at `num_inputs`. Drive the result through
    /// `optimize_with_constants_and_inputs_oprc` so these OpRcs are the
    /// canonical producers later args name via `from_bound_op`.
    fn build_trace(
        num_inputs: u32,
        specs: &[OpSpec],
        arena: &CompileArena,
    ) -> (Vec<OpRc>, Vec<Type>) {
        let mut input_types = vec![Type::Int; num_inputs as usize];
        let mut ops: Vec<OpRc> = Vec::new();
        // Lazily bind a header input box, recording its type from first use.
        let mut input_boxes: Vec<Option<Operand>> = vec![None; num_inputs as usize];
        for (i, spec) in specs.iter().enumerate() {
            let arg_ops: Vec<Operand> = spec
                .args
                .iter()
                .map(|a| match a {
                    Arg::In(idx) => {
                        let slot = *idx as usize;
                        input_boxes[slot]
                            .get_or_insert_with(|| {
                                crate::history::test_support::rooted_inputarg_operand(
                                    Type::Int,
                                    *idx,
                                )
                            })
                            .clone()
                    }
                    Arg::Prod(pos) => Operand::from_bound_op(&ops[*pos]),
                    Arg::Const(v) => Operand::const_from_value_in(*v, arena),
                })
                .collect();
            let op = match &spec.descr {
                Some(d) => OpRc::new(Op::with_descr(spec.opcode, &arg_ops, d.clone())),
                None => OpRc::new(Op::new(spec.opcode, &arg_ops)),
            };
            op.pos().set(OpRef::op_typed(
                num_inputs + i as u32,
                spec.opcode.result_type(),
            ));
            ops.push(op);
        }
        let _ = &mut input_types;
        (ops, input_types)
    }

    /// Build a bound trace from `specs` and run `OptPure` (plus any
    /// `extra_passes`, applied first) over it via the OpRc entry. Mirrors the
    /// raw `Optimizer::new(); add_pass(OptPure); optimize_with_constants_and
    /// _inputs` shape the position-only fixtures used, but with no
    /// `Operand::Box` minted.
    fn run_pure(
        num_inputs: u32,
        specs: &[OpSpec],
        constants: &mut majit_ir::ConstMap<majit_ir::Value>,
        extra_passes: &[fn() -> Box<dyn crate::optimizeopt::Optimization>],
        seed_guard_snapshots: bool,
    ) -> (Vec<Op>, Rc<CompileArena>) {
        let mut opt = Optimizer::new();
        let (producers, inputs) = build_trace(num_inputs, specs, &opt.arena);
        opt.trace_inputargs = trace_inputargs_from_ops(&producers, &inputs);
        for make in extra_passes {
            opt.add_pass(make());
        }
        opt.add_pass(Box::new(OptPure::new()));
        // `producers` is held to the end of the call so every `from_bound_op`
        // arg box's `Weak<Op>` upgrade stays live (forwarding.rs). The
        // guard-snapshot path wraps the seeded `Vec<Op>` in fresh Rcs whose
        // args still point at `producers`, so those originals must outlive the
        // run.
        let run_ops: Vec<OpRc> = if seed_guard_snapshots {
            let flat: Vec<Op> = producers.iter().map(|o| (**o).clone()).collect();
            let (seeded, snapshots) = super::super::seed_empty_guard_snapshots(&flat);
            opt.snapshot_boxes = snapshots;
            seeded.into_iter().map(OpRc::new).collect()
        } else {
            producers.clone()
        };
        let result = opt
            .optimize_with_constants_and_inputs_oprc(&run_ops, constants, num_inputs as usize)
            .expect("test: unexpected InvalidLoop")
            .into_iter()
            .map(|rc| (*rc).clone())
            .collect();
        drop(producers);
        let arena = Rc::clone(&opt.arena);
        (result, arena)
    }

    #[test]
    fn two_int_eq_of_the_same_input_and_const_cse() {
        let (result, _arena) = run_pure(
            1,
            &[
                op_spec(OpCode::IntEq, &[Arg::In(0), Arg::Const(Value::Int(97))]),
                op_spec(OpCode::IntEq, &[Arg::In(0), Arg::Const(Value::Int(97))]),
                op_spec(OpCode::IntEq, &[Arg::In(0), Arg::Const(Value::Int(98))]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );
        let eqs: Vec<_> = result
            .iter()
            .filter(|op| op.opcode == OpCode::IntEq)
            .collect();
        assert_eq!(
            eqs.len(),
            2,
            "IntEq(i0, 97) must CSE; IntEq(i0, 98) stays. got {result:?}"
        );
    }

    #[test]
    fn pure_history_keeps_the_configured_number_of_distinct_emitted_ops() {
        let limit = crate::jit::PARAMETERS.pureop_historylength;
        let mut specs: Vec<_> = (0..limit)
            .map(|i| op_spec(OpCode::IntNeg, &[Arg::In(i)]))
            .collect();
        specs.push(op_spec(OpCode::IntNeg, &[Arg::In(0)]));
        let (result, _arena) = run_pure(
            limit,
            &specs,
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );
        assert_eq!(result.len(), limit as usize);
    }

    #[test]
    fn downstream_remove_does_not_unrecord_a_pure_op() {
        struct RemoveFirst(Cell<bool>);
        impl Optimization for RemoveFirst {
            fn name(&self) -> &'static str {
                "remove-first"
            }
            fn propagate_forward(
                &self,
                _: &Op,
                _: &OpRc,
                _opt: &mut Option<&mut crate::optimizeopt::optimizer::Optimizer>,
                _: &mut OptContext,
            ) -> OptimizationResult {
                if self.0.replace(true) {
                    OptimizationResult::PassOn
                } else {
                    OptimizationResult::Remove
                }
            }
        }
        let mut optimizer = Optimizer::new();
        let (ops, types) = build_trace(
            1,
            &[
                op_spec(OpCode::IntNeg, &[Arg::In(0)]),
                op_spec(OpCode::IntNeg, &[Arg::In(0)]),
            ],
            &optimizer.arena,
        );
        optimizer.add_pass(Box::new(OptPure::new()));
        optimizer.add_pass(Box::new(RemoveFirst(Cell::new(false))));
        let result = optimizer
            .optimize_with_constants_and_inputs_oprc(
                &ops,
                &mut majit_ir::ConstMap::default(),
                types.len(),
            )
            .unwrap();
        // pure.py `recentops.add(op)` records the optimized op even when a
        // later pyre pass Removes it (RPython emits from OptPure before later
        // passes run). The second IntNeg CSEs away, so nothing is emitted.
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn history_length_change_keeps_the_shared_table() {
        let mut ctx = OptContext::new(8);
        let pass = OptPure::new();
        pass.state.borrow_mut().publish_pure_ops(&mut ctx);
        let shared = ctx.pure_ops.clone().unwrap();
        let ring_len = |opcode| {
            let mut table = shared.borrow_mut();
            table.getrecentops(opcode, true).unwrap().lst.len()
        };
        let default_limit = crate::jit::PARAMETERS.pureop_historylength as usize;
        assert_eq!(ring_len(OpCode::IntNeg), default_limit);

        // An unchanged limit keeps the rings already made.
        pass.set_pureop_historylength(default_limit);
        assert!(shared.borrow().bucket(OpCode::IntNeg).is_some());

        let limit = default_limit + 3;
        pass.set_pureop_historylength(limit);
        assert!(Rc::ptr_eq(&shared, &pass.state.borrow().cache));
        assert!(shared.borrow().bucket(OpCode::IntNeg).is_none());
        assert_eq!(ring_len(OpCode::IntNeg), limit);
        assert_eq!(ring_len(OpCode::IntInvert), limit);
    }

    #[test]
    fn ring_lookup_rejects_a_forced_preamble_result_in_another_bank() {
        let mut ctx = OptContext::with_inputarg_types(8, &[Type::Int, Type::Ref]);
        let arg = rooted_inputarg_operand(Type::Int, 0);
        let wrong = rooted_inputarg_operand(Type::Ref, 1);
        let query = OpRc::new(Op::new(OpCode::IntNeg, &[arg]));
        let pop = PreambleOp {
            op: wrong.clone(),
            invented_name: false,
            preamble_op: query.clone(),
            same_as_source: None,
        };
        let mut pass = OptPure::new();
        {
            let state = pass.state.borrow_mut();
            state
                .cache
                .borrow_mut()
                .insert_preamble(PureOpKey::from_operand_op(&query), pop);
        }
        {
            let state = pass.state.borrow_mut();
            let mut cache = state.cache.borrow_mut();
            let bucket = cache.buckets.iter_mut().flatten().next().unwrap();
            if let Some((_, PureRingValue::Preamble { forced, .. })) = &mut bucket.lst[0] {
                *forced = Some(wrong.clone());
            }
        }
        assert_eq!(pass.lookup_pure(&query, &mut ctx), None);
    }

    #[test]
    fn test_cse_int_add() {
        // i2 = int_add(i0, i1)
        // i3 = int_add(i0, i1)  <- should be eliminated, replaced by i2
        let (result, _arena) = run_pure(
            2,
            &[
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]),
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        // Only the first IntAdd should remain.
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::IntAdd);
    }

    /// A collection can move the object between two casts, so each cast stays.
    /// The way back still finds the ref, which the GC keeps up to date.
    #[test]
    fn cast_of_a_movable_ref_is_not_reused() {
        let (result, _arena) = run_pure(
            1,
            &[
                op_spec(OpCode::CastIntToPtr, &[Arg::In(0)]),
                op_spec(OpCode::CastPtrToInt, &[Arg::Prod(0)]),
                op_spec(OpCode::CastPtrToInt, &[Arg::Prod(0)]),
                op_spec(OpCode::CastIntToPtr, &[Arg::Prod(1)]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[|| Box::new(crate::optimizeopt::rewrite::OptRewrite::new())],
            false,
        );

        let opcodes: Vec<OpCode> = result.iter().map(|op| op.opcode).collect();
        assert_eq!(
            opcodes,
            [
                OpCode::CastIntToPtr,
                OpCode::CastPtrToInt,
                OpCode::CastPtrToInt,
            ]
        );
    }

    /// A duplicate pure op is removed, including a commutative argument swap.
    /// Different args, a non-commutative swap, or a different opcode stays.
    #[test]
    fn cse_drops_a_duplicate_pure_op_and_keeps_a_distinct_one() {
        for (name, ninputs, first, second, expected) in [
            // int_add(i0, i1) then int_add(i0, i2).
            (
                "different_args",
                3,
                (OpCode::IntAdd, [0, 1]),
                (OpCode::IntAdd, [0, 2]),
                2,
            ),
            (
                "commutative_add",
                2,
                (OpCode::IntAdd, [0, 1]),
                (OpCode::IntAdd, [1, 0]),
                1,
            ),
            (
                "non_commutative_sub",
                2,
                (OpCode::IntSub, [0, 1]),
                (OpCode::IntSub, [1, 0]),
                2,
            ),
            (
                "different_opcodes",
                2,
                (OpCode::IntAdd, [0, 1]),
                (OpCode::IntMul, [0, 1]),
                2,
            ),
            (
                "commutative_xor",
                2,
                (OpCode::IntXor, [0, 1]),
                (OpCode::IntXor, [1, 0]),
                1,
            ),
            (
                "commutative_and",
                2,
                (OpCode::IntAnd, [0, 1]),
                (OpCode::IntAnd, [1, 0]),
                1,
            ),
            // int_lt(i0, i1) repeated.
            (
                "same_comparison",
                2,
                (OpCode::IntLt, [0, 1]),
                (OpCode::IntLt, [0, 1]),
                1,
            ),
        ] {
            let (op1, args1) = first;
            let (op2, args2) = second;
            let (result, _arena) = run_pure(
                ninputs,
                &[
                    op_spec(op1, &[Arg::In(args1[0]), Arg::In(args1[1])]),
                    op_spec(op2, &[Arg::In(args2[0]), Arg::In(args2[1])]),
                ],
                &mut majit_ir::ConstMap::default(),
                &[],
                false,
            );
            assert_eq!(result.len(), expected, "{name}");
        }
    }

    #[test]
    fn test_cse_three_duplicates() {
        // i2 = int_add(i0, i1)
        // i3 = int_add(i0, i1)  <- eliminated
        // i4 = int_add(i0, i1)  <- eliminated
        let (result, _arena) = run_pure(
            2,
            &[
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]),
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]),
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        assert_eq!(result.len(), 1);
    }

    #[test]
    fn test_call_pure_demoted_to_call() {
        // call_pure_i(args...) -> should become call_i(args...)
        let (result, _arena) = run_pure(
            2,
            &[op_spec(OpCode::CallPureI, &[Arg::In(0), Arg::In(1)])],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::CallI);
        // Demotion preserves the operand identities — the two header inputs.
        assert_eq!(
            result[0]
                .args_slice()
                .iter()
                .map(|a| a.to_opref())
                .collect::<Vec<_>>(),
            &[OpRef::input_arg_int(0), OpRef::input_arg_int(1)]
        );
    }

    #[test]
    fn test_call_pure_r_demoted() {
        // CallPureR / CallR carry RPython `RefOp.type = 'r'` parity
        // (resoperation.py): the result is a Ref-typed Box, and
        // the function-pointer arg is also Ref-typed.
        let mut b = crate::history::test_support::TraceBuilder::new();
        let funcptr = b.input(Type::Ref, 0);
        b.op(OpCode::CallPureR, &[funcptr]);
        let (ops, inputs, _arena) = b.build();

        let mut opt = Optimizer::new();
        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &inputs);
        opt.add_pass(Box::new(OptPure::new()));
        let result = opt
            .optimize_with_constants_and_inputs_oprc(
                &ops,
                &mut majit_ir::ConstMap::default(),
                inputs.len(),
            )
            .expect("test: unexpected InvalidLoop");

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::CallR);
        assert_eq!(result[0].pos().get().ty(), Some(Type::Ref));
    }

    #[test]
    fn test_non_pure_op_passes_through() {
        // setfield_gc is not pure, should pass through unchanged.
        // struct is a Ref input, value an Int input.
        let mut b = crate::history::test_support::TraceBuilder::new();
        let struct_box = b.input(Type::Ref, 0);
        let value = b.input(Type::Int, 1);
        b.op(OpCode::SetfieldGc, &[struct_box, value]);
        let (ops, inputs, _arena) = b.build();

        let mut opt = Optimizer::new();
        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &inputs);
        opt.add_pass(Box::new(OptPure::new()));
        let result = opt
            .optimize_with_constants_and_inputs_oprc(
                &ops,
                &mut majit_ir::ConstMap::default(),
                inputs.len(),
            )
            .expect("test: unexpected InvalidLoop");

        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::SetfieldGc);
    }

    /// Two `getarrayitem_gc_pure_r(arr, const_i, descr)` operations
    /// against the SAME (immutable) array, index, and descr are CSE'd by
    /// OptPure — the second is folded to the first (`make_equal_to`).  This
    /// is the producer-side invariant the canonical-tuple `t[i]` arm relies
    /// on: purity is carried by the `GetarrayitemGcPureR` OPCODE (the descr
    /// stays the shared non-pure singleton), and OptPure never invalidates a
    /// pure load on an intervening write.
    #[test]
    fn test_cse_getarrayitem_gc_pure_r() {
        let arr_descr = majit_ir::descr::make_array_descr(8, 8, Type::Ref);
        let (result, _arena) = run_pure(
            1,
            &[
                op_spec_descr(
                    OpCode::GetarrayitemGcPureR,
                    &[Arg::In(0), Arg::Const(Value::Int(0))],
                    arr_descr.clone(),
                ),
                op_spec_descr(
                    OpCode::GetarrayitemGcPureR,
                    &[Arg::In(0), Arg::Const(Value::Int(0))],
                    arr_descr.clone(),
                ),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        // Only the first pure load survives; the second is CSE'd away.
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::GetarrayitemGcPureR);
    }

    /// Negative control for the pure CSE above: two pure loads at DIFFERENT
    /// indices are NOT folded together (the index discriminates the slot).
    #[test]
    fn test_cse_getarrayitem_gc_pure_r_distinct_index_not_folded() {
        let arr_descr = majit_ir::descr::make_array_descr(8, 8, Type::Ref);
        let (result, _arena) = run_pure(
            1,
            &[
                op_spec_descr(
                    OpCode::GetarrayitemGcPureR,
                    &[Arg::In(0), Arg::Const(Value::Int(0))],
                    arr_descr.clone(),
                ),
                op_spec_descr(
                    OpCode::GetarrayitemGcPureR,
                    &[Arg::In(0), Arg::Const(Value::Int(1))],
                    arr_descr.clone(),
                ),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_cse_unary_ops() {
        // i1 = int_neg(i0)
        // i2 = int_neg(i0)  <- should be eliminated
        let (result, _arena) = run_pure(
            1,
            &[
                op_spec(OpCode::IntNeg, &[Arg::In(0)]),
                op_spec(OpCode::IntNeg, &[Arg::In(0)]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        assert_eq!(result.len(), 1);
    }

    #[test]
    fn test_cse_float_ops() {
        // f2 = float_add(f0, f1)
        // f3 = float_add(f0, f1)  <- should be eliminated
        let mut b = crate::history::test_support::TraceBuilder::new();
        let f0 = b.input(Type::Float, 0);
        let f1 = b.input(Type::Float, 1);
        b.op(OpCode::FloatAdd, &[f0.clone(), f1.clone()]);
        b.op(OpCode::FloatAdd, &[f0, f1]);
        let (ops, inputs, _arena) = b.build();

        let mut opt = Optimizer::new();
        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &inputs);
        opt.add_pass(Box::new(OptPure::new()));
        let result = opt
            .optimize_with_constants_and_inputs_oprc(
                &ops,
                &mut majit_ir::ConstMap::default(),
                inputs.len(),
            )
            .expect("test: unexpected InvalidLoop");

        assert_eq!(result.len(), 1);
    }

    #[test]
    fn test_rewrite_float_mul_neg_one_cses_with_prior_float_neg() {
        // FLOAT_NEG(x) then FLOAT_MUL(x, -1.0). OptRewrite turns the mul
        // into FLOAT_NEG(x); OptPure must CSE against the first FLOAT_NEG,
        // reading the replaced op rather than the walked-in FLOAT_MUL box.
        let arena = CompileArena::new();
        let mut b = crate::history::test_support::TraceBuilder::new();
        let x = b.input(Type::Float, 0);
        b.op(OpCode::FloatNeg, &[x.clone()]);
        let neg_one = Operand::const_from_value_in(Value::Float(-1.0), &arena);
        b.op(OpCode::FloatMul, &[x, neg_one]);
        let (ops, inputs, _arena) = b.build();

        let mut opt = Optimizer::new();
        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &inputs);
        opt.add_pass(Box::new(crate::optimizeopt::rewrite::OptRewrite::new()));
        opt.add_pass(Box::new(OptPure::new()));
        let result = opt
            .optimize_with_constants_and_inputs_oprc(
                &ops,
                &mut majit_ir::ConstMap::default(),
                inputs.len(),
            )
            .expect("test: unexpected InvalidLoop");

        let negs = result
            .iter()
            .filter(|o| o.opcode == OpCode::FloatNeg)
            .count();
        assert_eq!(
            negs, 1,
            "FLOAT_MUL(x, -1.0) must CSE with FLOAT_NEG(x); got {result:?}"
        );
        assert!(
            result.iter().all(|o| o.opcode != OpCode::FloatMul),
            "FLOAT_MUL must not remain; got {result:?}"
        );
    }

    #[test]
    fn test_postponed_ovf_nextop_keeps_rewrite_replacement() {
        // INT_ADD_OVF then FLOAT_MUL(x, -1.0). OptRewrite replaces the mul
        // with FLOAT_NEG; OptPure has postponed the ovf, so the replacement
        // is `nextop` (`pure.py OptPure.optimize_default`).
        let arena = CompileArena::new();
        let mut b = crate::history::test_support::TraceBuilder::new();
        let a = b.input(Type::Int, 0);
        let rhs = b.input(Type::Int, 1);
        let x = b.input(Type::Float, 2);
        b.op(OpCode::IntAddOvf, &[a, rhs]);
        let neg_one = Operand::const_from_value_in(Value::Float(-1.0), &arena);
        b.op(OpCode::FloatMul, &[x, neg_one]);
        let (ops, inputs, _arena) = b.build();

        let mut opt = Optimizer::new();
        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &inputs);
        opt.add_pass(Box::new(crate::optimizeopt::rewrite::OptRewrite::new()));
        opt.add_pass(Box::new(OptPure::new()));
        let result = opt
            .optimize_with_constants_and_inputs_oprc(
                &ops,
                &mut majit_ir::ConstMap::default(),
                inputs.len(),
            )
            .expect("test: unexpected InvalidLoop");

        assert!(
            result.iter().any(|o| o.opcode == OpCode::IntAddOvf),
            "postponed ovf is emitted; got {result:?}"
        );
        assert!(
            result.iter().any(|o| o.opcode == OpCode::FloatNeg),
            "nextop must be the FLOAT_NEG replacement; got {result:?}"
        );
        assert!(
            result.iter().all(|o| o.opcode != OpCode::FloatMul),
            "FLOAT_MUL must not remain as nextop; got {result:?}"
        );
    }

    #[test]
    fn postponed_received_nextop_mints_a_replaced_op() {
        let arena = CompileArena::new();
        let original = OpRc::new(Op::new(
            OpCode::FloatMul,
            &[
                Operand::const_from_value_in(Value::Float(1.0), &arena),
                Operand::const_from_value_in(Value::Float(-1.0), &arena),
            ],
        ));
        let replacement = Op::new(OpCode::FloatNeg, std::slice::from_ref(&original.arg(0)));
        let nextop = postponed_received_nextop(&replacement, &original, &arena);
        assert_eq!(nextop.opcode, OpCode::FloatNeg);
        assert!(!OpRc::ptr_eq(&nextop, &original));
        let same = postponed_received_nextop(original.as_ref(), &original, &arena);
        assert!(OpRc::ptr_eq(&same, &original));
    }

    #[test]
    fn test_cache_eviction() {
        // Force a tiny cache so eviction behavior is deterministic even if
        // the production default changes. Each op's operands (i, i+100) are
        // distinct header inputs; the final op re-reads inputs 0 and 100.
        let mut specs = Vec::new();
        for i in 0..17u32 {
            specs.push(op_spec(OpCode::IntAdd, &[Arg::In(i), Arg::In(i + 100)]));
        }
        // Re-insert op #0: same args as specs[0]
        specs.push(op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(100)]));
        let num_inputs = 117u32;
        let mut opt = Optimizer::new();
        let (ops, inputs) = build_trace(num_inputs, &specs, &opt.arena);
        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &inputs);
        opt.add_pass(Box::new(OptPure::with_history_limit(16)));
        let result = opt
            .optimize_with_constants_and_inputs_oprc(
                &ops,
                &mut majit_ir::ConstMap::default(),
                num_inputs as usize,
            )
            .expect("test: unexpected InvalidLoop");

        // All 17 unique ops should be emitted, plus the re-inserted one
        // (since the first was evicted from the LRU cache of size 16).
        assert_eq!(result.len(), 18);
    }

    #[test]
    fn test_cse_with_forwarding() {
        // Test that CSE works correctly when OpRef forwarding is involved.
        let mut ctx = OptContext::new(10);
        let pass = OptPure::new();

        // Production binds the input operands a, b before the int_add is
        // processed; bind bound InputArg boxes here and reuse them across both
        // ops so same_box resolves both ops' args to one shared identity.
        let a = crate::history::test_support::rooted_inputarg_operand(Type::Int, 0);
        let b = crate::history::test_support::rooted_inputarg_operand(Type::Int, 1);

        // Simulate: op0 = int_add(a, b)
        let op0 = Op::new(OpCode::IntAdd, &[a.clone(), b.clone()]);
        let op0 = op0;
        op0.pos().set(OpRef::int_op(2));
        let result0 = pass.propagate_forward(&op0, &OpRc::new(op0.clone()), &mut None, &mut ctx);
        assert!(matches!(result0, OptimizationResult::PassOn));
        let op0_rc = OpRc::new(op0.clone());
        ctx.push_new_operation(op0_rc.clone());
        pass.propagate_postprocess(&op0, &op0_rc, &mut ctx);

        // Simulate: op1 = int_add(a, b) with same args
        let op1 = Op::new(OpCode::IntAdd, &[a.clone(), b.clone()]);
        let op1 = op1;
        op1.pos().set(OpRef::int_op(3));
        let result1 = pass.propagate_forward(&op1, &OpRc::new(op1.clone()), &mut None, &mut ctx);
        assert!(matches!(result1, OptimizationResult::Remove));
    }

    #[test]
    fn pure_history_does_not_merge_distinct_unregistered_producers() {
        let mut ctx = OptContext::with_num_inputs(16, 0);
        let mut pass = OptPure::new();
        let mut keep = Vec::new();
        let arena = Rc::clone(&ctx.arena);
        let make_arg = |keep: &mut Vec<OpRc>| {
            let op = OpRc::new(Op::new(
                OpCode::SameAsI,
                &[Operand::const_from_value_in(Value::Int(7), &arena)],
            ));
            op.pos().set(OpRef::int_op(2));
            let operand = Operand::from_bound_op(&op);
            keep.push(op);
            operand
        };
        let first = make_arg(&mut keep);
        let different = make_arg(&mut keep);
        let op = OpRc::new(Op::new(OpCode::IntNeg, &[first]));
        op.pos().set(OpRef::int_op(4));
        pass.pure(&op, &op);
        let query = Op::new(OpCode::IntNeg, &[different]);
        assert_eq!(pass.get_pure_result(&query, &mut ctx), None);
    }

    #[test]
    fn pure_history_retains_argument_boxes_and_observes_forwarding() {
        let mut ctx = OptContext::with_num_inputs(16, 0);
        let mut pass = OptPure::new();
        let a = rooted_resop_operand(Type::Int, 2);
        let b = rooted_resop_operand(Type::Int, 3);
        let op = OpRc::new(Op::new(OpCode::IntAdd, &[a.clone(), b.clone()]));
        op.pos().set(OpRef::int_op(4));
        pass.pure(&op, &op);
        let stored = {
            let state = pass.state.borrow();
            let cache = state.cache.borrow();
            cache.bucket(OpCode::IntAdd).unwrap().lst[0]
                .as_ref()
                .unwrap()
                .0
                .args[0]
                .clone()
        };
        assert!(OpRc::ptr_eq(
            &stored.bound_op().unwrap(),
            &a.bound_op().unwrap(),
        ));
        ctx.make_constant_box(&a, Value::Int(7));
        let c7 = Operand::const_from_value_in(Value::Int(7), &ctx.arena);
        let query = Op::new(OpCode::IntAdd, &[c7, b]);
        assert!(
            pass.get_pure_result(&query, &mut ctx)
                .is_some_and(|r| r.same_box(&Operand::from_bound_op(&op)))
        );
    }

    #[test]
    fn commutative_lookup_resolves_each_stored_argument_once() {
        let arena = CompileArena::new();
        let mut recent = RecentPureOps::new(4);
        let keep_result = OpRc::new(Op::new(
            OpCode::SameAsI,
            &[Operand::const_from_value_in(Value::Int(3), &arena)],
        ));
        keep_result.pos().set(OpRef::int_op(3));
        let operand = Operand::from_bound_op(&keep_result);
        recent.insert(
            PureOpKey {
                opcode: OpCode::IntAdd,
                args: smallvec::smallvec![
                    Operand::const_from_value_in(Value::Int(2), &arena),
                    Operand::const_from_value_in(Value::Int(1), &arena)
                ],
                descr_identity: None,
            },
            operand,
        );
        let resolved = std::cell::Cell::new(0);
        let c1 = Operand::const_from_value_in(Value::Int(1), &arena);
        let c2 = Operand::const_from_value_in(Value::Int(2), &arena);
        let result = recent.lookup2(
            &c1,
            &c2,
            None,
            true,
            |arg| {
                resolved.set(resolved.get() + 1);
                arg.clone()
            },
            |query, stored| query.same_box(stored),
        );
        assert_eq!(
            result.map(|(opcode, r)| (opcode, r.to_opref())),
            Some((OpCode::IntAdd, OpRef::int_op(3)))
        );
        assert_eq!(resolved.get(), 2);
        let _keep_result = keep_result;
    }

    #[test]
    fn pure_keys_keep_unary_and_binary_arguments_inline() {
        let arena = CompileArena::new();
        for arity in [1, 2, 8] {
            let args: Vec<_> = (0..arity)
                .map(|i| Operand::const_from_value_in(Value::Int(i), &arena))
                .collect();
            let op = Op::new(OpCode::CallPureI, &args);
            let key = PureOpKey::from_operand_op(&op);
            assert_eq!(key.args.len(), arity as usize);
            assert_eq!(key.args.spilled(), arity > 2);
            for (i, arg) in key.args.iter().enumerate() {
                assert_eq!(arg.to_opref(), OpRef::const_int(i as i64));
            }
        }
    }

    #[test]
    fn test_pure_op_key_equality() {
        let key1 = PureOpKey {
            opcode: OpCode::IntAdd,
            args: smallvec::smallvec![OpRef::int_op(0), OpRef::int_op(1)],
            descr_identity: None,
        };
        let key2 = PureOpKey {
            opcode: OpCode::IntAdd,
            args: smallvec::smallvec![OpRef::int_op(0), OpRef::int_op(1)],
            descr_identity: None,
        };
        let key3 = PureOpKey {
            opcode: OpCode::IntAdd,
            args: smallvec::smallvec![OpRef::int_op(1), OpRef::int_op(0)],
            descr_identity: None,
        };
        assert_eq!(key1, key2);
        assert_ne!(key1, key3);
    }

    #[test]
    fn test_call_pure_f_n_demoted() {
        // CallPureF / CallF carry RPython `FloatOp.type = 'f'` parity
        // (resoperation.py). CallPureN / CallN are void-result —
        // `AbstractResOp.type = 'v'` (resoperation.py) — and pyre
        // mints them as `OpRef::VoidOp(pos)` whose `ty()` is
        // `Some(Type::Void)`.
        let mut b = crate::history::test_support::TraceBuilder::new();
        let f0 = b.input(Type::Float, 0);
        b.op(OpCode::CallPureF, std::slice::from_ref(&f0));
        b.op(OpCode::CallPureN, &[f0]);
        let (ops, inputs, _arena) = b.build();

        let mut opt = Optimizer::new();
        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &inputs);
        opt.add_pass(Box::new(OptPure::new()));
        let result = opt
            .optimize_with_constants_and_inputs_oprc(
                &ops,
                &mut majit_ir::ConstMap::default(),
                inputs.len(),
            )
            .expect("test: unexpected InvalidLoop");

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].opcode, OpCode::CallF);
        assert_eq!(result[0].pos().get().ty(), Some(Type::Float));
        assert_eq!(result[1].opcode, OpCode::CallN);
        assert_eq!(result[1].pos().get().ty(), Some(Type::Void));
    }

    #[test]
    fn test_mixed_pure_and_non_pure() {
        // Mix of pure and non-pure operations, only duplicated pure ops get CSE'd.
        let (result, _arena) = run_pure(
            2,
            &[
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]), // pure, kept
                op_spec(OpCode::SetfieldGc, &[Arg::In(0), Arg::In(1)]), // not pure, kept
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]), // pure dup, eliminated
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].opcode, OpCode::IntAdd);
        assert_eq!(result[1].opcode, OpCode::SetfieldGc);
    }

    fn rewrite_pass() -> Box<dyn crate::optimizeopt::Optimization> {
        Box::new(crate::optimizeopt::rewrite::OptRewrite::new())
    }

    #[test]
    fn test_call_loopinvariant_cse() {
        // Two identical CALL_LOOPINVARIANT_I calls → second eliminated.
        // The func pointer (arg0) is a known Const; arg1 a regular input.
        let func = Arg::Const(Value::Int(0xCAFE));
        let (result, _arena) = run_pure(
            1,
            &[
                op_spec(OpCode::CallLoopinvariantI, &[func.clone(), Arg::In(0)]),
                op_spec(OpCode::CallLoopinvariantI, &[func, Arg::In(0)]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[rewrite_pass],
            false,
        );

        // Only the first call should remain, demoted to CallI.
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::CallI);
    }

    #[test]
    fn test_call_loopinvariant_different_args() {
        // CALL_LOOPINVARIANT_I with different args → both kept. The func
        // pointer is a plain input here (not a known constant), so OptRewrite
        // only demotes to CallI without loop-invariant CSE.
        let (result, _arena) = run_pure(
            3,
            &[
                op_spec(OpCode::CallLoopinvariantI, &[Arg::In(0), Arg::In(1)]),
                op_spec(OpCode::CallLoopinvariantI, &[Arg::In(0), Arg::In(2)]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[rewrite_pass],
            false,
        );

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].opcode, OpCode::CallI);
        assert_eq!(result[1].opcode, OpCode::CallI);
    }

    #[test]
    fn test_call_loopinvariant_all_types() {
        for (loopinv_op, expected_op) in [
            (OpCode::CallLoopinvariantI, OpCode::CallI),
            (OpCode::CallLoopinvariantR, OpCode::CallR),
            (OpCode::CallLoopinvariantF, OpCode::CallF),
            (OpCode::CallLoopinvariantN, OpCode::CallN),
        ] {
            let (result, _arena) = run_pure(
                1,
                &[op_spec(loopinv_op, &[Arg::In(0)])],
                &mut majit_ir::ConstMap::default(),
                &[rewrite_pass],
                false,
            );

            assert_eq!(result.len(), 1);
            assert_eq!(result[0].opcode, expected_op);
        }
    }

    #[test]
    fn test_call_loopinvariant_no_eviction() {
        // Unlike pure CSE (LRU limit 16), loop-invariant cache has no eviction.
        // Create 20 unique calls, then re-check the first one. Each func
        // pointer is a distinct known Const (required for OptRewrite CSE);
        // they all share one non-const input arg.
        let mut specs = Vec::new();
        for i in 0..20u32 {
            specs.push(op_spec(
                OpCode::CallLoopinvariantI,
                &[Arg::Const(Value::Int((i + 100) as i64)), Arg::In(0)],
            ));
        }
        // Re-insert call #0: same args as specs[0]
        specs.push(op_spec(
            OpCode::CallLoopinvariantI,
            &[Arg::Const(Value::Int(100)), Arg::In(0)],
        ));
        let (result, _arena) = run_pure(
            1,
            &specs,
            &mut majit_ir::ConstMap::default(),
            &[rewrite_pass],
            false,
        );

        // 20 unique calls + the duplicate (#0) should be eliminated → 20 total
        assert_eq!(result.len(), 20);
    }

    #[test]
    fn test_call_loopinvariant_mixed_with_pure() {
        // Loop-invariant and pure CSE should coexist. The loop-invariant call's
        // func pointer is a known Const; its other arg and the pure-op operands
        // are inputs.
        let func = Arg::Const(Value::Int(0xBEEF));
        let (result, _arena) = run_pure(
            3,
            &[
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]), // pure
                op_spec(OpCode::CallLoopinvariantI, &[func.clone(), Arg::In(2)]), // loopinvariant
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]), // pure dup → removed
                op_spec(OpCode::CallLoopinvariantI, &[func, Arg::In(2)]), // loopinv dup → removed
            ],
            &mut majit_ir::ConstMap::default(),
            &[rewrite_pass],
            false,
        );

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].opcode, OpCode::IntAdd);
        assert_eq!(result[1].opcode, OpCode::CallI);
    }

    #[test]
    fn test_constant_fold_int_add() {
        // IntAdd(const(3), const(4)) → eliminated, result = const(7).
        // Finish consumes the result so the fold is observed.
        let (result, _arena) = run_pure(
            0,
            &[
                op_spec(
                    OpCode::IntAdd,
                    &[Arg::Const(Value::Int(3)), Arg::Const(Value::Int(4))],
                ),
                // Use the result in a finish to prevent dead code elimination
                op_spec(OpCode::Finish, &[Arg::Prod(0)]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        // IntAdd should be folded away (only Finish remains)
        assert_eq!(result.len(), 1, "IntAdd(3,4) should be constant-folded");
        assert_eq!(result[0].opcode, OpCode::Finish);
    }

    #[test]
    fn test_constant_fold_int_lt() {
        // IntLt(const(3), const(5)) → const(1) (true)
        let (result, _arena) = run_pure(
            0,
            &[
                op_spec(
                    OpCode::IntLt,
                    &[Arg::Const(Value::Int(3)), Arg::Const(Value::Int(5))],
                ),
                op_spec(OpCode::Finish, &[Arg::Prod(0)]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        assert_eq!(result.len(), 1, "IntLt(3,5) should be constant-folded");
    }

    /// A repeated pure op is removed together with the guard after the copy.
    /// `int_add_ovf` is left once; `call_pure_i` leaves one `guard_no_exception`.
    #[test]
    fn duplicate_pure_op_and_its_following_guard_are_eliminated() {
        for (name, pure_op, guard_op, counted) in [
            (
                "add_ovf",
                OpCode::IntAddOvf,
                OpCode::GuardNoOverflow,
                OpCode::IntAddOvf,
            ),
            (
                "call_pure",
                OpCode::CallPureI,
                OpCode::GuardNoException,
                OpCode::GuardNoException,
            ),
        ] {
            let (result, _arena) = run_pure(
                2,
                &[
                    op_spec(pure_op, &[Arg::In(0), Arg::In(1)]),
                    op_spec(guard_op, &[]),
                    op_spec(pure_op, &[Arg::In(0), Arg::In(1)]),
                    op_spec(guard_op, &[]),
                    op_spec(OpCode::Finish, &[]),
                ],
                &mut majit_ir::ConstMap::default(),
                &[],
                true,
            );
            let count = result.iter().filter(|o| o.opcode == counted).count();
            assert_eq!(count, 1, "{name}");
        }
    }

    #[test]
    fn test_ovf_constant_fold() {
        // INT_ADD_OVF(const(3), const(4)) + GUARD_NO_OVERFLOW → both removed
        let (result, _arena) = run_pure(
            0,
            &[
                op_spec(
                    OpCode::IntAddOvf,
                    &[Arg::Const(Value::Int(3)), Arg::Const(Value::Int(4))],
                ),
                op_spec(OpCode::GuardNoOverflow, &[]),
                op_spec(OpCode::Finish, &[]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            true,
        );

        // Both OVF and guard should be folded away
        let ovf_count = result
            .iter()
            .filter(|o| o.opcode == OpCode::IntAddOvf)
            .count();
        assert_eq!(ovf_count, 0, "OVF(3,4) should be constant-folded");
    }

    /// The all-constant pair that actually overflows. `constant_fold` panics
    /// on `Err(NoConstExecutor)` — upstream's `NotImplementedError` — and the
    /// `all_args_const` pre-check above the call does not filter this case, so
    /// the executor must answer `Ok(None)` here and not fall through to
    /// `Err`. The op and its guard then stay, and the runtime guard fires.
    #[test]
    fn test_ovf_constant_fold_declines_on_real_overflow() {
        let (result, _arena) = run_pure(
            0,
            &[
                op_spec(
                    OpCode::IntAddOvf,
                    &[Arg::Const(Value::Int(i64::MAX)), Arg::Const(Value::Int(1))],
                ),
                op_spec(OpCode::GuardNoOverflow, &[]),
                op_spec(OpCode::Finish, &[]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            true,
        );

        let opcodes: Vec<OpCode> = result.iter().map(|o| o.opcode).collect();
        let ovf_at = opcodes
            .iter()
            .position(|opcode| *opcode == OpCode::IntAddOvf)
            .unwrap_or_else(|| panic!("the OVF op must survive the fold, got {opcodes:?}"));
        assert_eq!(
            opcodes.get(ovf_at + 1),
            Some(&OpCode::GuardNoOverflow),
            "the guard that catches the overflow must still follow it, got {opcodes:?}"
        );
    }

    fn run_immutable_getfield_cse(opcode: OpCode, index: u32, field_type: Type) -> Vec<Op> {
        let flag = match field_type {
            Type::Int => majit_ir::ArrayFlag::Signed,
            Type::Float => majit_ir::ArrayFlag::Float,
            Type::Ref => majit_ir::ArrayFlag::Unsigned,
            _ => unreachable!("getfield CSE test requires a typed field"),
        };
        let group = majit_ir::descr::make_simple_descr_group_keyed(
            index,
            16,
            1,
            majit_ir::descr::path_hash(&format!(
                "majit_metainterp::optimizeopt::pure::tests::run_immutable_getfield_cse::CseField{index}"
            )),
            0,
            true,
            &[majit_ir::descr::SimpleFieldDescrSpec {
                is_class_word: Some(false),
                index,
                field_key: format!("CseField{index}"),
                name: format!("CseField{index}"),
                offset: 0,
                field_size: 8,
                field_type,
                is_immutable: true,
                is_quasi_immutable: false,
                flag,
                virtualizable: false,
                index_in_parent: 0,
                load_is_acquire: false,
                store_is_release: false,
            }],
        );
        let descr = group.field_descrs[0].clone() as majit_ir::DescrRef;
        let base = crate::history::test_support::rooted_inputarg_operand(Type::Ref, 100);
        let mut ops = vec![
            Op::with_descr(opcode, std::slice::from_ref(&base), descr.clone()),
            Op::with_descr(opcode, &[base], descr),
            Op::new(OpCode::Jump, &[]),
        ];
        assign_positions(&mut ops);
        let mut opt = Optimizer::new();
        opt.add_pass(Box::new(crate::optimizeopt::heap::OptHeap::new()));
        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &vec![Type::Ref; 1024]);
        let (ops, snapshots) = super::super::seed_empty_guard_snapshots(&ops);
        opt.snapshot_boxes = snapshots;
        opt.optimize_with_constants_and_inputs(&ops, &mut majit_ir::ConstMap::default(), 1024)
    }

    #[test]
    fn test_immutable_getfield_gc_i_cse_uses_heap_cache() {
        let result = run_immutable_getfield_cse(OpCode::GetfieldGcI, 1, Type::Int);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].opcode, OpCode::GetfieldGcI);
        assert_eq!(result[1].opcode, OpCode::Jump);
    }

    #[test]
    fn test_immutable_getfield_gc_f_cse_uses_heap_cache() {
        let result = run_immutable_getfield_cse(OpCode::GetfieldGcF, 2, Type::Float);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].opcode, OpCode::GetfieldGcF);
        assert_eq!(result[1].opcode, OpCode::Jump);
    }

    #[test]
    fn test_immutable_getfield_gc_r_cse_uses_heap_cache() {
        let result = run_immutable_getfield_cse(OpCode::GetfieldGcR, 3, Type::Ref);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].opcode, OpCode::GetfieldGcR);
        assert_eq!(result[1].opcode, OpCode::Jump);
    }

    #[test]
    #[should_panic(expected = "must be a gcref")]
    fn test_constant_fold_getfield_gc_does_not_treat_int_constant_as_gc_pointer() {
        // Upstream `optimizer.py protect_speculative_operation`
        // derefs `op.getarg(0)` via `getref_base()` — only `ConstPtr`
        // supports that. RPython's type system makes a `GETFIELD_GC_I`
        // with `ConstInt` arg0 unconstructible. Pyre's
        // strict-orthodoxy port panics on the variant mismatch instead
        // of returning `None`; this test pins that behavior.
        let descr = make_field_descr_full(4, 0, 8, Type::Int, true);
        let mut ctx = OptContext::with_num_inputs(4, 0);
        let arg_box = rooted_resop_operand(Type::Int, 10);
        ctx.make_constant_box(&arg_box, Value::Int(2));
        let op = Op::with_descr(OpCode::GetfieldGcI, std::slice::from_ref(&arg_box), descr);
        op.pos().set(OpRef::int_op(0));

        // Resolve forwarded args (mirrors propagate_from_pass_range) so the op
        // carries the canonical const box the pass reads via get_constant_box.
        let resolved = ctx
            .resolve_operand_operand_opt(op.arg_ref(0))
            .expect("constant arg resolves");
        op.setarg(0, resolved);

        let _ = ctx.constant_fold(&op);
    }

    /// `pure.py` / `history.py AbstractValue.same_box` semantics for
    /// constant args. `history.py AbstractValue.same_constant` —
    /// `same_box(a, b) == same_constant(a, b)` for Const subclasses, so
    /// cache hits are value-equality. With inline `ConstInt.value`, two
    /// `make_constant_int(5)` calls return the same `OpRef::ConstInt(5)`
    /// and the cache hit is by OpRef equality (which is now value
    /// equality).
    #[test]
    fn lookup_pure_matches_same_value_constants_across_slots() {
        let mut pass = OptPure::new();
        let mut ctx = OptContext::new(0);

        let c5_a = ctx.make_constant_int(5);
        let c5_b = ctx.make_constant_int(5);
        assert_eq!(
            c5_a, c5_b,
            "two ConstInt(5) boxes are same_constant-equal (history.py AbstractValue.same_constant)"
        );
        assert_eq!(c5_a.inline_const_to_value(), c5_b.inline_const_to_value());

        // Cache `IntAdd(c5_a, x)` and look up `IntAdd(c5_b, x)`. `x` is the
        // bound ResOp box; the constants are Const operands.
        let x_box = rooted_resop_operand(Type::Int, 7);
        let x8_box = rooted_resop_operand(Type::Int, 8);
        let c5 = Operand::const_from_value_in(Value::Int(5), &ctx.arena);
        let result42 = rooted_resop_operand(Type::Int, 42);
        pass.pure_from_args2(OpCode::IntAdd, &c5, &x_box, &result42, &mut ctx);

        let q = Op::new(
            OpCode::IntAdd,
            &[
                Operand::const_from_value_in(Value::Int(5), &ctx.arena),
                x_box.clone(),
            ],
        );
        q.pos().set(OpRef::int_op(99));
        assert!(
            pass.get_pure_result(&q, &mut ctx)
                .is_some_and(|r| r.same_box(&result42)),
            "lookup_pure must use same_box for constant args (history.py AbstractValue.same_box)"
        );

        // A non-constant slot mismatch must still miss.
        let q_miss = Op::new(
            OpCode::IntAdd,
            &[
                Operand::const_from_value_in(Value::Int(5), &ctx.arena),
                x8_box.clone(),
            ],
        );
        q_miss.pos().set(OpRef::int_op(100));
        assert_eq!(pass.get_pure_result(&q_miss, &mut ctx), None);
    }

    /// pure.py applies get_box_replacement to the lookup-side op args
    /// before comparing them with stored pure op args.
    #[test]
    fn lookup_pure_replaces_query_args_before_matching() {
        let mut pass = OptPure::new();
        let mut ctx = OptContext::new(0);

        let b_query = rooted_resop_operand(Type::Int, 7);
        let b_canonical = rooted_resop_operand(Type::Int, 8);
        ctx.make_equal_to(&b_query.clone(), &b_canonical.clone());
        let b_other = rooted_resop_operand(Type::Int, 9);

        let result_box = rooted_resop_operand(Type::Int, 42);
        pass.pure_from_args2(
            OpCode::IntAdd,
            &b_canonical,
            &b_other,
            &result_box,
            &mut ctx,
        );

        // Query op carries the bound boxes (b_query forwards to
        // b_canonical via make_equal_to).
        let q = Op::new(OpCode::IntAdd, &[b_query.clone(), b_other.clone()]);
        q.pos().set(OpRef::int_op(99));
        assert!(
            pass.get_pure_result(&q, &mut ctx)
                .is_some_and(|r| r.same_box(&result_box)),
            "lookup_pure must apply get_box_replacement to query args"
        );
    }

    #[test]
    fn test_pure_and_pure_from_args() {
        let mut pass = OptPure::new();

        let mut ctx = OptContext::new(0);
        // Bind the operand boxes so same_box resolves the
        // looked-up op's args to the same boxes the cache recorded.
        let b10 = rooted_resop_operand(Type::Int, 10);
        let b20 = rooted_resop_operand(Type::Int, 20);
        let b30 = rooted_resop_operand(Type::Int, 30);
        let b40 = rooted_resop_operand(Type::Int, 40);

        // Manually record a pure operation via the API
        let op = OpRc::new(Op::new(OpCode::IntAdd, &[b10.clone(), b20.clone()]));
        op.pos().set(OpRef::int_op(0));
        pass.pure(&op, &op);

        // Should find it via get_pure_result
        let lookup_op = Op::new(OpCode::IntAdd, &[b10.clone(), b20.clone()]);
        assert!(pass.get_pure_result(&lookup_op, &mut ctx).is_some());

        // pure_from_args
        let b5 = rooted_resop_operand(Type::Int, 5);
        pass.pure_from_args(OpCode::IntMul, &[b30.clone(), b40.clone()], &b5, &mut ctx);
        let lookup_mul = Op::new(OpCode::IntMul, &[b30.clone(), b40.clone()]);
        lookup_mul.pos().set(OpRef::int_op(99));
        assert!(pass.get_pure_result(&lookup_mul, &mut ctx).is_some());
    }

    #[test]
    fn test_extra_call_pure() {
        let mut pass = OptPure::new();

        // Inject extra_call_pure from a previous loop iteration
        let arg0 = rooted_resop_operand(Type::Int, 100);
        let arg1 = rooted_resop_operand(Type::Int, 101);
        let expected_result = rooted_resop_operand(Type::Int, 50);
        let args = vec![arg0, arg1];
        pass.set_extra_call_pure(vec![(args.clone(), expected_result.clone())]);

        // extra_call_pure entries are searched via optimize_call_pure_old
        // in the CALL_PURE handler (pure.py), not via
        // lookup_known_result (which only searches known_result_call_pure).
        let key = super::PureOpKey {
            opcode: OpCode::CallPureI,
            args: smallvec::SmallVec::from_vec(args),
            descr_identity: None,
        };
        // Verify entries exist in extra_call_pure
        {
            let state = pass.state.borrow();
            assert_eq!(state.extra_call_pure.len(), 1);
            match &state.extra_call_pure[0] {
                super::ExtraCallPureEntry::Direct { key: k, result } => {
                    assert_eq!(k, &key);
                    assert!(result.same_box(&expected_result));
                }
                _ => panic!("expected Direct entry"),
            }
        }
    }

    #[test]
    fn test_known_result_call_pure_lookup() {
        let pass = OptPure::new();
        let ctx = OptContext::with_num_inputs(4, 0);
        // Bind the matched call args so same_box resolves them.
        let b100 = rooted_resop_operand(Type::Int, 100);
        let b101 = rooted_resop_operand(Type::Int, 101);
        let b999 = rooted_resop_operand(Type::Int, 999);
        let result50 = rooted_resop_operand(Type::Int, 50);

        // pure.py: self.known_result_call_pure.append(op)
        pass.state
            .borrow_mut()
            .known_result_call_pure
            .push(super::KnownResultEntry {
                descr_identity: None,
                args: vec![b100.clone(), b101.clone()],
                result: result50.clone(),
            });

        // CALL_PURE lookup: start_index=0, descr matches (both None), args match
        let op = Op::new(OpCode::CallPureI, &[b100.clone(), b101.clone()]);
        assert!(
            pass.lookup_known_result(&op, 0, &ctx)
                .is_some_and(|r| r.same_box(&result50))
        );

        // COND_CALL_VALUE lookup: start_index=1, skip arg(0)
        let cond_op = Op::new(
            OpCode::CondCallValueI,
            &[b999.clone(), b100.clone(), b101.clone()],
        );
        assert!(
            pass.lookup_known_result(&cond_op, 1, &ctx)
                .is_some_and(|r| r.same_box(&result50))
        );

        // Args mismatch → None
        let bad_args = Op::new(OpCode::CallPureI, &[b100.clone(), b999.clone()]);
        assert_eq!(pass.lookup_known_result(&bad_args, 0, &ctx), None);
    }

    #[test]
    fn test_imported_short_pure_is_not_a_produce_side_table() {
        // pure.py produce_potential_short_preamble_ops walks
        // `_newoperations` only. An imported PreambleOp seeds RecentPureOps
        // (shortpreamble.py opt.pure) and is not re-exported as a short box
        // unless this compilation emits it again.
        let pass = OptPure::new();
        let mut ctx = OptContext::with_num_inputs(6, 0);
        let const_box = Operand::const_from_value_in(Value::Int(7), &ctx.arena);
        ctx.seed_constant(&const_box.clone(), majit_ir::Value::Int(7));
        let box0 = rooted_resop_operand(Type::Int, 0);
        let result = rooted_resop_operand(Type::Int, 2);
        let imported = crate::optimizeopt::ImportedShortPureOp::new(
            OpCode::IntAdd,
            None,
            vec![box0.clone(), const_box],
            result.clone(),
            result,
            false,
            None,
        );
        ctx.imported_short_pure_ops.push(imported);

        pass.setup();
        pass.install_preamble_pure_ops(&mut ctx);

        let b0 = box0;
        let b1 = rooted_resop_operand(Type::Int, 1);
        let mut sb = crate::optimizeopt::shortpreamble::ShortBoxes::with_label_args(&[
            b0.clone(),
            b1.clone(),
        ]);
        for arg in [b0, b1] {
            sb.add_short_input_arg(&mut ctx, arg);
        }
        pass.produce_potential_short_preamble_ops(&mut sb, &mut ctx);
        let collected = sb.produced_ops(&mut ctx);
        let pure: Vec<_> = collected
            .iter()
            .filter(|(_, p)| {
                matches!(
                    p.kind,
                    crate::optimizeopt::shortpreamble::PreambleOpKind::Pure
                )
            })
            .collect();
        assert!(pure.is_empty());
    }

    #[test]
    fn imported_short_pure_getfields_with_shared_layout_are_not_eq() {
        // `ImportedShortPureOp` compares descrs by `Descr::index()`. A
        // layout hash would collapse two getfields of different STRUCTs
        // that share `(offset, size, Ref)`.
        let mut gc = majit_ir::descr::GcCache::new();
        let descr_a = gc.get_field_descr(
            majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash("PureA")),
            "f",
            Some("PureA.f"),
            24,
            8,
            Type::Ref,
            false,
            false,
            majit_ir::descr::ArrayFlag::Pointer,
            u32::MAX,
            false,
            Some(0),
            false,
            false,
        );
        let descr_b = gc.get_field_descr(
            majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash("PureB")),
            "f",
            Some("PureB.f"),
            24,
            8,
            Type::Ref,
            false,
            false,
            majit_ir::descr::ArrayFlag::Pointer,
            u32::MAX,
            false,
            Some(0),
            false,
            false,
        );
        assert_ne!(descr_a.index(), descr_b.index());
        let box0 = rooted_resop_operand(Type::Ref, 0);
        let result = rooted_resop_operand(Type::Ref, 1);
        let a = crate::optimizeopt::ImportedShortPureOp::new(
            OpCode::GetfieldGcR,
            Some(descr_a as majit_ir::DescrRef),
            vec![box0.clone()],
            result.clone(),
            result.clone(),
            false,
            None,
        );
        let b = crate::optimizeopt::ImportedShortPureOp::new(
            OpCode::GetfieldGcR,
            Some(descr_b as majit_ir::DescrRef),
            vec![box0],
            result.clone(),
            result,
            false,
            None,
        );
        assert_ne!(a, b);
    }

    #[test]
    fn imported_preamble_pure_is_found_through_the_recent_ops_ring() {
        // shortpreamble.py opt.pure(opnum, PreambleOp) writes the same
        // RecentPureOps ring body CSE reads. A later IntAdd with those
        // args must force the preamble slot rather than miss it.
        let pass = OptPure::new();
        let mut ctx = OptContext::with_num_inputs(6, 0);
        let const_box = Operand::const_from_value_in(Value::Int(7), &ctx.arena);
        ctx.seed_constant(&const_box.clone(), majit_ir::Value::Int(7));
        let arg0 = rooted_resop_operand(Type::Int, 0);
        let result = rooted_resop_operand(Type::Int, 2);
        let imported = crate::optimizeopt::ImportedShortPureOp::new(
            OpCode::IntAdd,
            None,
            vec![arg0.clone(), const_box.clone()],
            result.clone(),
            result,
            false,
            None,
        );
        ctx.imported_short_pure_ops.push(imported);
        pass.setup();
        pass.install_preamble_pure_ops(&mut ctx);
        let query = Op::new(OpCode::IntAdd, &[arg0, const_box]);
        assert!(
            pass.recent_ops_has_preamble(&query, &ctx),
            "imported IntAdd must land in RecentPureOps"
        );
    }

    #[test]
    fn test_imported_short_call_pure_result_replays_into_pure_cache() {
        let pass = OptPure::new();
        let mut ctx = OptContext::with_num_inputs(8, 0);
        // Bind the non-const call arg so same_box resolves the
        // dispatched op's arg to the same box the imported op recorded.
        let arg0 = rooted_resop_operand(Type::Int, 0);
        let const_box = Operand::const_from_value_in(Value::Int(0x1234), &ctx.arena);
        let call_descr = majit_ir::descr::make_call_descr_full(
            77,
            vec![majit_ir::Type::Int, majit_ir::Type::Int],
            majit_ir::Type::Int,
            true,
            8,
            majit_ir::EffectInfo::new(
                majit_ir::ExtraEffect::ElidableCannotRaise,
                majit_ir::OopSpecIndex::None,
            ),
        );
        let imported_result = rooted_resop_operand(Type::Int, 1);
        let mut imported = crate::optimizeopt::ImportedShortPureOp::new(
            OpCode::CallPureI,
            Some(call_descr.clone()),
            vec![const_box, arg0.clone()],
            imported_result.clone(),
            imported_result.clone(),
            false,
            None,
        );
        let src1 = initialize_imported_short_pure_builder(
            &mut ctx,
            (*imported.pop.preamble_op).clone(),
            Some(1),
        );
        // Production threads the builder's replay Rc into the pop
        // (produce_pure); mirror it so use_box sees one object. The
        // builder keys by the entry res box (`from_bound_op` of the preamble op).
        if let Some(p) = ctx
            .imported_short_preamble_builder
            .as_ref()
            .and_then(|b| b.produced_short_op(&src1))
        {
            imported.pop.preamble_op = p.preamble_op;
        }
        ctx.imported_short_pure_ops.push(imported);

        pass.setup();
        pass.install_preamble_pure_ops(&mut ctx);

        let c1234 = Operand::const_from_value_in(Value::Int(0x1234), &ctx.arena);
        let op = Op::new(OpCode::CallPureI, &[c1234, arg0.clone()]);
        op.pos().set(OpRef::int_op(2));
        op.setdescr(call_descr);
        let op_rc = OpRc::new(op.clone());
        let result = pass.propagate_forward(&op, &op_rc, &mut None, &mut ctx);
        assert!(matches!(result, OptimizationResult::Remove));
        assert!(
            Operand::from_bound_op(&op_rc)
                .get_box_replacement(false)
                .same_box(&imported_result)
        );
    }

    #[test]
    fn test_short_preamble_collects_pure_op_candidate() {
        let pass = OptPure::new();
        let mut ctx = OptContext::with_num_inputs(4, 0);
        pass.setup();

        let a0 = rooted_resop_operand(Type::Int, 0);
        let a1 = rooted_resop_operand(Type::Int, 1);
        let op = Op::new(OpCode::IntAdd, &[a0.clone(), a1.clone()]);
        op.pos().set(OpRef::int_op(2));
        let result = pass.propagate_forward(&op, &OpRc::new(op.clone()), &mut None, &mut ctx);
        assert!(matches!(result, OptimizationResult::PassOn));

        // Only `_newoperations` (pure.py:317) makes the producer a candidate.
        let op_rc = OpRc::new(op.clone());
        ctx.push_new_operation(op_rc.clone());
        pass.propagate_postprocess(&op, &op_rc, &mut ctx);

        // The address of a movable object is no candidate, although its
        // argument is available.
        let a3 = rooted_resop_operand(Type::Ref, 3);
        let cast = Op::new(OpCode::CastPtrToInt, &[a3.clone()]);
        cast.pos().set(OpRef::int_op(4));
        ctx.push_new_operation(OpRc::new(cast));

        let a2 = Operand::from_bound_op(&op_rc);
        let mut sb = crate::optimizeopt::shortpreamble::ShortBoxes::with_label_args(&[
            a0.clone(),
            a1.clone(),
            a2,
            a3.clone(),
        ]);
        // Seed the renamed ShortInputargs for the op's deps (0, 1, 3); the op
        // result (pos 2) is not a ShortInputArg.
        for arg in [a0, a1, a3] {
            sb.add_short_input_arg(&mut ctx, arg);
        }
        pass.produce_potential_short_preamble_ops(&mut sb, &mut ctx);
        let collected = sb.produced_ops(&mut ctx);
        let pure: Vec<_> = collected
            .iter()
            .filter(|(_, p)| {
                matches!(
                    p.kind,
                    crate::optimizeopt::shortpreamble::PreambleOpKind::Pure
                )
            })
            .collect();
        assert_eq!(pure.len(), 1);
        assert_eq!(pure[0].1.preamble_op.opcode, OpCode::IntAdd);
    }

    #[test]
    fn test_short_preamble_collects_non_raising_call_pure_candidate() {
        let pass = OptPure::new();
        let mut ctx = OptContext::with_num_inputs(6, 0);
        pass.setup();

        let a100 = rooted_resop_operand(Type::Int, 100);
        let a0 = rooted_resop_operand(Type::Int, 0);
        let a1 = rooted_resop_operand(Type::Int, 1);
        let op = Op::new(OpCode::CallPureI, &[a100.clone(), a0.clone(), a1.clone()]);
        op.pos().set(OpRef::int_op(2));
        op.setdescr(majit_ir::descr::make_call_descr(
            vec![
                majit_ir::Type::Int,
                majit_ir::Type::Int,
                majit_ir::Type::Int,
            ],
            majit_ir::Type::Int,
            majit_ir::EffectInfo::new(
                majit_ir::ExtraEffect::ElidableCannotRaise,
                majit_ir::OopSpecIndex::None,
            ),
        ));
        let result = pass.propagate_forward(&op, &OpRc::new(op.clone()), &mut None, &mut ctx);
        // The demote routes the CALL through the remaining passes (Replace),
        // mirroring RPython's `self.emit(newop)`, so OptHeap still processes it.
        let emitted = match result {
            OptimizationResult::Replace(emitted) => {
                assert_eq!(emitted.opcode, OpCode::CallI);
                emitted
            }
            other => panic!("expected demoted call routed via Replace, got {other:?}"),
        };
        // pure.py reads the demoted CALL out of `_newoperations`
        // at `call_pure_positions`.
        let emitted_rc = OpRc::new(emitted.clone());
        ctx.push_new_operation(emitted_rc.clone());
        pass.propagate_postprocess(&emitted, &emitted_rc, &mut ctx);

        // Deps are the call args (100, 0, 1); the call result (pos 2) is not a
        // label arg.
        let mut sb = crate::optimizeopt::shortpreamble::ShortBoxes::with_label_args(&[
            a0.clone(),
            a1.clone(),
            a100.clone(),
        ]);
        for arg in [a0, a1, a100] {
            sb.add_short_input_arg(&mut ctx, arg);
        }
        pass.produce_potential_short_preamble_ops(&mut sb, &mut ctx);
        let collected = sb.produced_ops(&mut ctx);
        let pure: Vec<_> = collected
            .iter()
            .filter(|(_, p)| {
                matches!(
                    p.kind,
                    crate::optimizeopt::shortpreamble::PreambleOpKind::Pure
                )
            })
            .collect();
        assert_eq!(pure.len(), 1);
        assert_eq!(pure[0].1.preamble_op.opcode, OpCode::CallPureI);
    }

    #[test]
    fn test_short_preamble_collects_loopinvariant_candidate() {
        let rewrite = crate::optimizeopt::rewrite::OptRewrite::new();
        let pass = OptPure::new();
        let mut ctx = OptContext::with_num_inputs(6, 0);
        // func pointer arg must be a known constant for OptRewrite tracking
        let func_box = rooted_resop_operand(Type::Int, 100);
        ctx.seed_constant(&func_box.clone(), majit_ir::Value::Int(0xCAFE));
        rewrite.setup();
        pass.setup();

        let a0 = rooted_resop_operand(Type::Int, 0);
        let op = Op::new(OpCode::CallLoopinvariantI, &[func_box.clone(), a0.clone()]);
        op.pos().set(OpRef::int_op(2));
        op.setdescr(majit_ir::descr::make_call_descr(
            vec![majit_ir::Type::Int, majit_ir::Type::Int],
            majit_ir::Type::Int,
            majit_ir::EffectInfo::new(
                majit_ir::ExtraEffect::ElidableCannotRaise,
                majit_ir::OopSpecIndex::None,
            ),
        ));
        // optimizer.py:651-652 setarg loop parity: canonicalize args the way
        // propagate_from_pass_range does before propagate_forward.
        for i in 0..op.num_args() {
            op.setarg(
                i,
                ctx.resolve_operand_operand_opt(op.arg_ref(i))
                    .unwrap_or_else(|| op.arg_ref(i).clone()),
            );
        }
        // OptRewrite demotes CallLoopinvariantI → CallI
        let rewrite_result =
            rewrite.propagate_forward(&op, &OpRc::new(op.clone()), &mut None, &mut ctx);
        let demoted = match rewrite_result {
            OptimizationResult::Emit(emitted) => emitted,
            other => panic!("expected OptRewrite to emit demoted call, got {other:?}"),
        };
        assert_eq!(demoted.opcode, OpCode::CallI);
        // The driver runs OptRewrite's postprocess on the emitted call.
        let demoted_rc = OpRc::new(demoted.clone());
        rewrite.propagate_postprocess(&demoted, &demoted_rc, &mut ctx);
        // OptPure sees the demoted CallI
        let result = pass.propagate_forward(&demoted, &demoted_rc, &mut None, &mut ctx);
        assert!(matches!(result, OptimizationResult::PassOn), "{result:?}");

        // OptRewrite tracks loopinvariant for short preamble collection.
        let a2 = Operand::from_bound_op(&demoted_rc);
        let mut sb = crate::optimizeopt::shortpreamble::ShortBoxes::with_label_args(&[
            a0.clone(),
            a2,
            func_box.clone(),
        ]);
        // The func arg 100 is a known constant (produce_arg returns it
        // unrenamed); only the real input 0 gets a renamed ShortInputArg.
        sb.note_known_constant(OpRef::int_op(100));
        sb.add_short_input_arg(&mut ctx, a0);
        rewrite.produce_potential_short_preamble_ops(&mut sb, &mut ctx);
        let collected = sb.produced_ops(&mut ctx);
        let loopinv: Vec<_> = collected
            .iter()
            .filter(|(_, p)| {
                matches!(
                    p.kind,
                    crate::optimizeopt::shortpreamble::PreambleOpKind::LoopInvariant
                )
            })
            .collect();
        assert_eq!(loopinv.len(), 1);
        assert_eq!(loopinv[0].1.preamble_op.opcode, OpCode::CallLoopinvariantI);
    }

    #[test]
    fn test_lookup1_lookup2() {
        let mut pass = OptPure::new();
        let mut ctx = OptContext::with_num_inputs(64, 0);

        // Record via pure_from_args
        let a10 = rooted_resop_operand(Type::Int, 10);
        let a20 = rooted_resop_operand(Type::Int, 20);
        let a30 = rooted_resop_operand(Type::Int, 30);
        pass.pure_from_args(OpCode::IntAdd, &[a10.clone(), a20.clone()], &a30, &mut ctx);

        // lookup2 should find it
        assert!(
            pass.lookup2(OpCode::IntAdd, &a10, &a20, None, false, &ctx)
                .is_some()
        );
        // lookup2 with commutative should find swapped
        assert!(
            pass.lookup2(OpCode::IntAdd, &a20, &a10, None, true, &ctx)
                .is_some()
        );
        // Non-commutative swapped should NOT find it
        assert!(
            pass.lookup2(OpCode::IntAdd, &a20, &a10, None, false, &ctx)
                .is_none()
        );

        // lookup1 for a unary op
        let a10b = a10.clone();
        let a40 = rooted_resop_operand(Type::Int, 40);
        let a99 = rooted_resop_operand(Type::Int, 99);
        pass.pure_from_args(OpCode::IntNeg, &[a10b.clone()], &a40, &mut ctx);
        assert!(pass.lookup1(OpCode::IntNeg, &a10b, None, &ctx).is_some());
        assert!(pass.lookup1(OpCode::IntNeg, &a99, None, &ctx).is_none());
    }

    #[test]
    fn test_cond_call_value_cse() {
        // COND_CALL_VALUE_I(cond, func, arg) → CSE using args[1..]
        // A second COND_CALL_VALUE_I with same func+arg should reuse result.
        // The two conds differ (inputs 0/1); func and arg are shared inputs.
        let (result, _arena) = run_pure(
            4,
            &[
                op_spec(
                    OpCode::CondCallValueI,
                    &[Arg::In(0), Arg::In(2), Arg::In(3)],
                ),
                op_spec(
                    OpCode::CondCallValueI,
                    &[Arg::In(1), Arg::In(2), Arg::In(3)],
                ),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            false,
        );

        // First COND_CALL_VALUE emitted, second removed by CSE
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].opcode, OpCode::CondCallValueI);
    }

    #[test]
    fn test_cond_call_value_uses_call_pure_results_starting_at_arg1() {
        // cond is a header input; func and arg are Const literals.
        let mut opt = Optimizer::new();
        let (ops, inputs) = build_trace(
            1,
            &[op_spec(
                OpCode::CondCallValueI,
                &[
                    Arg::In(0),
                    Arg::Const(Value::Int(0xCAFE)),
                    Arg::Const(Value::Int(7)),
                ],
            )],
            &opt.arena,
        );
        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &inputs);
        opt.record_call_pure_result(vec![Value::Int(0xCAFE), Value::Int(7)], Value::Int(42));
        opt.add_pass(Box::new(OptPure::new()));

        let mut constants: majit_ir::ConstMap<majit_ir::Value> = majit_ir::ConstMap::default();
        let result = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut constants, inputs.len())
            .expect("test: unexpected InvalidLoop");

        assert!(result.is_empty());
        assert_eq!(
            ops[0].forwarded().borrow().const_value(),
            Some(majit_ir::Value::Int(42))
        );
    }

    /// REF analog of `test_cond_call_value_uses_call_pure_results_*` /
    /// the Int `test_call_pure_results`: a `CALL_PURE_R` whose all-const
    /// args (funcptr + Ref) hit a seeded `call_pure_results` entry must
    /// be removed by OptPure and its result made a Ref constant.
    ///
    /// pure.py `optimize_CALL_PURE_R` → start_index=0 (the
    /// funcptr is part of the lookup key).  `_can_optimize_call_pure`
    /// (optimizer.py) reads `get_constant_box(arg)` per arg →
    /// `Value::Ref(ConstPtr)` for the Ref arg — value equality, so the
    /// 2nd identical call collapses to the 1st's stored result.
    ///
    /// resoperation.py `RefOp.type = 'r'`: the folded constant must
    /// be `Value::Ref` (history.py ConstPtr), NOT `Value::Int`
    /// (history.py ConstInt) of the same numeric value.
    #[test]
    fn test_call_pure_r_results_folds_second_identical_call() {
        let result_ptr = GcRef(0xDEAD_BEEF);

        // op0's all-const args (funcptr 0xCAFE + Ref GcRef(0x4242)) hit the
        // seeded cache and fold to a Ref constant. A second residual CallPureR
        // (distinct key, no cache hit) consumes op0's result via a bound
        // `from_bound_op` reference (Prod(0)), so the fold is observed where it
        // matters in production: the folded Ref reaches its consumer as an
        // inline `ConstPtr` operand (later rewritten to `LoadFromGcTable` by the
        // GC rewrite). compilation-panic: a Ref constant is NEVER exported as a raw `GcRef`
        // into the backend constant pool — that pool has no GC root walker, so
        // refs live only in the GC-traced gc_table. (The Int analog DOES export
        // to the pool; ints carry no GC concern.)
        let mut opt = Optimizer::new();
        let (ops, inputs) = build_trace(
            0,
            &[
                op_spec(
                    OpCode::CallPureR,
                    &[
                        Arg::Const(Value::Int(0xCAFE)),
                        Arg::Const(Value::Ref(GcRef(0x4242))),
                    ],
                ),
                // arg(1) binds op0's result box (Prod(0) → RefOp(0)); after the
                // fold it resolves to the inline ConstPtr of the cached result.
                op_spec(
                    OpCode::CallPureR,
                    &[Arg::Const(Value::Int(0xF00D)), Arg::Prod(0)],
                ),
            ],
            &opt.arena,
        );
        // `build_trace` types op.pos via result_type() → CallPureR gives a
        // Ref-typed position OpRef.
        assert_eq!(
            ops[0].pos().get().ty(),
            Some(Type::Ref),
            "CallPureR position must be Ref-typed (resoperation.py:638)"
        );

        opt.trace_inputargs = trace_inputargs_from_ops(&ops, &inputs);
        // Seed the cross-call result keyed on [funcptr, ref_arg] (Ref
        // value), as record_result_of_call_pure does at trace time.
        opt.record_call_pure_result(
            vec![Value::Int(0xCAFE), Value::Ref(GcRef(0x4242))],
            Value::Ref(result_ptr),
        );
        opt.add_pass(Box::new(OptPure::new()));

        let mut constants: majit_ir::ConstMap<majit_ir::Value> = majit_ir::ConstMap::default();
        let result = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut constants, inputs.len())
            .expect("test: unexpected InvalidLoop");

        // op0 collapses to the cached constant (removed); op1 is the residual
        // call that consumes it.
        assert_eq!(
            result.len(),
            1,
            "op0 folds via call_pure_results; op1 residual remains; got {result:?}"
        );
        // A pure call with no cache hit lowers to a residual `CallR`.
        let consumer = &result[0];
        assert_eq!(consumer.opcode, OpCode::CallR);
        // The folded constant reaches the consumer as ConstPtr(result_ptr)
        // (history.py), NOT a ConstInt of the same numeric value
        // (resoperation.py `RefOp.type = 'r'`).
        assert_eq!(
            consumer.arg_ref(1).to_opref(),
            OpRef::const_ptr(result_ptr),
            "CallPureR fold must yield ConstPtr(result_ptr), got {:?}",
            consumer.arg_ref(1).to_opref()
        );
        assert!(
            !matches!(consumer.arg_ref(1).to_opref(), OpRef::ConstInt(_)),
            "folded CallPureR constant aliased to ConstInt — ConstPtr/ConstInt distinction lost"
        );
        // compilation-panic: no raw GcRef is exported into the backend constant pool.
        assert!(
            constants.values().all(|v| !matches!(v, Value::Ref(_))),
            "backend constant pool must not retain a raw GcRef (use the gc_table); got {constants:?}"
        );
    }

    #[test]
    fn guard_no_exception_preserved_after_folded_or_csed_pure_op() {
        // CALL_N -> INT_ADD(1, 2) (constant-folded) -> GUARD_NO_EXCEPTION:
        // pure.py `optimize_default` never sets `last_emitted_operation = REMOVED`.
        let (result, _arena) = run_pure(
            0,
            &[
                op_spec(OpCode::CallN, &[]),
                op_spec(
                    OpCode::IntAdd,
                    &[Arg::Const(Value::Int(1)), Arg::Const(Value::Int(2))],
                ),
                op_spec(OpCode::GuardNoException, &[]),
                op_spec(OpCode::Finish, &[]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            true,
        );
        assert!(
            result.iter().any(|o| o.opcode == OpCode::GuardNoException),
            "GUARD_NO_EXCEPTION after constant-folded pure op must stay; got {result:?}"
        );

        // CALL_N -> INT_ADD(i0, i1) -> INT_ADD(i0, i1) (CSE'd) -> GUARD_NO_EXCEPTION:
        let (result, _arena) = run_pure(
            2,
            &[
                op_spec(OpCode::CallN, &[]),
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]),
                op_spec(OpCode::IntAdd, &[Arg::In(0), Arg::In(1)]),
                op_spec(OpCode::GuardNoException, &[]),
                op_spec(OpCode::Finish, &[]),
            ],
            &mut majit_ir::ConstMap::default(),
            &[],
            true,
        );
        assert_eq!(
            result.iter().filter(|o| o.opcode == OpCode::IntAdd).count(),
            1
        );
        assert!(
            result.iter().any(|o| o.opcode == OpCode::GuardNoException),
            "GUARD_NO_EXCEPTION after CSE'd pure op must stay; got {result:?}"
        );
    }

    #[test]
    fn guard_no_exception_still_removed_when_record_known_result_intervenes() {
        // CALL_PURE_I (folded via call_pure_results) -> RECORD_KNOWN_RESULT -> GUARD_NO_EXCEPTION:
        // RECORD_KNOWN_RESULT does not emit, so `last_emitted_was_removed` stays true.
        let mut opt = crate::optimizeopt::optimizer::Optimizer::new();
        let fn1 = Operand::const_in(majit_ir::Const::Int(0x1000), &opt.arena);
        let arg7 = Operand::const_in(majit_ir::Const::Int(7), &opt.arena);
        let fn2 = Operand::const_in(majit_ir::Const::Int(0x2000), &opt.arena);
        let i0_ia = majit_ir::InputArgRc::new(majit_ir::InputArg::new_int(0));
        let i1_ia = majit_ir::InputArgRc::new(majit_ir::InputArg::new_int(1));
        let i0 = Operand::InputArg(&i0_ia);
        let i1 = Operand::InputArg(&i1_ia);

        let call_pure = OpRc::new(Op::new(OpCode::CallPureI, &[fn1, arg7]));
        call_pure.pos().set(OpRef::int_op(10));
        let rec = OpRc::new(Op::new(OpCode::RecordKnownResult, &[i0, fn2, i1]));
        rec.pos().set(OpRef::void_op(11));
        let guard = OpRc::new(Op::new(OpCode::GuardNoException, &[]));
        guard.pos().set(OpRef::void_op(12));
        let finish = OpRc::new(Op::new(OpCode::Finish, &[]));
        finish.pos().set(OpRef::void_op(13));
        let ops = [call_pure, rec, guard, finish];
        let scratch: Vec<Op> = ops.iter().map(|op| (**op).clone()).collect();
        let (seeded, snapshots) = crate::optimizeopt::seed_empty_guard_snapshots(&scratch);
        for (op, seed) in ops.iter().zip(seeded.iter()) {
            op.set_rd_resume_position(seed.rd_resume_position());
        }
        opt.snapshot_boxes = snapshots;
        opt.record_call_pure_result(vec![Value::Int(0x1000), Value::Int(7)], Value::Int(42));
        opt.add_pass(Box::new(OptPure::new()));

        let mut constants = majit_ir::ConstMap::default();
        let result = opt
            .optimize_with_constants_and_inputs_oprc(&ops, &mut constants, 2)
            .expect("test: unexpected InvalidLoop");
        assert!(
            !result.iter().any(|o| o.opcode == OpCode::GuardNoException),
            "GUARD_NO_EXCEPTION must still be removed after folded CALL_PURE_I + RECORD_KNOWN_RESULT; got {result:?}"
        );
    }
}
