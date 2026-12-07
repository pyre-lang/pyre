use std::cell::RefCell;
#[cfg(any(debug_assertions, feature = "jit-audits"))]
use std::panic::Location;
use std::rc::Rc;
#[cfg(any(debug_assertions, feature = "jit-audits"))]
use std::sync::atomic::{AtomicU32, Ordering};

use crate::const_cell::{ConstChunkCursor, ConstRc, store_wide};
use crate::forwarding::Forwarded;
#[cfg(debug_assertions)]
use crate::forwarding::ForwardingHost;
use crate::intbound::IntBoundChunkCursor;
use crate::operand::Operand;
use crate::ptr_info::PtrInfo;
#[cfg(debug_assertions)]
use crate::resoperation::Op;
use crate::resoperation::OpRc;
#[cfg(debug_assertions)]
use crate::value::InputArg;
use crate::value::{GcRef, InputArgRc, Value};

#[cfg(any(debug_assertions, feature = "jit-audits"))]
static NEXT_ARENA_ID: AtomicU32 = AtomicU32::new(1);

/// Per-compile keepalive for iterator-minted `Op` / `InputArg` payloads.
///
/// Upstream boxes are GC objects (`resoperation.py AbstractValue`).
/// `history.py TargetToken.short_preamble`, `unroll.py ExportedState`,
/// and `compile.py compile_retrace` `partial_trace` keep those objects
/// reachable after `compile_*` returns. This list is that reachability.
/// Arena-minted ops are bump-allocated in this arena's chunks.
///
/// Single-thread compile only. `TargetToken` already `unsafe impl Send
/// + Sync` over `Rc`-carrying `ShortPreamble` (`history.rs` TargetToken).
#[derive(Debug)]
pub struct CompileArena {
    ops: RefCell<Vec<OpRc>>,
    inputargs: RefCell<Vec<InputArgRc>>,
    consts: RefCell<Vec<ConstRc>>,
    op_cursor: crate::resoperation::OpChunkCursor,
    const_cursor: ConstChunkCursor,
    int_bound_cursor: IntBoundChunkCursor,
    parents: RefCell<Vec<Rc<CompileArena>>>,
    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    id: u32,
    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    origin: &'static Location<'static>,
}

impl CompileArena {
    #[track_caller]
    pub fn new() -> Rc<Self> {
        #[cfg(any(debug_assertions, feature = "jit-audits"))]
        let origin = Location::caller();
        Rc::new(Self {
            ops: RefCell::new(Vec::new()),
            inputargs: RefCell::new(Vec::new()),
            consts: RefCell::new(Vec::new()),
            op_cursor: crate::resoperation::OpChunkCursor::new(),
            const_cursor: ConstChunkCursor::new(),
            int_bound_cursor: IntBoundChunkCursor::new(),
            parents: RefCell::new(Vec::new()),
            #[cfg(any(debug_assertions, feature = "jit-audits"))]
            id: NEXT_ARENA_ID.fetch_add(1, Ordering::Relaxed),
            #[cfg(any(debug_assertions, feature = "jit-audits"))]
            origin,
        })
    }

    /// Record `parent` as an ancestor of this arena.
    ///
    /// An edge always points from a newer arena to an older one; leaf
    /// (token/backend-owned) arenas never call it.
    pub fn add_parent(&self, parent: &Rc<CompileArena>) {
        if std::ptr::eq(self, Rc::as_ptr(parent)) {
            return;
        }
        if self.parents.borrow().iter().any(|p| Rc::ptr_eq(p, parent)) {
            return;
        }
        assert!(
            !parent.has_ancestor(self),
            "CompileArena::add_parent would close an Rc cycle"
        );
        self.parents.borrow_mut().push(Rc::clone(parent));
    }

    fn has_ancestor(&self, target: &CompileArena) -> bool {
        self.parents
            .borrow()
            .iter()
            .any(|p| std::ptr::eq(Rc::as_ptr(p), target) || p.has_ancestor(target))
    }

    #[doc(hidden)]
    pub fn parent_count(&self) -> usize {
        self.parents.borrow().len()
    }

    pub(crate) fn op_cursor(&self) -> &crate::resoperation::OpChunkCursor {
        &self.op_cursor
    }

    pub(crate) fn const_cursor(&self) -> &ConstChunkCursor {
        &self.const_cursor
    }

    pub(crate) fn int_bound_cursor(&self) -> &IntBoundChunkCursor {
        &self.int_bound_cursor
    }

    pub fn adopt_op(&self, op: &OpRc) {
        self.ops.borrow_mut().push(OpRc::clone(op));
    }

    pub fn adopt_inputarg(&self, ia: &InputArgRc) {
        self.inputargs.borrow_mut().push(InputArgRc::clone(ia));
    }

    pub(crate) fn adopt_const(&self, c: &ConstRc) {
        self.consts.borrow_mut().push(ConstRc::clone(c));
    }

    /// Mint a constant operand into this arena (`history.py` `ConstInt` /
    /// `ConstFloat` / `ConstPtr` construction). Null refs and i32 ints stay
    /// inline; every other value is a chunk cell this arena holds.
    pub fn mint_const(&self, value: Value) -> Operand {
        if value == Value::Ref(GcRef::NULL) {
            return Operand::NullRef;
        }
        if let Value::Int(v) = value
            && let Some(encoded) = crate::operand::fresh_small_int(v)
        {
            return Operand::SmallInt(encoded);
        }
        let c = ConstRc::new_in(self, store_wide(value));
        let operand = Operand::from_bound_const(&c);
        self.consts.borrow_mut().push(c);
        operand
    }

    #[doc(hidden)]
    pub fn const_count(&self) -> usize {
        self.consts.borrow().len()
    }

    /// Adopt the producer `operand` names (op, inputarg, or arena const).
    /// Inline `None` / small-int / null-ref name none.
    pub fn adopt_operand(&self, operand: &Operand) {
        if operand.is_none() || operand.is_small_int() || operand.is_null_ref() {
            return;
        }
        if let Some(cell) = operand.const_handle() {
            self.adopt_const(&cell);
            return;
        }
        if let Some(op) = operand.bound_op() {
            self.adopt_op(&op);
        } else if let Some(ia) = operand.bound_inputarg() {
            self.adopt_inputarg(&ia);
        }
    }

    /// Adopt every box `info` stores, then the boxes stored in the infos those
    /// boxes carry, depth-first (`info.py` `visitor_walk_recursive`).
    pub fn adopt_ptr_info(&self, info: &PtrInfo) {
        let mut roots: Vec<Operand> = Vec::new();
        info.for_each_box(&mut |operand| roots.push(operand.clone()));
        self.adopt_closure(&roots);
    }

    /// Adopt `roots` and everything reachable from them: each producer's args,
    /// fail args, `_forwarded` target and the boxes its `PtrInfo` stores,
    /// transitively (the objects the GC would keep alive from these roots).
    /// A producer the arena already holds is not adopted again.
    pub fn adopt_closure<'a>(&self, roots: impl IntoIterator<Item = &'a Operand>) {
        let mut held: Vec<usize> = {
            let ops = self.ops.borrow();
            let inputargs = self.inputargs.borrow();
            let consts = self.consts.borrow();
            ops.iter()
                .map(|rc| OpRc::as_ptr(rc) as usize)
                .chain(inputargs.iter().map(|ia| InputArgRc::as_ptr(ia) as usize))
                .chain(consts.iter().map(|c| ConstRc::as_ptr(c) as usize))
                .collect()
        };
        held.sort_unstable();
        let mut stack: Vec<Operand> = roots.into_iter().cloned().collect();
        let mut seen: Vec<usize> = Vec::new();
        while let Some(operand) = stack.pop() {
            if operand.is_none() || operand.is_small_int() || operand.is_null_ref() {
                continue;
            }
            if let Some(cell) = operand.const_handle() {
                let addr = ConstRc::as_ptr(&cell) as usize;
                match seen.binary_search(&addr) {
                    Ok(_) => continue,
                    Err(i) => seen.insert(i, addr),
                }
                if held.binary_search(&addr).is_err() {
                    self.adopt_const(&cell);
                    match held.binary_search(&addr) {
                        Err(i) => held.insert(i, addr),
                        Ok(_) => {}
                    }
                }
                continue;
            }
            let Some(addr) = producer_addr(&operand) else {
                continue;
            };
            match seen.binary_search(&addr) {
                Ok(_) => continue,
                Err(i) => seen.insert(i, addr),
            }
            if held.binary_search(&addr).is_err() {
                self.adopt_operand(&operand);
            }
            push_producer_edges(&mut stack, &operand);
        }
    }

    /// Adopt everything reachable from the args and fail args of `ops`, in one
    /// `adopt_closure` walk.
    pub fn adopt_args_of(&self, ops: &[OpRc]) {
        let mut roots: Vec<Operand> = Vec::new();
        for op in ops {
            roots.extend(op.args_slice().iter().cloned());
            if let Some(fail_args) = op.guard_fail_args() {
                roots.extend(fail_args.iter().cloned());
            }
        }
        self.adopt_closure(&roots);
    }

    pub fn op_count(&self) -> usize {
        self.ops.borrow().len()
    }

    pub fn holds_op(&self, op: &OpRc) -> bool {
        self.ops.borrow().iter().any(|o| OpRc::ptr_eq(o, op))
    }

    pub fn holds_inputarg(&self, ia: &InputArgRc) -> bool {
        self.inputargs
            .borrow()
            .iter()
            .any(|a| InputArgRc::ptr_eq(a, ia))
    }

    /// Sorted `OpRc::as_ptr` view of the keepalive list of this arena
    /// and its ancestors (`add_parent`). Debug audit lookup is
    /// `binary_search`; `holds_op` stays the linear unit-test probe
    /// and is not used in the walk.
    #[cfg(debug_assertions)]
    pub fn op_ptr_snapshot(&self) -> Vec<*const Op> {
        let mut v = Vec::new();
        let mut visited = Vec::new();
        self.collect_op_ptrs(&mut v, &mut visited);
        v.sort_unstable();
        v
    }

    #[cfg(debug_assertions)]
    fn collect_op_ptrs(&self, out: &mut Vec<*const Op>, visited: &mut Vec<*const CompileArena>) {
        let me = self as *const CompileArena;
        if visited.contains(&me) {
            return;
        }
        visited.push(me);
        out.extend(self.ops.borrow().iter().map(OpRc::as_ptr));
        for p in self.parents.borrow().iter() {
            p.collect_op_ptrs(out, visited);
        }
    }

    /// Sorted `InputArgRc::as_ptr` twin of [`Self::op_ptr_snapshot`].
    #[cfg(debug_assertions)]
    pub fn inputarg_ptr_snapshot(&self) -> Vec<*const InputArg> {
        let mut v = Vec::new();
        let mut visited = Vec::new();
        self.collect_inputarg_ptrs(&mut v, &mut visited);
        v.sort_unstable();
        v
    }

    #[cfg(debug_assertions)]
    fn collect_inputarg_ptrs(
        &self,
        out: &mut Vec<*const InputArg>,
        visited: &mut Vec<*const CompileArena>,
    ) {
        let me = self as *const CompileArena;
        if visited.contains(&me) {
            return;
        }
        visited.push(me);
        out.extend(self.inputargs.borrow().iter().map(InputArgRc::as_ptr));
        for p in self.parents.borrow().iter() {
            p.collect_inputarg_ptrs(out, visited);
        }
    }

    /// Walk every optimizer-emitted op's `ResOp._args` / `GuardResOp._fail_args`
    /// / `_forwarded` (`Forwarded::Op` / `Forwarded::InputArg`) plus one hop of
    /// each arg producer's `_forwarded`. A reachable `Op` / `InputArg` box must
    /// sit in this arena or an ancestor, in `ops`, in `extra_ops`
    /// (`OptContext.live_synthetics`), or in the `InputArg` boxes bound on
    /// `inputargs` (`OptContext.inputargs`). `Const` / `Operand::None` are
    /// skipped. Lookup is sorted-ptr `binary_search`.
    #[cfg(debug_assertions)]
    pub fn audit_reachable(&self, ops: &[OpRc], extra_ops: &[OpRc], inputargs: &[Operand]) {
        let mut op_snap = self.op_ptr_snapshot();
        op_snap.extend(ops.iter().map(OpRc::as_ptr));
        op_snap.extend(extra_ops.iter().map(OpRc::as_ptr));
        op_snap.sort_unstable();

        let mut ia_snap = self.inputarg_ptr_snapshot();
        for operand in inputargs {
            if let Some(ia) = operand.bound_inputarg() {
                ia_snap.push(InputArgRc::as_ptr(&ia));
            }
        }
        ia_snap.sort_unstable();

        let mut seen: Vec<*const ()> = Vec::new();
        for op in ops {
            for (index, arg) in op.args_slice().iter().enumerate() {
                audit_operand(arg, op, "arg", index, &op_snap, &ia_snap, &mut seen);
            }
            if let Some(fail_args) = op.guard_fail_args() {
                for (index, arg) in fail_args.iter().enumerate() {
                    audit_operand(arg, op, "fail-arg", index, &op_snap, &ia_snap, &mut seen);
                }
            }
            match op.get_forwarded() {
                Forwarded::Op(target) => {
                    accept_op(&target, op, "forwarded", 0, &op_snap);
                }
                Forwarded::InputArg(target) => {
                    accept_ia(&target, op, "forwarded", 0, &ia_snap);
                }
                _ => {}
            }
        }
    }

    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    fn collect_held(&self, out: &mut Vec<usize>, visited: &mut Vec<*const CompileArena>) {
        let me = self as *const CompileArena;
        if visited.contains(&me) {
            return;
        }
        visited.push(me);
        out.extend(self.ops.borrow().iter().map(|rc| OpRc::as_ptr(rc) as usize));
        out.extend(
            self.inputargs
                .borrow()
                .iter()
                .map(|ia| InputArgRc::as_ptr(ia) as usize),
        );
        out.extend(
            self.consts
                .borrow()
                .iter()
                .map(|c| ConstRc::as_ptr(c) as usize),
        );
        for p in self.parents.borrow().iter() {
            p.collect_held(out, visited);
        }
    }

    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    fn ancestor_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut visited = Vec::new();
        self.push_ancestor_ids(&mut ids, &mut visited);
        ids
    }

    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    fn push_ancestor_ids(&self, ids: &mut Vec<u32>, visited: &mut Vec<*const CompileArena>) {
        let me = self as *const CompileArena;
        if visited.contains(&me) {
            return;
        }
        visited.push(me);
        for p in self.parents.borrow().iter() {
            ids.push(p.id);
            p.push_ancestor_ids(ids, visited);
        }
    }

    /// Same edges as `adopt_closure`; adopts nothing; panics listing unheld producers.
    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    pub fn audit_closure_held<'a>(
        &self,
        site: &'static str,
        roots: impl IntoIterator<Item = &'a Operand>,
    ) {
        note_audit_site(site);
        self.audit_closure_from_roots(site, roots);
    }

    /// Roots exactly as `adopt_args_of`.
    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    pub fn audit_args_held(&self, site: &'static str, ops: &[OpRc]) {
        note_audit_site(site);
        let mut roots: Vec<Operand> = Vec::new();
        for op in ops {
            roots.extend(op.args_slice().iter().cloned());
            if let Some(fail_args) = op.guard_fail_args() {
                roots.extend(fail_args.iter().cloned());
            }
        }
        self.audit_closure_from_roots(site, &roots);
    }

    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    fn audit_closure_from_roots<'a>(
        &self,
        site: &'static str,
        roots: impl IntoIterator<Item = &'a Operand>,
    ) {
        let mut held = Vec::new();
        self.collect_held(&mut held, &mut Vec::new());
        held.sort_unstable();
        let mut stack: Vec<Operand> = roots.into_iter().cloned().collect();
        let mut seen: Vec<usize> = Vec::new();
        let mut unheld: Vec<String> = Vec::new();
        while let Some(operand) = stack.pop() {
            if operand.is_none() || operand.is_small_int() || operand.is_null_ref() {
                continue;
            }
            if let Some(cell) = operand.const_handle() {
                let addr = ConstRc::as_ptr(&cell) as usize;
                if let Err(i) = seen.binary_search(&addr) {
                    seen.insert(i, addr);
                    if held.binary_search(&addr).is_err() {
                        unheld.push(describe_const(&cell));
                    }
                }
                continue;
            }
            let Some(addr) = producer_addr(&operand) else {
                continue;
            };
            match seen.binary_search(&addr) {
                Ok(_) => continue,
                Err(i) => seen.insert(i, addr),
            }
            if held.binary_search(&addr).is_err() {
                unheld.push(describe_producer(&operand));
            }
            push_producer_edges(&mut stack, &operand);
        }
        assert!(
            unheld.is_empty(),
            "arena closure audit [{site}] arena #{} ({}) ancestors {:?}: {} unheld:\n{}",
            self.id,
            self.origin,
            self.ancestor_ids(),
            unheld.len(),
            unheld.join("\n")
        );
    }
}

fn producer_addr(operand: &Operand) -> Option<usize> {
    if let Some(op) = operand.bound_op() {
        Some(OpRc::as_ptr(&op) as usize)
    } else if let Some(ia) = operand.bound_inputarg() {
        Some(InputArgRc::as_ptr(&ia) as usize)
    } else {
        None
    }
}

fn push_forwarded_box(stack: &mut Vec<Operand>, operand: &Operand) {
    match operand.get_forwarded() {
        Forwarded::Op(target) => stack.push(Operand::from_bound_op(&target)),
        Forwarded::InputArg(target) => stack.push(Operand::from_bound_inputarg(&target)),
        _ => {}
    }
}

fn push_producer_edges(stack: &mut Vec<Operand>, operand: &Operand) {
    if let Some(op) = operand.bound_op() {
        stack.extend(op.args_slice().iter().cloned());
        if let Some(fail_args) = op.getfailargs() {
            stack.extend(fail_args.iter().cloned());
        }
    }
    push_forwarded_box(stack, operand);
    if let Some(borrow) = operand.ptr_info() {
        borrow.for_each_box(&mut |child| stack.push(child.clone()));
    }
}

#[cfg(any(debug_assertions, feature = "jit-audits"))]
fn note_audit_site(site: &'static str) {
    if std::env::var_os("MAJIT_ARENA_AUDIT_SITES").is_some() {
        eprintln!("[arena-audit] site={site}");
    }
}

#[cfg(any(debug_assertions, feature = "jit-audits"))]
fn describe_producer(operand: &Operand) -> String {
    if let Some(op) = operand.bound_op() {
        let mint = if OpRc::is_arena_slot(&op) {
            "arena-slot"
        } else {
            "host-minted"
        };
        format!("Op opcode={:?} pos={:?} {mint}", op.opcode, op.pos().get())
    } else if let Some(ia) = operand.bound_inputarg() {
        format!("InputArg index={} host-minted", ia.index)
    } else {
        "unknown producer".to_string()
    }
}

#[cfg(any(debug_assertions, feature = "jit-audits"))]
fn describe_const(cell: &ConstRc) -> String {
    let mint = if ConstRc::is_arena_slot(cell) {
        "arena-slot"
    } else {
        "host-minted"
    };
    format!("Const value={:?} {mint}", cell.value())
}

#[cfg(debug_assertions)]
fn snapshot_contains<T>(snap: &[*const T], ptr: *const T) -> bool {
    snap.binary_search(&ptr).is_ok()
}

#[cfg(debug_assertions)]
fn seen_contains_or_insert(seen: &mut Vec<*const ()>, ptr: *const ()) -> bool {
    match seen.binary_search(&ptr) {
        Ok(_) => true,
        Err(i) => {
            seen.insert(i, ptr);
            false
        }
    }
}

#[cfg(debug_assertions)]
fn accept_op(box_: &OpRc, host: &Op, role: &str, index: usize, op_snap: &[*const Op]) {
    if snapshot_contains(op_snap, OpRc::as_ptr(box_)) {
        return;
    }
    panic!(
        "optimizer arena audit: opcode={:?} pos={:?} {role}[{index}] is not arena-owned",
        host.opcode,
        host.pos().get(),
    );
}

#[cfg(debug_assertions)]
fn accept_ia(box_: &InputArgRc, host: &Op, role: &str, index: usize, ia_snap: &[*const InputArg]) {
    if snapshot_contains(ia_snap, InputArgRc::as_ptr(box_)) {
        return;
    }
    panic!(
        "optimizer arena audit: opcode={:?} pos={:?} {role}[{index}] is not arena-owned",
        host.opcode,
        host.pos().get(),
    );
}

#[cfg(debug_assertions)]
fn audit_forwarded_one_hop(
    operand: &Operand,
    host: &Op,
    index: usize,
    op_snap: &[*const Op],
    ia_snap: &[*const InputArg],
) {
    match operand.get_forwarded() {
        Forwarded::Op(target) => accept_op(&target, host, "forwarded", index, op_snap),
        Forwarded::InputArg(target) => accept_ia(&target, host, "forwarded", index, ia_snap),
        _ => {}
    }
}

#[cfg(debug_assertions)]
fn audit_operand(
    operand: &Operand,
    host: &Op,
    role: &str,
    index: usize,
    op_snap: &[*const Op],
    ia_snap: &[*const InputArg],
    seen: &mut Vec<*const ()>,
) {
    if operand.is_none() || operand.is_constant() {
        return;
    }
    if let Some(rc) = operand.bound_op() {
        let ptr = OpRc::as_ptr(&rc) as *const ();
        if seen_contains_or_insert(seen, ptr) {
            return;
        }
        accept_op(&rc, host, role, index, op_snap);
        audit_forwarded_one_hop(operand, host, index, op_snap, ia_snap);
        return;
    }
    if let Some(ia) = operand.bound_inputarg() {
        let ptr = InputArgRc::as_ptr(&ia) as *const ();
        if seen_contains_or_insert(seen, ptr) {
            return;
        }
        accept_ia(&ia, host, role, index, ia_snap);
        audit_forwarded_one_hop(operand, host, index, op_snap, ia_snap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descr::make_size_descr;
    use crate::op_info::OpInfo;
    use crate::resoperation::{Op, OpCode, OpRef};

    #[test]
    fn adopt_ptr_info_owns_nested_and_cyclic_boxes() {
        let arena = CompileArena::new();
        let source = CompileArena::new();
        let descr = make_size_descr(16);

        let inner = Operand::bound_from_opref_in(OpRef::int_op(1), &source);
        let inner_rc = inner.bound_op().expect("bound op");
        let mut inner_info = PtrInfo::virtual_obj(descr.clone(), None);
        inner_info.setfield(0, inner);

        let mid = Operand::bound_from_opref_in(OpRef::int_op(2), &source);
        let mid_rc = mid.bound_op().expect("bound op");
        mid.set_forwarded_info(OpInfo::ptr(inner_info));

        let mut outer = PtrInfo::virtual_obj(descr.clone(), None);
        outer.setfield(0, mid);
        arena.adopt_ptr_info(&outer);
        assert!(arena.holds_op(&mid_rc));
        assert!(arena.holds_op(&inner_rc));

        let owner = Operand::bound_from_opref_in(OpRef::int_op(3), &source);
        let owner_rc = owner.bound_op().expect("bound op");
        let mut cyclic = PtrInfo::virtual_obj(descr, None);
        cyclic.setfield(0, owner.clone());
        owner.set_forwarded_info(OpInfo::ptr(cyclic.clone()));
        arena.adopt_ptr_info(&cyclic);
        assert!(arena.holds_op(&owner_rc));
    }

    #[test]
    fn adopt_closure_owns_arg_forwarded_and_self_cycle() {
        let arena = CompileArena::new();
        let source = CompileArena::new();

        let third = Operand::bound_from_opref_in(OpRef::int_op(3), &source);
        let third_rc = third.bound_op().expect("bound op");

        let mid = Operand::bound_from_opref_in(OpRef::int_op(2), &source);
        let mid_rc = mid.bound_op().expect("bound op");
        mid.set_forwarded_op(&third_rc);

        let outer = OpRc::new(Op::new(OpCode::SameAsI, std::slice::from_ref(&mid)));
        let outer_operand = Operand::from_bound_op(&outer);
        arena.adopt_closure(std::iter::once(&outer_operand));
        assert!(arena.holds_op(&outer));
        assert!(arena.holds_op(&mid_rc));
        assert!(arena.holds_op(&third_rc));

        let cyclic = OpRc::new(Op::new(OpCode::SameAsI, &[Operand::none()]));
        let cyclic_operand = Operand::from_bound_op(&cyclic);
        cyclic.args_slice_mut()[0] = cyclic_operand.clone();
        arena.adopt_closure(std::iter::once(&cyclic_operand));
        assert!(arena.holds_op(&cyclic));
    }

    #[test]
    fn adopt_closure_does_not_duplicate_held_producers() {
        let arena = CompileArena::new();
        let source = CompileArena::new();

        let third = Operand::bound_from_opref_in(OpRef::int_op(3), &source);
        let third_rc = third.bound_op().expect("bound op");

        let mid = Operand::bound_from_opref_in(OpRef::int_op(2), &source);
        let mid_rc = mid.bound_op().expect("bound op");
        mid.set_forwarded_op(&third_rc);

        let outer = OpRc::new(Op::new(OpCode::SameAsI, std::slice::from_ref(&mid)));
        let outer_operand = Operand::from_bound_op(&outer);
        arena.adopt_closure(std::iter::once(&outer_operand));
        arena.adopt_closure(std::iter::once(&outer_operand));
        assert_eq!(arena.op_count(), 3);
        assert!(arena.holds_op(&outer));
        assert!(arena.holds_op(&mid_rc));
        assert!(arena.holds_op(&third_rc));
    }

    #[test]
    fn adopted_wide_const_survives_source_arena_drop() {
        let dest = CompileArena::new();
        let operand = {
            let source = CompileArena::new();
            let operand = source.mint_const(crate::value::Value::Float(1.25));
            dest.adopt_operand(&operand);
            operand
        };
        assert_eq!(
            operand.const_value(),
            Some(crate::value::Value::Float(1.25))
        );
        let handle = operand.const_handle().expect("arena const");
        let handle2 = operand.const_handle().expect("arena const");
        assert!(crate::const_cell::ConstRc::ptr_eq(&handle, &handle2));
        assert_eq!(crate::const_cell::ConstRc::strong_count(&handle), 3);
        drop(handle2);
        drop(dest);
        assert_eq!(crate::const_cell::ConstRc::strong_count(&handle), 1);
        assert_eq!(
            operand.const_value(),
            Some(crate::value::Value::Float(1.25))
        );
        drop(handle);
    }

    #[test]
    fn add_parent_and_adopt_closure_keep_wide_cells() {
        let source = CompileArena::new();
        let int = source.mint_const(crate::value::Value::Int(i64::MAX));
        let float = source.mint_const(crate::value::Value::Float(-0.0));
        let pref = source.mint_const(crate::value::Value::Ref(crate::value::GcRef(0x5000)));
        let void = source.mint_const(crate::value::Value::Void);
        let dest = CompileArena::new();
        dest.add_parent(&source);
        drop(source);
        assert_eq!(int.const_value(), Some(crate::value::Value::Int(i64::MAX)));
        assert_eq!(float.const_value(), Some(crate::value::Value::Float(-0.0)));
        assert_eq!(
            pref.const_value(),
            Some(crate::value::Value::Ref(crate::value::GcRef(0x5000)))
        );
        assert_eq!(void.const_value(), Some(crate::value::Value::Void));

        let producer_source = CompileArena::new();
        let inner = producer_source.mint_const(crate::value::Value::Float(2.5));
        let op = OpRc::new(Op::new(OpCode::SameAsF, std::slice::from_ref(&inner)));
        let dest2 = CompileArena::new();
        dest2.adopt_closure(std::iter::once(&Operand::from_bound_op(&op)));
        drop(producer_source);
        drop(op);
        assert_eq!(inner.const_value(), Some(crate::value::Value::Float(2.5)));
    }

    #[test]
    fn add_parent_keeps_parent_boxes_after_external_handles_drop() {
        let dest = CompileArena::new();
        let operand = {
            let source = CompileArena::new();
            let operand = source.mint_const(crate::value::Value::Float(3.5));
            dest.add_parent(&source);
            operand
        };
        assert_eq!(operand.const_value(), Some(crate::value::Value::Float(3.5)));
    }

    #[test]
    fn add_parent_ignores_self_and_duplicates() {
        let arena = CompileArena::new();
        arena.add_parent(&arena);
        assert_eq!(arena.parent_count(), 0);
        let parent = CompileArena::new();
        arena.add_parent(&parent);
        arena.add_parent(&parent);
        assert_eq!(arena.parent_count(), 1);
    }

    #[test]
    fn add_parent_rejects_ancestor_cycle() {
        fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
            payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_default()
        }

        let a = CompileArena::new();
        let b = CompileArena::new();
        a.add_parent(&b);
        let two = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            b.add_parent(&a);
        }))
        .expect_err("A→B then B→A must panic");
        assert!(
            panic_message(two).contains("Rc cycle"),
            "two-arena cycle must mention Rc cycle"
        );

        let a = CompileArena::new();
        let b = CompileArena::new();
        let c = CompileArena::new();
        a.add_parent(&b);
        b.add_parent(&c);
        let three = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.add_parent(&a);
        }))
        .expect_err("A→B→C then C→A must panic");
        assert!(
            panic_message(three).contains("Rc cycle"),
            "three-arena cycle must mention Rc cycle"
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    fn audit_reachable_accepts_parent_held_producers() {
        let parent = CompileArena::new();
        let child = CompileArena::new();
        let parent_held = Operand::bound_from_opref_in(OpRef::int_op(1), &parent);
        let child_op = OpRc::new(Op::new(OpCode::SameAsI, std::slice::from_ref(&parent_held)));
        child.add_parent(&parent);
        child.audit_reachable(&[child_op], &[], &[]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "is not arena-owned")]
    fn audit_reachable_panics_on_foreign_arena_producer() {
        let parent = CompileArena::new();
        let child = CompileArena::new();
        let parent_held = Operand::bound_from_opref_in(OpRef::int_op(1), &parent);
        let child_op = OpRc::new(Op::new(OpCode::SameAsI, std::slice::from_ref(&parent_held)));
        child.audit_reachable(&[child_op], &[], &[]);
    }

    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    #[test]
    fn audit_closure_held_accepts_self_and_ancestor_producers() {
        let parent = CompileArena::new();
        let child = CompileArena::new();
        let ancestor = Operand::bound_from_opref_in(OpRef::int_op(1), &parent);
        let own = Operand::bound_from_opref_in(OpRef::int_op(2), &child);
        child.add_parent(&parent);
        child.audit_closure_held("self_and_ancestor", [&ancestor, &own]);
    }

    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    #[test]
    #[should_panic(expected = "unheld")]
    fn audit_closure_held_panics_on_foreign_arena_producer() {
        let dest = CompileArena::new();
        let source = CompileArena::new();
        let foreign = Operand::bound_from_opref_in(OpRef::int_op(1), &source);
        dest.audit_closure_held("foreign", std::iter::once(&foreign));
    }

    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    #[test]
    #[should_panic(expected = "unheld")]
    fn audit_closure_held_follows_forwarded_and_ptr_info_edges() {
        let arena = CompileArena::new();
        let source = CompileArena::new();
        let descr = make_size_descr(16);

        let unheld = Operand::bound_from_opref_in(OpRef::int_op(1), &source);
        let mid = Operand::bound_from_opref_in(OpRef::int_op(2), &arena);
        let mut info = PtrInfo::virtual_obj(descr, None);
        info.setfield(0, unheld);
        mid.set_forwarded_info(OpInfo::ptr(info));

        let outer = Operand::bound_from_opref_in(OpRef::int_op(3), &arena);
        let mid_rc = mid.bound_op().expect("bound op");
        outer.set_forwarded_op(&mid_rc);
        arena.audit_closure_held("forwarded_ptr_info", std::iter::once(&outer));
    }

    #[test]
    fn parented_arena_drop_releases_chunks() {
        let n = crate::const_cell::const_chunk_capacity() * 3 + 11;
        let first = {
            let parent = CompileArena::new();
            let child = CompileArena::new();
            for i in 0..n {
                let _ = parent.mint_const(crate::value::Value::Float(i as f64 + 0.5));
            }
            child.add_parent(&parent);
            let chunks = parent.const_cursor().chunks_allocated();
            assert!(
                chunks >= 3,
                "expected several chunks, got {chunks} for {n} constants"
            );
            assert_eq!(parent.const_count(), n);
            chunks
        };
        let second = {
            let parent = CompileArena::new();
            let child = CompileArena::new();
            for i in 0..n {
                let _ = parent.mint_const(crate::value::Value::Float(i as f64 + 0.25));
            }
            child.add_parent(&parent);
            let chunks = parent.const_cursor().chunks_allocated();
            assert_eq!(parent.const_count(), n);
            chunks
        };
        assert_eq!(first, second);
    }

    #[test]
    fn repeated_arena_drop_releases_const_chunks() {
        let n = crate::const_cell::const_chunk_capacity() * 3 + 11;
        let first = {
            let arena = CompileArena::new();
            for i in 0..n {
                let _ = arena.mint_const(crate::value::Value::Float(i as f64 + 0.5));
            }
            let chunks = arena.const_cursor().chunks_allocated();
            assert!(
                chunks >= 3,
                "expected several chunks, got {chunks} for {n} constants"
            );
            assert_eq!(arena.const_count(), n);
            chunks
        };
        let second = {
            let arena = CompileArena::new();
            for i in 0..n {
                let _ = arena.mint_const(crate::value::Value::Float(i as f64 + 0.25));
            }
            let chunks = arena.const_cursor().chunks_allocated();
            assert_eq!(arena.const_count(), n);
            chunks
        };
        assert_eq!(first, second);
    }
}
