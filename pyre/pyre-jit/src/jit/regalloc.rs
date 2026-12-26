//! Register allocation: port of PyPy's two-file split.
//!
//! Mirrors:
//!
//!   * `rpython/jit/codewriter/regalloc.py perform_register_allocation
//!     perform_register_allocation(graph, kind)` — thin 2-arg wrapper.
//!     Pyre's analog is `perform_register_allocation(graph, kind)`
//!     below.
//!   * `rpython/tool/algo/regalloc.py
//!     perform_register_allocation(graph, consider_var, ListOfKind)`:
//!     ```python
//!     regalloc = RegAllocator(graph, consider_var, ListOfKind)
//!     regalloc.make_dependencies()    # interference graph
//!     regalloc.coalesce_variables()   # union-find on jump edges
//!     regalloc.find_node_coloring()   # chordal coloring
//!     ```
//!     Pyre's analog is the `RegAllocator` struct below plus its three
//!     private methods of the same name.
//!   * `rpython/jit/codewriter/flatten.py enforce_input_args` —
//!     after coloring, `swapcolors` rotates inputarg colors into
//!     `0..n-1`. Pyre's analog is the `enforce_input_args` free
//!     function below (called by `GraphFlattener::enforce_input_args`
//!     at `flatten.rs` to mirror `flatten.py flattener.enforce_input_args()`,
//!     and directly by `codewriter.rs` before it builds the canonical
//!     `codewriter.py:53 flatten_graph(graph, regallocs, cpu)` stream).
//!   * `rpython/jit/codewriter/codewriter.py:62-67` —
//!     `num_regs[kind] = max(coloring)+1` per kind, packed into the
//!     `JitCode`. Pyre's analog is `RegAllocator::find_num_colors`
//!     plus the `AllocationResult.num_regs` field.
//!
//! The chordal coloring algorithm itself is shared with
//! `majit-translate`'s flow-graph regalloc through
//! `majit_jitcode::tool::algo::color::DependencyGraph::find_node_coloring`
//! (line-by-line port of `rpython/tool/algo/color.py`).

use rustc_hash::FxHashMap;

/// `VariableId` is a `u32` newtype, and `make_dependencies` probes these tables
/// once per operand of every operation in every block.  Upstream keys the same
/// dictionaries on `Variable` objects hashed by identity, so its probe is a
/// pointer read; `std`'s default `RandomState` runs SipHash-1-3 over the four
/// bytes instead, which is the dominant cost of allocating registers for a
/// jitcode.  These ids never leave the codewriter, so nothing needs the
/// collision resistance.  No iteration here is order-sensitive: `die_at` is
/// sorted by die time before use, and `coloring` is only point-read and
/// value-rewritten.
type HashMap<K, V> = FxHashMap<K, V>;

/// Per-block live set for `make_dependencies`. `VariableId` is a dense
/// `u32`, so a sparse-set (`regalloc.py` `livevars = set(...)`) is membership
/// plus iteration without hashing each insert/remove.
struct SparseIdSet {
    dense: Vec<super::flow::VariableId>,
    sparse: Vec<u32>,
}

impl SparseIdSet {
    fn new() -> Self {
        Self {
            dense: Vec::new(),
            sparse: Vec::new(),
        }
    }

    fn reserve(&mut self, additional: usize) {
        self.dense.reserve(additional);
    }

    fn clear(&mut self) {
        for &v in &self.dense {
            let i = v.0 as usize;
            if i < self.sparse.len() {
                self.sparse[i] = u32::MAX;
            }
        }
        self.dense.clear();
    }

    fn contains(&self, v: super::flow::VariableId) -> bool {
        let i = v.0 as usize;
        if i >= self.sparse.len() {
            return false;
        }
        let d = self.sparse[i];
        d != u32::MAX && self.dense.get(d as usize) == Some(&v)
    }

    fn insert(&mut self, v: super::flow::VariableId) {
        if self.contains(v) {
            return;
        }
        let i = v.0 as usize;
        if i >= self.sparse.len() {
            self.sparse.resize(i + 1, u32::MAX);
        }
        self.sparse[i] = self.dense.len() as u32;
        self.dense.push(v);
    }

    fn remove(&mut self, v: &super::flow::VariableId) {
        if !self.contains(*v) {
            return;
        }
        let i = v.0 as usize;
        let d = self.sparse[i] as usize;
        self.sparse[i] = u32::MAX;
        let last = self.dense.pop().expect("contains implies a dense entry");
        if d != self.dense.len() {
            self.dense[d] = last;
            self.sparse[last.0 as usize] = d as u32;
        }
    }

    fn extend(&mut self, vs: impl IntoIterator<Item = super::flow::VariableId>) {
        for v in vs {
            self.insert(v);
        }
    }

    fn iter(&self) -> impl Iterator<Item = super::flow::VariableId> + '_ {
        self.dense.iter().copied()
    }
}

/// `regalloc.py` `die_at = {Variable: index}`. `VariableId` is dense, so
/// the map is a time vector plus a sparse member set — same last-write
/// wins as the dict, without hashing each operand.
struct DieAt {
    times: Vec<usize>,
    members: SparseIdSet,
}

impl DieAt {
    fn new() -> Self {
        Self {
            times: Vec::new(),
            members: SparseIdSet::new(),
        }
    }

    fn insert(&mut self, v: super::flow::VariableId, time: usize) {
        let i = v.0 as usize;
        if i >= self.times.len() {
            self.times.resize(i + 1, 0);
        }
        self.times[i] = time;
        self.members.insert(v);
    }

    fn remove(&mut self, v: &super::flow::VariableId) {
        self.members.remove(v);
    }

    fn drain_into(&mut self, out: &mut Vec<(usize, super::flow::VariableId)>) {
        for v in self.members.iter() {
            out.push((self.times[v.0 as usize], v));
        }
        self.members.clear();
    }
}

/// The coloring a [`GraphAllocationResult`] carries, nameable by the
/// codewriter passes that build one directly or take one by reference.
pub type Coloring = FxHashMap<super::flow::VariableId, u16>;

use majit_jitcode::tool::algo::color::DependencyGraph;
use majit_jitcode::tool::algo::unionfind::UnionFind;

use super::flatten::{DescrOperand, Insn, Kind, Operand, Register, SSARepr, TLabel};
use super::flow::{ExitSwitch, ExitSwitchElement, FlowValue, FunctionGraph as FlowGraph, Variable};

#[derive(Debug, Clone)]
pub struct GraphAllocationResult {
    pub coloring: Coloring,
    pub num_colors: u16,
}

impl GraphAllocationResult {
    /// `rpython/tool/algo/regalloc.py RegAllocator.getcolor` —
    /// return the post-coloring color for a Variable.  Panics when
    /// `v` is not colored (matches PyPy `_coloring[...]` KeyError).
    /// Pyre's `enforce_input_args` short-circuits via direct
    /// `coloring.get` to skip the inputargs-never-referenced case (the
    /// pyre walker can produce that shape; PyPy's `make_dependencies`
    /// always adds inputargs as nodes, so the case can't arise there).
    pub fn getcolor(&self, v: super::flow::VariableId) -> u16 {
        *self.coloring.get(&v).unwrap_or_else(|| {
            panic!("GraphAllocationResult::getcolor: missing color for {v:?}");
        })
    }

    /// `rpython/tool/algo/regalloc.py RegAllocator.swapcolors`
    /// — swap every occurrence of `col1` and `col2` across the coloring
    /// dict.  Called by `enforce_input_args` (`flatten.py`) when
    /// an inputarg's coloring lands on a higher color than its
    /// positional `realcol`.
    pub fn swapcolors(&mut self, col1: u16, col2: u16) {
        for color in self.coloring.values_mut() {
            if *color == col1 {
                *color = col2;
            } else if *color == col2 {
                *color = col1;
            }
        }
    }
}

/// Field names follow `rpython/tool/algo/regalloc.py __init__` —
/// `self.graph = graph` (py:22), `self.consider_var = consider_var`
/// (py:23 — pyre uses a `kind: Kind` filter because `Kind` is a closed
/// enum), `_depgraph` (`make_dependencies`, py:77), `_unionfind`
/// (`coalesce_variables`, py:80), `_coloring` (`find_node_coloring`,
/// py:115).  `self.ListOfKind` is omitted because pyre has exactly one
/// such type (`FlowListOfKind`).  The union-find is the real
/// `tool/algo/unionfind.py UnionFind` port (`()` info, matching
/// upstream `info_factory=None`).
struct RegAllocator<'a> {
    graph: &'a FlowGraph,
    kind: Kind,
    _depgraph: DependencyGraph<super::flow::VariableId>,
    _unionfind: UnionFind<super::flow::VariableId, ()>,
    _coloring: HashMap<super::flow::VariableId, u16>,
}

impl<'a> RegAllocator<'a> {
    fn new(graph: &'a FlowGraph, kind: Kind) -> Self {
        Self {
            graph,
            kind,
            _depgraph: DependencyGraph::new(),
            _unionfind: UnionFind::new(|_| ()),
            _coloring: HashMap::default(),
        }
    }

    fn make_dependencies(&mut self) {
        let kind = self.kind;
        // Per-block tables, emptied at the end of each block rather than
        // reallocated for the next one.
        let mut die_at = DieAt::new();
        let mut die_list: Vec<(usize, super::flow::VariableId)> = Vec::new();
        let mut livevar_list: Vec<super::flow::VariableId> = Vec::new();
        let mut livevars = SparseIdSet::new();
        for block in self.graph.iterblocks() {
            let block_borrow = block.borrow();
            for arg in &block_borrow.inputargs {
                if let Some(v) = arg.as_variable() {
                    if v.kind == Some(kind) {
                        die_at.insert(v.id, 0);
                    }
                }
            }
            for (i, op) in block_borrow.operations.iter().enumerate() {
                for arg in &op.args {
                    for v in arg.variables() {
                        if v.kind == Some(kind) {
                            die_at.insert(v.id, i);
                        }
                    }
                }
                if let Some(v) = op.result.as_ref().and_then(FlowValue::as_variable) {
                    if v.kind == Some(kind) {
                        die_at.insert(v.id, i + 1);
                    }
                }
            }
            match &block_borrow.exitswitch {
                Some(ExitSwitch::Value(value)) => {
                    if let Some(v) = value.as_variable() {
                        die_at.remove(&v.id);
                    }
                }
                Some(ExitSwitch::Tuple(values)) => {
                    for value in values {
                        if let ExitSwitchElement::Value(value) = value {
                            if let Some(v) = value.as_variable() {
                                die_at.remove(&v.id);
                            }
                        }
                    }
                }
                None => {}
            }
            for link in &block_borrow.exits {
                for arg in &link.borrow().args {
                    if let Some(v) = arg.as_ref().and_then(FlowValue::as_variable) {
                        die_at.remove(&v.id);
                    }
                }
            }
            die_list.clear();
            die_at.drain_into(&mut die_list);
            die_list.sort_by_key(|(time, _)| *time);
            die_list.push((usize::MAX, super::flow::VariableId(u32::MAX)));

            livevar_list.clear();
            livevar_list.extend(
                block_borrow
                    .inputargs
                    .iter()
                    .filter_map(FlowValue::as_variable)
                    .filter(|v| v.kind == Some(kind))
                    .map(|v| v.id),
            );
            let block_cap = livevar_list.len() + block_borrow.operations.len();
            livevars.reserve(block_cap);
            for (i, &v) in livevar_list.iter().enumerate() {
                self._depgraph.add_node(v);
                self._depgraph
                    .add_star_edges(v, livevar_list[..i].iter().copied());
            }
            // upstream: `livevars = set(livevars)`.
            livevars.clear();
            livevars.extend(livevar_list.iter().copied());
            let mut die_index = 0;
            for (i, op) in block_borrow.operations.iter().enumerate() {
                while die_list[die_index].0 == i {
                    livevars.remove(&die_list[die_index].1);
                    die_index += 1;
                }
                if let Some(result) = op.result.as_ref().and_then(FlowValue::as_variable) {
                    if result.kind == Some(kind) {
                        self._depgraph.add_node(result.id);
                        // `regalloc.py` `for v in livevars: dg.add_edge(v, op.result)`.
                        self._depgraph.add_star_edges(result.id, livevars.iter());
                        livevars.insert(result.id);
                    }
                }
            }
        }
    }

    fn coalesce_variables(&mut self) {
        let kind = self.kind;
        let mut pendingblocks = self.graph.iterblocks();
        while let Some(block) = pendingblocks.pop() {
            // Match `rpython/tool/algo/regalloc.py:82-86`: walk from the
            // end of the graph first because resume/blackhole execution
            // typically restarts in the middle rather than at the entry.
            let block_borrow = block.borrow();
            for link in &block_borrow.exits {
                let link_borrow = link.borrow();
                if let Some(v) = link_borrow.last_exception {
                    if v.kind == Some(kind) {
                        self._depgraph.add_node(v.id);
                    }
                }
                if let Some(v) = link_borrow.last_exc_value {
                    if v.kind == Some(kind) {
                        self._depgraph.add_node(v.id);
                    }
                }
                let Some(target) = link_borrow.target.clone() else {
                    continue;
                };
                let target_borrow = target.borrow();
                for (arg, target_input) in
                    link_borrow.args.iter().zip(target_borrow.inputargs.iter())
                {
                    let Some(src) = arg.as_ref().and_then(FlowValue::as_variable) else {
                        continue;
                    };
                    let Some(dst) = target_input.as_variable() else {
                        continue;
                    };
                    self.try_coalesce(src, dst);
                }
            }
        }
    }

    /// `rpython/tool/algo/regalloc.py _try_coalesce` — kind
    /// check + identity short-circuit + interference check + union.
    /// A link argument may be used by no operation of its block, so the
    /// endpoints are added as nodes here.
    fn try_coalesce(&mut self, v: Variable, w: Variable) {
        if v.kind != Some(self.kind) || w.kind != Some(self.kind) {
            return;
        }
        if v.id == w.id {
            return;
        }
        let v0 = self._unionfind.find_rep(v.id);
        let w0 = self._unionfind.find_rep(w.id);
        self._depgraph.add_node(v0);
        self._depgraph.add_node(w0);
        if v0 == w0 {
            return;
        }
        if self._depgraph.has_edge(&v0, &w0) {
            return;
        }
        let (_, rep) = self._unionfind.union(v0, w0);
        debug_assert_eq!(self._unionfind.find_rep(v0), rep);
        debug_assert_eq!(self._unionfind.find_rep(w0), rep);
        if rep == v0 {
            self._depgraph.coalesce(w0, v0);
        } else {
            debug_assert_eq!(rep, w0);
            self._depgraph.coalesce(v0, w0);
        }
    }

    fn find_node_coloring(&mut self) {
        self._coloring = self
            ._depgraph
            .find_node_coloring()
            .into_iter()
            .map(|(value, color)| (value, color as u16))
            .collect();
    }

    fn getcolor(&mut self, v: Variable) -> Option<u16> {
        let rep = self._unionfind.find_rep(v.id);
        self._coloring.get(&rep).copied()
    }

    fn find_num_colors(&self) -> u16 {
        self._coloring.values().copied().max().map_or(0, |m| m + 1)
    }
}

/// `rpython/jit/codewriter/regalloc.py perform_register_allocation(graph, kind)`
/// — thin wrapper over `rpython/tool/algo/regalloc.py
/// perform_register_allocation(graph, consider_var, ListOfKind=())`.
///
/// Pyre bakes `consider_var` into the single `kind` filter because
/// `Kind` is a closed enum (Int/Ref/Float) whereas upstream's
/// `consider_var` is an open predicate over lltype concreteness.
/// `ListOfKind` is not a parameter because pyre has exactly one such
/// class (`FlowListOfKind`).
///
/// Invoked from production via `perform_register_allocation_all_kinds`
/// at `codewriter.rs:transform_graph_to_jitcode`, where its result
/// feeds the canonical `flatten_graph` splice regalloc, which colors
/// the production stream.  `coalesce_variables` runs here over
/// `link.args ↔ target.inputargs` pairs.
pub(super) fn perform_register_allocation(graph: &FlowGraph, kind: Kind) -> GraphAllocationResult {
    let mut allocator = RegAllocator::new(graph, kind);
    allocator.make_dependencies();
    allocator.coalesce_variables();
    allocator.find_node_coloring();

    let mut coloring = HashMap::default();
    // A variable met again already has its color, so only its first
    // occurrence asks the allocator.
    let mut record = |v: Variable| {
        if v.kind != Some(kind) {
            return;
        }
        if let std::collections::hash_map::Entry::Vacant(entry) = coloring.entry(v.id) {
            if let Some(color) = allocator.getcolor(v) {
                entry.insert(color);
            }
        }
    };
    for block in graph.iterblocks() {
        let block_borrow = block.borrow();
        // `Block.getvariables()` walked in place.
        let block_variables = block_borrow
            .inputargs
            .iter()
            .filter_map(FlowValue::as_variable)
            .chain(block_borrow.operations.iter().flat_map(|op| {
                op.args
                    .iter()
                    .flat_map(|arg| arg.variables())
                    .chain(op.result.as_ref().and_then(FlowValue::as_variable))
            }));
        for variable in block_variables {
            record(variable);
        }
        for link in &block_borrow.exits {
            let link_borrow = link.borrow();
            let link_variables = [link_borrow.last_exception, link_borrow.last_exc_value]
                .into_iter()
                .flatten()
                .chain(
                    link_borrow
                        .args
                        .iter()
                        .filter_map(|arg| arg.as_ref().and_then(FlowValue::as_variable)),
                );
            for v in link_variables {
                record(v);
            }
        }
    }

    GraphAllocationResult {
        coloring,
        num_colors: allocator.find_num_colors(),
    }
}

/// Each colored variable of `kind` paired with the representative
/// `coalesce_variables` merged it into.
pub fn coalesced_pairs(
    graph: &FlowGraph,
    kind: Kind,
) -> Vec<(super::flow::VariableId, super::flow::VariableId)> {
    let mut allocator = RegAllocator::new(graph, kind);
    allocator.make_dependencies();
    allocator.coalesce_variables();
    let ids: Vec<_> = allocator._unionfind.keys().copied().collect();
    ids.into_iter()
        .map(|id| (id, allocator._unionfind.find_rep(id)))
        .collect()
}

/// Run `perform_register_allocation` once per `Kind` and collect
/// the per-kind `GraphAllocationResult`s, mirroring
/// `rpython/jit/codewriter/codewriter.py:44-46`:
///
/// ```python
/// regallocs = {}
/// for kind in KINDS:
///     regallocs[kind] = perform_register_allocation(graph, kind)
/// ```
///
/// The resulting `[GraphAllocationResult; 3]` is indexed by
/// `Kind::index()` (`Int=0, Ref=1, Float=2`).  Upstream uses a Python
/// dict; pyre uses `[T; 3]`: the
/// RPython `KINDS` list has 3 statically-known entries so the dict
/// degenerates to a position-indexed array in any RPython-orthodox
/// port.  This is the input shape that the canonical
/// `flatten_graph(graph, regallocs, ...)` driver consumes.
pub fn perform_register_allocation_all_kinds(graph: &FlowGraph) -> [GraphAllocationResult; 3] {
    [
        perform_register_allocation(graph, Kind::Int),
        perform_register_allocation(graph, Kind::Ref),
        perform_register_allocation(graph, Kind::Float),
    ]
}

/// Mirrors `rpython/jit/codewriter/flatten.py enforce_input_args`
///
/// Walks the startblock's inputargs in source order; for each inputarg
/// of kind `K` whose current color in `regallocs[K]` does not equal
/// the next "real" color for that kind (`0, 1, 2, ...` per appearance),
/// invokes `swapcolors(realcol, curcol)` over the entire
/// `coloring` map (`rpython/tool/algo/regalloc.py`).
///
/// Upstream `flatten_graph` runs this immediately after
/// `regallocs[kind] = perform_register_allocation(graph, kind)` and
/// before `generate_ssa_form` walks links, so every downstream
/// observer sees the post-swap coloring.  Pyre's canonical
/// `flatten_graph` entry (`flatten.rs::flatten_graph`) and the
/// walker-side post-walk path both call this free function rather
/// than a `GraphFlattener` method: pyre's `get_register` closure
/// captures `&regallocs` immutably, so the `&mut regallocs`
/// swap must run BEFORE the closure is constructed.
pub fn enforce_input_args(graph: &FlowGraph, regallocs: &mut [GraphAllocationResult; 3]) {
    let inputargs = graph.startblock.borrow().inputargs.clone();
    // RPython `numkinds = {}` (flatten.py); pyre stores the per-kind
    // counter in a `[u16; 3]` array indexed by `Kind::index()`.
    let mut numkinds: [u16; 3] = [0; 3];
    for arg in &inputargs {
        let Some(v) = arg.as_variable() else { continue };
        let Some(kind) = v.kind else { continue };
        let kind_idx = kind.index();
        let realcol = numkinds[kind_idx];
        numkinds[kind_idx] = realcol + 1;
        let alloc = &mut regallocs[kind_idx];
        // Inputarg never appeared in any instruction — coloring
        // skipped it. Swap is unnecessary because no register refers
        // to its color.
        let Some(&curcol) = alloc.coloring.get(&v.id) else {
            continue;
        };
        if curcol == realcol {
            continue;
        }
        assert!(
            curcol > realcol,
            "enforce_input_args: inputarg color {} must be >= realcol {} \
             (regalloc.py invariant)",
            curcol,
            realcol,
        );
        // `flatten.py self.regallocs[kind].swapcolors(realcol, curcol)`.
        alloc.swapcolors(realcol, curcol);
    }
}

/// Per-kind coloring facts the assembler needs, packed for the
/// `codewriter.rs` production path.
///
/// `rename` carries a per-kind pre→post coloring map: `[Vec<u16>; 3]`
/// indexed by `Kind::index()`, each inner `Vec<u16>` indexed by the
/// pre-coloring slot and yielding the post-coloring color.  Entries
/// past the vector's length implicitly map to identity.  Mirrors
/// RPython's `(kind, pre) → post` dict at `codewriter.py:62-67`
/// projected onto pyre's u16 slot space.  The production path builds
/// this map empty: the canonical `flatten_graph` splice coloring is
/// the sole authority over the stream's register indices, so every
/// lookup resolves to identity.
///
/// `num_regs` carries the per-kind `max(color)+1` value the assembler
/// stores in `JitCode.num_regs_*` (codewriter.py:62-67).
pub(super) struct AllocationResult {
    pub rename: [Vec<u16>; 3],
    /// Per-kind `max(coloring)+1` indexed by `Kind::index()`.
    /// Mirrors RPython
    /// `codewriter.py:62-67 num_regs[kind]` — pyre's `KINDS` array
    /// of 3 statically-known kinds collapses the dict to `[u16; 3]`.
    pub num_regs: [u16; 3],
}

/// Lookup helper for the kind-indexed rename vec: returns the post
/// coloring for `pre`, falling back to identity when no rename was
/// recorded.
#[inline]
pub(super) fn rename_lookup(rename: &[Vec<u16>; 3], kind: Kind, pre: u16) -> u16 {
    rename[kind.index()]
        .get(pre as usize)
        .copied()
        .filter(|&p| p != u16::MAX)
        .unwrap_or(pre)
}

#[cfg(test)]
mod tests {
    use super::super::flatten::Kind;
    use super::super::flow::{
        Block, Constant, FlowListOfKind, FunctionGraph, Link, SpaceOperation, Variable, VariableId,
        push_op,
    };
    use super::*;

    fn flow_var(id: u32, kind: Kind) -> Variable {
        Variable::new(VariableId(id), kind)
    }

    #[test]
    fn all_kinds_driver_produces_regalloc_for_every_kind() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Build a graph with one variable per kind as startblock inputs,
        // and a returnblock that takes a single Int so the link has
        // matching arity.
        let v0 = flow_var(0, Kind::Int);
        let vr = flow_var(1, Kind::Ref);
        let vf = flow_var(2, Kind::Float);
        let start = Block::shared(vec![v0.into(), vr.into(), vf.into()]);
        let graph = FunctionGraph::new("all_kinds", start.clone(), Some(v0));
        start.closeblock(vec![
            Link::new(vec![v0.into()], Some(graph.returnblock.clone()), None).into_ref(),
        ]);

        let regallocs = perform_register_allocation_all_kinds(&graph);
        for &kind in &Kind::ALL {
            let result = &regallocs[kind.index()];
            // Each kind has at least one variable (Int: v0 twice via
            // return link; Ref: vr in startblock inputargs; Float: vf).
            // Colorings never exceed num_colors.
            assert!(
                result.num_colors >= 1,
                "kind {kind:?} expected at least one color, got {}",
                result.num_colors
            );
            for (_id, color) in &result.coloring {
                assert!(
                    *color < result.num_colors,
                    "kind {kind:?} color {color} exceeds num_colors {}",
                    result.num_colors
                );
            }
        }
    }

    #[test]
    fn graph_regalloc_reuses_color_for_non_overlapping_values() {
        let _test_gil = crate::TestGilGuard::acquire();
        let v0 = flow_var(0, Kind::Int);
        let v1 = flow_var(1, Kind::Int);
        let start = Block::shared(vec![v0.into()]);
        let graph = FunctionGraph::new("graph_regalloc", start.clone(), Some(v1));
        push_op(
            &start,
            SpaceOperation::new("same_as", vec![v0.into()], Some(v1.into()), 0),
        );
        start.closeblock(vec![
            Link::new(vec![v1.into()], Some(graph.returnblock.clone()), None).into_ref(),
        ]);

        let result = perform_register_allocation(&graph, Kind::Int);
        assert_eq!(result.coloring.get(&v0.id), result.coloring.get(&v1.id));
        assert_eq!(result.num_colors, 1);
    }

    #[test]
    fn a_live_marker_keeps_an_ssa_disjoint_link_pair_apart() {
        let _test_gil = crate::TestGilGuard::acquire();
        // v0 (inputarg) is copied into v1, and the link passes v0 to v2.
        // `_try_coalesce` merges v0 and v2.  A `-live-` op that keeps v2's
        // block carrying both v1 and v2 makes v1 and v2 interfere, so the
        // link pair (v1, v2) of the second edge stays apart.
        let build = |with_live_marker: bool| {
            let v0 = flow_var(0, Kind::Ref);
            let v1 = flow_var(1, Kind::Ref);
            let v2 = flow_var(2, Kind::Ref);
            let start = Block::shared(vec![v0.into()]);
            let graph = FunctionGraph::new("xslot_colive", start.clone(), None);
            let next = graph.new_block(vec![v2.into()]);
            start.closeblock(vec![
                Link::new(vec![v0.into()], Some(next.clone()), None).into_ref(),
            ]);
            push_op(
                &next,
                SpaceOperation::new("ref_copy", vec![v2.into()], Some(v1.into()), 0),
            );
            if with_live_marker {
                push_op(
                    &next,
                    SpaceOperation::new(
                        super::super::flatten::OPNAME_LIVE,
                        vec![v1.into(), v2.into()],
                        None,
                        0,
                    ),
                );
            }
            // Back edge: v1 replaces v2.
            next.closeblock(vec![
                Link::new(vec![v1.into()], Some(next.clone()), None).into_ref(),
            ]);
            let coloring = perform_register_allocation(&graph, Kind::Ref).coloring;
            (coloring[&v0.id], coloring[&v1.id], coloring[&v2.id])
        };
        let (v0, v1, v2) = build(false);
        assert_eq!((v0, v1), (v2, v2), "both link pairs coalesce");
        let (v0, v1, v2) = build(true);
        assert_eq!(v0, v2, "the pair that does not interfere coalesces");
        assert_ne!(v1, v2, "a co-live pair stays apart");
    }

    #[test]
    fn graph_regalloc_coalesces_goto_link_args_with_target_inputargs() {
        let _test_gil = crate::TestGilGuard::acquire();
        let v0 = flow_var(0, Kind::Int);
        let v1 = flow_var(1, Kind::Int);
        let start = Block::shared(vec![v0.into()]);
        let mut graph = FunctionGraph::new("graph_goto", start.clone(), None);
        let next = graph.new_block(vec![v1.into()]);
        start.closeblock(vec![
            Link::new(vec![v0.into()], Some(next.clone()), None).into_ref(),
        ]);
        next.closeblock(vec![
            Link::new(vec![v1.into()], Some(graph.returnblock.clone()), None).into_ref(),
        ]);

        let result = perform_register_allocation(&graph, Kind::Int);
        assert_eq!(result.coloring.get(&v0.id), result.coloring.get(&v1.id));
        assert_eq!(result.num_colors, 1);
    }

    #[test]
    fn graph_regalloc_seeds_exception_extravars_as_colorable_nodes() {
        let _test_gil = crate::TestGilGuard::acquire();
        let start = Block::shared(Vec::new());
        let mut graph = FunctionGraph::new("graph_exc", start.clone(), None);
        let target = graph.new_block(Vec::new());
        let exc_type = flow_var(10, Kind::Int);
        let mut link = Link::new(Vec::new(), Some(target), None);
        link.extravars(Some(exc_type), None);
        start.closeblock(vec![link.into_ref()]);

        let result = perform_register_allocation(&graph, Kind::Int);
        assert_eq!(result.coloring.get(&exc_type.id), Some(&0));
        assert_eq!(result.num_colors, 1);
    }

    #[test]
    fn graph_regalloc_marks_listofkind_args_as_uses() {
        let _test_gil = crate::TestGilGuard::acquire();
        let v0 = flow_var(0, Kind::Int);
        let v1 = flow_var(1, Kind::Int);
        let start = Block::shared(vec![v0.into()]);
        let graph = FunctionGraph::new("graph_listofkind", start.clone(), Some(v1));
        push_op(
            &start,
            SpaceOperation::new(
                "same_as",
                vec![Constant::signed(1).into()],
                Some(v1.into()),
                0,
            ),
        );
        push_op(
            &start,
            SpaceOperation::new(
                "consume",
                vec![FlowListOfKind::new(Kind::Int, vec![v0.into()]).into()],
                None,
                0,
            ),
        );
        start.closeblock(vec![
            Link::new(vec![v1.into()], Some(graph.returnblock.clone()), None).into_ref(),
        ]);

        let result = perform_register_allocation(&graph, Kind::Int);
        assert_ne!(result.coloring.get(&v0.id), result.coloring.get(&v1.id));
        assert_eq!(result.num_colors, 2);
    }

    /// `flatten.py enforce_input_args` parity at the graph
    /// allocator level: after the swap, every kind's startblock
    /// inputargs occupy colors `0, 1, 2, …` in source order.
    #[test]
    fn enforce_input_args_graph_side_normalises_inputarg_colors() {
        let _test_gil = crate::TestGilGuard::acquire();
        // 2 Ref inputargs + 1 Int inputarg, all live across an op
        // that defines fresh Variables of each kind so the chordal
        // coloring has to place every node on its own color.
        let a = flow_var(0, Kind::Ref);
        let b = flow_var(1, Kind::Ref);
        let i = flow_var(2, Kind::Int);
        let r0 = flow_var(10, Kind::Ref);
        let i0 = flow_var(11, Kind::Int);
        let start = Block::shared(vec![a.into(), b.into(), i.into()]);
        let mut graph = FunctionGraph::new("enforce_sim", start.clone(), None);
        push_op(
            &start,
            SpaceOperation::new("consume_ref", vec![a.into(), b.into()], Some(r0.into()), 0),
        );
        push_op(
            &start,
            SpaceOperation::new("consume_int", vec![i.into()], Some(i0.into()), 0),
        );
        let next = graph.new_block(vec![r0.into(), i0.into()]);
        start.closeblock(vec![
            Link::new(vec![r0.into(), i0.into()], Some(next), None).into_ref(),
        ]);

        let mut regallocs = perform_register_allocation_all_kinds(&graph);
        enforce_input_args(&graph, &mut regallocs);

        let ref_colors = &regallocs[Kind::Ref.index()].coloring;
        let int_colors = &regallocs[Kind::Int.index()].coloring;
        assert_eq!(
            ref_colors.get(&a.id).copied(),
            Some(0),
            "first Ref inputarg must occupy color 0 post-enforce_input_args"
        );
        assert_eq!(
            ref_colors.get(&b.id).copied(),
            Some(1),
            "second Ref inputarg must occupy color 1 post-enforce_input_args"
        );
        assert_eq!(
            int_colors.get(&i.id).copied(),
            Some(0),
            "first Int inputarg must occupy color 0 post-enforce_input_args"
        );
    }
}
