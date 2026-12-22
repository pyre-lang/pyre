//! Chordal graph coloring helper from `rpython/tool/algo/color.py`.

use std::hash::BuildHasherDefault;

use indexmap::IndexSet;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};

/// Nodes are compiler-internal identities — a flow-graph `Variable`, a jitcode
/// variable id — and upstream hashes them by object identity, so a probe there
/// is a pointer read.  `std`'s default `RandomState` runs SipHash-1-3 over the
/// key instead, and the chordal walk probes the adjacency of every node once
/// per node.  Iteration order is not observable: `getnodes` orders from the
/// `_all_nodes` insertion list, and the adjacency sets are only ever tested
/// for membership or folded into an order-independent accumulator.
type HashMap<K, V> = FxHashMap<K, V>;
type HashSet<T> = FxHashSet<T>;

/// `color.py` `DependencyGraph.neighbours` (`{node: set}`). Compact index is
/// assigned in `add_node` order so a dict keyed by a dense insertion key is a
/// Vec of per-node sets.
///
/// The public surface matches a `HashMap<N, HashSet<N>>` at the call sites
/// (`get` / `get_mut` / `contains_key` / `insert` / `remove` / `&self`
/// iteration): `majit-translate` `regalloc.rs` reads
/// `dg.neighbours.get(&w0).is_some_and(|ns| ns.contains(&v0))`.
#[derive(Debug, Clone)]
pub struct NeighbourMap<N: Eq + std::hash::Hash + Clone> {
    index: HashMap<N, usize>,
    sets: Vec<HashSet<N>>,
    keys: Vec<N>,
    live: Vec<bool>,
}

impl<N: Eq + std::hash::Hash + Clone> Default for NeighbourMap<N> {
    fn default() -> Self {
        Self {
            index: HashMap::default(),
            sets: Vec::new(),
            keys: Vec::new(),
            live: Vec::new(),
        }
    }
}

impl<N: Eq + std::hash::Hash + Clone> NeighbourMap<N> {
    pub fn get(&self, k: &N) -> Option<&HashSet<N>> {
        let i = *self.index.get(k)?;
        Some(&self.sets[i])
    }

    pub fn get_mut(&mut self, k: &N) -> Option<&mut HashSet<N>> {
        let i = *self.index.get(k)?;
        Some(&mut self.sets[i])
    }

    pub fn contains_key(&self, k: &N) -> bool {
        self.index.contains_key(k)
    }

    pub fn insert(&mut self, k: N, set: HashSet<N>) -> Option<HashSet<N>> {
        if let Some(&i) = self.index.get(&k) {
            return Some(std::mem::replace(&mut self.sets[i], set));
        }
        let i = self.sets.len();
        self.index.insert(k.clone(), i);
        self.keys.push(k);
        self.sets.push(set);
        self.live.push(true);
        None
    }

    pub fn remove(&mut self, k: &N) -> Option<HashSet<N>> {
        let i = self.index.remove(k)?;
        self.live[i] = false;
        Some(std::mem::take(&mut self.sets[i]))
    }
}

/// Iterator over live `(node, neighbour-set)` pairs in `add_node` order.
pub struct NeighbourMapIter<'a, N> {
    keys: &'a [N],
    sets: &'a [HashSet<N>],
    live: &'a [bool],
    pos: usize,
}

impl<'a, N> Iterator for NeighbourMapIter<'a, N> {
    type Item = (&'a N, &'a HashSet<N>);

    fn next(&mut self) -> Option<Self::Item> {
        while self.pos < self.live.len() {
            let i = self.pos;
            self.pos += 1;
            if self.live[i] {
                return Some((&self.keys[i], &self.sets[i]));
            }
        }
        None
    }
}

impl<'a, N: Eq + std::hash::Hash + Clone> IntoIterator for &'a NeighbourMap<N> {
    type Item = (&'a N, &'a HashSet<N>);
    type IntoIter = NeighbourMapIter<'a, N>;

    fn into_iter(self) -> Self::IntoIter {
        NeighbourMapIter {
            keys: &self.keys,
            sets: &self.sets,
            live: &self.live,
            pos: 0,
        }
    }
}

/// Interference graph for register allocation.
///
/// RPython: `color.py::DependencyGraph`.
///
/// Generic over the node identity type `N` so both
/// majit-translate (which keys nodes on
/// `flowspace::model::Variable` — upstream-orthodox
/// `tool/algo/regalloc.py:31 coloring: dict[Variable, int]`) and
/// the pyre CPython-bytecode codewriter
/// (`pyre/pyre-jit/src/jit/regalloc.rs`, which keys on
/// `pyre-jit-trace::flow::VariableId` for its detached-index IR)
/// can share the chordal coloring engine. Per-kind callers run the
/// coloring independently per kind (see `regalloc.py:8`).
///
/// Node identity must be `Eq + Hash + Clone`; the chordal walk
/// requires deterministic identity ordering from insertion order,
/// matching upstream's `_all_nodes` list.
#[derive(Debug, Clone)]
pub struct DependencyGraph<N: Eq + std::hash::Hash + Clone> {
    _all_nodes: Vec<N>,
    pub neighbours: NeighbourMap<N>,
}

impl<N: Eq + std::hash::Hash + Clone> Default for DependencyGraph<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N: Eq + std::hash::Hash + Clone> DependencyGraph<N> {
    pub fn new() -> Self {
        Self {
            _all_nodes: Vec::new(),
            neighbours: NeighbourMap::default(),
        }
    }

    pub fn add_node(&mut self, v: N) {
        if !self.neighbours.contains_key(&v) {
            self._all_nodes.push(v.clone());
            self.neighbours.insert(v, HashSet::default());
        }
    }

    pub fn add_edge(&mut self, v1: N, v2: N) {
        assert!(v1 != v2);
        // `neighbours[v1].add(v2)` — both endpoints must already be `add_node`d
        // (absent key panics, mirroring upstream's KeyError); `add_edge` does
        // not register nodes itself.
        self.neighbours.get_mut(&v1).unwrap().insert(v2.clone());
        self.neighbours.get_mut(&v2).unwrap().insert(v1);
    }

    /// `for n in others: add_edge(n, center)` without re-probing `center`'s
    /// bucket on every neighbour (`color.py` `DependencyGraph.add_edge`).
    pub fn add_star_edges(&mut self, center: N, others: impl IntoIterator<Item = N>) {
        let others: Vec<N> = others.into_iter().filter(|n| *n != center).collect();
        {
            let ns = self
                .neighbours
                .get_mut(&center)
                .expect("DependencyGraph node must exist");
            ns.reserve(others.len());
            for n in &others {
                ns.insert(n.clone());
            }
        }
        for n in others {
            self.neighbours
                .get_mut(&n)
                .expect("DependencyGraph node must exist")
                .insert(center.clone());
        }
    }

    /// RPython: `color.py::DependencyGraph.coalesce(vold, vnew)`.
    /// Folds `vold`'s adjacency list into `vnew` and removes `vold`.
    /// Used by `RegAllocator.coalesce_variables` after a successful
    /// union so the chordal coloring sees a single combined node.
    ///
    /// Upstream `neighbours[vnew].add(n)` for each former neighbour of
    /// `vold`; the port reserves `vnew`'s set once then rewrites each `n`.
    pub fn coalesce(&mut self, vold: N, vnew: N) {
        let old_neighbours = self
            .neighbours
            .remove(&vold)
            .expect("DependencyGraph.coalesce: old node must exist");
        {
            let new_neighbours = self
                .neighbours
                .get_mut(&vnew)
                .expect("DependencyGraph.coalesce: new node must exist");
            new_neighbours.reserve(old_neighbours.len());
            for n in &old_neighbours {
                assert!(vnew != *n);
                new_neighbours.insert(n.clone());
            }
        }
        for n in old_neighbours {
            let n_neighbours = self
                .neighbours
                .get_mut(&n)
                .expect("DependencyGraph.coalesce: neighbour node must exist");
            n_neighbours.remove(&vold);
            n_neighbours.insert(vnew.clone());
        }
    }

    /// RPython: `regalloc.py` `v0 not in dg.neighbours[w0]`.
    /// Returns true iff there is an interference edge between `v1` and `v2`.
    pub fn has_edge(&self, v1: &N, v2: &N) -> bool {
        self.neighbours.get(v1).is_some_and(|ns| ns.contains(v2))
    }

    pub fn getnodes(&self) -> Vec<N> {
        self._all_nodes
            .iter()
            .filter(|v| self.neighbours.contains_key(*v))
            .cloned()
            .collect()
    }

    /// RPython: `DependencyGraph.lexicographic_order()`.
    ///
    /// O(n²): each of the n iterations re-partitions every remaining node
    /// across `sigma`, independent of edge density. This is the codewriter-side
    /// super-linear compile cost. The O(V+E)
    /// lex-BFS (partition-refinement) rewrite that would remove it is
    /// deliberately declined to keep this a line-by-line port of `color.py`,
    /// which is identically O(n²); the quadratic term only manifests on
    /// pathologically large single-function graphs, not the small per-function
    /// graphs real code produces.
    ///
    /// `sigma`, upstream a list of lists, is kept as one flat run of items
    /// plus the length of each list in order, and every refinement writes the
    /// next `sigma` into a second pair of buffers that are then swapped in, so
    /// a step allocates nothing.
    ///
    /// The items of `sigma` are positions in `getnodes()`.  `x in neighb` is
    /// answered from `marked[x]`, the step at which `x` was last entered as a
    /// neighbour of the popped node, so a step looks up the popped node's
    /// neighbours once instead of probing its neighbour set for every
    /// remaining node.
    pub fn lexicographic_order(&self) -> Vec<N> {
        let nodes: IndexSet<N, BuildHasherDefault<FxHasher>> =
            self.getnodes().into_iter().collect();
        if nodes.is_empty() {
            return Vec::new();
        }
        let mut marked: Vec<usize> = vec![usize::MAX; nodes.len()];
        let mut sigma_items: Vec<usize> = (0..nodes.len()).rev().collect();
        let mut sigma_lens: Vec<usize> = vec![sigma_items.len()];
        let mut new_items: Vec<usize> = Vec::with_capacity(sigma_items.len());
        let mut new_lens: Vec<usize> = Vec::new();
        let mut s2: Vec<usize> = Vec::new();
        let mut result = Vec::with_capacity(nodes.len());
        while !sigma_lens.is_empty() && sigma_lens[0] != 0 {
            // `v = sigma[0].pop()`: the popped item is left out of the
            // first list when it is split below.
            let v = &nodes[sigma_items[sigma_lens[0] - 1]];
            let step = result.len();
            if let Some(neighb) = self.neighbours.get(v) {
                for n in neighb {
                    if let Some(x) = nodes.get_index_of(n) {
                        marked[x] = step;
                    }
                }
            }
            result.push(v.clone());
            new_items.clear();
            new_lens.clear();
            let mut start = 0;
            for (k, &len) in sigma_lens.iter().enumerate() {
                let end = start + len;
                let s = &sigma_items[start..if k == 0 { end - 1 } else { end }];
                start = end;
                // `s1` (the neighbours of `v`) goes straight into the new
                // `sigma`; `s2` waits in its own buffer to follow it.
                let s1_start = new_items.len();
                for &x in s {
                    if marked[x] == step {
                        new_items.push(x);
                    } else {
                        s2.push(x);
                    }
                }
                if new_items.len() != s1_start {
                    new_lens.push(new_items.len() - s1_start);
                }
                if !s2.is_empty() {
                    new_lens.push(s2.len());
                    new_items.append(&mut s2);
                }
            }
            std::mem::swap(&mut sigma_items, &mut new_items);
            std::mem::swap(&mut sigma_lens, &mut new_lens);
        }
        result
    }

    /// RPython: `DependencyGraph.size_of_largest_clique()`.
    ///
    /// Assumes the graph is chordal, as upstream does.
    pub fn size_of_largest_clique(&self) -> usize {
        let mut result = 0;
        let mut seen = HashSet::default();
        for v in self.lexicographic_order() {
            let mut num = 1;
            if let Some(neighbours) = self.neighbours.get(&v) {
                for n in neighbours {
                    if seen.contains(n) {
                        num += 1;
                    }
                }
            }
            result = result.max(num);
            seen.insert(v);
        }
        result
    }

    /// RPython: `DependencyGraph.find_node_coloring()`.
    /// Uses `HashSet<usize>` — no color limit (fixes u64 overflow).
    pub fn find_node_coloring(&self) -> HashMap<N, usize> {
        let mut result = HashMap::default();
        // Emptied per node rather than rebuilt.
        let mut forbidden: HashSet<usize> = HashSet::default();
        for v in self.lexicographic_order() {
            forbidden.clear();
            if let Some(neighbours) = self.neighbours.get(&v) {
                for n in neighbours {
                    if let Some(&color) = result.get(n) {
                        forbidden.insert(color);
                    }
                }
            }
            let mut num = 0;
            while forbidden.contains(&num) {
                num += 1;
            }
            result.insert(v, num);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph1() -> DependencyGraph<char> {
        let mut dg = DependencyGraph::new();
        for node in ['a', 'b', 'c', 'd', 'e'] {
            dg.add_node(node);
        }
        dg.add_edge('a', 'b');
        dg.add_edge('a', 'd');
        dg.add_edge('d', 'b');
        dg.add_edge('d', 'e');
        dg.add_edge('b', 'c');
        dg.add_edge('b', 'e');
        dg.add_edge('e', 'c');
        dg
    }

    #[test]
    fn lexicographic_order_matches_rpython_tests() {
        let dg = graph1();
        let order: String = dg.lexicographic_order().into_iter().collect();
        assert_eq!(order, "abdec");
    }

    #[test]
    fn lexicographic_order_empty_matches_rpython_tests() {
        let dg = DependencyGraph::<char>::new();
        assert_eq!(dg.lexicographic_order(), Vec::<char>::new());
    }

    #[test]
    #[should_panic]
    fn add_edge_requires_preregistered_nodes() {
        // `neighbours[v1].add(v2)` raises KeyError when a node was not
        // `add_node`d first; the caller must register nodes before edges.
        let mut dg = DependencyGraph::new();
        dg.add_edge('a', 'b');
    }

    #[test]
    fn size_of_largest_clique_matches_rpython_tests() {
        let dg = graph1();
        assert_eq!(dg.size_of_largest_clique(), 3);
    }

    #[test]
    fn find_node_coloring_matches_rpython_tests() {
        let dg = graph1();
        let coloring = dg.find_node_coloring();
        assert_eq!(coloring.len(), 5);
        let mut keys: Vec<_> = coloring.keys().copied().collect();
        keys.sort();
        assert_eq!(keys, vec!['a', 'b', 'c', 'd', 'e']);
        let mut values: Vec<_> = coloring.values().copied().collect();
        values.sort();
        values.dedup();
        assert_eq!(values, vec![0, 1, 2]);
        for (v1, v2s) in &dg.neighbours {
            for v2 in v2s {
                assert_ne!(coloring[v1], coloring[v2]);
            }
        }
    }

    #[test]
    fn find_node_coloring_empty_matches_rpython_tests() {
        let dg = DependencyGraph::<char>::new();
        assert!(dg.find_node_coloring().is_empty());
    }

    #[test]
    fn star_edges_and_coalesce_preserve_membership() {
        let mut dg = DependencyGraph::new();
        for x in 0u32..8 {
            dg.add_node(x);
        }
        dg.add_star_edges(0, 1u32..8);
        for x in 1u32..8 {
            assert!(dg.has_edge(&0, &x));
        }
        dg.coalesce(1, 2);
        assert!(!dg.neighbours.contains_key(&1));
        assert!(dg.has_edge(&0, &2));
        let coloring = dg.find_node_coloring();
        assert_eq!(coloring.len(), 7);
        for (v1, v2s) in &dg.neighbours {
            for v2 in v2s {
                assert_ne!(coloring[v1], coloring[v2]);
            }
        }
    }
}
