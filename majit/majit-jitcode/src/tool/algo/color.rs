//! Chordal graph coloring helper from `rpython/tool/algo/color.py`.

use rustc_hash::FxHashMap;

/// Nodes are compiler-internal identities — a flow-graph `Variable`, a jitcode
/// variable id — and upstream hashes them by object identity, so a probe there
/// is a pointer read.  `std`'s default `RandomState` runs SipHash-1-3 over the
/// key instead.  Nothing iterates these tables.
type HashMap<K, V> = FxHashMap<K, V>;

/// One value of `color.py` `DependencyGraph.neighbours`: the set of a node's
/// neighbours, by node number.
///
/// A graph has far more edges than nodes and `coalesce` rewrites whole sets,
/// so the set is a bitmap.  Only the non-zero words are kept, sorted by word
/// number: most nodes interfere with nodes added next to them, and a full
/// bitmap per node would grow with the square of the node count.
#[derive(Debug, Clone, Default)]
struct NodeSet {
    words: Vec<(u32, u64)>,
}

impl NodeSet {
    fn split(i: usize) -> (u32, u64) {
        ((i / 64) as u32, 1 << (i % 64))
    }

    /// Where word `w` is, or where it would go.
    fn find(&self, w: u32) -> Result<usize, usize> {
        // Nodes are numbered as they are added, so the last word is the one
        // asked for most.
        match self.words.last() {
            Some(&(last, _)) if last == w => Ok(self.words.len() - 1),
            Some(&(last, _)) if last > w => self.words.binary_search_by_key(&w, |&(n, _)| n),
            _ => Err(self.words.len()),
        }
    }

    fn insert_word(&mut self, w: u32, bits: u64) {
        match self.find(w) {
            Ok(at) => self.words[at].1 |= bits,
            Err(at) => self.words.insert(at, (w, bits)),
        }
    }

    fn insert(&mut self, i: usize) {
        let (w, bit) = Self::split(i);
        self.insert_word(w, bit);
    }

    fn remove(&mut self, i: usize) {
        let (w, bit) = Self::split(i);
        if let Ok(at) = self.find(w) {
            self.words[at].1 &= !bit;
            if self.words[at].1 == 0 {
                self.words.remove(at);
            }
        }
    }

    fn contains(&self, i: usize) -> bool {
        let (w, bit) = Self::split(i);
        self.find(w).is_ok_and(|at| self.words[at].1 & bit != 0)
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().flat_map(|&(w, bits)| {
            let mut rest = bits;
            std::iter::from_fn(move || {
                (rest != 0).then(|| {
                    let bit = rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                    w as usize * 64 + bit
                })
            })
        })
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
    /// Node numbers in the order `add_node` appended them. A node added again
    /// after `coalesce` popped it is appended again.
    _all_nodes: Vec<usize>,
    /// The node of each number.
    nodes: Vec<N>,
    /// The number of each node.
    index: HashMap<N, usize>,
    /// `neighbours[v]`, at `v`'s number; `None` once `coalesce` popped `v`.
    neighbours: Vec<Option<NodeSet>>,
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
            nodes: Vec::new(),
            index: HashMap::default(),
            neighbours: Vec::new(),
        }
    }

    /// Number of `v`, which must be a node of the graph (`neighbours[v]`
    /// raises KeyError otherwise).
    fn number(&self, v: &N) -> usize {
        let i = *self.index.get(v).expect("node used before add_node");
        assert!(
            self.neighbours[i].is_some(),
            "DependencyGraph node was coalesced away"
        );
        i
    }

    fn neighbours_at(&mut self, i: usize) -> &mut NodeSet {
        self.neighbours[i]
            .as_mut()
            .expect("DependencyGraph node was coalesced away")
    }

    pub fn add_node(&mut self, v: N) {
        match self.index.entry(v) {
            std::collections::hash_map::Entry::Occupied(at) => {
                let i = *at.get();
                if self.neighbours[i].is_none() {
                    self._all_nodes.push(i);
                    self.neighbours[i] = Some(NodeSet::default());
                }
            }
            std::collections::hash_map::Entry::Vacant(at) => {
                let i = self.nodes.len();
                self._all_nodes.push(i);
                self.nodes.push(at.key().clone());
                self.neighbours.push(Some(NodeSet::default()));
                at.insert(i);
            }
        }
    }

    pub fn add_edge(&mut self, v1: N, v2: N) {
        assert!(v1 != v2);
        // `neighbours[v1].add(v2)`: an absent key is a KeyError.
        let (i1, i2) = (self.number(&v1), self.number(&v2));
        self.neighbours_at(i1).insert(i2);
        self.neighbours_at(i2).insert(i1);
    }

    /// `for n in others: add_edge(n, center)`, looking `center` up once.
    /// `center` itself is skipped.
    pub fn add_star_edges(&mut self, center: N, others: impl IntoIterator<Item = N>) {
        let c = self.number(&center);
        let mut center_neighbours = std::mem::take(self.neighbours_at(c));
        for n in others {
            let i = self.number(&n);
            if i != c {
                center_neighbours.insert(i);
                self.neighbours_at(i).insert(c);
            }
        }
        *self.neighbours_at(c) = center_neighbours;
    }

    /// RPython: `color.py::DependencyGraph.coalesce(vold, vnew)`.
    /// Folds `vold`'s adjacency list into `vnew` and removes `vold`.
    /// Used by `RegAllocator.coalesce_variables` after a successful
    /// union so the chordal coloring sees a single combined node.
    pub fn coalesce(&mut self, vold: N, vnew: N) {
        let (old, new) = (self.number(&vold), self.number(&vnew));
        let old_neighbours = self.neighbours[old].take().expect("number checked it");
        assert!(old != new && !old_neighbours.contains(new));
        for n in old_neighbours.iter() {
            let n_neighbours = self.neighbours_at(n);
            n_neighbours.remove(old);
            n_neighbours.insert(new);
        }
        let new_neighbours = self.neighbours_at(new);
        for &(w, bits) in &old_neighbours.words {
            new_neighbours.insert_word(w, bits);
        }
    }

    /// RPython: `regalloc.py` `v0 not in dg.neighbours[w0]`.
    /// Returns true iff there is an interference edge between `v1` and `v2`.
    pub fn has_edge(&self, v1: &N, v2: &N) -> bool {
        let (Some(&i1), Some(&i2)) = (self.index.get(v1), self.index.get(v2)) else {
            return false;
        };
        self.neighbours[i1]
            .as_ref()
            .is_some_and(|neighbours| neighbours.contains(i2))
    }

    /// `getnodes()` by number.
    fn live_numbers(&self) -> impl DoubleEndedIterator<Item = usize> + '_ {
        let all_nodes = self._all_nodes.iter().copied();
        all_nodes.filter(|&i| self.neighbours[i].is_some())
    }

    fn neighbours_of(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        self.neighbours[i].iter().flat_map(NodeSet::iter)
    }

    pub fn getnodes(&self) -> Vec<N> {
        self.live_numbers().map(|i| self.nodes[i].clone()).collect()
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
    /// The items of `sigma` are node numbers.  `x in neighb` is
    /// answered from `marked[x]`, the step at which `x` was last entered as a
    /// neighbour of the popped node, so a step walks the popped node's
    /// neighbours once instead of probing its neighbour set for every
    /// remaining node.
    pub fn lexicographic_order(&self) -> Vec<N> {
        self.lexicographic_numbers()
            .into_iter()
            .map(|i| self.nodes[i].clone())
            .collect()
    }

    /// `lexicographic_order()` by number.
    fn lexicographic_numbers(&self) -> Vec<usize> {
        let mut sigma_items: Vec<usize> = self.live_numbers().rev().collect();
        if sigma_items.is_empty() {
            return Vec::new();
        }
        let mut result = Vec::with_capacity(sigma_items.len());
        let mut marked: Vec<usize> = vec![usize::MAX; self.nodes.len()];
        let mut sigma_lens: Vec<usize> = vec![sigma_items.len()];
        let mut new_items: Vec<usize> = Vec::with_capacity(sigma_items.len());
        let mut new_lens: Vec<usize> = Vec::new();
        let mut s2: Vec<usize> = Vec::new();
        while !sigma_lens.is_empty() && sigma_lens[0] != 0 {
            // `v = sigma[0].pop()`: the popped item is left out of the
            // first list when it is split below.
            let v = sigma_items[sigma_lens[0] - 1];
            let step = result.len();
            for x in self.neighbours_of(v) {
                marked[x] = step;
            }
            result.push(v);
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
        let mut seen = vec![false; self.nodes.len()];
        for v in self.lexicographic_numbers() {
            let num = 1 + self.neighbours_of(v).filter(|&n| seen[n]).count();
            result = result.max(num);
            seen[v] = true;
        }
        result
    }

    /// RPython: `DependencyGraph.find_node_coloring()`.
    /// `forbidden[c]` is the last step whose node had a neighbour of color
    /// `c`, standing for bit `c` of upstream's `forbidden` long, so the number
    /// of colors is not limited by a word size.
    pub fn find_node_coloring(&self) -> HashMap<N, usize> {
        let order = self.lexicographic_numbers();
        let mut colors: Vec<Option<usize>> = vec![None; self.nodes.len()];
        let mut forbidden: Vec<usize> = Vec::new();
        for (step, &v) in order.iter().enumerate() {
            for color in self.neighbours_of(v).filter_map(|n| colors[n]) {
                forbidden[color] = step;
            }
            let num = forbidden
                .iter()
                .position(|&last| last != step)
                .unwrap_or(forbidden.len());
            if num == forbidden.len() {
                forbidden.push(usize::MAX);
            }
            colors[v] = Some(num);
        }
        order
            .into_iter()
            .filter_map(|v| Some((self.nodes[v].clone(), colors[v]?)))
            .collect()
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

    fn assert_neighbours_differ<N: Eq + std::hash::Hash + Clone + std::fmt::Debug>(
        dg: &DependencyGraph<N>,
        coloring: &HashMap<N, usize>,
    ) {
        for v1 in dg.getnodes() {
            for v2 in dg.getnodes() {
                if dg.has_edge(&v1, &v2) {
                    assert_ne!(coloring[&v1], coloring[&v2], "{v1:?} and {v2:?}");
                }
            }
        }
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
    #[should_panic(expected = "add_node")]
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
        assert_neighbours_differ(&dg, &coloring);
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
        assert!(!dg.getnodes().contains(&1));
        assert!(dg.has_edge(&0, &2));
        let coloring = dg.find_node_coloring();
        assert_eq!(coloring.len(), 7);
        assert_neighbours_differ(&dg, &coloring);
    }

    /// `color.py` transcribed onto plain sets, to compare the bitmap against.
    #[derive(Default)]
    struct SetGraph {
        all_nodes: Vec<u32>,
        neighbours: std::collections::BTreeMap<u32, std::collections::BTreeSet<u32>>,
    }

    impl SetGraph {
        fn add_node(&mut self, v: u32) {
            if !self.neighbours.contains_key(&v) {
                self.all_nodes.push(v);
                self.neighbours.insert(v, Default::default());
            }
        }

        fn add_edge(&mut self, a: u32, b: u32) {
            self.neighbours.get_mut(&a).unwrap().insert(b);
            self.neighbours.get_mut(&b).unwrap().insert(a);
        }

        fn coalesce(&mut self, vold: u32, vnew: u32) {
            for n in self.neighbours.remove(&vold).unwrap() {
                let ns = self.neighbours.get_mut(&n).unwrap();
                ns.remove(&vold);
                ns.insert(vnew);
                self.neighbours.get_mut(&vnew).unwrap().insert(n);
            }
        }

        fn getnodes(&self) -> Vec<u32> {
            let live = |v: &&u32| self.neighbours.contains_key(*v);
            self.all_nodes.iter().filter(live).copied().collect()
        }

        fn lexicographic_order(&self) -> Vec<u32> {
            let mut order = Vec::new();
            let mut sigma = vec![self.getnodes().into_iter().rev().collect::<Vec<_>>()];
            while sigma.first().is_some_and(|s| !s.is_empty()) {
                let v = sigma[0].pop().unwrap();
                order.push(v);
                sigma = sigma
                    .into_iter()
                    .flat_map(|s| {
                        let (s1, s2): (Vec<_>, Vec<_>) =
                            s.into_iter().partition(|x| self.neighbours[&v].contains(x));
                        [s1, s2]
                    })
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            order
        }

        fn find_node_coloring(&self) -> HashMap<u32, usize> {
            let mut result = HashMap::default();
            for v in self.lexicographic_order() {
                let taken: Vec<usize> = self.neighbours[&v]
                    .iter()
                    .filter_map(|n| result.get(n).copied())
                    .collect();
                let num = (0..).find(|c| !taken.contains(c)).unwrap();
                result.insert(v, num);
            }
            result
        }
    }

    #[test]
    fn a_node_added_again_after_coalesce_is_appended() {
        let mut dg = DependencyGraph::new();
        dg.add_node('a');
        dg.add_node('b');
        dg.coalesce('a', 'b');
        dg.add_node('a');
        assert_eq!(dg.getnodes(), ['a', 'b', 'a']);
    }

    #[test]
    fn matches_plain_sets_through_random_edges_and_coalesces() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rand = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % u64::from(n)) as u32
        };
        for round in 0..60 {
            let n = 2 + rand(300);
            let mut dg = DependencyGraph::new();
            let mut sets = SetGraph::default();
            // Node values unrelated to the order they are added in.
            let value = |i: u32| (i * 7919) % 100_003;
            for i in 0..n {
                dg.add_node(value(i));
                sets.add_node(value(i));
                // Neighbours added next to the node, and one far away.
                let mut others: Vec<u32> = (0..rand(12)).map(|_| i - rand(i.min(20) + 1)).collect();
                others.push(rand(i + 1));
                others.retain(|&o| o != i);
                dg.add_star_edges(value(i), others.iter().map(|&o| value(o)));
                for o in others {
                    sets.add_edge(value(i), value(o));
                }
            }
            for _ in 0..n {
                let live = sets.getnodes();
                let a = live[rand(live.len() as u32) as usize];
                let b = live[rand(live.len() as u32) as usize];
                assert_eq!(dg.has_edge(&a, &b), sets.neighbours[&a].contains(&b));
                if a != b && !dg.has_edge(&a, &b) {
                    dg.coalesce(a, b);
                    sets.coalesce(a, b);
                    assert!(!dg.has_edge(&a, &b));
                    if rand(8) == 0 {
                        // The popped node comes back without its edges.
                        dg.add_node(a);
                        sets.add_node(a);
                        dg.add_edge(a, b);
                        sets.add_edge(a, b);
                    }
                }
            }
            assert_eq!(dg.getnodes(), sets.getnodes(), "round {round}");
            assert_eq!(dg.lexicographic_order(), sets.lexicographic_order());
            assert_eq!(dg.find_node_coloring(), sets.find_node_coloring());
        }
    }
}
