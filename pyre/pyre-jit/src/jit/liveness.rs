//! Line-by-line port of `rpython/jit/codewriter/liveness.py`.
//!
//! The encoder/decoder helpers (`encode_offset`, `decode_offset`,
//! `encode_liveness`, `LivenessIterator`, `OFFSET_SIZE`) already live in
//! `majit_jitcode::liveness`; this module re-exports them and adds the
//! `compute_liveness` / `remove_repeated_live` passes operating on the
//! pyre-local `SSARepr` from `super::flatten`.
//!
//! RPython's `liveness.py` works on an untyped list of Python tuples. The
//! pyre port walks the typed `Insn` enum instead, but the ordering, case
//! analysis, and set-update semantics reproduce `liveness.py`
//! line-for-line.

use std::collections::{HashMap, HashSet};

use rustc_hash::{FxHashMap, FxHashSet};

use super::flatten::{DescrOperand, Insn, Operand, Register, SSARepr, TLabel};

pub use majit_jitcode::liveness::{
    LivenessIterator, OFFSET_SIZE, decode_offset, encode_liveness, encode_offset,
};

/// `liveness.py` `def compute_liveness(ssarepr)`.
///
/// Python:
/// ```py
/// def compute_liveness(ssarepr):
///     label2alive = {}
///     while _compute_liveness_must_continue(ssarepr, label2alive):
///         pass
///     remove_repeated_live(ssarepr)
/// ```
pub fn compute_liveness(ssarepr: &mut SSARepr) {
    let _ = compute_liveness_with_remap_internal(ssarepr);
}

/// pyre walker bridge — resolves the post-merge SSARepr index of each
/// Python PC's `-live-` marker.  Internal-only helper that supports
/// pyre's per-PC `-live-` emission (TODO: deviates from upstream RPython,
/// which emits `-live-` only at JIT-relevant block boundaries).
///
/// `walker_tracked_pc_live_indices[py_pc]` is the pre-merge SSARepr
/// position the walker recorded for Python PC `py_pc`'s `-live-`
/// marker.  This function:
/// 1. Runs `compute_liveness` (which calls `remove_repeated_live`).
/// 2. Returns `live_markers[py_pc]` = post-merge SSARepr index of the
///    surviving `-live-` marker for Python PC `py_pc`, ready to be
///    translated to a byte offset by the assembler for runtime
///    `pc_map` resolution.
///
/// `remove_repeated_live` may fold adjacent walker-recorded `-live-`
/// markers into one survivor.  Multiple PCs in such a fold map to
/// the same post-merge index; `filter_liveness_in_place` emits the
/// UNION of per-PC narrowed sets at that index, so the shared marker
/// is a safe conservative superset for any PC in the fold.
pub(super) fn compute_liveness_with_pc_anchors(
    ssarepr: &mut SSARepr,
    walker_tracked_pc_live_indices: &[usize],
    after_call_anchors: &[Option<usize>],
) -> (
    Vec<usize>,
    Vec<Option<usize>>,
    Vec<usize>,
    HashMap<String, HashSet<Register>>,
) {
    // `remove_repeated_live` folds adjacent `-live-` markers freely,
    // matching upstream `liveness.py` semantics.  Multiple Python PCs
    // may share a post-merge marker index; `filter_liveness_in_place`
    // groups PCs by `insn_idx` and writes the UNION of per-PC narrowed
    // sets, so per-PC pc_map dispatch reads a conservative superset.
    //
    // `after_call_anchors[py_pc]` carries the pre-merge index of the
    // post-`residual_call` `-live-` (the one immediately preceding a
    // `catch_exception`) for canraise opcodes, `None` otherwise.  Each
    // such marker is a lone live followed by `catch_exception`, so it
    // never folds and `remap` maps it to its own surviving position —
    // resolving the after-residual-call resume target through the same
    // `remove_repeated_live` remap as the per-PC start markers.
    let (remap, label2alive) = compute_liveness_with_remap_internal(ssarepr);
    let live_markers = walker_tracked_pc_live_indices
        .iter()
        .map(|&old| remap[old])
        .collect();
    let after_call = after_call_anchors
        .iter()
        .map(|entry| entry.map(|old| remap[old]))
        .collect();
    // The remap is returned so the caller can translate further pre-merge
    // stream positions (e.g. `pc_first_insn_pos`) through the same
    // `remove_repeated_live` rewrite.
    (live_markers, after_call, remap, label2alive)
}

fn intern_label_names(ssarepr: &SSARepr) -> FxHashMap<String, usize> {
    let mut ids = FxHashMap::default();
    for insn in &ssarepr.insns {
        if let Insn::Label(label) = insn
            && !ids.contains_key(&label.name)
        {
            let id = ids.len();
            ids.insert(label.name.clone(), id);
        }
    }
    ids
}

fn compute_liveness_with_remap_internal(
    ssarepr: &mut SSARepr,
) -> (Vec<usize>, HashMap<String, HashSet<Register>>) {
    let name_ids = intern_label_names(ssarepr);
    let mut label2alive_vec: Vec<Option<HashSet<Register>>> =
        (0..name_ids.len()).map(|_| None).collect();
    while _compute_liveness_must_continue(ssarepr, &name_ids, &mut label2alive_vec) {}
    let remap = remove_repeated_live_with_remap_internal(ssarepr);
    let mut label2alive = HashMap::with_capacity(name_ids.len());
    for (name, id) in name_ids {
        label2alive.insert(name, label2alive_vec[id].take().unwrap_or_default());
    }
    (remap, label2alive)
}

/// `liveness.py` `_compute_liveness_must_continue(ssarepr, label2alive)`.
///
/// Walks the instruction list backwards, maintaining the set of live
/// registers at each point. When a `-live-` marker is reached, the set
/// is snapshot into the marker's argument list (the "expansion" described
/// in the module docstring).
///
/// Returns `True` iff any `label2alive[label]` grew during this pass —
/// the caller iterates to fixpoint.
fn _compute_liveness_must_continue(
    ssarepr: &mut SSARepr,
    name_ids: &FxHashMap<String, usize>,
    label2alive: &mut [Option<HashSet<Register>>],
) -> bool {
    // `liveness.py` `alive = set()`.  Its iteration order only fixes the
    // order of a `-live-` marker's registers, which every reader treats as
    // a set.
    let mut alive: FxHashSet<Register> = FxHashSet::default();
    // `liveness.py` `must_continue = False`.
    let mut must_continue = false;

    // `liveness.py` `def follow_label(lbl)`.
    //
    // Captured closures in Rust fight the borrow checker, so the helper
    // is inlined at its two call sites (`-live-` TLabels, and regular-
    // instruction TLabels / SwitchDictDescr). Inlining preserves the
    // `alive_at_point = label2alive.get(lbl.name, ()); alive.update(...)`
    // semantic exactly. Names are interned once per `compute_liveness`
    // so a pass is a vec index, not a `HashMap<String, _>` probe.
    #[inline]
    fn follow_label(
        alive: &mut FxHashSet<Register>,
        name_ids: &FxHashMap<String, usize>,
        label2alive: &[Option<HashSet<Register>>],
        lbl: &TLabel,
    ) {
        if let Some(&id) = name_ids.get(&lbl.name)
            && let Some(alive_at_point) = label2alive[id].as_ref()
        {
            alive.extend(alive_at_point.iter().copied());
        }
    }

    // `liveness.py` `for i in range(len(ssarepr.insns)-1, -1, -1):`.
    for i in (0..ssarepr.insns.len()).rev() {
        // `liveness.py` `insn = ssarepr.insns[i]`.  Borrowed: the one
        // write back, `ssarepr.insns[i] = ...` below, comes
        // after the last read of `insn`.
        let insn = &ssarepr.insns[i];

        // `liveness.py` `if isinstance(insn[0], Label)`.
        if let Insn::Label(label) = insn {
            let id = *name_ids
                .get(&label.name)
                .expect("Label name interned before the liveness walk");
            // `label2alive.setdefault(insn[0].name, set())` on first visit.
            let alive_at_point = label2alive[id].get_or_insert_with(HashSet::new);
            // `liveness.py` `prevlength = len(alive_at_point)`.
            let prevlength = alive_at_point.len();
            // `liveness.py` `alive_at_point.update(alive)`.
            alive_at_point.extend(alive.iter().copied());
            // `liveness.py:40-41`.
            if prevlength != alive_at_point.len() {
                must_continue = true;
            }
            // `liveness.py:42` `continue`.
            continue;
        }

        // `liveness.py` `if insn[0] == '-live-':`.
        if let Some(args) = insn.live_args() {
            // `liveness.py:45` `labels = []`.
            let mut labels: Vec<Operand> = Vec::new();
            // `liveness.py:46-51` — iterate args, add registers to alive,
            // follow TLabels, and remember the TLabels for the rewrite.
            for x in args {
                match x {
                    Operand::Register(reg) => {
                        // `liveness.py:47-48`.
                        alive.insert(*reg);
                    }
                    Operand::TLabel(lbl) => {
                        // `liveness.py:49-51`.
                        follow_label(&mut alive, name_ids, label2alive, lbl);
                        labels.push(Operand::TLabel(lbl.clone()));
                    }
                    _ => {}
                }
            }
            // `liveness.py:52`:
            //   ssarepr.insns[i] = insn[:1] + tuple(alive) + tuple(labels)
            //
            // The first slot is the `-live-` tag itself (preserved by
            // constructing another `Insn::live(...)`), followed by the
            // alive set, followed by the labels.
            let mut new_args: Vec<Operand> = alive.iter().copied().map(Operand::Register).collect();
            new_args.extend(labels);
            ssarepr.insns[i] = Insn::live(new_args);
            // `liveness.py:53` `continue`.
            continue;
        }

        // `liveness.py` `if insn[0] == '---':`.
        if let Insn::Unreachable = insn {
            // `liveness.py:56` `alive = set()`.
            alive.clear();
            // `liveness.py:57` `continue`.
            continue;
        }

        // Regular instruction (`liveness.py:59-78`).
        //
        // `liveness.py:59-65` pre-strips the `-> result` suffix: the
        // trailing `'->', reg` pair means `reg` is defined here, so we
        // `alive.discard(reg)` and drop the last two slots before
        // consuming operands.
        let (args, result) = match insn {
            Insn::Op { args, result, .. } => (args.as_slice(), result),
            // `Label`, `-live-` (via `live_args`), and `Unreachable`
            // were handled above.
            _ => unreachable!("non-Op insn after branches"),
        };
        if let Some(reg) = result {
            // `liveness.py:63-64`
            //   assert isinstance(reg, Register)
            //   alive.discard(reg)
            alive.remove(reg);
        }
        // `liveness.py:67-78` — scan remaining args, add register reads
        // to alive, recurse through ListOfKind, and follow TLabels /
        // SwitchDictDescr label tables.
        for x in args {
            match x {
                Operand::Register(reg) => {
                    // `liveness.py:68-69`.
                    alive.insert(*reg);
                }
                Operand::ListOfKind(lst) => {
                    // `liveness.py:70-73`.
                    for y in &lst.content {
                        if let Operand::Register(reg) = y {
                            alive.insert(*reg);
                        }
                    }
                }
                Operand::TLabel(lbl) => {
                    // `liveness.py:74-75`.
                    follow_label(&mut alive, name_ids, label2alive, lbl);
                }
                Operand::Descr(rc) => match &**rc {
                    DescrOperand::SwitchDict(descr) => {
                        // `liveness.py:76-78`:
                        //   elif isinstance(x, SwitchDictDescr):
                        //       for key, label in x._labels:
                        //           follow_label(label)
                        for (_, label) in &descr.labels {
                            follow_label(&mut alive, name_ids, label2alive, label);
                        }
                    }
                    DescrOperand::JitCode(_)
                    | DescrOperand::Bh(_)
                    | DescrOperand::CallDescrStub(_)
                    | DescrOperand::VableArrayField(_)
                    | DescrOperand::VableArray(_)
                    | DescrOperand::VableStaticField(_) => {
                        // RPython `liveness.py:59-78` ignores non-`SwitchDictDescr`
                        // descrs — they contribute no control-flow edges.
                        // The residual-call CallDescr, `VableArrayField` /
                        // `VableArray`, and `VableStaticField` carry no
                        // control-flow edges.
                    }
                },
                _ => {}
            }
        }
    }

    must_continue
}

/// `live[1:]` element type, the Rust stand-in for the Python-side
/// heterogeneous tuple that `liveness.py:111-113` unions into a `set()`.
///
/// RPython's `liveset = set(); liveset.update(live[1:])` consumes any
/// element appearing in a `-live-` tuple after the opname slot — that
/// includes `Register` objects (always expanded by
/// `_compute_liveness_must_continue`) and `TLabel` objects (the
/// `labels` list preserved at `liveness.py`). Rust needs a single
/// hashable type to back the same `HashSet` semantics.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum LiveItem {
    Register(Register),
    TLabel(TLabel),
}

impl LiveItem {
    fn from_operand(op: &Operand) -> Option<Self> {
        match op {
            Operand::Register(r) => Some(Self::Register(*r)),
            Operand::TLabel(t) => Some(Self::TLabel(t.clone())),
            _ => None,
        }
    }

    fn into_operand(self) -> Operand {
        match self {
            Self::Register(r) => Operand::Register(r),
            Self::TLabel(t) => Operand::TLabel(t),
        }
    }
}

/// `liveness.py` `def remove_repeated_live(ssarepr)`.
///
/// Merges runs of consecutive `-live-` markers (optionally with intervening
/// `Label` markers) into a single `-live-` whose arguments are the union
/// of all collapsed markers.
pub fn remove_repeated_live(ssarepr: &mut SSARepr) {
    let _ = remove_repeated_live_with_remap_internal(ssarepr);
}

/// Internal `remove_repeated_live` variant returning a position remap.
///
/// `remap[old_idx] = new_idx`: indices that survived map to their
/// rebuilt position; indices folded into a preceding `-live-` map to
/// the surviving marker's new index.  The remap is consumed by
/// `compute_liveness_with_pc_anchors` to resolve each Python PC's
/// post-merge marker offset for `pc_map` dispatch.
fn remove_repeated_live_with_remap_internal(ssarepr: &mut SSARepr) -> Vec<usize> {
    // `liveness.py:83-85` `last_i_pos = None; i = 0; res = []`.
    let mut res: Vec<Insn> = Vec::with_capacity(ssarepr.insns.len());
    let mut remap: Vec<usize> = vec![0usize; ssarepr.insns.len()];
    // `res` replaces `ssarepr.insns` wholesale below, so each instruction is
    // moved out of the old list instead of copied.
    let mut insns = std::mem::take(&mut ssarepr.insns)
        .into_iter()
        .enumerate()
        .peekable();

    while let Some((i, insn)) = insns.next() {
        // `liveness.py:88-91`.
        if !insn.is_live() {
            remap[i] = res.len();
            res.push(insn);
            continue;
        }
        // `liveness.py:92-95` — collect `lives` and `labels` runs.
        let mut labels: Vec<Insn> = Vec::new();
        let mut label_old_positions: Vec<usize> = Vec::new();
        let mut lives: Vec<Insn> = vec![insn];
        let mut live_old_positions: Vec<usize> = vec![i];

        // `liveness.py:97-106` inner loop.
        while let Some((_, next)) = insns.peek() {
            let is_live = next.is_live();
            if !is_live && !matches!(next, Insn::Label(_)) {
                break;
            }
            let (pos, next) = insns.next().expect("peeked above");
            if is_live {
                live_old_positions.push(pos);
                lives.push(next);
            } else {
                label_old_positions.push(pos);
                labels.push(next);
            }
        }

        // `liveness.py:107-110`.
        if lives.len() == 1 {
            for (k, label) in labels.into_iter().enumerate() {
                remap[label_old_positions[k]] = res.len();
                res.push(label);
            }
            remap[live_old_positions[0]] = res.len();
            res.push(lives.into_iter().next().unwrap());
            continue;
        }

        // `liveness.py:111-115` — union of all live sets.
        //
        // RPython `live[1:]` includes every tuple element after the
        // `-live-` tag: Register objects expanded by the backward pass
        // and any TLabel objects that survived from the original marker
        // (`liveness.py:44-52`). Both must be dedup'd by identity and
        // re-emitted, otherwise the merged marker loses control-flow
        // edges — this drops `L1` in `test_live_with_label` /
        // `test_live_duplicate`.
        let mut liveset: HashSet<LiveItem> = HashSet::new();
        for live in &lives {
            if let Some(args) = live.live_args() {
                for a in args {
                    if let Some(item) = LiveItem::from_operand(a) {
                        liveset.insert(item);
                    }
                }
            }
        }
        for (k, label) in labels.into_iter().enumerate() {
            remap[label_old_positions[k]] = res.len();
            res.push(label);
        }
        // `liveness.py` `res.append(('-live-', ) + tuple(sorted(liveset)))`.
        //
        // Python's `sorted(set_of_mixed_objects)` raises `TypeError` in
        // Python 3 but RPython's `set()` elements are homogeneous per
        // call site (all `Register` or all `TLabel`-like), so a total
        // order is fine. Mirror the intent with a tiered comparator:
        // Registers first (by kind then index), TLabels after (by name).
        let mut sorted: Vec<LiveItem> = liveset.into_iter().collect();
        sorted.sort_by(|a, b| match (a, b) {
            (LiveItem::Register(ra), LiveItem::Register(rb)) => {
                (ra.kind as u32, ra.index).cmp(&(rb.kind as u32, rb.index))
            }
            (LiveItem::Register(_), LiveItem::TLabel(_)) => std::cmp::Ordering::Less,
            (LiveItem::TLabel(_), LiveItem::Register(_)) => std::cmp::Ordering::Greater,
            (LiveItem::TLabel(la), LiveItem::TLabel(lb)) => la.name.cmp(&lb.name),
        });
        let merged_new_pos = res.len();
        for &pos in &live_old_positions {
            remap[pos] = merged_new_pos;
        }
        res.push(Insn::live(
            sorted.into_iter().map(LiveItem::into_operand).collect(),
        ));
    }

    // `liveness.py` `ssarepr.insns = res`.
    ssarepr.insns = res;
    remap
}

#[cfg(test)]
mod tests {
    use super::super::flatten::{Kind, Label as FLabel};
    use super::*;

    fn r_i(index: u16) -> Register {
        Register::new(Kind::Int, index)
    }

    #[test]
    fn empty_ssa_is_noop() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut s = SSARepr::new("t");
        compute_liveness(&mut s);
        assert!(s.insns.is_empty());
    }

    #[test]
    fn single_live_after_op_contains_operand() {
        let _test_gil = crate::TestGilGuard::acquire();
        // seq: (int_add, r1, r2, '->', r3)
        //      ('-live-',)
        //      ('int_return/i', r3)
        let mut s = SSARepr::new("t");
        s.insns.push(Insn::op_with_result(
            "int_add",
            vec![Operand::Register(r_i(1)), Operand::Register(r_i(2))],
            r_i(3),
        ));
        s.insns.push(Insn::live(Vec::new()));
        s.insns
            .push(Insn::op("int_return", vec![Operand::Register(r_i(3))]));
        compute_liveness(&mut s);
        // The `-live-` marker should now hold `r3` (read by `int_return`
        // and live across the placeholder).
        let expanded = s
            .insns
            .iter()
            .find_map(|insn| insn.live_args().map(|a| a.to_vec()))
            .expect("Live marker survives compute_liveness");
        let regs: Vec<Register> = expanded
            .iter()
            .filter_map(|o| {
                if let Operand::Register(r) = o {
                    Some(*r)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(regs, vec![r_i(3)]);
    }

    #[test]
    fn unreachable_resets_alive_set() {
        let _test_gil = crate::TestGilGuard::acquire();
        // seq: ('-live-',) ('---',) (int_return, r1)
        // After Unreachable, no registers are alive for the earlier Live.
        let mut s = SSARepr::new("t");
        s.insns.push(Insn::live(Vec::new()));
        s.insns.push(Insn::Unreachable);
        s.insns
            .push(Insn::op("int_return", vec![Operand::Register(r_i(1))]));
        compute_liveness(&mut s);
        let expanded = s.insns[0]
            .live_args()
            .expect("expected Live first")
            .to_vec();
        assert!(
            expanded.is_empty(),
            "Live before '---' should have empty alive set, got {:?}",
            expanded
        );
    }

    #[test]
    fn remove_repeated_live_merges_runs() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Two consecutive -live- markers collapse into one.
        let mut s = SSARepr::new("t");
        s.insns.push(Insn::live(vec![Operand::Register(r_i(1))]));
        s.insns.push(Insn::live(vec![Operand::Register(r_i(2))]));
        remove_repeated_live(&mut s);
        assert_eq!(s.insns.len(), 1);
        let args = s.insns[0]
            .live_args()
            .expect("expected single -live- marker");
        let regs: Vec<Register> = args
            .iter()
            .filter_map(|o| {
                if let Operand::Register(r) = o {
                    Some(*r)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(regs, vec![r_i(1), r_i(2)]);
    }

    #[test]
    fn backward_label_flows_through_jump_argument() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Simulate:
        //   (Label('L0'),)
        //   ('-live-',)
        //   ('int_return/i', r1)
        //   ('---',)
        //   (Label('L1'),)       <- unreached in layout, but label-based
        //   ('-live-',)
        //
        // We only check that `-live-` after the unreachable marker picks
        // up nothing (`alive` reset) and that the one before `int_return`
        // picks up r1.
        let mut s = SSARepr::new("t");
        s.insns.push(Insn::Label(FLabel::new("L0")));
        s.insns.push(Insn::live(Vec::new()));
        s.insns
            .push(Insn::op("int_return", vec![Operand::Register(r_i(1))]));
        s.insns.push(Insn::Unreachable);
        s.insns.push(Insn::Label(FLabel::new("L1")));
        s.insns.push(Insn::live(Vec::new()));
        compute_liveness(&mut s);
        let regs_at = |idx: usize| -> Vec<Register> {
            s.insns[idx]
                .live_args()
                .expect("expected Live")
                .iter()
                .filter_map(|o| {
                    if let Operand::Register(r) = o {
                        Some(*r)
                    } else {
                        None
                    }
                })
                .collect()
        };
        assert_eq!(regs_at(1), vec![r_i(1)]);
        assert!(regs_at(5).is_empty());
    }

    // rpython/jit/codewriter/test/test_liveness.py `test_live_with_label`.
    //
    // Source:
    //     -live- L1
    //     foo %i0
    //     ---
    //     L1:
    //     bar %i1
    // Expected:
    //     -live- %i0, %i1, L1
    //     foo %i0 ...
    #[test]
    fn live_with_tlabel_keeps_label() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut s = SSARepr::new("t");
        s.insns
            .push(Insn::live(vec![Operand::TLabel(TLabel::new("L1"))]));
        s.insns
            .push(Insn::op("foo", vec![Operand::Register(r_i(0))]));
        s.insns.push(Insn::Unreachable);
        s.insns.push(Insn::Label(FLabel::new("L1")));
        s.insns
            .push(Insn::op("bar", vec![Operand::Register(r_i(1))]));
        compute_liveness(&mut s);

        let args = s.insns[0].live_args().expect("expected -live- marker");
        assert!(
            args.iter()
                .any(|a| matches!(a, Operand::Register(r) if *r == r_i(0)))
        );
        assert!(
            args.iter()
                .any(|a| matches!(a, Operand::Register(r) if *r == r_i(1)))
        );
        assert!(
            args.iter()
                .any(|a| matches!(a, Operand::TLabel(t) if t.name == "L1"))
        );
    }

    // rpython/jit/codewriter/test/test_liveness.py `test_live_duplicate`.
    //
    // Source:
    //     -live- L1
    //     -live- %i12
    //     foo %i0
    //     ---
    //     L1:
    //     bar %i1
    // Expected:
    //     -live- %i0, %i1, %i12, L1
    //     foo %i0 ...
    #[test]
    fn repeated_live_merges_registers_and_tlabels() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut s = SSARepr::new("t");
        s.insns
            .push(Insn::live(vec![Operand::TLabel(TLabel::new("L1"))]));
        s.insns.push(Insn::live(vec![Operand::Register(r_i(12))]));
        s.insns
            .push(Insn::op("foo", vec![Operand::Register(r_i(0))]));
        s.insns.push(Insn::Unreachable);
        s.insns.push(Insn::Label(FLabel::new("L1")));
        s.insns
            .push(Insn::op("bar", vec![Operand::Register(r_i(1))]));
        compute_liveness(&mut s);

        let live_idx = s.insns.iter().position(|insn| insn.is_live()).unwrap();
        let args = s.insns[live_idx]
            .live_args()
            .expect("expected -live- marker");
        assert!(
            args.iter()
                .any(|a| matches!(a, Operand::Register(r) if *r == r_i(0)))
        );
        assert!(
            args.iter()
                .any(|a| matches!(a, Operand::Register(r) if *r == r_i(1)))
        );
        assert!(
            args.iter()
                .any(|a| matches!(a, Operand::Register(r) if *r == r_i(12)))
        );
        assert!(
            args.iter()
                .any(|a| matches!(a, Operand::TLabel(t) if t.name == "L1"))
        );
    }

    // rpython/jit/codewriter/test/test_liveness.py `test_switch`.
    //
    // Source:
    //     goto_maybe L1
    //     -live-
    //     fooswitch <SwitchDictDescr 4:L2, 5:L3>
    //     ---
    //     L3:  int_return %i7
    //     ---
    //     L1:  int_return %i4
    //     ---
    //     L2:  int_return %i3
    // Expected `-live-` picks up %i3 (L2) + %i7 (L3) because those are the
    // switch-table targets. %i4 is reached only via the default L1 edge,
    // which is NOT part of `SwitchDictDescr._labels` and so is not added
    // to the alive set at the switch.
    #[test]
    fn switch_descr_follows_target_labels_for_liveness() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut descr = super::super::flatten::SwitchDictDescr::new();
        descr.labels.push((4, TLabel::new("L2")));
        descr.labels.push((5, TLabel::new("L3")));

        let mut s = SSARepr::new("t");
        s.insns.push(Insn::op(
            "goto_maybe",
            vec![Operand::TLabel(TLabel::new("L1"))],
        ));
        s.insns.push(Insn::live(Vec::new()));
        s.insns.push(Insn::op(
            "fooswitch",
            vec![Operand::descr(
                super::super::flatten::DescrOperand::SwitchDict(descr),
            )],
        ));
        s.insns.push(Insn::Unreachable);
        s.insns.push(Insn::Label(FLabel::new("L3")));
        s.insns
            .push(Insn::op("int_return", vec![Operand::Register(r_i(7))]));
        s.insns.push(Insn::Unreachable);
        s.insns.push(Insn::Label(FLabel::new("L1")));
        s.insns
            .push(Insn::op("int_return", vec![Operand::Register(r_i(4))]));
        s.insns.push(Insn::Unreachable);
        s.insns.push(Insn::Label(FLabel::new("L2")));
        s.insns
            .push(Insn::op("int_return", vec![Operand::Register(r_i(3))]));

        compute_liveness(&mut s);

        let live_idx = s.insns.iter().position(|insn| insn.is_live()).unwrap();
        let args = s.insns[live_idx]
            .live_args()
            .expect("expected -live- marker");
        assert!(
            args.iter()
                .any(|a| matches!(a, Operand::Register(r) if *r == r_i(3)))
        );
        assert!(
            args.iter()
                .any(|a| matches!(a, Operand::Register(r) if *r == r_i(7)))
        );
        assert!(
            !args
                .iter()
                .any(|a| matches!(a, Operand::Register(r) if *r == r_i(4)))
        );
    }
}
