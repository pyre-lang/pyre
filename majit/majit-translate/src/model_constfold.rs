//! `crate::model` (codewriter graph) port of RPython
//! `rpython/translator/backendopt/constfold.py`.
//!
//! The flowspace-model port of the same algorithm lives in
//! [`crate::translator::backendopt::constfold`] and runs on rtyped graphs.
//! The MIR front needs the folding on its own graphs before annotation: a
//! constant arm can hold operations the annotator has no lowering for.
//!
//! Three differences follow from the representation:
//!
//! - A constant is the result of a `Const*` operation here, not a
//!   `Constant` operand.  [`known_constants`] reads those operations, so
//!   `constant_fold_block` and the second half of `constant_diffuse` are one
//!   analysis instead of a rewrite that replaces operands.  The operations
//!   that are left unread go with the other dead variables
//!   (`transform_dead_op_vars`).
//! - The operations are the high-level ones, so [`fold_op`] evaluates
//!   `flowspace/operation.py`'s `pyfunc` instead of a `llop`.
//! - The front's graphs may read a variable below its block without passing it
//!   on a link.  Rewiring needs every block to read its own inputargs, so
//!   [`ssa_to_ssi`] runs before the first block or link is folded.

use std::collections::{HashMap, HashSet};

use crate::flowspace::model::{ConstValue, Constant, Variable};
use crate::flowspace::operation;
use crate::model::{
    BlockId, ExitCase, ExitSwitch, FunctionGraph, Link, LinkArg, OpKind, ValueType,
};
use crate::model_ssa::{is_ssi, iterblocks_of_all_entries, ssa_to_ssi};

/// The value of every Variable that is a constant on all paths.
type KnownConstants = HashMap<Variable, ConstValue>;

/// The constants a switch or an integer operation can be decided by.
fn foldable(value: &ConstValue) -> Option<ConstValue> {
    matches!(
        value,
        ConstValue::Bool(_) | ConstValue::Int(_) | ConstValue::UInt(_)
    )
    .then(|| value.clone())
}

/// The evaluation step of `fold_op_list`: the result of `kind` when every
/// operand is a constant.
///
/// `floordiv`, `mod` and the shifts are absent: the front spells the
/// truncating machine operations with those names, and `pyfunc` rounds down.
fn fold_op(
    kind: &OpKind,
    value_of: impl Fn(&Variable) -> Option<ConstValue>,
) -> Option<ConstValue> {
    let (result, result_ty) = match kind {
        OpKind::ConstBool(flag) => return Some(ConstValue::Bool(*flag)),
        OpKind::ConstInt(n) => return Some(ConstValue::Int(*n)),
        OpKind::ConstUInt(n) => return Some(ConstValue::UInt(*n)),
        OpKind::UnaryOp { op, operand, .. } if op == "same_as" => return value_of(operand),
        OpKind::UnaryOp {
            op,
            operand,
            result_ty,
        } if op == "bool" => (
            operation::pyfunc(operation::OpKind::Bool, &[&value_of(operand)?])?,
            result_ty,
        ),
        OpKind::BinOp {
            op,
            lhs,
            rhs,
            result_ty,
        } => {
            let op = match op.as_str() {
                "eq" => operation::OpKind::Eq,
                "ne" => operation::OpKind::Ne,
                "lt" => operation::OpKind::Lt,
                "le" => operation::OpKind::Le,
                "gt" => operation::OpKind::Gt,
                "ge" => operation::OpKind::Ge,
                // `canonical_binop_label` spells a MIR operation `bit*`; the
                // front's own expansions use the bare name.
                "and" | "bitand" => operation::OpKind::And,
                "or" | "bitor" => operation::OpKind::Or,
                "xor" | "bitxor" => operation::OpKind::Xor,
                "add" => operation::OpKind::Add,
                "sub" => operation::OpKind::Sub,
                "mul" => operation::OpKind::Mul,
                _ => return None,
            };
            (
                operation::pyfunc(op, &[&value_of(lhs)?, &value_of(rhs)?])?,
                result_ty,
            )
        }
        _ => return None,
    };
    let typed = match result_ty {
        ValueType::Bool => matches!(result, ConstValue::Bool(_)),
        // The front has no `Bool` result for a MIR comparison: it types the
        // destination `Int`.
        ValueType::Int => matches!(result, ConstValue::Int(_) | ConstValue::Bool(_)),
        ValueType::Unsigned => matches!(result, ConstValue::UInt(_)),
        _ => false,
    };
    typed.then_some(result)
}

/// The first half of `constant_diffuse`: after `exitswitch vexit`, `vexit` is
/// the exit's own case on that exit.
fn diffused_exitcase(
    exitswitch: &Option<ExitSwitch>,
    link: &Link,
    v: &Variable,
) -> Option<ConstValue> {
    if !matches!(exitswitch, Some(ExitSwitch::Value(vexit)) if vexit == v) {
        return None;
    }
    match link.exitcase.as_ref()? {
        ExitCase::Bool(flag) => Some(ConstValue::Bool(*flag)),
        ExitCase::Const(value) => foldable(value),
        _ => None,
    }
}

/// The constant `link` passes in position `slot`, if it passes one.
fn link_constant(
    graph: &FunctionGraph,
    known: &KnownConstants,
    source: BlockId,
    link: &Link,
    slot: usize,
) -> Option<ConstValue> {
    match link.args.get(slot)? {
        LinkArg::Const(c) => foldable(&c.value),
        LinkArg::Value(v) => known
            .get(v)
            .cloned()
            .or_else(|| diffused_exitcase(&graph.block(source).exitswitch, link, v)),
    }
}

/// `constant_fold_block` on every block and the second half of
/// `constant_diffuse` (the same constant at the same position of all links
/// into a block), to a fixpoint.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn known_constants(graph: &FunctionGraph) -> KnownConstants {
    let mut entries: Vec<Vec<(BlockId, usize)>> = vec![Vec::new(); graph.blocks.len()];
    for block in &graph.blocks {
        for (exit, link) in block.exits.iter().enumerate() {
            entries[link.target.0].push((block.id, exit));
        }
    }
    let mut known = KnownConstants::new();
    loop {
        let before = known.len();
        for block in &graph.blocks {
            let links = &entries[block.id.0];
            if block.id != graph.startblock && !links.is_empty() {
                for (slot, inputarg) in block.inputargs.iter().enumerate() {
                    if known.contains_key(inputarg) {
                        continue;
                    }
                    let mut constants = links.iter().map(|&(source, exit)| {
                        let link = &graph.block(source).exits[exit];
                        link_constant(graph, &known, source, link, slot)
                    });
                    if let Some(Some(first)) = constants.next()
                        && constants.all(|other| other.as_ref() == Some(&first))
                    {
                        known.insert(inputarg.clone(), first);
                    }
                }
            }
            for op in &block.operations {
                if let Some(result) = &op.result
                    && !known.contains_key(result)
                    && let Some(value) = fold_op(&op.kind, |v| known.get(v).cloned())
                {
                    known.insert(result.clone(), value);
                }
            }
        }
        if known.len() == before {
            return known;
        }
    }
}

/// The exit a switch on `value` takes, if any arm does.
fn exit_for_switch_constant(
    graph: &FunctionGraph,
    block: BlockId,
    value: &ConstValue,
) -> Option<usize> {
    // The matched exitcase spellings: an `If` branch carries
    // `ExitCase::Bool` (`set_branch`), a MIR `SwitchInt` carries
    // `ExitCase::Const(Int)` plus the `"default"` catch-all arm
    // (`front::mir` terminator lowering).
    let int_case = match value {
        ConstValue::Bool(flag) => i64::from(*flag),
        ConstValue::Int(n) => *n,
        ConstValue::UInt(n) => *n as i64,
        _ => return None,
    };
    let matches_case = |link: &Link| match &link.exitcase {
        Some(ExitCase::Bool(flag)) => i64::from(*flag) == int_case,
        Some(ExitCase::Const(ConstValue::Int(n))) => *n == int_case,
        Some(ExitCase::Const(ConstValue::UInt(n))) => *n as i64 == int_case,
        _ => false,
    };
    let is_default = |link: &Link| {
        matches!(
            &link.exitcase,
            Some(ExitCase::Const(ConstValue::UniStr(s))) if s == "default"
        )
    };
    // `constant_fold_block` collects *every* arm whose exitcase equals the
    // constant and asserts exactly one survivor
    // (`assert len(remaining_exits) == 1`), falling back to the `"default"`
    // catch-all only when none match: a constant matching two arms is a
    // malformed switch that checkgraph's exitcase uniqueness invariant
    // (`flowspace/model.py`, `checkgraph`:
    // `assert len(allexitcases) == len(block.exits)`) forbids.
    let exits = &graph.block(block).exits;
    let matching: Vec<usize> = (0..exits.len())
        .filter(|&exit| matches_case(&exits[exit]))
        .collect();
    match matching.as_slice() {
        [only] => Some(*only),
        [] => exits.iter().position(is_default),
        _ => panic!(
            "const-fold: constant switch matched {} arms (duplicate exitcase) in graph {:?}",
            matching.len(),
            graph.name
        ),
    }
}

/// The exitswitch half of `constant_fold_block`: a block whose switch is a
/// constant keeps the exit it selects, as an unconditional link.  The
/// disconnected arms are left to
/// [`clear_unreachable_blocks`](crate::model::clear_unreachable_blocks).
/// Returns the number of folded switches.
pub fn fold_constant_exitswitch(graph: &mut FunctionGraph) -> usize {
    let known = known_constants(graph);
    fold_known_exitswitches(graph, &known)
}

#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn fold_known_exitswitches(graph: &mut FunctionGraph, known: &KnownConstants) -> usize {
    let mut folded = 0;
    for idx in 0..graph.blocks.len() {
        let block = &graph.blocks[idx];
        let Some(ExitSwitch::Value(vexit)) = &block.exitswitch else {
            continue;
        };
        let Some(value) = known.get(vexit) else {
            continue;
        };
        let Some(chosen) = exit_for_switch_constant(graph, block.id, value) else {
            continue;
        };
        let block = &mut graph.blocks[idx];
        let mut taken = block.exits.swap_remove(chosen);
        taken.exitcase = None;
        taken.llexitcase = None;
        block.exits = vec![taken];
        block.exitswitch = None;
        folded += 1;
    }
    folded
}

/// What `prepare_constant_fold_link` found out about one link.
enum FoldedLink {
    /// The link's constants decide everything `link.target` does: it goes to
    /// this target with these args.
    Rewire(BlockId, Vec<LinkArg>),
    /// They decide the operations before this position.
    Split(usize, HashMap<Variable, LinkArg>),
}

/// `complete_constants`: `constants` maps some Variables of `link.target` to
/// Constants; its inputargs are what the link passes for them.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn complete_constants(
    graph: &FunctionGraph,
    link: &Link,
    constants: &mut HashMap<Variable, LinkArg>,
) {
    let inputargs = &graph.block(link.target).inputargs;
    for (v1, v2) in link.args.iter().zip(inputargs) {
        constants.insert(v2.clone(), v1.clone());
    }
}

/// `prepare_constant_fold_link`.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn prepare_constant_fold_link(
    graph: &FunctionGraph,
    known: &KnownConstants,
    source: BlockId,
    exit: usize,
) -> Option<FoldedLink> {
    let link = &graph.block(source).exits[exit];
    let block = graph.block(link.target);
    let mut values = KnownConstants::new();
    for (slot, inputarg) in block.inputargs.iter().enumerate() {
        if !known.contains_key(inputarg)
            && let Some(value) = link_constant(graph, known, source, link, slot)
        {
            values.insert(inputarg.clone(), value);
        }
    }
    if values.is_empty() {
        return None;
    }

    let mut constants: HashMap<Variable, LinkArg> = HashMap::new();

    // `fold_op_list(block, constants, exit_early=True)`
    let mut operations = block.operations.as_slice();
    if matches!(block.exitswitch, Some(ExitSwitch::LastException)) {
        operations = &operations[..operations.len() - 1];
    }
    let mut folded_count = 0;
    let mut position = 0;
    for op in operations {
        let Some(result) = &op.result else {
            break;
        };
        // An operation that is constant on every link is an operand to
        // upstream; passing over it folds nothing.
        let value = match known.get(result) {
            Some(value) => value.clone(),
            None => {
                let value_of = |v: &Variable| values.get(v).or_else(|| known.get(v)).cloned();
                let Some(value) = fold_op(&op.kind, value_of) else {
                    break;
                };
                folded_count += 1;
                value
            }
        };
        let mut constant = Constant::new(value.clone());
        constant.concretetype = result.concretetype();
        constants.insert(result.clone(), LinkArg::Const(constant));
        values.insert(result.clone(), value);
        position += 1;
    }

    if position == block.operations.len() {
        let next = match &block.exitswitch {
            // `rewire_link_for_known_exitswitch`
            Some(ExitSwitch::Value(vexit)) => values
                .get(vexit)
                .and_then(|value| exit_for_switch_constant(graph, block.id, value)),
            // `rewire_links`: a split here would leave nothing in the second
            // part.
            None if folded_count > 0 && block.exits.len() == 1 => Some(0),
            _ => None,
        };
        if let Some(next) = next {
            let next = &block.exits[next];
            complete_constants(graph, link, &mut constants);
            return Some(FoldedLink::Rewire(
                next.target,
                substitute(&next.args, &constants),
            ));
        }
    }
    (folded_count > 0).then_some(FoldedLink::Split(position, constants))
}

/// `[constants.get(v, v) for v in args]`
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn substitute(args: &[LinkArg], constants: &HashMap<Variable, LinkArg>) -> Vec<LinkArg> {
    args.iter()
        .map(|arg| match arg {
            LinkArg::Value(v) => constants.get(v).unwrap_or(arg).clone(),
            LinkArg::Const(_) => arg.clone(),
        })
        .collect()
}

/// A link into a block to be split: the position, the link, and its constants.
type Split = (usize, (BlockId, usize), HashMap<Variable, LinkArg>);

/// The link half of `constant_fold_graph`, one round.  A link is followed
/// until its constants decide nothing more.  One that comes back to a block
/// with the same args is in a ring of constant switches, which upstream
/// follows for ever; it stops there.  Returns the number of rewired links.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn constant_fold_links(graph: &mut FunctionGraph, known: &KnownConstants) -> usize {
    let mut rewired = 0;
    let mut splitblocks: Vec<(BlockId, Vec<Split>)> = Vec::new();
    for source in iterblocks_of_all_entries(graph) {
        for exit in 0..graph.block(source).exits.len() {
            let original = graph.block(source).exits[exit].clone();
            let mut seen = HashSet::from([(original.target, original.args.clone())]);
            while let Some(fold) = prepare_constant_fold_link(graph, known, source, exit) {
                let link = &mut graph.block_mut(source).exits[exit];
                match fold {
                    FoldedLink::Rewire(next, args) => {
                        link.target = next;
                        link.args = args;
                        if !seen.insert((next, link.args.clone())) {
                            break;
                        }
                    }
                    FoldedLink::Split(position, constants) => {
                        let target = link.target;
                        let split = (position, (source, exit), constants);
                        match splitblocks.iter_mut().find(|(block, _)| *block == target) {
                            Some((_, splits)) => splits.push(split),
                            None => splitblocks.push((target, vec![split])),
                        }
                        break;
                    }
                }
            }
            let link = &graph.block(source).exits[exit];
            if link.target != original.target || link.args != original.args {
                rewired += 1;
            }
        }
    }
    rewired + rewire_links(graph, splitblocks)
}

/// `rewire_links`: the incoming links of a block may split it at different
/// positions, so it is split gradually, from the end.
fn rewire_links(graph: &mut FunctionGraph, splitblocks: Vec<(BlockId, Vec<Split>)>) -> usize {
    let mut rewired = 0;
    // A split moves the exits of a block to its second part.
    let mut moved: HashMap<BlockId, BlockId> = HashMap::new();
    for (block, mut splits) in splitblocks {
        splits.sort_by_key(|&(position, link, _)| std::cmp::Reverse((position, link.0.0, link.1)));
        for (position, (source, exit), mut constants) in splits {
            let current = graph.block(block);
            if position < current.operations.len() || current.exitswitch.is_some() {
                let rest = crate::unsimplify::split_block(graph, block, position, None);
                moved.entry(block).or_insert(rest);
            }
            // The exits of a block that was itself split are in the part that
            // the first split took off its end.
            let source = moved.get(&source).copied().unwrap_or(source);
            let link = &graph.block(source).exits[exit];
            assert_eq!(link.target, block);
            complete_constants(graph, link, &mut constants);
            let [splitlink] = graph.block(block).exits.as_slice() else {
                unreachable!("rewire_links: a split block has one exit");
            };
            let (target, args) = (splitlink.target, substitute(&splitlink.args, &constants));
            let link = &mut graph.block_mut(source).exits[exit];
            link.target = target;
            link.args = args;
            rewired += 1;
        }
    }
    rewired
}

/// `constant_fold_graph`: fold inside the blocks, then along the links, until
/// nothing changes.  Returns whether anything did.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
pub fn constant_fold_graph(graph: &mut FunctionGraph) -> bool {
    let mut changed = false;
    crate::model::eliminate_empty_blocks(graph);
    crate::model::clear_unreachable_blocks(graph);
    // The flow space hands upstream a graph in SSI form.  Here a block below
    // may read what a folded block defines, and a link may not go past the
    // definition then.  The folds keep the form, so one conversion is enough.
    // It leaves an operand alone that no path defines; the graph is in SSI
    // form once the arm that reads it is gone.
    let mut ssi = is_ssi(graph);
    if !ssi && is_foldable(graph) {
        ssa_to_ssi(graph);
        ssi = is_ssi(graph);
        changed = true;
    }
    loop {
        let known = known_constants(graph);
        let mut folded = fold_known_exitswitches(graph, &known);
        if folded == 0 && ssi {
            folded = constant_fold_links(graph, &known);
        }
        if folded == 0 {
            return changed;
        }
        changed = true;
        crate::model::eliminate_empty_blocks(graph);
        crate::model::clear_unreachable_blocks(graph);
        ssi = ssi || is_ssi(graph);
    }
}

/// Whether a switch is decided by a constant, or a link's constants decide
/// anything in its target.
fn is_foldable(graph: &FunctionGraph) -> bool {
    let known = known_constants(graph);
    graph.blocks.iter().any(|block| {
        let decided = matches!(
            &block.exitswitch,
            Some(ExitSwitch::Value(vexit)) if known.get(vexit).is_some_and(|value| {
                exit_for_switch_constant(graph, block.id, value).is_some()
            })
        );
        decided
            || (0..block.exits.len())
                .any(|exit| prepare_constant_fold_link(graph, &known, block.id, exit).is_some())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::clear_unreachable_blocks;

    fn push(graph: &mut FunctionGraph, block: BlockId, kind: OpKind) -> Variable {
        graph.push_op_var(block, kind, true).unwrap()
    }

    fn binop(op: &str, lhs: &Variable, rhs: &Variable, result_ty: ValueType) -> OpKind {
        OpKind::BinOp {
            op: op.into(),
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            result_ty,
        }
    }

    fn truth(operand: &Variable) -> OpKind {
        OpKind::UnaryOp {
            op: "bool".into(),
            operand: operand.clone(),
            result_ty: ValueType::Bool,
        }
    }

    /// An operation no fold removes.
    fn effect() -> OpKind {
        OpKind::input("effect", ValueType::Int)
    }

    /// The body of `Result::map_err`: the `Ok` arm reaches the join with the
    /// closure's drop flag set, the `Err` arm with it cleared, and the join
    /// only tests the flag. Returns the graph, the two arms, the join, the
    /// drop block and the value each arm returns.
    fn drop_flag_join() -> (FunctionGraph, [BlockId; 2], BlockId, BlockId, [Variable; 2]) {
        let mut graph = FunctionGraph::new("drop_flag_join");
        let entry = graph.startblock;
        let is_ok = graph.alloc_value_var();
        graph.push_inputarg_var(entry, is_ok.clone());
        let ok = graph.create_block();
        let err = graph.create_block();
        let (join, join_args) = graph.create_block_with_arg_vars(2);
        let (drop_block, drop_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, is_ok, ok, vec![], err, vec![]);
        let mut results = Vec::new();
        for (arm, flag) in [(ok, true), (err, false)] {
            let flag = push(&mut graph, arm, OpKind::ConstBool(flag));
            let value = push(&mut graph, arm, effect());
            graph.set_goto(arm, join, vec![flag, value.clone()]);
            results.push(value);
        }
        graph.set_branch(
            join,
            join_args[0].clone(),
            drop_block,
            vec![join_args[1].clone()],
            graph.returnblock,
            vec![join_args[1].clone()],
        );
        push(&mut graph, drop_block, effect());
        graph.set_goto(drop_block, graph.returnblock, vec![drop_args[0].clone()]);
        let [ok_value, err_value] = results.try_into().unwrap();
        (graph, [ok, err], join, drop_block, [ok_value, err_value])
    }

    /// Give the switch in `block` the `SwitchInt` spelling: case 1, then the
    /// catch-all.
    fn switch_on_one_or_default(graph: &mut FunctionGraph, block: BlockId) {
        for exit in &mut graph.block_mut(block).exits {
            exit.exitcase = Some(ExitCase::Const(match exit.exitcase {
                Some(ExitCase::Bool(true)) => ConstValue::Int(1),
                _ => ConstValue::uni_str("default"),
            }));
        }
    }

    /// `entry` passes `flag` to a block that switches on it.  Returns the
    /// graph, the switch block, and its true and false targets.
    fn switch_below(
        flag: impl FnOnce(&mut FunctionGraph, BlockId) -> Variable,
    ) -> (FunctionGraph, BlockId, BlockId, BlockId) {
        let mut graph = FunctionGraph::new("switch_below");
        let entry = graph.startblock;
        let flag = flag(&mut graph, entry);
        let (switch, args) = graph.create_block_with_arg_vars(1);
        let live = graph.create_block();
        let dead = graph.create_block();
        graph.block_mut(graph.returnblock).inputargs.clear();
        graph.set_goto(entry, switch, vec![flag]);
        graph.set_branch(switch, args[0].clone(), live, vec![], dead, vec![]);
        for arm in [live, dead] {
            push(&mut graph, arm, effect());
            graph.set_goto(arm, graph.returnblock, vec![]);
        }
        (graph, switch, live, dead)
    }

    /// A switch whose discriminant is a constant defined not in the switch
    /// block itself but in a single predecessor and threaded across the link
    /// arg — the shape the front's `we_are_jitted()` → `ConstBool(true)` fold
    /// produces.
    #[test]
    fn fold_constant_exitswitch_resolves_single_pred_link_arg() {
        let (mut graph, switch, live, dead) =
            switch_below(|graph, entry| push(graph, entry, OpKind::ConstBool(true)));
        assert_eq!(fold_constant_exitswitch(&mut graph), 1);
        let block = graph.block(switch);
        assert!(block.exitswitch.is_none());
        assert_eq!(block.exits.len(), 1);
        assert_eq!(block.exits[0].target, live);
        clear_unreachable_blocks(&mut graph);
        assert!(graph.block(dead).operations.is_empty() && graph.block(dead).exits.is_empty());
    }

    /// `fold_op_list` evaluates `bool` before the exit is selected: 2 is true
    /// under either spelling of the exits, wherever the operation is.
    #[test]
    fn a_constant_switch_takes_the_truth_of_its_operand() {
        for int_cases in [false, true] {
            for above in [false, true] {
                let (mut graph, switch, live, _) = switch_below(|graph, entry| {
                    let two = push(graph, entry, OpKind::ConstInt(2));
                    if above {
                        push(graph, entry, truth(&two))
                    } else {
                        two
                    }
                });
                if int_cases {
                    switch_on_one_or_default(&mut graph, switch);
                }
                assert_eq!(fold_constant_exitswitch(&mut graph), 1);
                assert_eq!(graph.block(switch).exits[0].target, live);
            }
            let (mut graph, [ok, err], join, drop_block, _) = drop_flag_join();
            graph.block_mut(ok).operations[0].kind = OpKind::ConstInt(2);
            if int_cases {
                switch_on_one_or_default(&mut graph, join);
            }
            assert!(constant_fold_graph(&mut graph));
            assert_eq!(graph.block(ok).exits[0].target, drop_block);
            assert_eq!(graph.block(err).exits[0].target, graph.returnblock);
        }
    }

    /// A ring that feeds a `bool` back into its own operand has no constant;
    /// one that is only entered through its own false exit does
    /// (`constant_diffuse`).
    #[test]
    fn a_bool_fed_by_its_own_ring_is_known_only_on_its_exits() {
        for own_exit in [false, true] {
            let mut graph = FunctionGraph::new("bool_ring");
            let (ring, args) = graph.create_block_with_arg_vars(2);
            let out = graph.create_block();
            graph.block_mut(graph.returnblock).inputargs.clear();
            graph.set_goto(graph.startblock, graph.returnblock, vec![]);
            let flag = push(&mut graph, ring, truth(&args[0]));
            let back = vec![flag.clone(), args[1].clone()];
            graph.set_branch(ring, args[1].clone(), out, vec![], ring, back);
            if own_exit {
                graph.block_mut(ring).exitswitch = Some(ExitSwitch::Value(flag.clone()));
            }
            graph.set_goto(out, graph.returnblock, vec![]);
            assert_eq!(
                known_constants(&graph).get(&flag),
                own_exit.then_some(&ConstValue::Bool(false))
            );
        }
    }

    /// `test_fold_exitswitch_along_one_path` (`test_constfold.py`), with both
    /// paths known.
    #[test]
    fn a_known_exitswitch_sends_each_arm_to_its_exit() {
        let (mut graph, [ok, err], join, drop_block, [ok_value, err_value]) = drop_flag_join();
        assert!(constant_fold_graph(&mut graph));
        let exit = |arm: BlockId| graph.block(arm).exits[0].clone();
        assert_eq!(exit(ok).target, drop_block);
        assert_eq!(exit(ok).args, vec![LinkArg::Value(ok_value)]);
        assert_eq!(exit(err).target, graph.returnblock);
        assert_eq!(exit(err).args, vec![LinkArg::Value(err_value)]);
        assert!(
            graph.block(join).exits.is_empty(),
            "nothing reaches the join"
        );
        assert!(!constant_fold_graph(&mut graph));
    }

    /// The front lets a block read a dominating definition directly.  Once a
    /// link goes past the join the definition no longer dominates, so the
    /// reader has to get the value on its links.
    #[test]
    fn a_join_read_below_is_passed_on_the_links() {
        for read_the_bool in [false, true] {
            let (mut graph, [ok, err], join, drop_block, [ok_value, _]) = drop_flag_join();
            let read = if read_the_bool {
                graph.block(join).operations[0].result.clone().unwrap()
            } else {
                graph.block(join).inputargs[1].clone()
            };
            let used = push(&mut graph, drop_block, truth(&read));
            assert!(!is_ssi(&graph));
            assert!(constant_fold_graph(&mut graph));
            assert!(is_ssi(&graph));
            assert_eq!(graph.block(ok).exits[0].target, drop_block);
            assert_eq!(graph.block(err).exits[0].target, graph.returnblock);
            let block = graph.block(drop_block);
            let operand = block
                .operations
                .iter()
                .find(|op| op.result.as_ref() == Some(&used))
                .and_then(|op| match &op.kind {
                    OpKind::UnaryOp { operand, .. } => Some(operand),
                    _ => None,
                })
                .unwrap();
            let slot = block.inputargs.iter().position(|v| v == operand).unwrap();
            match &graph.block(ok).exits[0].args[slot] {
                LinkArg::Value(v) => assert!(!read_the_bool && *v == ok_value),
                LinkArg::Const(c) => assert!(read_the_bool && c.value == ConstValue::Bool(true)),
            }
        }
    }

    /// `eliminate_empty_blocks` sends the links past a block once its switch
    /// is folded; a block below still gets what that block defined.
    #[test]
    fn a_folded_empty_switch_read_below_is_passed_on_the_links() {
        let mut graph = FunctionGraph::new("empty_switch");
        let entry = graph.startblock;
        let cond = graph.alloc_value_var();
        graph.push_inputarg_var(entry, cond.clone());
        let arms = [graph.create_block(), graph.create_block()];
        let (switch, args) = graph.create_block_with_arg_vars(2);
        let live = graph.create_block();
        let dead = graph.create_block();
        graph.set_branch(entry, cond, arms[0], vec![], arms[1], vec![]);
        for arm in arms {
            let flag = push(&mut graph, arm, OpKind::ConstBool(true));
            let value = push(&mut graph, arm, effect());
            graph.set_goto(arm, switch, vec![flag, value]);
        }
        graph.set_branch(switch, args[0].clone(), live, vec![], dead, vec![]);
        graph.block_mut(switch).operations.clear();
        graph.block_mut(switch).exitswitch = Some(ExitSwitch::Value(args[0].clone()));
        for arm in [live, dead] {
            let read = push(&mut graph, arm, truth(&args[1]));
            graph.set_goto(arm, graph.returnblock, vec![read]);
        }
        assert!(constant_fold_graph(&mut graph));
        assert!(is_ssi(&graph));
        for arm in arms {
            assert_eq!(graph.block(arm).exits[0].target, live);
        }
        assert!(
            graph.block(switch).inputargs.is_empty(),
            "nothing reaches it"
        );
    }

    /// The body of a secondary entry is folded like that of the startblock.
    #[test]
    fn the_body_of_a_secondary_entry_is_folded() {
        for read_below in [false, true] {
            let (mut graph, [ok, err], join, drop_block, _) = drop_flag_join();
            if read_below {
                let read = graph.block(join).inputargs[1].clone();
                push(&mut graph, drop_block, truth(&read));
            }
            let (secondary, args) = graph.create_block_with_arg_vars(1);
            graph.push_op_with_result_var(
                secondary,
                OpKind::input("is_ok", ValueType::Int),
                args[0].clone(),
            );
            graph.set_branch(secondary, args[0].clone(), ok, vec![], err, vec![]);
            let entry = graph.startblock;
            let cond = graph.block(entry).inputargs[0].clone();
            graph.block_mut(entry).operations.clear();
            graph.set_goto(entry, graph.returnblock, vec![cond]);
            assert_eq!(is_ssi(&graph), !read_below);
            assert!(constant_fold_graph(&mut graph));
            assert!(is_ssi(&graph));
            assert_eq!(graph.block(ok).exits[0].target, drop_block);
            assert_eq!(graph.block(err).exits[0].target, graph.returnblock);
        }
    }

    /// An exit that passes the switched value on gets the folded value.
    #[test]
    fn a_folded_operation_is_passed_on_as_a_constant() {
        let (mut graph, [ok, err], join, _, _) = drop_flag_join();
        let truth = graph.block(join).operations[0].result.clone().unwrap();
        for exit in &mut graph.block_mut(join).exits {
            exit.args = vec![LinkArg::Value(truth.clone())];
        }
        assert!(constant_fold_graph(&mut graph));
        for (arm, expected) in [(ok, true), (err, false)] {
            let [LinkArg::Const(passed)] = graph.block(arm).exits[0].args.as_slice() else {
                panic!("the folded bool is passed as a constant");
            };
            assert_eq!(passed.value, ConstValue::Bool(expected));
        }
    }

    /// Two links into a join that starts with integer operations: `one_path`
    /// passes 3, the other an unknown.  Returns the graph, both arms, the join
    /// and its inputarg.
    fn integer_join() -> (FunctionGraph, [BlockId; 2], BlockId, Variable) {
        let mut graph = FunctionGraph::new("integer_join");
        let entry = graph.startblock;
        let cond = graph.alloc_value_var();
        graph.push_inputarg_var(entry, cond.clone());
        let known = graph.create_block();
        let unknown = graph.create_block();
        let (join, args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, cond, known, vec![], unknown, vec![]);
        let three = push(&mut graph, known, OpKind::ConstInt(3));
        graph.set_goto(known, join, vec![three]);
        let value = push(&mut graph, unknown, effect());
        graph.set_goto(unknown, join, vec![value]);
        (graph, [known, unknown], join, args[0].clone())
    }

    /// An operation on `arg` and a constant in front of the switch, on the one
    /// path that knows `arg` is 3.  The front types a MIR comparison `Int` and
    /// names a MIR bit operation `bit*`.
    #[test]
    fn an_operation_before_the_switch_is_folded_along_one_path() {
        for (op, operand, result_ty, taken) in [
            ("eq", 0, ValueType::Bool, false),
            ("eq", 3, ValueType::Int, true),
            ("lt", 3, ValueType::Int, false),
            ("and", 4, ValueType::Int, false),
            ("bitand", 1, ValueType::Int, true),
            ("bitor", 0, ValueType::Int, true),
            ("bitxor", 3, ValueType::Int, false),
        ] {
            let (mut graph, [known, unknown], join, arg) = integer_join();
            let operand = push(&mut graph, join, OpKind::ConstInt(operand));
            let result = push(&mut graph, join, binop(op, &arg, &operand, result_ty));
            let arms = [graph.create_block(), graph.create_block()];
            graph.set_branch(join, result, arms[0], vec![], arms[1], vec![]);
            for arm in arms {
                let result = push(&mut graph, arm, effect());
                graph.set_goto(arm, graph.returnblock, vec![result]);
            }
            assert!(constant_fold_graph(&mut graph));
            let expected = arms[usize::from(!taken)];
            assert_eq!(graph.block(known).exits[0].target, expected, "{op}");
            assert_eq!(graph.block(unknown).exits[0].target, join, "{op}");
            assert_eq!(graph.block(join).exits.len(), 2, "{op}");
        }
    }

    /// `rewire_links` splits the join behind the operations one link folds.
    #[test]
    fn a_folded_prefix_splits_the_join() {
        let (mut graph, [known, unknown], join, arg) = integer_join();
        let one = push(&mut graph, join, OpKind::ConstInt(1));
        let sum = push(&mut graph, join, binop("add", &arg, &one, ValueType::Int));
        push(&mut graph, join, effect());
        graph.set_goto(join, graph.returnblock, vec![sum.clone()]);
        assert!(constant_fold_graph(&mut graph));
        let rest = graph.block(join).exits[0].clone();
        assert_eq!(rest.args, vec![LinkArg::Value(sum)]);
        assert_eq!(graph.block(rest.target).operations.len(), 1);
        assert_eq!(graph.block(unknown).exits[0].target, join);
        let link = &graph.block(known).exits[0];
        assert_eq!(link.target, rest.target);
        let [LinkArg::Const(passed)] = link.args.as_slice() else {
            panic!("the folded sum is passed as a constant");
        };
        assert_eq!(passed.value, ConstValue::Int(4));
    }

    /// The front's `floordiv` truncates, which `pyfunc` does not.
    #[test]
    fn a_truncating_division_is_not_folded() {
        let (mut graph, [known, _], join, arg) = integer_join();
        let two = push(&mut graph, join, OpKind::ConstInt(2));
        let half = push(
            &mut graph,
            join,
            binop("floordiv", &arg, &two, ValueType::Int),
        );
        graph.set_goto(join, graph.returnblock, vec![half]);
        assert!(!constant_fold_graph(&mut graph));
        assert_eq!(graph.block(known).exits[0].target, join);
    }

    /// `loop {}` over a constant flag has no exit to go to.
    #[test]
    fn a_ring_of_constant_switches_terminates() {
        let mut graph = FunctionGraph::new("ring");
        let entry = graph.startblock;
        let cond = graph.alloc_value_var();
        graph.push_inputarg_var(entry, cond.clone());
        let flag = push(&mut graph, entry, OpKind::ConstBool(true));
        let (a, a_args) = graph.create_block_with_arg_vars(1);
        let (b, b_args) = graph.create_block_with_arg_vars(1);
        let out = graph.create_block();
        graph.block_mut(graph.returnblock).inputargs.clear();
        graph.set_branch(entry, cond.clone(), a, vec![flag], b, vec![cond]);
        graph.set_branch(a, a_args[0].clone(), b, a_args.clone(), out, vec![]);
        graph.set_branch(b, b_args[0].clone(), a, b_args.clone(), out, vec![]);
        push(&mut graph, out, effect());
        graph.set_goto(out, graph.returnblock, vec![]);
        assert!(!constant_fold_graph(&mut graph));
        let targets = graph.block(entry).exits.iter().map(|exit| exit.target);
        assert!(targets.eq([b, a]), "the false exit comes first");
    }

    /// A link that comes back to a block with other constants goes on: the
    /// steps of a counter are followed to the exit of its loop.
    #[test]
    fn a_loop_of_constant_steps_is_followed_to_its_end() {
        let mut graph = FunctionGraph::new("counter");
        let entry = graph.startblock;
        let (head, args) = graph.create_block_with_arg_vars(1);
        let (out, out_args) = graph.create_block_with_arg_vars(1);
        let zero = push(&mut graph, entry, OpKind::ConstInt(0));
        push(&mut graph, entry, effect());
        graph.set_goto(entry, head, vec![zero]);
        let one = push(&mut graph, head, OpKind::ConstInt(1));
        let next = push(
            &mut graph,
            head,
            binop("add", &args[0], &one, ValueType::Int),
        );
        let limit = push(&mut graph, head, OpKind::ConstInt(3));
        let more = push(&mut graph, head, binop("lt", &next, &limit, ValueType::Int));
        graph.set_branch(head, more, head, vec![next.clone()], out, vec![next]);
        push(&mut graph, out, effect());
        graph.set_goto(out, graph.returnblock, vec![out_args[0].clone()]);
        assert!(constant_fold_graph(&mut graph));
        let [exit] = graph.block(entry).exits.as_slice() else {
            panic!("one exit");
        };
        assert_eq!(exit.target, out);
        let [LinkArg::Const(last)] = exit.args.as_slice() else {
            panic!("the last value of the counter: {:?}", exit.args);
        };
        assert_eq!(last.value, ConstValue::Int(3));
    }

    /// An operand that no path defines keeps the graph out of SSI form only
    /// as long as the arm that reads it is there.
    #[test]
    fn links_are_folded_once_the_arm_with_an_undefined_operand_is_gone() {
        let (mut graph, [ok, _], _, drop_block, _) = drop_flag_join();
        let undefined = graph.alloc_value_var();
        let value = graph.block(drop_block).inputargs[0].clone();
        let dead = graph.create_block();
        let read = push(&mut graph, dead, truth(&undefined));
        graph.set_goto(dead, graph.returnblock, vec![read]);
        let flag = push(&mut graph, drop_block, OpKind::ConstBool(true));
        graph.block_mut(drop_block).exits.clear();
        graph.set_branch(
            drop_block,
            flag,
            graph.returnblock,
            vec![value],
            dead,
            vec![],
        );
        assert!(!is_ssi(&graph));
        assert!(constant_fold_graph(&mut graph));
        assert!(is_ssi(&graph));
        assert_eq!(graph.block(ok).exits[0].target, drop_block);
    }

    /// An empty block defines its inputarg for a block that reads it without
    /// a link arg.
    #[test]
    fn an_empty_block_whose_inputarg_is_read_below_stays() {
        let mut graph = FunctionGraph::new("empty_definition");
        let entry = graph.startblock;
        let value = push(&mut graph, entry, effect());
        let (empty, args) = graph.create_block_with_arg_vars(1);
        let below = graph.create_block();
        graph.set_goto(entry, empty, vec![value]);
        graph.set_goto(empty, below, vec![]);
        let read = push(&mut graph, below, truth(&args[0]));
        graph.set_goto(below, graph.returnblock, vec![read]);
        assert!(!constant_fold_graph(&mut graph));
        assert_eq!(graph.block(entry).exits[0].target, empty);
        assert_eq!(graph.block(empty).inputargs, args);
    }
}
