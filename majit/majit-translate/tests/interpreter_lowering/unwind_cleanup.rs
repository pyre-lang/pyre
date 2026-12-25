//! `on_unwind` edges of the interpreter artefact. The front end drops them,
//! which loses nothing only while each one leads to destructor cleanup.

use majit_charon_reader::ullbc::{BasicBlock, Rvalue, StmtKind, SwitchTargets, TermKind};
use majit_charon_reader::{Llbc, Statement};

use crate::common::{INTERPRETER_LLBC, load_llbc};

/// The reads that feed a drop flag or the discriminant of a partly moved
/// value belong to the cleanup itself.
fn is_real_work(stmt: &Statement) -> bool {
    match stmt.stmt_kind() {
        Ok(StmtKind::StorageLive(_))
        | Ok(StmtKind::StorageDead(_))
        | Ok(StmtKind::PlaceMention(_))
        | Ok(StmtKind::Assert(_))
        | Ok(StmtKind::Borrowck(_)) => false,
        Ok(StmtKind::Assign(_, rv)) => !matches!(
            rv,
            Rvalue::Use(..) | Rvalue::Ref { .. } | Rvalue::RawPtr { .. } | Rvalue::Discriminant(..)
        ),
        Ok(StmtKind::Unknown) | Err(_) => true,
    }
}

/// What the blocks reachable from an unwind edge do.
struct UnwindPath {
    /// A call, or a return to the normal path.
    leaves_cleanup: Option<&'static str>,
    /// A statement other than bookkeeping.
    works: bool,
}

/// Follow every path from `start`; a drop flag branches around its `Drop`.
fn unwind_path(llbc: &Llbc, blocks: &[BasicBlock], start: usize) -> UnwindPath {
    let mut path = UnwindPath {
        leaves_cleanup: None,
        works: false,
    };
    let mut seen = vec![false; blocks.len()];
    let mut pending = vec![start];
    while let Some(index) = pending.pop() {
        if std::mem::replace(&mut seen[index], true) {
            continue;
        }
        let block = &blocks[index];
        path.works |= block.statements.iter().any(is_real_work);
        match block.term(llbc) {
            Ok(
                TermKind::Goto { target }
                | TermKind::Drop { target, .. }
                | TermKind::Assert { target, .. },
            ) => pending.push(target as usize),
            Ok(TermKind::Switch { targets, .. }) => match targets {
                SwitchTargets::If(yes, no) => pending.extend([yes as usize, no as usize]),
                SwitchTargets::SwitchInt(_, arms, default) => {
                    pending.extend(arms.iter().map(|(_, target)| *target as usize));
                    pending.push(default as usize);
                }
            },
            Ok(TermKind::Return) => path.leaves_cleanup = Some("Return"),
            Ok(TermKind::Call { .. }) => path.leaves_cleanup = Some("Call"),
            _ => {}
        }
    }
    path
}

#[test]
fn unwind_edges_lead_only_to_destructor_cleanup() {
    let llbc = load_llbc(INTERPRETER_LLBC);
    let mut inspected = 0;
    let mut handlers = Vec::new();
    for fd in llbc.iter_local_fns() {
        let Some(body) = fd.unstructured() else {
            continue;
        };
        let name = fd.item_meta.name_path_str();
        let blocks = body.body();
        for (index, block) in blocks.iter().enumerate() {
            let (is_drop, on_unwind) = match block.term(llbc) {
                Ok(TermKind::Drop { on_unwind, .. }) => (true, on_unwind),
                Ok(TermKind::Call { on_unwind, .. } | TermKind::Assert { on_unwind, .. }) => {
                    (false, on_unwind)
                }
                _ => continue,
            };
            inspected += 1;
            let path = unwind_path(llbc, &blocks, on_unwind as usize);
            if let Some(end) = path.leaves_cleanup {
                handlers.push(format!(
                    "{name}::bb{index} -> bb{on_unwind} reaches a {end}"
                ));
            } else if path.works && !is_drop {
                // The unwind edge of a `Drop` continues the destructors.
                handlers.push(format!("{name}::bb{index} -> bb{on_unwind} does work"));
            }
        }
    }
    assert!(inspected > 0);
    assert!(handlers.is_empty(), "{handlers:#?}");
}
