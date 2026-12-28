//! Guard resume-data snapshot capture.
//!
//! **Parity:** trace-side counterpart of `resume.py`'s `capture_resumedata`
//! (implementation mirror `majit-metainterp/resume.rs`).
//!
//! Builds the resume-data snapshot attached to the last recorded guard
//! (the `capture_resumedata` analogue): the single-frame path
//! (`walker_capture_snapshot_for_last_guard*`) and the multi-frame inline
//! path (`walker_capture_multi_frame_inline_snapshot`) plus the
//! inline-caller-frame computation helpers they rely on.

use super::*;

/// The JitCode `op_pc` is an offset into — the body currently being walked.
///
/// `fbw_mode.snapshot_sym.jitcode()` is the eval-loop portal. Pairing that
/// identity with a per-function or inlined-callee offset invents a coordinate
/// `can_decode_live_vars` rejects (`resume.py` `jitcodes[jitcode_pos]`).
/// Inline callees already name their body through [`InlineCalleeConsts`]; a
/// top-level per-function walk stamps [`WalkSession::recording_jitcode_index`].
pub(crate) fn walked_snapshot_jitcode<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Option<crate::state::JitCode> {
    let index = if let Some(consts) = ctx.inline_callee_consts {
        consts.jitcode_index
    } else {
        let rec = ctx.session.borrow().recording_jitcode_index;
        if rec >= 0 {
            rec
        } else {
            let snapshot_sym = ctx.fbw_mode.snapshot_sym;
            if snapshot_sym.is_null() {
                return None;
            }
            let sym = unsafe { &*snapshot_sym };
            if sym.jitcode().is_null() {
                return None;
            }
            unsafe { (*sym.jitcode()).index as i32 }
        }
    };
    if index < 0 {
        return None;
    }
    let snapshot_sym = ctx.fbw_mode.snapshot_sym;
    if !snapshot_sym.is_null() {
        let sym = unsafe { &*snapshot_sym };
        if !sym.jitcode().is_null() {
            let jc = unsafe { &*sym.jitcode() };
            if jc.index == index {
                return Some(crate::state::JitCode {
                    index,
                    payload: std::sync::Arc::clone(&jc.payload),
                });
            }
        }
    }
    let payload = crate::state::pyjitcode_for_jitcode_index(index)?;
    Some(crate::state::JitCode { index, payload })
}

/// Exact `jtransform.py handle_residual_call` trailing `-live-` marker.
///
/// The codewriter emits this immediately after every may-force/can-raise
/// residual (`[residual_call, -live-]`). `flatten.py insert_exits` then
/// emits `catch_exception` after those block ops, so the live is the
/// adjacent next op. `pyjitpl.py get_list_of_active_boxes` with
/// `after_residual_call=True` asserts `ord(self.jitcode.code[pc]) == op_live`
/// at `self.pc`; there is no catch to skip.
fn trailing_live_marker(payload: &crate::PyJitCode, call_pc: usize) -> Option<usize> {
    let call = op_at(payload, call_pc)?;
    let marker = op_at(payload, call.next_pc)?;
    (marker.opname == "live").then_some(marker.pc)
}

/// Instruction at `pc`: the cached list when `pc` is an op start, else
/// `decode_op_at`. `preceding_live_marker` subtracts `SIZE_LIVE_OP`, and
/// that byte is an op start only when the previous instruction is a `-live-`.
fn op_at(payload: &crate::PyJitCode, pc: usize) -> Option<crate::jitcode_runtime::DecodedOp> {
    payload
        .decoded_op_at(pc)
        .cloned()
        .or_else(|| crate::jitcode_runtime::decode_op_at(payload.jitcode.code.as_slice(), pc))
}

/// After-pops `-live-` of the residual whose trailing `-live-` is `jit_pc`
/// (`jtransform.py handle_residual_call`).
///
/// `GUARD_NOT_FORCED` / `GUARD_NO_EXCEPTION` capture at that trailing
/// marker (`get_list_of_active_boxes(after_residual_call=True)`). Leftover
/// dest colors still name the CALL GET dests; fallthrough pcdep maps those
/// colors onto locals. Encode must hide them the same way as after-pops.
pub(crate) fn after_pops_of_trailing_live(
    payload: &crate::PyJitCode,
    jit_pc: usize,
) -> Option<usize> {
    if let Some(slot) = payload.op_marker_facts_at(jit_pc) {
        return slot
            .after_pops_of_trailing_live
            .get_or_init(|| after_pops_of_trailing_live_uncached(payload, jit_pc));
    }
    after_pops_of_trailing_live_uncached(payload, jit_pc)
}

fn after_pops_of_trailing_live_uncached(
    payload: &crate::PyJitCode,
    jit_pc: usize,
) -> Option<usize> {
    if !payload
        .jitcode
        .can_decode_live_vars(jit_pc, crate::state::op_live())
    {
        return None;
    }
    let ops = payload.decoded_ops();
    if let Ok(i) = ops.binary_search_by_key(&jit_pc, |op| op.pc)
        && i > 0
    {
        let prev = &ops[i - 1];
        if prev.opname.starts_with("residual_call")
            && trailing_live_marker(payload, prev.pc) == Some(jit_pc)
        {
            return preceding_live_marker(payload, prev.pc);
        }
    }
    ops.iter()
        .find(|op| {
            op.opname.starts_with("residual_call")
                && trailing_live_marker(payload, op.pc) == Some(jit_pc)
        })
        .and_then(|op| preceding_live_marker(payload, op.pc))
}

/// The `-live-` directly before `op_pc`: the liveness a plain guard reads
/// (`get_list_of_active_boxes`, `pc = self.pc - SIZE_LIVE_OP`).
/// The marker must be a decodable `-live-` startpoint, not an operand byte equal to `op_live`.
pub(crate) fn preceding_live_marker(payload: &crate::PyJitCode, op_pc: usize) -> Option<usize> {
    const SIZE_LIVE_OP: usize = majit_jitcode::liveness::OFFSET_SIZE + 1;
    let pc = op_pc.checked_sub(SIZE_LIVE_OP)?;
    let marker = op_at(payload, pc)?;
    (marker.opname == "live"
        && marker.next_pc == op_pc
        && payload
            .jitcode
            .can_decode_live_vars(pc, crate::state::op_live()))
    .then_some(pc)
}

fn residual_call_follows(
    payload: &crate::PyJitCode,
    op: &crate::jitcode_runtime::DecodedOp,
) -> bool {
    op_at(payload, op.next_pc).is_some_and(|next| next.opname.starts_with("residual_call"))
}

/// Ops `handle_regular_call` may emit between the after-pops `-live-` and
/// the residual (`jtransform.py`). COMPARE wraps the call in
/// `catch_exception`; LOAD_ATTR plants a `ref_guard_value` on the receiver.
/// The after-pops `-live-` is re-keyed to fallthrough, so a containing-py
/// change here is still this opcode's residual, not the next opcode's body.
fn is_after_pops_to_residual_tail(opname: &str) -> bool {
    opname == "live"
        || opname == "catch_exception"
        || opname.contains("guard")
        || opname.starts_with("residual_call")
}

/// First `residual_call` still belonging to the opcode that owns `start`.
///
/// Walks past GET pops. An after-pops `-live-` re-keyed to the call's
/// fallthrough (`py_exact_by_jit_pc`) would otherwise look like a
/// containing-py change and stop the walk before the residual
/// (`leftover_residual_call_list_r` / [`after_pops_live_marker_in_opcode`]).
pub(crate) fn residual_call_in_opcode(
    payload: &crate::PyJitCode,
    start: usize,
) -> Option<crate::jitcode_runtime::DecodedOp> {
    let ops = payload.decoded_ops();
    match ops.binary_search_by_key(&start, |op| op.pc) {
        Ok(start_i) => residual_call_in_opcode_ops(payload, ops, start_i),
        Err(_) => residual_call_in_opcode_decode(payload, start),
    }
}

fn residual_call_in_opcode_ops(
    payload: &crate::PyJitCode,
    ops: &[crate::jitcode_runtime::DecodedOp],
    start_i: usize,
) -> Option<crate::jitcode_runtime::DecodedOp> {
    let start_op = &ops[start_i];
    if start_op.opname == "live" && residual_call_follows(payload, start_op) {
        return op_at(payload, start_op.next_pc);
    }
    let start_py = crate::py_coord::opcode_owner_py_pc_for_payload(payload, start_op.pc);
    for op in &ops[start_i..] {
        if op.opname.starts_with("residual_call") {
            return Some(op.clone());
        }
        if op.next_pc <= op.pc {
            break;
        }
        let next_py = crate::py_coord::opcode_owner_py_pc_for_payload(payload, op.next_pc);
        if next_py != start_py {
            // After-pops `-live-` re-keyed to fallthrough: still this CALL.
            if let Some(next_op) = op_at(payload, op.next_pc)
                && is_after_pops_to_residual_tail(next_op.opname)
            {
                continue;
            }
            break;
        }
    }
    None
}

fn residual_call_in_opcode_decode(
    payload: &crate::PyJitCode,
    start: usize,
) -> Option<crate::jitcode_runtime::DecodedOp> {
    let code = payload.jitcode.code.as_slice();
    if let Some(op) = crate::jitcode_runtime::decode_op_at(code, start)
        && op.opname == "live"
        && residual_call_follows(payload, &op)
    {
        return crate::jitcode_runtime::decode_op_at(code, op.next_pc);
    }
    let start_py = crate::py_coord::opcode_owner_py_pc_for_payload(payload, start);
    let mut pc = start;
    while pc < code.len() {
        let op = crate::jitcode_runtime::decode_op_at(code, pc)?;
        if op.opname.starts_with("residual_call") {
            return Some(op);
        }
        if op.next_pc <= pc {
            break;
        }
        let next_py = crate::py_coord::opcode_owner_py_pc_for_payload(payload, op.next_pc);
        if next_py != start_py {
            if let Some(next_op) = crate::jitcode_runtime::decode_op_at(code, op.next_pc)
                && is_after_pops_to_residual_tail(next_op.opname)
            {
                pc = op.next_pc;
                continue;
            }
            break;
        }
        pc = op.next_pc;
    }
    None
}

/// After-pops `-live-` of the Python opcode that owns `jit_pc`
/// (`jtransform.py` `handle_regular_call`).
///
/// `preceding_live_marker(jit_pc)` hits when `jit_pc` is the residual
/// itself. A collapsed helper is often entered at the opcode-start twin
/// (`resume_marker_for_jitcode_pc`); that coordinate has no adjacent
/// pre-call `-live-`, so scan this opcode for `residual_call` and take
/// the `-live-` immediately before it.
pub(crate) fn after_pops_live_marker_in_opcode(
    payload: &crate::PyJitCode,
    jit_pc: usize,
) -> Option<usize> {
    if let Some(slot) = payload.op_marker_facts_at(jit_pc) {
        return slot
            .after_pops_live_marker_in_opcode
            .get_or_init(|| after_pops_live_marker_in_opcode_uncached(payload, jit_pc));
    }
    after_pops_live_marker_in_opcode_uncached(payload, jit_pc)
}

fn after_pops_live_marker_in_opcode_uncached(
    payload: &crate::PyJitCode,
    jit_pc: usize,
) -> Option<usize> {
    // Adjacent residual / inline / assembler: the after-pops `-live-` is
    // the previous instruction. An opcode-entry `-live-` must not take
    // the previous opcode's trailing marker (`SIZE_LIVE_OP` adjacency).
    if let Some(op) = op_at(payload, jit_pc)
        && (op.opname.starts_with("residual_call")
            || op.opname.starts_with("inline_call")
            || op.opname.starts_with("call_assembler"))
        && let Some(marker) = preceding_live_marker(payload, jit_pc)
    {
        let start = payload
            .resume_marker_for_jitcode_pc(jit_pc)
            .unwrap_or(jit_pc);
        // Opcode-start is the pre-pop twin. Treating it as after-pops
        // hides dests at the wrong depth and blackhole re-GETs NULL
        // slots (`UNPACK_SEQUENCE` / `IMPORT_NAME` / `STORE_FAST`).
        // After-pops `-live-` can itself be a startpoint (`start ==
        // marker`) when portal merge-green aliases it
        // (`resume_marker_for_jitcode_pc`); GET pops immediately
        // before it still make it after-pops (`handle_regular_call`).
        if marker != start || pops_immediately_precede_live(payload, marker) {
            return Some(marker);
        }
    }
    // This pc is the after-pops `-live-` itself: GET/SET/`emit_vsd!`
    // then this live then residual / inline (`flatten.py` live one
    // before the op). Portal merge-green aliases it as the opcode-entry
    // twin, so the residual walk below starts here and never sees the
    // GET pops.
    if let Some(op) = op_at(payload, jit_pc)
        && op.opname == "live"
        && pops_immediately_precede_live(payload, jit_pc)
        && op_at(payload, op.next_pc).is_some_and(|next| after_pops_body_opname(next.opname))
    {
        return Some(jit_pc);
    }
    let start = payload
        .resume_marker_for_jitcode_pc(jit_pc)
        .unwrap_or(jit_pc);
    // Opcode-entry start can miss a residual that sits after a re-keyed
    // after-pops `-live-` plus `catch_exception` / a promote guard. The
    // resume pc itself is already that marker; search from there too.
    let residual = residual_call_in_opcode(payload, start).or_else(|| {
        (start != jit_pc)
            .then(|| residual_call_in_opcode(payload, jit_pc))
            .flatten()
    });
    if let Some(residual) = residual {
        // Opcode-start is the pre-pop twin (`residual_without_after_pops`).
        // After-pops `-live-` is itself a startpoint, so `start` can equal
        // that marker; GET pops immediately before it still make it
        // after-pops (`jtransform.py` `handle_regular_call`).
        let marker = preceding_live_marker(payload, residual.pc)
            .or_else(|| last_live_before(payload, start.min(residual.pc), residual.pc));
        if let Some(marker) = marker
            && (marker != start || pops_immediately_precede_live(payload, marker))
        {
            return Some(marker);
        }
    }
    // Inlined COMPARE / BINARY: `emit_popvalue_ref` still plants the
    // after-pops `-live-` (`jtransform.py handle_regular_call`) but the
    // body is not a residual. Opcode-start GET pops then this marker.
    after_pops_live_following_get_pops(payload, start).or_else(|| {
        (start != jit_pc)
            .then(|| after_pops_live_following_get_pops(payload, jit_pc))
            .flatten()
    })
}

/// Last `-live-` strictly before `end` in `[start, end)`. COMPARE wraps
/// the residual in `catch_exception`, so the after-pops marker is not
/// `SIZE_LIVE_OP`-adjacent (`after_pops_live_survives_catch_exception_and_promote_guard`).
fn last_live_before(payload: &crate::PyJitCode, start: usize, end: usize) -> Option<usize> {
    let prefix = payload.decoded_ops_before(end);
    if let Ok(i) = prefix.binary_search_by_key(&start, |op| op.pc) {
        return prefix[i..]
            .iter()
            .filter(|op| op.opname == "live")
            .last()
            .map(|op| op.pc);
    }
    let code = payload.jitcode.code.as_slice();
    let mut pc = start;
    let mut last = None;
    while pc < end {
        let op = crate::jitcode_runtime::decode_op_at(code, pc)?;
        if op.opname == "live" {
            last = Some(op.pc);
        }
        if op.next_pc <= pc {
            break;
        }
        pc = op.next_pc;
    }
    last
}

fn pop_dests_nonempty(payload: &crate::PyJitCode, py: usize) -> bool {
    payload
        .metadata
        .pop_slot_color_by_py_pc
        .get(py)
        .is_some_and(|v| !v.is_empty())
}

/// Whether `next` is the body that follows after-pops `-live-`
/// (`jtransform.py` `handle_regular_call` residual / inline, COMPARE
/// `catch_exception` wrap, `do_fixed_list_setitem` `setarrayitem_vable`).
pub(crate) fn after_pops_body_opname(opname: &str) -> bool {
    opname.starts_with("setarrayitem_vable")
        || opname.starts_with("residual_call")
        || opname.starts_with("inline_call")
        || opname.starts_with("call_assembler")
        || opname.starts_with("catch_exception")
}

/// `emit_popvalue_ref` is GET then SET-None then `emit_vsd!`
/// (`setfield_vable` of valuestackdepth) immediately before after-pops
/// `-live-`. A lone GET is `LOAD_FAST`; a SET without GET is
/// `do_fixed_list_setitem` of the previous opcode.
fn pops_immediately_precede_live(payload: &crate::PyJitCode, live_pc: usize) -> bool {
    let ops = payload.decoded_ops_before(live_pc);
    let mut seen_get = false;
    let mut expect_get_after_set = false;
    let mut get_py = None;
    for op in ops.iter().rev() {
        if op.opname.starts_with("setfield_vable") {
            continue;
        }
        if op.opname.starts_with("setarrayitem_vable") {
            expect_get_after_set = true;
            continue;
        }
        if op.opname.starts_with("getarrayitem_vable") {
            if !expect_get_after_set {
                return false;
            }
            get_py = Some(crate::py_coord::opcode_owner_py_pc_for_payload(
                payload, op.pc,
            ));
            seen_get = true;
            expect_get_after_set = false;
            continue;
        }
        break;
    }
    if !seen_get || expect_get_after_set {
        return false;
    }
    let Some(get_py) = get_py else {
        return false;
    };
    let Some(live_op) = op_at(payload, live_pc) else {
        return false;
    };
    // After-pops live is re-keyed to fallthrough in `py_exact_by_jit_pc`;
    // the GET owner is the popping opcode. The instruction after this
    // live is still that opcode (`handle_regular_call`). Opcode-start of
    // a peek residual (`IMPORT_FROM`) sits after the previous opcode's
    // LOAD_FAST GET/SET/vsd; those GETs belong to a different py.
    crate::py_coord::opcode_owner_py_pc_for_payload(payload, live_op.next_pc) == get_py
}

/// Python pc of the `emit_popvalue_ref` GET pops immediately before `jit_pc`.
///
/// After-pops `-live-` is re-keyed to fallthrough in `py_exact_by_jit_pc`,
/// and that next opcode also has dests (`STORE_FAST` / `COMPARE_OP` after
/// `IMPORT_NAME`). Exact-py dest_owner would then scan from the later
/// opcode and miss the GET pops. Walk back through the after-pops body
/// (`setarrayitem_vable` / residual / `catch_exception`) onto those GETs
/// and stop at the opcode-start `-live-` (next is GET) so a later
/// opcode-start does not steal the previous pop (`LOAD_FAST` entry).
fn preceding_get_pop_dest_py(payload: &crate::PyJitCode, jit_pc: usize) -> Option<usize> {
    if let Some(op) = op_at(payload, jit_pc)
        && op.opname == "live"
    {
        let through =
            op_at(payload, op.next_pc).is_some_and(|next| after_pops_body_opname(next.opname));
        // Opcode-start whose body is a residual (`IMPORT_FROM` peeks TOS)
        // looks like after-pops (next is `residual_call`) but has no GET
        // pops of its own. Walking would steal the previous opcode's dests.
        if !through || !pops_immediately_precede_live(payload, jit_pc) {
            return None;
        }
    }
    let ops = payload.decoded_ops_before(jit_pc);
    let mut seen_get = false;
    let mut get_py = None;
    for op in ops.iter().rev() {
        if op.opname.starts_with("getarrayitem_vable") {
            seen_get = true;
            get_py = Some(crate::py_coord::opcode_owner_py_pc_for_payload(
                payload, op.pc,
            ));
            continue;
        }
        if op.opname.starts_with("setarrayitem_vable") {
            continue;
        }
        if op.opname.starts_with("residual_call")
            || op.opname.starts_with("inline_call")
            || op.opname.starts_with("call_assembler")
        {
            if op.next_pc <= jit_pc {
                break;
            }
            continue;
        }
        if op.opname.starts_with("catch_exception") {
            continue;
        }
        if op.opname == "live" {
            let through =
                op_at(payload, op.next_pc).is_some_and(|next| after_pops_body_opname(next.opname));
            if through {
                continue;
            }
            break;
        }
        if seen_get {
            continue;
        }
        break;
    }
    get_py.filter(|&py| seen_get && pop_dests_nonempty(payload, py))
}

/// Python pc whose `emit_popvalue_ref` dests belong to `jit_pc`.
///
/// After-pops `-live-` is often re-keyed to fallthrough in
/// `py_exact_by_jit_pc` (`jtransform.py` `handle_regular_call`), so
/// [`opcode_owner_py_pc_for_payload`] at that marker (and at a
/// `setarrayitem_vable` interior with `py_pc=-1`) misses
/// `pop_slot_color_by_py_pc[STORE_FAST]`. The GET pops immediately
/// before `jit_pc` still name the popping opcode when fallthrough also
/// has dests. Containing then floor still name it at opcode-start.
/// Do not walk an earlier opcode: that would steal dests of a previous
/// pop for `LOAD_FAST` entry.
fn dest_owner_py_pc(payload: &crate::PyJitCode, jit_pc: usize) -> Option<usize> {
    if let Some(slot) = payload.op_marker_facts_at(jit_pc) {
        return slot
            .dest_owner_py_pc
            .get_or_init(|| dest_owner_py_pc_uncached(payload, jit_pc));
    }
    dest_owner_py_pc_uncached(payload, jit_pc)
}

fn dest_owner_py_pc_uncached(payload: &crate::PyJitCode, jit_pc: usize) -> Option<usize> {
    if let Some(py) = preceding_get_pop_dest_py(payload, jit_pc) {
        return Some(py);
    }
    let owner = crate::py_coord::opcode_owner_py_pc_for_payload(payload, jit_pc);
    if pop_dests_nonempty(payload, owner) {
        return Some(owner);
    }
    None
}

/// First decodable JitCode offset of `dest_py` (`py_exact_by_jit_pc`).
///
/// Opcode-start `-live-` opens that run. Scanning from an interior
/// non-decode pc, or from the after-pops live itself, never sees the
/// GET pops (`STORE_FAST` `setarrayitem_vable` body).
fn first_decodable_pc_of_py(payload: &crate::PyJitCode, dest_py: usize) -> Option<usize> {
    payload
        .metadata
        .py_exact_by_jit_pc
        .iter()
        .find_map(|&(off, py)| {
            if py as usize != dest_py {
                return None;
            }
            let off = off as usize;
            let op = op_at(payload, off)?;
            // After-pops `-live-` re-keyed to fallthrough is the first
            // exact key of the *next* opcode. Opcode-start is the live
            // whose next is not the after-pops body.
            if op.opname == "live" {
                let through = op_at(payload, op.next_pc)
                    .is_some_and(|next| after_pops_body_opname(next.opname));
                if through {
                    return None;
                }
            }
            Some(off)
        })
}

/// GET dest colors of the opcode whose `emit_popvalue_ref` owns `jit_pc`.
pub(crate) fn dest_slot_colors_at_jit_pc(
    payload: &crate::PyJitCode,
    jit_pc: usize,
) -> &[(u16, u16)] {
    dest_owner_py_pc(payload, jit_pc)
        .and_then(|py| payload.metadata.pop_slot_color_by_py_pc.get(py))
        .map(|v| v.as_slice())
        .unwrap_or(&[])
}

/// After-pops `-live-` that follows `emit_popvalue_ref` GET/SET-None
/// pairs when the opcode has no residual (`COMPARE_OP` / `BINARY_OP`
/// specialized in the codewriter, `STORE_FAST` `do_fixed_list_setitem`).
fn after_pops_live_following_get_pops(payload: &crate::PyJitCode, start: usize) -> Option<usize> {
    // `emit_popvalue_ref` publishes dest colors (`pop_slot_color_by_py_pc`).
    // LOAD_FAST is also GET then SET then the next opcode's `-live-`;
    // treating that live as after-pops collapses the helper onto the next
    // opcode (`locals_proxy_extra_key_hot` `probe_callee_extra`).
    let dest_py = dest_owner_py_pc(payload, start)?;
    if dest_slot_colors_at_jit_pc(payload, start).is_empty() {
        return None;
    }
    let pc = first_decodable_pc_of_py(payload, dest_py).unwrap_or(start);
    let ops = payload.decoded_ops();
    match ops.binary_search_by_key(&pc, |op| op.pc) {
        Ok(i) => after_pops_live_following_get_pops_ops(payload, ops, i, dest_py),
        Err(_) => after_pops_live_following_get_pops_decode(payload, pc, dest_py),
    }
}

fn after_pops_live_following_get_pops_ops(
    payload: &crate::PyJitCode,
    ops: &[crate::jitcode_runtime::DecodedOp],
    start_i: usize,
    dest_py: usize,
) -> Option<usize> {
    let mut seen_get = false;
    for op in &ops[start_i..] {
        if op.opname.starts_with("getarrayitem_vable") {
            seen_get = true;
        } else if op.opname == "live" && seen_get {
            return Some(op.pc);
        } else if op.opname.starts_with("residual_call")
            || op.opname.starts_with("inline_call")
            || op.opname.starts_with("call_assembler")
        {
            return None;
        }
        if op.next_pc <= op.pc {
            break;
        }
        let next_py = crate::py_coord::opcode_owner_py_pc_for_payload(payload, op.next_pc);
        if next_py != dest_py {
            if let Some(next_op) = op_at(payload, op.next_pc)
                && next_op.opname == "live"
                && seen_get
            {
                return Some(next_op.pc);
            }
            break;
        }
    }
    None
}

fn after_pops_live_following_get_pops_decode(
    payload: &crate::PyJitCode,
    mut pc: usize,
    dest_py: usize,
) -> Option<usize> {
    let code = payload.jitcode.code.as_slice();
    if crate::jitcode_runtime::decode_op_at(code, pc).is_none() {
        return None;
    }
    let mut seen_get = false;
    while pc < code.len() {
        let op = crate::jitcode_runtime::decode_op_at(code, pc)?;
        if op.opname.starts_with("getarrayitem_vable") {
            seen_get = true;
        } else if op.opname == "live" && seen_get {
            return Some(op.pc);
        } else if op.opname.starts_with("residual_call")
            || op.opname.starts_with("inline_call")
            || op.opname.starts_with("call_assembler")
        {
            return None;
        }
        if op.next_pc <= pc {
            break;
        }
        let next_py = crate::py_coord::opcode_owner_py_pc_for_payload(payload, op.next_pc);
        if next_py != dest_py {
            if let Some(next_op) = crate::jitcode_runtime::decode_op_at(code, op.next_pc)
                && next_op.opname == "live"
                && seen_get
            {
                return Some(next_op.pc);
            }
            break;
        }
        pc = op.next_pc;
    }
    None
}

/// After `do_residual_call` / `execute_varargs`, `MIFrame._get_opimpl_method`
/// (`pyjitpl.py`) has already advanced `self.pc` past the call. After
/// `MetaInterp.finishframe_exception`, that pc is the `catch_exception`
/// target. `MetaInterp.generate_guard` / `capture_resumedata` snapshot that
/// live frame pc. `live_after_jit_pc` is the walker word for it; a nested
/// helper walk must not clobber it (`run_orthodox_helper_subwalk`).
pub(crate) fn current_frame_guard_capture_pc(
    payload: &crate::PyJitCode,
    op_pc: usize,
    live_after_jit_pc: usize,
) -> usize {
    let op_live = crate::state::op_live();
    if live_after_jit_pc != usize::MAX
        && payload
            .jitcode
            .can_decode_live_vars(live_after_jit_pc, op_live)
    {
        live_after_jit_pc
    } else {
        op_pc
    }
}

/// When a guard is captured at or after the after-pops `-live-`, resume
/// there rather than at the opcode-start twin.
///
/// `resume_marker_for_jitcode_pc` is the containing Python opcode's
/// leading `-live-`. `emit_popvalue_ref` has already written NULL into
/// the dest slots, so blackhole re-running those GETs from opcode-start
/// is `call on null callable` / `comparison on null operand`.
/// `get_list_of_active_boxes` at the after-pops `-live-` numbers the GET
/// dests (`jtransform.py` `handle_regular_call`, `pc = self.pc - SIZE_LIVE_OP`).
///
/// `generate_guard(resumepc=orgpc)` (`pyjitpl.py`) stores the recording
/// op itself. When that orgpc is a decode startpoint, keep it — the
/// adjacent `-live-` is liveness, not the resume pc (`flatten.py`
/// "`-live-` should be one before" `int_sub_jump_if_ovf`). An opcode-start
/// chosen still moves to after-pops (`handle_regular_call`).
pub(crate) fn resume_pc_past_call_pops(
    payload: &crate::PyJitCode,
    op_pc: usize,
    chosen: i32,
) -> i32 {
    let Some(after_pops) = after_pops_live_marker_in_opcode(payload, op_pc).or_else(|| {
        (chosen >= 0)
            .then(|| after_pops_live_marker_in_opcode(payload, chosen as usize))
            .flatten()
    }) else {
        return chosen;
    };
    let chosen_u = if chosen >= 0 { chosen as usize } else { op_pc };
    if chosen_u == op_pc
        && payload
            .jitcode
            .can_decode_live_vars(op_pc, crate::state::op_live())
    {
        return chosen;
    }
    if op_pc >= after_pops || chosen_u >= after_pops {
        after_pops as i32
    } else {
        chosen
    }
}

/// Byte after a catch-entry `-live-` plus `last_exception` / `last_exc_value`.
///
/// `flatten.py generate_last_exc` plants those reads at the catch-link
/// target, immediately after the target's leading `-live-`.
fn last_exception_prefix_end(payload: &crate::PyJitCode, live_pc: usize) -> Option<usize> {
    let live = op_at(payload, live_pc)?;
    if live.opname != "live" {
        return None;
    }
    let mut pc = live.next_pc;
    let mut saw = false;
    loop {
        let Some(op) = op_at(payload, pc) else {
            break;
        };
        if op.opname == "last_exception" || op.opname == "last_exc_value" {
            saw = true;
            if op.next_pc <= pc {
                break;
            }
            pc = op.next_pc;
            continue;
        }
        break;
    }
    saw.then_some(pc)
}

/// Catch-entry `-live-` and first byte after `last_exception` /
/// `last_exc_value` when `pc` is that landing or one of those reads.
fn last_exception_prefix_bounds(payload: &crate::PyJitCode, pc: usize) -> Option<(usize, usize)> {
    if let Some(end) = last_exception_prefix_end(payload, pc) {
        return Some((pc, end));
    }
    let live = live_marker_at_or_before(payload, pc)?;
    let end = last_exception_prefix_end(payload, live)?;
    (pc < end && pc >= live).then_some((live, end))
}

/// When `chosen` is a catch-entry landing, resume at the recording op's
/// own `-live-` (`pyjitpl.py generate_guard(resumepc=orgpc)`).
///
/// `resume_marker_for_jitcode_pc` is the handler's leading `-live-`.
/// `blackhole.py handle_exception_in_frame` sets `exception_last_value`
/// before jumping there. A guard captured after `flatten.py
/// generate_last_exc` already sits past those reads; remapping back to
/// the landing starts `bhimpl_last_exception` with a null slot.
///
/// Capture at the landing itself keeps that `-live-`: it is a decodable
/// startpoint, and `handle_exception_in_frame` seeds the cell before the
/// jump. Abort convert with a null latch uses
/// [`resume_pc_skip_last_exception_prefix`].
pub(crate) fn resume_pc_past_last_exception(
    payload: &crate::PyJitCode,
    op_pc: usize,
    chosen: i32,
) -> i32 {
    if chosen < 0 {
        return chosen;
    }
    let chosen_u = chosen as usize;
    if last_exception_prefix_end(payload, chosen_u).is_none() {
        return chosen;
    }
    let op_live = crate::state::op_live();
    if let Some(m) = live_marker_at_or_before(payload, op_pc)
        && payload.jitcode.can_decode_live_vars(m, op_live)
    {
        return m as i32;
    }
    chosen
}

/// Abort convert with `raising_exception=False` and a null latch must not
/// resume inside `flatten.py generate_last_exc`. `bhimpl_last_exception`
/// asserts `exception_last_value`. Skip to the first byte after those reads.
pub(crate) fn resume_pc_skip_last_exception_prefix(payload: &crate::PyJitCode, pc: usize) -> usize {
    last_exception_prefix_bounds(payload, pc)
        .map(|(_, end)| end)
        .unwrap_or(pc)
}

/// The last `-live-` at or before `op_pc`.
fn live_marker_at_or_before(payload: &crate::PyJitCode, op_pc: usize) -> Option<usize> {
    if let Some(op) = payload.decoded_op_at(op_pc)
        && op.opname == "live"
    {
        return Some(op.pc);
    }
    if let Some(marker) = preceding_live_marker(payload, op_pc) {
        return Some(marker);
    }
    let ops = payload.decoded_ops();
    let end = ops.partition_point(|op| op.pc <= op_pc);
    ops[..end]
        .iter()
        .rev()
        .find(|op| op.opname == "live")
        .map(|op| op.pc)
}

/// Whether a `jit_merge_point` sits in `[op_pc, marker)`.
fn merge_point_between(payload: &crate::PyJitCode, op_pc: usize, marker: usize) -> bool {
    if marker <= op_pc {
        return false;
    }
    let ops = payload.decoded_ops();
    let start = ops.partition_point(|op| op.pc < op_pc);
    let end = ops.partition_point(|op| op.pc < marker);
    ops[start..end]
        .iter()
        .any(|op| op.opname == "jit_merge_point")
}

/// Exact `pcdep_by_jit_pc` row emptiness — not the predecessor scan.
///
/// `pcdep_for_jitcode_pc` is a largest-offset-≤ lookup, so an absent
/// later `-live-` would inherit the previous opcode's map.
/// `get_live_vars_info` walks BACK onto the marker itself; the producer
/// ships a row at every assembled `-live-` so an exact hit is that
/// marker's own map.
#[cfg(test)]
pub(crate) fn exact_pcdep_row_is_empty_in(
    table: &[(usize, Vec<(u8, u16, u16)>)],
    jit_pc: usize,
) -> bool {
    match table.binary_search_by_key(&jit_pc, |&(off, _)| off) {
        Ok(i) => table[i].1.is_empty(),
        Err(_) => true,
    }
}

/// Exact-hit vs predecessor-scan rule used by [`PyJitCode::pcdep_for_snapshot_entry`].
#[cfg(test)]
pub(crate) fn pcdep_for_snapshot_entry_in(
    table: &[(usize, Vec<(u8, u16, u16)>)],
    jit_pc: usize,
    predecessor: &[(u8, u16, u16)],
) -> Vec<(u8, u16, u16)> {
    match table.binary_search_by_key(&jit_pc, |&(off, _)| off) {
        Ok(i) => table[i].1.clone(),
        Err(_) => predecessor.to_vec(),
    }
}

/// Resume coordinate for a plain (non-after-residual) guard.
///
/// `op_pc` is the capture coordinate. Branch guards pass the jump's own
/// `-live-` (`guarded_branch_core` capture_pc = `live_before_jit_pc`;
/// `pyjitpl.py` `opimpl_goto_if_not` → `generate_guard(resumepc=orgpc)`).
/// That word is already the `get_list_of_active_boxes` coordinate
/// (`pc = self.pc - SIZE_LIVE_OP` when `self.pc` is the goto). Subtracting
/// `SIZE_LIVE_OP` from the `-live-` itself looks at a non-adjacent byte;
/// the opcode-start twin then re-executes the residual before the jump
/// (`bhimpl_goto_if_not` must re-run only the jump). When `op_pc` is still
/// the instruction after a `-live-`, [`preceding_live_marker`] recovers it.
/// The opcode-start marker of a loop-header floor is past its `jit_merge_point`
/// (`jtransform.py handle_jit_marker__jit_merge_point` op2 `-live-`), the
/// point the opcode body re-executes from.
pub(crate) fn plain_guard_resume_jitcode_pc(payload: &crate::PyJitCode, op_pc: usize) -> i32 {
    let op_live = crate::state::op_live();
    if payload.jitcode.can_decode_live_vars(op_pc, op_live) {
        return op_pc as i32;
    }
    let from_adjacent_or_twin = preceding_live_marker(payload, op_pc)
        .or_else(|| payload.resume_marker_for_jitcode_pc(op_pc))
        .map(|m| {
            jit_merge_point_pc_in_containing_floor(payload, op_pc)
                .filter(|&merge_pc| m < merge_pc && merge_pc < op_pc)
                .and_then(|merge_pc| resume_pc_past_merge_point(payload, merge_pc))
                .unwrap_or(m)
        });
    if let Some(marker) = from_adjacent_or_twin
        && payload.jitcode.can_decode_live_vars(marker, op_live)
    {
        return marker as i32;
    }
    // Quasi-immut `getfield` / `catch_exception` sit between the last `-live-`
    // and this instruction, so SIZE_LIVE_OP adjacency fails. A helper body
    // has no opcode-start twin. `get_list_of_active_boxes` still reads
    // `self.pc` of the paused frame (`pyjitpl.py generate_guard(resumepc=orgpc)`);
    // `last_live_before` is that marker when the live is not adjacent.
    last_live_before(payload, 0, op_pc)
        .filter(|&marker| payload.jitcode.can_decode_live_vars(marker, op_live))
        .map(|marker| marker as i32)
        .unwrap_or(op_pc as i32)
}

/// Select the resume marker for an after-residual-call guard.  The bytecode's
/// immediate trailing `-live-` is the RPython authority; metadata twins are
/// compatibility fallbacks for incomplete/fixture bodies.
pub(crate) fn after_residual_guard_marker(
    payload: &crate::PyJitCode,
    op_pc: usize,
    marker_call_jit_pc: Option<usize>,
) -> Option<usize> {
    trailing_live_marker(payload, op_pc).or_else(|| {
        marker_call_jit_pc
            .and_then(|call_jit_pc| payload.after_residual_call_resume_for_jitcode_pc(call_jit_pc))
            .or_else(|| payload.after_residual_marker_for_jitcode_pc(op_pc))
            .or_else(|| payload.after_residual_call_resume_for_jitcode_pc(op_pc))
    })
}

/// `pyjitpl.py capture_resumedata(after_residual_call=True)`: resume at
/// the trailing `-live-` after the residual call. Structural marker first,
/// then the walker's `live_after_jit_pc` cursor (`residual_call.rs` records
/// `op.next_pc` there), then the metadata twins inside
/// [`after_residual_guard_marker`].
fn after_residual_resume_jitcode_pc(
    payload: &crate::PyJitCode,
    op_pc: usize,
    marker_call_jit_pc: Option<usize>,
    live_after_jit_pc: usize,
) -> Option<usize> {
    after_residual_guard_marker(payload, op_pc, marker_call_jit_pc).or_else(|| {
        (live_after_jit_pc != usize::MAX
            && payload
                .jitcode
                .can_decode_live_vars(live_after_jit_pc, crate::state::op_live()))
        .then_some(live_after_jit_pc)
    })
}

/// Read the Python PC paired with a native resume word.  The codewriter builds
/// this table from Python-PC keys, including the same forward trivia skip as
/// `trivia_normalized_py_pc_for_jitcode_pc`; capture deliberately never derives
/// it from the word.
fn forward_snapshot_py_pc(jitcode_index: u32, pc: u32) -> Result<u32, DispatchError> {
    if pc == majit_ir::resumedata::NO_JITCODE_PC as u32 {
        return Ok(u32::MAX);
    }
    let payload = crate::state::pyjitcode_for_jitcode_index(jitcode_index as i32)
        .ok_or(DispatchError::GuardResumeCoordinateUnavailable { pc: pc as usize })?;
    forward_snapshot_py_pc_on(&payload, jitcode_index, pc)
}

fn forward_snapshot_py_pc_on(
    payload: &crate::PyJitCode,
    jitcode_index: u32,
    pc: u32,
) -> Result<u32, DispatchError> {
    if pc == majit_ir::resumedata::NO_JITCODE_PC as u32 {
        return Ok(u32::MAX);
    }
    // A level with no Python code object has no Python pc, and so no entry in
    // a table keyed by one. Helper bodies and `descr_call`'s tail
    // (`crate::ctor_continuation`) are such levels; `u32::MAX` is the same
    // "no coordinate" answer the sentinel arm above gives, and what every
    // reader of this field already treats as absent.
    // `jitcode_is_transparent_helper` requires `code_ptr.is_null()`, so a
    // non-null payload never takes that arm (`||` short-circuits on null).
    if payload.code_ptr.is_null() {
        return Ok(u32::MAX);
    }
    // Same reconstruction rebuild uses (`resume_py_pc_for_jitcode_word`): a
    // trailing `-live-` after a Python-call jitcode op is the CALL's
    // fallthrough, not the containing CALL / cache word.
    Ok(
        crate::py_coord::resume_py_pc_for_jitcode_word_on(payload, jitcode_index as i32, pc as i32)
            as u32,
    )
}

fn snapshot_typed_ref(value: OpRef) -> Option<OpRef> {
    (value != OpRef::NONE && value.ty() == Some(majit_ir::Type::Ref)).then_some(value)
}

fn const_ptr_is_null(value: OpRef) -> bool {
    value
        .as_const_ptr()
        .is_some_and(|r| r.is_null() || r == majit_ir::GcRef::NO_CONCRETE)
}

/// A pcdep `ConstPtr(NULL)` fills a hole only for a stored live NULL.
/// Any other NULL is a dead color.
pub(crate) fn snapshot_stack_box(value: OpRef, live_null: bool) -> Option<OpRef> {
    if opref_is_null_const_ptr(value) {
        live_null.then_some(value)
    } else {
        snapshot_typed_ref(value).filter(|v| !const_ptr_is_null(*v))
    }
}

/// Portal `virtualizable_boxes` for every array slot `0..nlocals+depth`.
///
/// `pyjitpl.py MetaInterp.virtualizable_boxes` / `resume.py`
/// `ResumeDataVirtualAdder._add_virtualizable` record every field and every
/// array item, independent of `get_list_of_active_boxes` (registers only).
/// A later `-live-` that drops the PUSH_EXC_INFO TOS register must still
/// snapshot the live frame's TOS (`virtualizable.py write_from_resume_data_partial`).
///
/// The frame-array SSA wins, including `read_boxes` wrapping a null `lst[i]`
/// as `ConstPtr(NULL)`. Register liveness never blanks that item. A
/// pcdep `ConstPtr(NULL)` fills a hole only when
/// `virtualizable_slot_stored_live_null` (`PUSH_NULL` / resume `NULLREF`)
/// and does not replace a real vable box (a dead color).
/// A real `ConstPtr(NULL)` stays; `MetaInterp.capture_resumedata` /
/// `Trace.capture_resumedata` encode the boxes that already exist and
/// never record. A missing declared box is an invariant failure.
/// A pcdep register fills a hole only when its color is in the Ref bank
/// live at the resume jitcode pc (`MIFrame.get_list_of_active_boxes`
/// liveness); a dead color never does.
/// For a `GUARD_NOT_FORCED` after a Ref residual call, skip
/// `async_force_result_slot`: `compile.py
/// ResumeGuardForcedDescr.handle_async_forcing` / `resume.py
/// force_from_resumedata` write the vable image back while the call is
/// still running, so that result home must not be published as a Ref.
/// The skipped slot keeps its existing vable box, neither filled from
/// pcdep nor cleared. `async_force_result_color` is that
/// call's result register: no pcdep entry fills a slot from it
/// (`pyjitpl.py` `MIFrame.get_list_of_active_boxes` clears it via
/// `_result_argcode`).
pub(crate) fn publish_frame_array_slots_for_snapshot<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    nlocals: usize,
    depth: usize,
    pcdep_entries: &[(u8, u16, u16)],
    live_ref_colors: &[u32],
    async_force_result_slot: Option<usize>,
    async_force_result_color: Option<u8>,
    saved: &mut Vec<(usize, Option<OpRef>)>,
) {
    let nvs = crate::virtualizable_gen::NUM_VABLE_SCALARS;
    let stack_end = nlocals + depth;
    saved.clear();
    saved.reserve(stack_end);
    let mut live_ref = [false; 256];
    for &color in live_ref_colors {
        if let Some(slot) = live_ref.get_mut(color as usize) {
            *slot = true;
        }
    }
    let mut hole = [false; 256];
    let mut hole_live_null = [false; 256];
    let mut any_hole = false;
    for slot in 0..stack_end {
        let vable_index = nvs + slot;
        saved.push((vable_index, ctx.trace_ctx.virtualizable_box_at(vable_index)));
        if Some(slot) == async_force_result_slot {
            continue;
        }
        // Slot values are `virtualizable_boxes`, independent of `-live-`
        // (`pyjitpl.py generate_guard` / `capture_resumedata` passes the
        // list as-is; `get_list_of_active_boxes` is registers only).
        let existing = ctx
            .trace_ctx
            .virtualizable_box_at(vable_index)
            .unwrap_or(OpRef::NONE);
        let live_null = ctx
            .trace_ctx
            .virtualizable_slot_stored_live_null(vable_index);
        let mut value = snapshot_typed_ref(existing).filter(|v| !const_ptr_is_null(*v));
        // A stored live NULL is a real item (`capture_resumedata` encodes
        // the existing box); only a dead or unwritten slot is a hole.
        if value.is_none() && !existing.is_none() && (!const_ptr_is_null(existing) || live_null) {
            value = Some(existing);
        }
        if value.is_none() && slot >= nlocals {
            if slot < 256 {
                hole[slot] = true;
                hole_live_null[slot] = live_null;
                any_hole = true;
                continue;
            }
            // A pcdep Ref register may fill a hole. A ConstPtr(NULL) fills
            // only a stored live NULL (`PUSH_NULL`); a color the `-live-`
            // bitmap marks dead (`get_list_of_active_boxes`) must not.
            for &(bank, color, mapped) in pcdep_entries {
                if bank == 1
                    && mapped as usize == slot
                    && Some(color as u8) != async_force_result_color
                    && live_ref.get(color as usize).copied().unwrap_or(false)
                {
                    if let Some(reg) = ctx
                        .registers_r
                        .get(color as usize)
                        .and_then(|v| snapshot_stack_box(v, live_null))
                    {
                        value = Some(reg);
                        break;
                    }
                }
            }
        }
        if let Some(value) = value {
            ctx.trace_ctx.set_virtualizable_box_at(vable_index, value);
        } else if !const_ptr_is_null(existing) {
            ctx.trace_ctx
                .set_virtualizable_box_at(vable_index, OpRef::NONE);
        }
    }
    if any_hole {
        for &(bank, color, mapped) in pcdep_entries {
            let s = mapped as usize;
            if bank != 1 || s >= stack_end || s >= 256 || !hole[s] {
                continue;
            }
            if Some(color as u8) == async_force_result_color {
                continue;
            }
            if !live_ref.get(color as usize).copied().unwrap_or(false) {
                continue;
            }
            if let Some(reg) = ctx
                .registers_r
                .get(color as usize)
                .and_then(|v| snapshot_stack_box(v, hole_live_null[s]))
            {
                ctx.trace_ctx.set_virtualizable_box_at(nvs + s, reg);
                hole[s] = false;
            }
        }
        for slot in nlocals..stack_end.min(256) {
            if !hole[slot] {
                continue;
            }
            let existing = saved[slot].1.unwrap_or(OpRef::NONE);
            if !const_ptr_is_null(existing) {
                ctx.trace_ctx
                    .set_virtualizable_box_at(nvs + slot, OpRef::NONE);
            }
        }
    }
    debug_assert!(
        ctx.trace_ctx
            .virtualizable_boxes_declared_through(stack_end)
    );
}

/// `valuestackdepth` currently in `virtualizable_boxes` — the last
/// `_opimpl_setfield_vable` box (`pyjitpl.py capture_resumedata` copies
/// those boxes as `write_box_at` left them).
pub(crate) fn published_snapshot_valuestackdepth(tc: &TraceCtx) -> Option<usize> {
    let idx = tc
        .current_virtualizable_info()?
        .static_field_index_by_name("valuestackdepth")?;
    match tc.virtualizable_entry_at(idx)?.1 {
        majit_ir::Value::Int(n) if n >= 0 => Some(n as usize),
        _ => None,
    }
}

/// Cap a `locals_cells_stack_w` publish window at the snapshot's
/// `valuestackdepth` box. `pyjitpl.py capture_resumedata` copies
/// `virtualizable_boxes` as `write_box_at` left them; slots at or above
/// that index keep the last `setarrayitem_vable` (`pyframe.py
/// popvalue_maybe_none`).
fn snapshot_stack_publish_limit(tc: &TraceCtx, limit: usize) -> usize {
    published_snapshot_valuestackdepth(tc)
        .map(|vsd| limit.min(vsd))
        .unwrap_or(limit)
}

/// Semantic slot of a `GUARD_NOT_FORCED` residual's Ref result home in
/// `locals_cells_stack_w`. `None` unless async force would write this
/// capture back while that home is still unwritten.
pub(crate) fn async_force_result_slot(
    last_guard: Option<OpCode>,
    after_residual_call: bool,
    residual_result_argcode: Option<char>,
    nlocals: usize,
    post_call_depth: usize,
) -> Option<usize> {
    if after_residual_call
        && last_guard == Some(OpCode::GuardNotForced)
        && residual_result_argcode == Some('r')
    {
        crate::trace::pending_call_result_semantic_slot(nlocals, post_call_depth)
    } else {
        None
    }
}

/// Per-guard capture buffers taken out of [`WalkSession`] so encode may
/// collect without a session borrow. Drop returns them empty with capacity
/// kept (`opencoder.py create_top_snapshot` allocates only the snapshot arrays).
struct CaptureScratch<'a> {
    session: &'a std::cell::RefCell<WalkSession>,
    active: Vec<OpRef>,
    vable: Vec<majit_metainterp::recorder::SnapshotTagged>,
    vref: Vec<majit_metainterp::recorder::SnapshotTagged>,
    stack_sync: Vec<(usize, OpRef)>,
    saved_shadow: Vec<(usize, Option<OpRef>)>,
    live_ref: Vec<u32>,
}

impl<'a> CaptureScratch<'a> {
    fn take(session: &'a std::cell::RefCell<WalkSession>) -> Self {
        let mut s = session.borrow_mut();
        Self {
            session,
            active: std::mem::take(&mut s.snapshot_active),
            vable: std::mem::take(&mut s.snapshot_vable),
            vref: std::mem::take(&mut s.snapshot_vref),
            stack_sync: std::mem::take(&mut s.snapshot_stack_sync),
            saved_shadow: std::mem::take(&mut s.snapshot_saved_shadow),
            live_ref: std::mem::take(&mut s.snapshot_live_ref),
        }
    }
}

impl Drop for CaptureScratch<'_> {
    fn drop(&mut self) {
        self.active.clear();
        self.vable.clear();
        self.vref.clear();
        self.stack_sync.clear();
        self.saved_shadow.clear();
        self.live_ref.clear();
        let mut s = self.session.borrow_mut();
        s.snapshot_active = std::mem::take(&mut self.active);
        s.snapshot_vable = std::mem::take(&mut self.vable);
        s.snapshot_vref = std::mem::take(&mut self.vref);
        s.snapshot_stack_sync = std::mem::take(&mut self.stack_sync);
        s.snapshot_saved_shadow = std::mem::take(&mut self.saved_shadow);
        s.snapshot_live_ref = std::mem::take(&mut self.live_ref);
    }
}

/// Number each paused caller once, outermost-first.
///
/// `opencoder.py` `capture_resumedata` / `_ensure_parent_resumedata`
/// walks `metainterp.framestack` and numbers each `MIFrame` once
/// (`ResumeDataLoopMemo.number`). Each `InlineFrame.parents` is the paused
/// chain this level recorded at enter: Python-to-Python stores the
/// immediate caller, a helper-reached portal copies the parked driver
/// helpers (`recursive_portal_inline_parents`). Concatenating every list
/// lists those parked helpers twice; identity is the live `WalkFrameState`
/// Rc (`InlineParentFrame::same_activation` / `MetaInterp.newframe`), so a
/// helper that recurses through itself still occupies two sections
/// (`blackhole.py` `convert_and_run_from_pyjitpl`).
pub(crate) fn framestack_resume_parent_frames(
    framestack: &[InlineFrame],
) -> Vec<InlineParentFrame> {
    let mut chain = Vec::new();
    for frame in framestack {
        extend_resume_parent_chain(&mut chain, &frame.parents);
    }
    chain
}

fn extend_resume_parent_chain(chain: &mut Vec<InlineParentFrame>, parents: &[InlineParentFrame]) {
    for parent in parents {
        if chain.iter().any(|listed| listed.same_activation(parent)) {
            continue;
        }
        chain.push(parent.clone());
    }
}

fn fill_vable_vref_into(
    ctx: &majit_metainterp::TraceCtx,
    vable: &mut Vec<majit_metainterp::recorder::SnapshotTagged>,
    vref: &mut Vec<majit_metainterp::recorder::SnapshotTagged>,
) {
    majit_metainterp::recorder::fill_vable_snapshot_from_trace(ctx, vable);
    // Empty `virtualref_boxes` encodes a 0-length vref array
    // (`opencoder.py` `_list_of_boxes([])`).
    if ctx.virtualref_boxes_len() == 0 {
        vref.clear();
    } else {
        majit_metainterp::recorder::fill_vref_snapshot_from_trace(ctx, vref);
    }
}

/// `generate_guard` (`pyjitpl.py`) keys `after_residual_call`
/// on the guard opcode itself: `GUARD_EXCEPTION` / `GUARD_NO_EXCEPTION` /
/// `GUARD_NOT_FORCED` / `GUARD_ALWAYS_FAILS` resume *after* the residual
/// call; every other guard resumes at its own opcode.  The call already
/// executed in compiled code and consumed its Python stack operands;
/// resuming at the call's own opcode would re-execute it from a
/// coordinate whose stack no longer holds those operands,
/// dropping/duplicating the side effect (e.g. an in-place `a[i] = a[j]`
/// swap losing one store at a guard-failure transition).  #124/#281.
pub(crate) fn walker_capture_snapshot_for_last_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
) -> Result<(), DispatchError> {
    walker_capture_snapshot_for_last_guard_scoped(ctx, op_pc, GuardCaptureScope::default())
}

/// `jit_merge_point` inside the Python-opcode floor that contains `jit_pc`.
///
/// Loop-header py_pcs lower `emit_portal_is_being_profiled_read` at the floor
/// and `jit_merge_point` later in the same `py_floor_by_jit_pc` region.
/// The merge point comes from the body's `LoopScanIndex` rather than re-decoding the floor.
/// Opcode case floors of a shared `PyFrame.dispatch` head contain no merge;
/// returning the head marker would snapshot the head's live Int greens
/// (`next_instr`) at a call whose own `-live-` has none.
pub(crate) fn jit_merge_point_pc_in_containing_floor(
    payload: &crate::PyJitCode,
    jit_pc: usize,
) -> Option<usize> {
    let floors = &payload.metadata.py_floor_by_jit_pc;
    let (floor_start, _) = crate::pyjitcode::floor_segment_for_jitcode_pc(floors, jit_pc)?;
    let next = floors.partition_point(|&(off, _)| off as usize <= floor_start);
    let region_end = floors
        .get(next)
        .map_or(payload.jitcode.code.len(), |&(off, _)| off as usize);
    payload
        .loop_scan()
        .merge_point_at_or_after(floor_start)
        .filter(|&merge_pc| merge_pc < region_end)
}

/// Byte after `jit_merge_point`: the op2 `-live-` when present, otherwise
/// `op.next_pc` (`jtransform.py handle_jit_marker__jit_merge_point`).
pub(super) fn resume_pc_past_merge_point(
    payload: &crate::PyJitCode,
    merge_pc: usize,
) -> Option<usize> {
    trailing_live_marker(payload, merge_pc)
        .or_else(|| op_at(payload, merge_pc).map(|op| op.next_pc))
}

/// Resume pc for a synthesized per-opcode cut: op2 `-live-` after a
/// same-floor `jit_merge_point` (`pyjitpl.py generate_guard`
/// `after_residual_call=True`), else the cut itself.
pub(crate) fn segmented_python_opcode_resume_pc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    op_pc: usize,
) -> usize {
    walked_snapshot_jitcode(ctx)
        .and_then(|jc| {
            jit_merge_point_pc_in_containing_floor(&jc.payload, op_pc)
                .and_then(|merge_pc| resume_pc_past_merge_point(&jc.payload, merge_pc))
        })
        .unwrap_or(op_pc)
}

/// Capture the `GUARD_ALWAYS_FAILS` used by a synthesized per-Python-opcode
/// debug merge point.
///
/// Recorded only for a floor that has no portal `jit_merge_point`
/// (`record_python_debug_merge_point`). The synthesized DMP sits at the
/// first operation of that Python opcode, so applying the generic
/// `GUARD_ALWAYS_FAILS` advance would skip the opcode entirely.
pub(crate) fn walker_capture_segmented_python_opcode_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
) -> Result<(), DispatchError> {
    let resume_pc = segmented_python_opcode_resume_pc(ctx, op_pc);
    if resume_pc != op_pc {
        return walker_capture_snapshot_for_last_guard_impl(
            ctx,
            op_pc,
            false,
            GuardCaptureScope {
                carried_resume_jit_pc: Some(resume_pc),
                liveness_jit_pc: Some(resume_pc),
                ..GuardCaptureScope::default()
            },
        );
    }
    walker_capture_snapshot_for_last_guard_impl(ctx, op_pc, false, GuardCaptureScope::default())
}

/// JitCode pc the segmented merge-point guard resumes at: the op2 `-live-`
/// immediately after `jit_merge_point` (`jtransform.py
/// handle_jit_marker__jit_merge_point` op2). Falls back to
/// the first byte after the merge op when that marker is missing.
pub(crate) fn segmented_merge_point_resume_pc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    merge_pc: usize,
) -> usize {
    walked_snapshot_jitcode(ctx)
        .and_then(|jc| resume_pc_past_merge_point(&jc.payload, merge_pc))
        .unwrap_or(merge_pc)
}

/// Capture the `GUARD_ALWAYS_FAILS` recorded at a portal `jit_merge_point`.
///
/// `pyjitpl.py generate_guard` with `after_residual_call=True` snapshots
/// `self.pc` after the merge-point handler has decoded the op
/// (`jtransform.py handle_jit_marker__jit_merge_point` op2 `-live-`). Carry
/// that following marker verbatim so the bridge walk enters at
/// `MIFrame.setup_resume_at_op`'s stored pc.
pub(crate) fn walker_capture_segmented_merge_point_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    merge_pc: usize,
) -> Result<(), DispatchError> {
    let resume_pc = segmented_merge_point_resume_pc(ctx, merge_pc);
    walker_capture_snapshot_for_last_guard_impl(
        ctx,
        merge_pc,
        false,
        GuardCaptureScope {
            carried_resume_jit_pc: Some(resume_pc),
            liveness_jit_pc: Some(resume_pc),
            ..GuardCaptureScope::default()
        },
    )
}

pub(crate) fn walker_capture_snapshot_for_last_guard_scoped<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    scope: GuardCaptureScope,
) -> Result<(), DispatchError> {
    // `generate_guard` (`pyjitpl.py`) sets `after_residual_call` for
    // GUARD_EXCEPTION / GUARD_NO_EXCEPTION / GUARD_NOT_FORCED /
    // GUARD_ALWAYS_FAILS. GUARD_NOT_FORCED_2 is not on that list:
    // `store_token_in_vable` records it at `compile_done_with_this_frame`
    // after `_get_opimpl_method` has already advanced `MIFrame.pc` to the
    // residual's op end, so `get_list_of_active_boxes(after_residual_call=False)`
    // reads `self.pc - SIZE_LIVE_OP` = the trailing `-live-`
    // (`jtransform.py handle_residual_call`). pyre still captures at the
    // residual_call byte; without this arm `resume_pc_past_call_pops`
    // pulls that snapshot to the after-pops dest colors the residual
    // already consumed, and leftover inputargs are numbered as CALL dests.
    let last_guard = ctx.trace_ctx.last_guard_opcode();
    let after_residual_call = matches!(
        last_guard,
        Some(
            OpCode::GuardException
                | OpCode::GuardNoException
                | OpCode::GuardNotForced
                | OpCode::GuardAlwaysFails
        )
    ) || (matches!(last_guard, Some(OpCode::GuardNotForced2))
        && walked_snapshot_jitcode(ctx)
            .and_then(|jc| trailing_live_marker(&jc.payload, op_pc))
            .is_some());
    // `optimizer.py Optimizer.emit_guard_operation` copies resume data onto
    // `GUARD_EXCEPTION` from `GUARD_NOT_FORCED`, then `_last_guard_op = None`
    // so a later guard does not inherit that catch-resume. `generate_guard`
    // (`pyjitpl.py MetaInterp.generate_guard`) sets `after_residual_call`
    // from the current opcode only.
    let scope = GuardCaptureScope {
        residual_call_catch_resume: scope.residual_call_catch_resume || after_residual_call,
        ..scope
    };
    // After residual, `MIFrame._get_opimpl_method` (`pyjitpl.py`) has already
    // advanced `self.pc` past the call; `finishframe_exception` then sets
    // `frame.pc` to the handler. `capture_resumedata` snapshots that live
    // frame pc. A later guard still passing the CALL orgpc is rewound to
    // after-pops by `resume_pc_past_call_pops` and re-executes the call
    // (`blackhole.py _resume_mainloop`). Use the current frame pc for every
    // non-after-residual guard.
    let capture_pc = if after_residual_call || scope.carried_resume_jit_pc.is_some() {
        op_pc
    } else {
        walked_snapshot_jitcode(ctx)
            .map(|jc| current_frame_guard_capture_pc(&jc.payload, op_pc, ctx.live_after_jit_pc))
            .unwrap_or(op_pc)
    };
    walker_capture_snapshot_for_last_guard_impl(ctx, capture_pc, after_residual_call, scope)
}

fn inline_snapshot_has_complete_parent_chain(n_parents: usize, n_callees: usize) -> bool {
    n_parents > 0 && n_parents == n_callees
}

/// Whether a guard emitted at the current inline depth resumes at its own
/// callee coordinate instead of collapsing to the caller's CALL boundary.
///
/// The multi-frame snapshot below fires only when the paused-caller chain
/// covers the full inline depth — one parent per active inlined callee.
/// `capture_resumedata` (`pyjitpl.py` / `resume.py`) snapshots every
/// `MIFrame` on `framestack`, so an admitted Python inline records its
/// caller (`perform_call` / `newframe`) and the chain is complete by
/// construction.  `walk_generator_resume` is that same shape: it pushes the
/// generator body as a Python `InlineFrame` whose parents are the FOR_ITER
/// caller and the `_send_ex` tail.  A generator body's `jit_merge_point` at
/// `portal_call_depth > 0` with `should_unroll_one_iteration` (`interp_jit.py`)
/// is not a loop header, so the body stays this MIFrame.  A shorter chain
/// falls through to the single-frame collapse, whose resume re-executes the
/// entire call.
pub(crate) fn walker_inline_guard_resumes_in_callee<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> bool {
    if !ctx.fbw_mode.inline_subwalk {
        return false;
    }
    let session = ctx.session.borrow();
    // Helper levels (`w_code == 0`) are looked-inside helper MIFrames, not
    // Python callees. `capture_resumedata` (`pyjitpl.py`) numbers each
    // Python `MIFrame`; a helper-reached `perform_call` records the paused
    // helper on that Python frame's parents
    // (`recursive_portal_inline_parents`). Counting helpers here made a
    // helper-reached `__index__` look like a short chain and collapsed
    // its guards to the CALL (`blackhole.py` `convert_and_run_from_pyjitpl`
    // re-enters the helper and compiles the dunder as a nested portal).
    let n_parents = session
        .framestack
        .iter()
        .filter(|frame| !frame.is_portal && !frame.is_helper_level() && !frame.parents.is_empty())
        .count();
    let n_callees = session.python_inline_depth();
    // Helpers sit on `framestack` too (`inline_depth`); they are numbered
    // from the live helper section, not this Python parent-chain test.
    if session.inline_depth() < n_callees {
        return false;
    }
    let complete = inline_snapshot_has_complete_parent_chain(n_parents, n_callees);
    debug_assert!(
        session
            .last_python_inline()
            .is_none_or(|frame| frame.parents.is_empty() || complete),
        "inlined level has parents but the chain is incomplete \
         (n_parents={n_parents} n_callees={n_callees}); every admitted \
         inline records its caller (`pyjitpl.py` `capture_resumedata`)"
    );
    if complete {
        return true;
    }
    // Driver-portal `perform_call` (`pyjitpl.py` `_opimpl_recursive_call`
    // / `newframe`): the portal jitcode is not a user `PyCode`, so
    // `w_code == 0` and the Python-callee census above skips it.
    // `capture_resumedata` still numbers that MIFrame plus the paused
    // callers `setup_call` left on `framestack`. `inline_callee_consts`
    // is the portal jitcode this walk executes.
    if !ctx.fbw_mode.transparent_helper_subwalk
        && ctx.inline_callee_consts.is_some()
        && session
            .last_inline()
            .is_some_and(|frame| !frame.parents.is_empty())
    {
        return true;
    }
    false
}

/// `pyopcode.py dispatch_bytecode`: `self.last_instr = intmask(next_instr)`
/// opens every dispatch. Bytes of the shared `interp_jit.py PyFrame.dispatch`
/// head (`PyJitCodeMetadata.dispatch_head_by_jit_pc`) run for whichever
/// instruction the `next_instr` green names; their static floor names an
/// unrelated opcode (the `bytecode_only_trace` arm lays out after the last
/// opcode body). The green is the first Int green of the head's
/// `jit_merge_point` and stays in that register across the whole head.
/// The value is the executing coordinate the per-opcode `last_instr` store
/// names (`dispatched_py_pc`); a resume coordinate normalizes it further.
/// `None` outside the head or when the register holds no concrete value.
pub(crate) fn dispatch_head_py_pc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    pjc: &crate::pyjitcode::PyJitCodePayload,
    jit_pc: usize,
) -> Option<u32> {
    if !pjc.metadata.dispatch_head_contains(jit_pc) {
        return None;
    }
    // SAFETY: `code_ptr` is the CodeObject this jitcode was built from; it
    // outlives the published jitcode.
    let code = unsafe { pjc.code_ptr.as_ref() }?;
    let color = usize::from(pjc.loop_scan().first_merge_point_int_green_reg?);
    let next_instr = match ctx.concrete_registers_i.get(color) {
        Some(ConcreteValue::Int(value)) => *value,
        _ => match ctx
            .registers_i
            .get(color)
            .and_then(|op| ctx.trace_ctx.concrete_of_opref(op))
        {
            Some(Value::Int(value)) => value,
            _ => return None,
        },
    };
    let next_instr = u32::try_from(next_instr).ok()?;
    Some(super::residual_call::dispatched_py_pc(code, next_instr))
}

/// `capture_resumedata(after_residual_call=True)` (`pyjitpl.py`) reads
/// the MIFrame registers and `virtualizable_boxes` as they stand after
/// the residual call (`write_box_at`).
pub(crate) fn walker_capture_snapshot_for_last_guard_impl<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    after_residual_call: bool,
    scope: GuardCaptureScope,
) -> Result<(), DispatchError> {
    // A guard whose resume snapshot cannot be built must abort the trace,
    // not panic.  `build_vable_snapshot_boxes` requires every virtualizable
    // box (including the identity at `[-1]`) to carry `OpRef::ty()`; a
    // deeper inlined / recursive frame can leave the identity untyped.
    // Surface a typed abort rather than tripping the
    // invariant panic (the multi-frame vable snapshot is unported).
    if !ctx.trace_ctx.vable_snapshot_buildable() {
        return Err(DispatchError::GuardSnapshotVableUntyped { pc: op_pc });
    }
    if let Some((instance, init_result, caller)) = scope.constructor_assembler {
        return walker_capture_constructor_assembler_guard(
            ctx,
            op_pc,
            instance,
            init_result,
            caller,
        );
    }
    if let Some((generator, pending, caller)) = scope.send_ex_assembler {
        return walker_capture_send_ex_assembler_guard(ctx, op_pc, generator, pending, caller);
    }
    if let Some((tail, caller, answer)) = scope.operator_tail_after_call {
        return walker_capture_operator_tail_after_call_guard(ctx, op_pc, tail, caller, answer);
    }
    let operator_tail = scope
        .operator_tail_assembler
        .clone()
        .or_else(|| ctx.session.borrow().call_entry_tail.clone());
    if let Some(entry) = operator_tail {
        return walker_capture_operator_tail_result_guard(
            ctx,
            op_pc,
            entry.tail,
            entry.caller,
            entry.result,
            entry.receiver,
        );
    }
    let ops_at_guard = ctx.trace_ctx.num_recorded_ops();
    // Snapshot semantics for walker-emitted guards
    // (`pyjitpl.py generate_guard` + `capture_resumedata`):
    //
    // `capture_resumedata` numbers one resume section per `MIFrame` on
    // `metainterp.framestack` (`resume.py` `ResumeDataLoopMemo.number`).
    // Helper jitcodes are real `MIFrame`s: `blackhole_from_resumedata`
    // re-enters each section, `_setup_return_value_*` writes the helper
    // result into the caller's result register (`code[position-1]`), and
    // `_resume_mainloop` continues the caller. A guard inside a
    // transparent helper therefore numbers the full stack
    // outermost-first: paused Python levels, the caller paused past its
    // CALL (`get_list_of_active_boxes(in_a_call=True)`), one section per
    // intermediate paused helper, and the innermost helper at the
    // guard's own jitcode coordinate (`plain_guard_resume_jitcode_pc` /
    // `after_residual_guard_marker`). Deopt runs the helper from the
    // guard to its return; nothing before the guard runs twice.
    //
    // A helper sub-walk with paused Python parents takes
    // `walker_capture_transparent_helper_snapshot`, which encodes those
    // parents at CALL `next_pc` dest-cleared and appends one section per
    // live helper (`collect_live_helper_guard_sections`); parents that
    // are images of those live helpers are dropped. `capture_resumedata`
    // numbers every `MIFrame` already on `framestack`. A numbered helper
    // whose seated pc can still reach `abort/` (`bhimpl_abort`) is
    // refused there (`append_innermost_helper_guard_section` /
    // `helper_resume_can_reach_abort`); that pc falls through to
    // `numbered_helper_guard_resume`, which collapses to the CALL-entry
    // snapshot when the helper has not yet written (`blackhole.py`
    // re-executes the CALL). A numberable helper stays on the transparent
    // snapshot. A helper entered without a paused caller (Root GET_ITER)
    // still collapses to the containing Python opcode.
    //
    // `opencoder.py create_top_snapshot` writes vable_array +
    // vref_array on the top snapshot. Feed the trace-time vable/vref
    // shadow through. Empty when no virtualizable / virtualref is live,
    // matching the upstream 0-length-array shape. The build is deferred
    // until after the resume py_pc is resolved so the numbered section
    // matches this guard. `last_instr` and `valuestackdepth` are the last
    // `_opimpl_setfield_vable` boxes (`pyjitpl.py capture_resumedata`
    // snapshots `virtualizable_boxes` as `write_box_at` left them).

    // Full-body walk (Phase 7): `op_pc` is an offset into the body being
    // walked (`recording_jitcode_index` / inlined callee), which is the
    // per-CodeObject jitcode for a portal-shaped Python function. Map it
    // back to the containing Python opcode (the blackhole resumes and
    // re-executes that opcode — `orgpc` parity) and read liveness from
    // the live walk register banks at that pc. `snapshot_sym.jitcode()` is
    // the eval-loop portal and does not own this offset.
    let full_body_sym = ctx.fbw_mode.snapshot_sym;
    if let Some(result) = scope.finished_callee_result {
        return walker_capture_finished_callee_snapshot(ctx, op_pc, result);
    }
    // Inline sub-walk: the guard's `op_pc` is a *callee* coordinate that
    // does not exist in the outer (`full_body_sym`) jitcode's py_pc→jitcode
    // tables.
    // Skip the full-body mapping and fall through to the caller-boundary
    // capture below, which resumes at the CALL site (re-execute the
    // call on deopt — see `fbw_mode.inline_subwalk`).
    let inline_subwalk = ctx.fbw_mode.inline_subwalk;
    // #68 multi-frame inline guard: a guard emitted inside an inlined callee
    // sub-walk with paused caller frames on the walk framestack resumes
    // BOTH the callee (at its own pc) and the caller(s) (at the CALL return
    // point), instead of collapsing to the caller boundary (re-execute).
    // Every admitted Python inline retains its caller (`perform_call` /
    // `newframe`). `Trace._ensure_parent_resumedata` memoizes paused parents
    // when the first callee guard needs them (`enter_with_resume`).
    if inline_subwalk {
        let parent_frames = {
            let session = ctx.session.borrow();
            framestack_resume_parent_frames(&session.framestack)
        };
        // Fire the multi-frame snapshot when the paused-caller chain covers
        // the current inline depth. Numbered helper levels number their
        // callers plus the helper sections (`capture_resumedata`). The Python
        // levels below them take the same full-chain rule
        // (`numbered_helper_guard_resume`).
        let helper_chain = if ctx.fbw_mode.transparent_helper_subwalk {
            ctx.session.borrow().helper_chain()
        } else {
            HelperChain::NoHelper
        };
        if helper_chain == HelperChain::Unresumable {
            // CalleePrologue / Converted on top of numbered helpers
            // (`call_trace` / `gettrace` under a looked-inside `__import__`).
            // The CallEntry parent is the enclosing numbered helper paused at
            // this CALL; number that chain and re-execute the CALL. Refusing
            // the guard aborted the portal (`get_list_of_active_boxes` still
            // reads the paused frame at its CALL).
            if unpublished_helper_resumes_at_call_entry(ctx) && !parent_frames.is_empty() {
                return walker_capture_transparent_helper_snapshot(
                    ctx,
                    op_pc,
                    parent_frames,
                    scope.guard_stamp,
                );
            }
            return Err(DispatchError::callee_inline_unsupported(op_pc));
        }
        if guard_resume_pc_probe_enabled() {
            eprintln!(
                "[guard-pc] helper_chain={helper_chain:?} op_pc={op_pc} \
                 after_residual={after_residual_call} n_parents={}",
                parent_frames.len()
            );
        }
        // `GUARD_NO_EXCEPTION` / `GUARD_EXCEPTION` failure is `blackhole.py
        // handle_exception_in_frame`: skip `-live-`, jump to this frame's
        // `catch_exception`. Swallowing a numbering miss collapsed those
        // guards to the Python CALL (`BINARY_POWER`) and left the residual
        // exception pending for a caller's `except OverflowError`.
        // Number this looked-inside helper before `numbered_helper_guard_resume`:
        // its after-residual `Frames` and CALL-entry collapse resume as if
        // the residual returned, so the exception becomes a stack value.
        // `GUARD_NOT_FORCED` keeps the CALL-boundary collapse
        // `helper_subwalk_level` `Ok(None)` preserved for FOR_ITER.
        let exception_guard = matches!(
            ctx.trace_ctx.last_guard_opcode(),
            Some(OpCode::GuardNoException | OpCode::GuardException)
        );
        if exception_guard && ctx.fbw_mode.transparent_helper_subwalk {
            let frames = looked_inside_helper_resume_frames(
                ctx,
                op_pc,
                after_residual_call,
                &scope,
                parent_frames,
                true,
            )?;
            return walker_capture_transparent_helper_snapshot(
                ctx,
                op_pc,
                frames,
                scope.guard_stamp,
            );
        }
        if helper_chain == HelperChain::Numbered {
            match numbered_helper_guard_resume(
                ctx,
                op_pc,
                after_residual_call,
                &scope,
                parent_frames,
            )? {
                NumberedHelperGuard::Frames(frames) => {
                    return walker_capture_transparent_helper_snapshot(
                        ctx,
                        op_pc,
                        frames,
                        scope.guard_stamp,
                    );
                }
                // Fall through to the root portal's CALL boundary below.
                // Nothing below reads `parent_frames` when `helper_chain == Numbered`.
                NumberedHelperGuard::CallerBoundary => {
                    if guard_resume_pc_probe_enabled() {
                        eprintln!(
                            "[guard-pc] numbered_helper CallerBoundary op_pc={op_pc} \
                             after_residual={after_residual_call}"
                        );
                    }
                    // Fall through straight past the non-Numbered branches below.
                }
            }
        } else {
            // `pyjitpl.py capture_resumedata` numbers every `MIFrame` already on
            // `metainterp.framestack`. A looked-inside helper is one of those;
            // a residual call does not push a frame. Portal helpers that
            // `helper_subwalk_level` left unpushed (`NoHelper`) are still this
            // walk (`transparent_helper_subwalk`).
            // A non-exception guard in an unpublished portal helper
            // (`HelperChain::NoHelper`) numbers paused callers plus live helper
            // sections (`looked_inside_helper_resume_frames`,
            // `call_entry_parent=false`). `resume.py blackhole_from_resumedata`
            // rebuilds one blackhole frame per section;
            // `blackhole.py _setup_return_value_*` writes the helper return into
            // the caller's CALL destination register.
            // A helper whose return is not the CALL's result (`HelperReturn::Converted`
            // / `CalleePrologue`, or a `call_entry_helper_chain` walk) still
            // collapses to that CALL entry, as `helper_subwalk_level` does: no
            // MIFrame holds the conversion.
            // The non-exception arm passes `call_entry_parent=false`:
            // `_setup_return_value_*` writes the helper's return into a Python caller
            // paused after the CALL (`get_list_of_active_boxes(in_a_call=True)`),
            // never into a CALL-entry image.
            if ctx.fbw_mode.transparent_helper_subwalk && helper_chain == HelperChain::NoHelper {
                let converted = unpublished_helper_resumes_at_call_entry(ctx);
                if !converted {
                    match looked_inside_helper_resume_frames(
                        ctx,
                        op_pc,
                        after_residual_call,
                        &scope,
                        parent_frames.clone(),
                        false,
                    ) {
                        Ok(frames) => {
                            if fbw_debug_abort_enabled() {
                                eprintln!("[looked-inside-guard] frames op_pc={op_pc}");
                            }
                            return walker_capture_transparent_helper_snapshot(
                                ctx,
                                op_pc,
                                frames,
                                scope.guard_stamp,
                            );
                        }
                        Err(err) => {
                            if fbw_debug_abort_enabled() {
                                eprintln!(
                                    "[looked-inside-guard] frames-err site=noHelper op_pc={op_pc} err={err:?}"
                                );
                            }
                        }
                    }
                }
                let heap_moved = ctx
                    .fbw_mode
                    .transparent_helper_heap_writing_at_entry
                    .is_some_and(|n| fbw_heap_writing_effect_count() != n);
                let journal_moved = ctx
                    .fbw_mode
                    .transparent_helper_journal_at_entry
                    .is_some_and(|m| {
                        fbw_journaled_effect_delta_since(m) != 0
                            || fbw_declined_residual_count() > m.declined
                    });
                if heap_moved || journal_moved {
                    if fbw_debug_abort_enabled() {
                        eprintln!(
                            "[looked-inside-guard] refuse op_pc={op_pc} converted={converted}"
                        );
                    }
                    return Err(DispatchError::OrthodoxSubWalkTraceUnsupported {
                        pc: op_pc,
                        symbolic: 0,
                    });
                }
                if fbw_debug_abort_enabled() {
                    eprintln!("[looked-inside-guard] collapse op_pc={op_pc} converted={converted}");
                }
            }
            if helper_chain != HelperChain::Numbered
                && capture_converted_driver_helper_guard(
                    ctx,
                    op_pc,
                    after_residual_call,
                    &scope,
                    &parent_frames,
                )
            {
                return Ok(());
            }
            if helper_chain != HelperChain::Numbered && walker_inline_guard_resumes_in_callee(ctx) {
                // A STRICT straight-line callee (gh#420) whose own frame is not
                // MF-snapshot-able (a kept operand-stack temp the sub-walk does not
                // mirror) propagates the `Unsupported` error the same as the branch
                // path: the enclosing inline declines to a residual call rather than
                // resuming through the single-frame collapse, whose caller-boundary
                // re-execute both mis-sizes the resumed frame (a decode/`LOAD_FAST`
                // out-of-bounds) and re-applies the callee's committed side effect.
                // The caller names the guard (`GuardFromEnd` when the guard is
                // not the last op). Overwriting that with `LastOp` attaches the
                // snapshot to a later op and leaves the guard at `resume_pos == -1`.
                let guard_stamp = scope.guard_stamp;
                return walker_capture_multi_frame_inline_snapshot(
                    ctx,
                    op_pc,
                    after_residual_call,
                    parent_frames,
                    scope,
                    guard_stamp,
                );
            }
        }
    }
    let session = ctx.session;
    let mut scratch = CaptureScratch::take(session);
    if !inline_subwalk && !full_body_sym.is_null() {
        // SAFETY: the pointer is set only for the lifetime of the
        // full-body `dispatch_via_miframe` (the guard restores it on
        // exit); the `PyreSym` outlives the walk.  Read-only access to
        // immutable layout fields (jitcode / color maps / frame / ec) —
        // the walk's mutable register file lives in `ctx.registers_*`
        // (fresh `top_regs`), not in `sym.registers_*`.
        let sym = unsafe { &*full_body_sym };
        if !sym.jitcode().is_null() {
            let walked_owned = walked_snapshot_jitcode(ctx).unwrap_or_else(|| {
                let jc = unsafe { &*sym.jitcode() };
                crate::state::JitCode {
                    index: jc.index,
                    payload: std::sync::Arc::clone(&jc.payload),
                }
            });
            // Set when an after-residual-call guard's residual call sits inside
            // a try-block (its per-CodeObject jitcode emitted a post-call
            // catch); the JitCode resume coordinate then selects that catch.
            let mut marker_call_jit_pc: Option<usize> = None;
            let (py_pc, jitcode_index, num_instrs) = unsafe {
                let jc = &walked_owned;
                // Forward py twin first (#73 phase-3): equals the containing
                // coordinate plus trivia normalization by construction; the
                // containing lookup survives for the empty-twin class.
                let mut py = jc
                    .payload
                    .forward_py_pc_for_jitcode_pc(op_pc)
                    .unwrap_or_else(|| {
                        crate::py_coord::containing_py_pc_for_jitcode_pc(
                            &jc.payload.metadata,
                            op_pc,
                        )
                    });
                // Head offsets floor to py 0; the `next_instr` green is the
                // opcode this head is running (`pyopcode.py dispatch_bytecode`).
                // A transparent helper sub-walk's registers are the helper's.
                if !ctx.fbw_mode.transparent_helper_subwalk
                    && let Some(head_py) = dispatch_head_py_pc(ctx, &jc.payload, op_pc)
                {
                    py = head_py;
                }
                // A resolved py must be a real opcode, never Python trivia
                // (e.g. a branch target whose block lowers `NOT_TAKEN`): the
                // interpreter resumes branches at `semantic_fallthrough_pc` /
                // `jump_target_forward`, both of which forward-skip trivia.
                // Land on the same real opcode so the resume reader's BACKWARD
                // trivia backtrack (call_jit.rs) is a no-op — otherwise a
                // `NOT_TAKEN` py_pc backtracks to the preceding branch
                // opcode, whose block-entry liveness differs from the
                // target's and desyncs the snapshot box-count.  The twin is
                // already trivia-normalized, so the skip below is an identity
                // on that path and normalizes only the inversion fallback.
                if !jc.payload.code_ptr.is_null() {
                    let code = &*jc.payload.code_ptr;
                    py = skip_python_trivia_forward(code, py as usize) as u32;
                    // Entry-resume capture: the carried coordinate is the
                    // authority; take its forward-py twin (the same pairing
                    // the decoder resolves) instead of the inversion above,
                    // so the liveness/entry windows key exactly where the
                    // decode will.
                    if let Some(carried) = scope.carried_resume_jit_pc {
                        if let Some(fwd) = jc.payload.forward_py_pc_for_jitcode_pc(carried) {
                            py = fwd;
                        }
                    }
                    // after_residual_call=True (`pyjitpl.py`): the
                    // may-force call already executed in compiled code and
                    // consumed its Python stack operands. Resume at the NEXT
                    // executable opcode so the blackhole continues past the call
                    // (re-executing from the call's coordinate would drop/dup the
                    // side effect, e.g. an in-place list swap store). The
                    // fallthrough resume routes a raise through the next opcode's
                    // own `catch_exception` (still inside the same try-block) and
                    // the bridge-decline path, which handles every sequential
                    // residual call whose NEXT opcode shares the try.
                    //
                    // A residual whose CALL pc is itself directly covered by an
                    // enclosing exception-table handler needs its OWN catch to
                    // receive the raise: its fallthrough may leave the covered
                    // region (e.g. FOR_ITER-next's fallthrough is the continue-arm
                    // body, reached only on a NON-null item, which carries no
                    // catch for the call's OWN raise). When the guard capture
                    // requested catch-resume
                    // (`GuardCaptureScope::residual_call_catch_resume`) and the
                    // call's CALL pc is covered by the code's exception table,
                    // carry the CALL jitcode offset so the blackhole resumes at
                    // the call's OWN catch and routes the raise to the enclosing
                    // handler instead of escaping the frame.
                    if after_residual_call {
                        let call_py_pc = py;
                        let exact_after_marker = trailing_live_marker(&jc.payload, op_pc)
                            .or_else(|| jc.payload.after_residual_marker_for_jitcode_pc(op_pc))
                            .or_else(|| {
                                jc.payload.after_residual_call_resume_for_jitcode_pc(op_pc)
                            });
                        py = exact_after_marker
                            .and_then(|marker| jc.payload.forward_py_pc_for_jitcode_pc(marker))
                            .unwrap_or_else(|| {
                                crate::pyjitpl::resume_py_pc_after_python_call(code, py as usize)
                                    as u32
                            });
                        let call_pc_has_catch = pyre_interpreter::pycode::lookup_exceptiontable(
                            &code.exceptiontable,
                            call_py_pc * 2,
                        )
                        .is_some();
                        if scope.residual_call_catch_resume
                            && call_pc_has_catch
                            && jc
                                .payload
                                .after_residual_call_resume_for_jitcode_pc(op_pc)
                                .is_some()
                        {
                            marker_call_jit_pc = Some(op_pc);
                        }
                    }
                }
                (
                    py,
                    jc.index as u32,
                    jc.payload.metadata.n_py_instrs as usize,
                )
            };
            // #67/#124: synthetic loop-close guard pc overshoots past the last
            // Python opcode → resume at the trace's entry py (loop header).
            let loop_close_overshoot = py_pc as usize >= num_instrs;
            let py_pc = if loop_close_overshoot {
                ctx.entry_py_pc()
            } else {
                py_pc
            };
            // The resume-depth consumer below (vable stack sync) shares one
            // JitCode-PC twin. Plain guards key
            // their trivia twin at `op_pc`; after-residual guards key the
            // same family at their post-call marker. A loop-close overshoot
            // falls back to entry_py_pc and has no corresponding
            // op_pc-derived twin, so it retains the legacy Python-PC lookup
            // below.
            let resume_depth_twin: Option<u16> = {
                let jc = &walked_owned;
                if loop_close_overshoot {
                    None
                } else if scope.carried_resume_jit_pc.is_some() {
                    // Entry-resume capture: the depth twins are keyed for
                    // op-START coordinates; keying them with an
                    // already-advanced resume coordinate reads the depth of
                    // the coordinate's KEY opcode (the call, with its
                    // operands still on the stack) — an over-count whose
                    // stack-sync window would publish garbage slots as Refs.
                    // Fall back to the raw static liveness at the resume py
                    // (the forward twin above), exactly what the decode
                    // derives.
                    None
                } else if after_residual_call {
                    trailing_live_marker(&jc.payload, op_pc)
                        .or_else(|| jc.payload.after_residual_marker_for_jitcode_pc(op_pc))
                        .or_else(|| jc.payload.after_residual_call_resume_for_jitcode_pc(op_pc))
                        .and_then(|marker| jc.payload.depth_trivia_for_jitcode_pc(marker))
                } else {
                    jc.payload.depth_trivia_for_jitcode_pc(op_pc)
                }
            };
            // Snapshot `last_instr` / `valuestackdepth` as they stand: the
            // last `_opimpl_setfield_vable` boxes (`pyjitpl.py
            // capture_resumedata`, `virtualizable.py write_box_at`). The
            // blackhole resumes at the guard's jitcode pc (`resume.py
            // blackhole_from_resumedata`) and writes the arm's own vsd
            // (`bhimpl_setfield_vable_i`).
            let last_guard = ctx.trace_ctx.last_guard_opcode();
            // Capture-only overlay of every portal array slot `0..nlocals+depth`
            // into `virtualizable_boxes` (`pyjitpl.py virtualizable_boxes`,
            // `resume.py _add_virtualizable`). Built after `guard_jitcode_pc`
            // so pcdep can name the resume coordinate's colors; applied just
            // before `fill_vable_vref_into`.
            // `MetaInterp.capture_resumedata` (`pyjitpl.py`) temporarily sets
            // `MIFrame.pc` to `resumepc` before `get_list_of_active_boxes`
            // and restores the tracing pc afterwards. A branch guard's
            // `resumepc` is the jump's own `-live-` (`generate_guard(resumepc=orgpc)`);
            // blackhole `bhimpl_goto_if_not` re-evaluates the restored
            // condition. Specialization and after-residual guards keep the
            // marker construction below so encoder banks and decoder
            // liveness stay on one coordinate.
            let op_live = crate::state::op_live();
            let op_pc_decodable = walked_owned
                .payload
                .jitcode
                .can_decode_live_vars(op_pc, op_live);
            let guard_jitcode_pc: i32 = if let Some(carried) = scope.carried_resume_jit_pc {
                // Bridge-entry flavor guard: re-carry the source guard's own
                // resume word verbatim (see `GuardCaptureScope`).  It is a
                // decodable `-live-` startpoint by construction — the runtime
                // resolved it to reach this walk.
                carried as i32
            } else if !after_residual_call
                && matches!(
                    last_guard,
                    Some(
                        OpCode::GuardValue
                            | OpCode::GuardClass
                            | OpCode::GuardTrue
                            | OpCode::GuardFalse
                            | OpCode::GuardIsnull
                            | OpCode::GuardNonnull
                    )
                )
            {
                // #366: carry the `-live-` marker offset, NOT the raw guard
                // `op_pc`. Reached on the specialization guards
                // (`GuardValue`/`GuardClass`), the compare-fused branch
                // guards (`GuardTrue`/`GuardFalse`), and the pointer-nullity
                // pair (`GuardIsnull`/`GuardNonnull`) from
                // `_establish_nullity` (`opimpl_goto_if_not_ptr_iszero` /
                // `opimpl_goto_if_not_ptr_nonzero`). For every guard here
                // the codewrite-time twin resolves the `-live-` marker,
                // keeping the encoder reg-bank window and decoder liveness
                // symmetric.  It is a valid startpoint
                // (`can_decode_live_vars` holds).
                // The `after_residual_call` family is excluded — it routes
                // through the separate post-call catch-marker twin, so the
                // ordinary marker would name a different resume point.
                // Every guard-capture point is emitted after a `-live-` marker;
                // its populated codewrite-time twin is therefore total here.
                // `generate_guard(resumepc=orgpc)` (`pyjitpl.py
                // opimpl_goto_if_not` / `_establish_nullity`): the recording
                // op is the resume pc when `get_live_vars_info` accepts it
                // (the op itself, or `OFFSET_SIZE+1` back to its `-live-`).
                // Branch capture already passes that `-live-` as `op_pc`.
                // A mid-opcode GuardClass on `inline_call` / `int_sub_jump_if_ovf`
                // must keep orgpc so leftover-fill does not treat the
                // adjacent after-pops `-live-` as opcode-entry.
                if op_pc_decodable {
                    op_pc as i32
                } else {
                    let live_before_decodable = ctx.live_before_jit_pc != usize::MAX
                        && (&walked_owned)
                            .payload
                            .jitcode
                            .can_decode_live_vars(ctx.live_before_jit_pc, op_live);
                    if live_before_decodable {
                        ctx.live_before_jit_pc as i32
                    } else {
                        plain_guard_resume_jitcode_pc(&walked_owned.payload, op_pc)
                    }
                }
            } else if after_residual_call {
                // #366: extend the direct-pc carry to the after-residual-call
                // guard family (`GuardException`/`GuardNoException`/
                // `GuardNotForced`/`GuardAlwaysFails`, and `GuardNotForced2`
                // when a trailing `-live-` follows the residual — exactly
                // what the `after_residual_call` bool tracks,
                // `walker_capture_snapshot_for_last_guard`).
                // These resume AFTER the residual call at the marker the
                // decoder already resolves for this guard, so carrying it
                // directly makes decode consult the carried word instead of a
                // fallback `py_pc → jitcode` resume translation.
                //
                // Which marker the decoder resolves depends on the sub-case
                // captured at the CALL pc:
                //   * `Some(call_jit_pc)` — the residual call is in a try-block
                //     (FOR_ITER-next catch resume): carry that same post-call
                //     catch `-live-` offset.
                //   * `None` — sequential residual: carry the trailing `-live-`
                //     after the call (`jtransform.py handle_residual_call`).
                //     Decode routes that word through the resume-translation.
                // Both offsets are the SAME physical post-call `-live-` insn by
                // codewriter construction (the plain fallthrough re-key and the
                // catch-predecessor anchor resolve to one marker), so the
                // carried value is identical to the decoder's fallback by
                // construction — encoder reg-bank window and decoder liveness
                // stay symmetric, and both pass `can_decode_live_vars` (a
                // `-live-` marker). Decline rather than `NO_JITCODE_PC` so
                // the opcode-start floor of FOR_ITER cannot become the
                // snapshot (`first_floor_boundary_for_py`).
                let jc = &walked_owned;
                // RPython `pyjitpl.py capture_resumedata(
                // after_residual_call=True)` snapshots the `-live-`
                // immediately following the residual call.  Read that
                // structural marker first for every after-call guard.  In
                // a try-block it sits before `catch_exception/L`, so its
                // liveness includes both the normal continuation and the
                // handler; a Python-PC fallthrough twin may instead name a
                // later normal-path marker and lose handler-only locals.
                let marker = after_residual_resume_jitcode_pc(
                    &jc.payload,
                    op_pc,
                    marker_call_jit_pc,
                    ctx.live_after_jit_pc,
                );
                match marker {
                    Some(jp) => jp as i32,
                    None => {
                        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
                    }
                }
            } else {
                // The remaining nonbranch guards (outside the
                // arm-2 allow-list, not after-residual) first take the
                // `-live-` directly before the guard-producing op
                // (`get_list_of_active_boxes` `pc - SIZE_LIVE_OP`).
                // When that marker is absent, keep the block-head /
                // merge-point logic: a guard recorded before its
                // opcode's `jit_merge_point` (the `is_being_profiled`
                // diamond, `promote_greens`, the merge itself) has a
                // block-head marker AFTER it: the op2 `-live-` the
                // opcode body resumes from.  Resuming there would skip
                // the merge point, so `bhimpl_jit_merge_point` would
                // never hand the opcode back to the interpreter.  Such
                // a guard resumes at the `-live-` before it,
                // `generate_guard(resumepc=orgpc)` (`pyjitpl.py`).
                let payload = &walked_owned.payload;
                // `generate_guard(resumepc=orgpc)`: GuardNoOverflow on
                // `int_sub_jump_if_ovf` / the inlined BINARY_SUBTRACT call
                // resumes at that op. `get_list_of_active_boxes` reads the
                // adjacent `-live-` (`flatten.py` / `rewrite_op_int_sub_ovf`).
                // The opcode-entry twin is only for a guard whose own pc is
                // not a decode startpoint.
                if op_pc_decodable {
                    op_pc as i32
                } else {
                    // A guard in the shared dispatch-loop head resumes at that
                    // head's own `-live-` (`generate_guard(resumepc=orgpc)`), so
                    // blackhole rebuilds `next_instr` there. The opcode-start twin
                    // floors head offsets to function-entry.
                    let head_marker = if payload.metadata.dispatch_head_contains(op_pc) {
                        live_marker_at_or_before(payload, op_pc)
                            .filter(|&marker| payload.metadata.dispatch_head_contains(marker))
                    } else {
                        None
                    };
                    if let Some(m) = head_marker {
                        m as i32
                    } else if let Some(live_pc) = preceding_live_marker(payload, op_pc) {
                        live_pc as i32
                    } else {
                        match payload.resume_marker_for_jitcode_pc(op_pc) {
                            Some(jp) if merge_point_between(payload, op_pc, jp) => {
                                live_marker_at_or_before(payload, op_pc)
                                    .map_or(jp as i32, |m| m as i32)
                            }
                            Some(jp) => jp as i32,
                            None => majit_ir::resumedata::NO_JITCODE_PC,
                        }
                    }
                }
            };
            let guard_jitcode_pc = if after_residual_call || scope.carried_resume_jit_pc.is_some() {
                guard_jitcode_pc
            } else {
                let past_pops =
                    resume_pc_past_call_pops(&walked_owned.payload, op_pc, guard_jitcode_pc);
                resume_pc_past_last_exception(&walked_owned.payload, op_pc, past_pops)
            };
            let payload = &walked_owned.payload;
            let resolved = payload.resolve_resume_pc_with_jitcode_pc(guard_jitcode_pc, op_live);
            let Some(resolved_offset) = resolved else {
                return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
            };
            let all_liveness = crate::state::liveness_info_snapshot();
            // `get_list_of_active_boxes` covers jitcode REGISTERS only.
            // Frame-array state is `virtualizable_boxes` for the portal
            // (`_add_virtualizable`): every slot `0..valuestackdepth`, taken
            // from the tracer's current values, independent of `-live-`.
            if sym.owns_virtualizable_shadow() {
                let overlay_pcdep: std::borrow::Cow<'_, [(u8, u16, u16)]> = if guard_jitcode_pc >= 0
                    && payload
                        .jitcode
                        .can_decode_live_vars(guard_jitcode_pc as usize, op_live)
                {
                    payload
                        .pcdep_for_jitcode_pc(guard_jitcode_pc as usize)
                        .unwrap_or_default()
                } else {
                    std::borrow::Cow::Borrowed(&[][..])
                };
                crate::state::fill_live_ref_bank_at(
                    payload,
                    resolved_offset,
                    op_live,
                    &all_liveness,
                    &mut scratch.live_ref,
                );
                let nlocals = sym.nlocals();
                // Operand depth for the capture-only array overlay. Cap at
                // the snapshot's `valuestackdepth` box (`pyjitpl.py
                // capture_resumedata` copies `virtualizable_boxes` as
                // `write_box_at` left them; slots at or above that index
                // keep the last `setarrayitem_vable`).
                // `maps.stack_depth_at_pc` is the later `-live-` pred twin and
                // can be 0 there, which would leave TOS outside `0..stack_end`
                // so a ConstPtr(NULL) hole survives into
                // `write_from_resume_data_partial`.
                let twin_depth = if payload.code_ptr.is_null() {
                    (sym.valuestackdepth() as usize).saturating_sub(nlocals)
                } else {
                    match resume_depth_twin {
                        Some(d) => d as usize,
                        None => crate::liveness::liveness_for(payload.code_ptr)
                            .depth_at_py_pc()
                            .get(py_pc as usize)
                            .copied()
                            .map(|d| d as usize)
                            .unwrap_or_else(|| {
                                (sym.valuestackdepth() as usize).saturating_sub(nlocals)
                            }),
                    }
                };
                let span = crate::state::pcdep_ref_stack_span(nlocals, &overlay_pcdep);
                // Walk `valuestackdepth` can sit below the resume `-live-`
                // (the walker already popped a named TOS the marker still
                // holds in `registers_r`). Floor at the pcdep span so every
                // named stack slot is in the overlay window;
                // `get_list_of_active_boxes` still reads the register.
                let depth = snapshot_stack_publish_limit(ctx.trace_ctx, nlocals + twin_depth)
                    .saturating_sub(nlocals)
                    .max(span);
                let residual_op = if after_residual_call
                    && last_guard == Some(OpCode::GuardNotForced)
                {
                    payload.decoded_op_at(op_pc).cloned().or_else(|| {
                        crate::jitcode_runtime::decode_op_at(payload.jitcode.code.as_slice(), op_pc)
                    })
                } else {
                    None
                };
                let residual_result_argcode = residual_op.as_ref().map(|op| op.result_argcode());
                let async_force_result_slot = self::async_force_result_slot(
                    last_guard,
                    after_residual_call,
                    residual_result_argcode,
                    nlocals,
                    twin_depth,
                );
                // The call's result register (the trailing byte of the call
                // instruction) is undefined while async force writes this
                // image back.
                let async_force_result_color = if async_force_result_slot.is_some() {
                    residual_op.as_ref().and_then(|op| {
                        payload
                            .jitcode
                            .code
                            .as_slice()
                            .get(op.next_pc.checked_sub(1)?)
                            .copied()
                    })
                } else {
                    None
                };
                publish_frame_array_slots_for_snapshot(
                    ctx,
                    nlocals,
                    depth,
                    &overlay_pcdep,
                    &scratch.live_ref,
                    async_force_result_slot,
                    async_force_result_color,
                    &mut scratch.saved_shadow,
                );
            } else {
                scratch.saved_shadow.clear();
            }
            fill_vable_vref_into(ctx.trace_ctx, &mut scratch.vable, &mut scratch.vref);
            for (idx, old) in scratch.saved_shadow.iter() {
                if let Some(old) = *old {
                    ctx.trace_ctx.set_virtualizable_box_at(*idx, old);
                }
            }
            let (entry_jitcode_pc, entry_twin) = if let Some(live_pc) =
                scope.liveness_jit_pc.or(scope.carried_resume_jit_pc)
            {
                // Resume and liveness share this later `-live-`.  The opcode
                // floor would snapshot the landing, whose live set omits the
                // caught exception a PUSH_EXC_INFO prev-nullity guard must
                // carry (`pyjitpl.py` `get_list_of_active_boxes` at the
                // interpreter pc that already bound `last_exc_value`).
                (live_pc as i32, OuterActiveBoxesEntryTwin::Plain)
            } else if after_residual_call && guard_jitcode_pc != majit_ir::resumedata::NO_JITCODE_PC
            {
                // `get_list_of_active_boxes(after_residual_call=True)` reads
                // `registers_X[index]` at the trailing `-live-` (`self.pc`).
                // `make_result_of_lastop` / `do_residual_call` /
                // `execute_varargs` wrote the call result into that
                // register before `generate_guard(GUARD_NOT_FORCED)` and
                // `handle_possible_exception`. Key pcdep at that same
                // trailing `-live-` (banks already use `guard_jitcode_pc`)
                // so `collect_outer_active_boxes` prefers the just-written
                // walk register. The fallthrough opcode floor's color→slot
                // map can name a reused pre-call slot; the virtualizable
                // overlay then substitutes that slot's shadow and the
                // GUARD_NOT_FORCED failargs omit the call result.
                // Never `first_floor_boundary_for_py`: that is the
                // opcode-start `-live-` of FOR_ITER, and a sharer would
                // re-run `for_iter_next`.
                (guard_jitcode_pc, OuterActiveBoxesEntryTwin::Plain)
            } else {
                // `get_list_of_active_boxes` (`pyjitpl.py`) reads the
                // registers live at the resume `-live-`; `ResumeDataLoopMemo.number`
                // (`resume.py`) encodes those boxes. The opcode-start floor
                // (`py_floor_by_jit_pc`) is the leading `-live-` before
                // `jit_merge_point`; a guard whose
                // resume is a later op2 (this opcode's post-merge marker,
                // or the next Python opcode's) would invert that later live
                // set through the floor's color→slot map.
                (resolved_offset as i32, OuterActiveBoxesEntryTwin::Plain)
            };
            collect_outer_active_boxes_into(
                sym,
                ctx.trace_ctx,
                ctx.registers_i,
                ctx.registers_r,
                ctx.registers_f,
                jitcode_index,
                guard_jitcode_pc,
                entry_jitcode_pc,
                entry_twin,
                &all_liveness,
                op_live,
                Some(resolved_offset),
                &mut scratch.active,
            );
            let pc_word = resolved_offset as u32;
            let forward_py_pc = forward_snapshot_py_pc_on(payload, jitcode_index, pc_word)?;
            debug_assert_eq!(
                ctx.trace_ctx.num_recorded_ops(),
                ops_at_guard,
                "snapshot capture recorded an operation after the guard"
            );
            publish_single_frame_snapshot(
                ctx,
                scope.guard_stamp,
                &scratch.active,
                jitcode_index,
                pc_word,
                forward_py_pc,
                &scratch.vable,
                &scratch.vref,
                "fbw",
                op_pc,
            );
            return Ok(());
        }
    }

    // Per-opcode arm path: `op_pc` is arm-local, so its snapshot must use
    // the carried static outer JitCode coordinate; an absent coordinate
    // declines instead of reconstructing one from the Python pc.
    //
    // A collapsed helper or inlined callee carries the parent resume
    // coordinate on `outer_resume_marker_jit_pc`. On a loop-header opcode
    // that is the op2 `-live-` after `jit_merge_point` (`jtransform.py
    // handle_jit_marker__jit_merge_point`). Active boxes were collected
    // at that same pc.
    fill_vable_vref_into(ctx.trace_ctx, &mut scratch.vable, &mut scratch.vref);
    // Helper guards skip full-body capture (`inline_subwalk`); boxes
    // were numbered at helper ENTRY against `outer_resume_marker_jit_pc`.
    // Publishing a different pc here desyncs the resume stream
    // (`blackhole_from_resumedata: invalid jitcode index`).
    let arm_word = ctx
        .outer_resume_marker_jit_pc
        .map(|m| m as i32)
        .unwrap_or(majit_ir::resumedata::NO_JITCODE_PC);
    let Some(arm_pc_word) =
        crate::state::pyjitcode_for_jitcode_index(ctx.outer_jitcode_index as i32)
            .and_then(|payload| {
                let resolved =
                    payload.resolve_resume_pc_with_jitcode_pc(arm_word, crate::state::op_live());
                resolved
            })
            .map(|offset| offset as u32)
    else {
        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
    };
    let arm_py_pc = forward_snapshot_py_pc(ctx.outer_jitcode_index, arm_pc_word)?;
    let active = std::mem::take(&mut ctx.frame_state.borrow_mut().outer_active_boxes);
    debug_assert_eq!(
        ctx.trace_ctx.num_recorded_ops(),
        ops_at_guard,
        "snapshot capture recorded an operation after the guard"
    );
    publish_single_frame_snapshot(
        ctx,
        scope.guard_stamp,
        &active,
        ctx.outer_jitcode_index,
        arm_pc_word,
        arm_py_pc,
        &scratch.vable,
        &scratch.vref,
        "carried",
        op_pc,
    );
    ctx.frame_state.borrow_mut().outer_active_boxes = active;
    Ok(())
}

/// `PYRE_GUARD_RESUME_PC=1` prints the coordinate every walker-emitted guard
/// resumes at.  A guard whose printed `py_pc` is not the opcode it was emitted
/// under re-executes the wrong bytecode on deopt, which reads as a livelock or
/// a corrupted local rather than as a crash, so the coordinate is otherwise
/// invisible.
fn guard_resume_pc_probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("PYRE_GUARD_RESUME_PC").as_deref() == Ok("1"))
}

/// Attach a freshly built single-frame snapshot to the guard this capture is
/// for. `guard_stamp` picks the recorder-side target: the default stamps the
/// last recorded op (the guard IS that op), while a guard that records further
/// ops after itself — the `_nonstandard_virtualizable` promote, whose
/// `emit_force_virtualizable` tail records GETFIELD_GC / PTR_NE / COND_CALL —
/// or shares an opcode with another guard must stamp the corresponding guard
/// op instead.
#[allow(clippy::too_many_arguments)]
fn publish_single_frame_snapshot<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    guard_stamp: GuardStampTarget,
    active: &[OpRef],
    jitcode_index: u32,
    pc: u32,
    py_pc: u32,
    vable_boxes: &[majit_metainterp::recorder::SnapshotTagged],
    vref_boxes: &[majit_metainterp::recorder::SnapshotTagged],
    origin: &str,
    op_pc: usize,
) {
    if guard_resume_pc_probe_enabled() || fbw_debug_abort_enabled() {
        let opcode = match guard_stamp {
            GuardStampTarget::LastOp => ctx.trace_ctx.last_op_opcode(),
        };
        let jc_name = crate::state::pyjitcode_for_jitcode_index(jitcode_index as i32)
            .map(|pjc| pjc.jitcode.name().to_string())
            .unwrap_or_default();
        eprintln!(
            "[guard-pc] {origin} {opcode:?} op_pc={op_pc} jc={jitcode_index} \
             name={jc_name} jit_pc={pc} py_pc={py_pc} active={}",
            active.len(),
        );
    }
    match guard_stamp {
        GuardStampTarget::LastOp => ctx
            .trace_ctx
            .capture_snapshot_for_last_guard_with_vable_vref(
                active,
                jitcode_index,
                pc,
                vable_boxes,
                vref_boxes,
            ),
    }
}

/// Build the paused caller frame for a multi-frame inline snapshot (#68),
/// computed at the inline CALL site where the caller's live register banks
/// (`ctx.registers_*`) are still in scope.  `call_jit_pc` is the CALL op's
/// jitcode pc in the caller.  Returns a named decline reason
/// when the caller frame is not snapshot-able for this first slice: missing
/// liveness / resume tables, or no result on the operand stack at the return
/// point.
///
/// The caller resumes at the CALL's return point (fallthrough) with the
/// not-yet-produced call-result slot nulled — `get_list_of_active_boxes(
/// in_a_call=true)` parity (`trace_opcode.rs`). Reuses
/// [`collect_outer_active_boxes`] (the caller owns the portal virtualizable)
/// after temporarily nulling the result slot's register.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InlineCallerFrameDecline {
    Unavailable,
}

/// Name the `Unavailable` site for the `[fbw-census]` tally, then return it.
/// Report-only: gated on `fbw_debug_abort_enabled`, so the cost on a build
/// without the flag is one predictable branch on an already-cold path.
fn unavail(site: &'static str) -> InlineCallerFrameDecline {
    if fbw_debug_abort_enabled() {
        crate::jitcode_dispatch::census_record(site);
    }
    InlineCallerFrameDecline::Unavailable
}

pub(crate) fn concrete_ref_for_color<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    color: usize,
) -> Option<pyre_object::PyObjectRef> {
    let paused = paused_python_live(ctx);
    let paused_concrete = paused
        .as_ref()
        .map(|live| live.frame_state().borrow().concrete_registers_r.clone());
    let paused_regs = paused.as_ref().map(|live| live.registers_r.clone());
    let concrete = match &paused_concrete {
        Some(concretes) => concretes.get(color).copied(),
        None => ctx
            .frame_state
            .borrow()
            .concrete_registers_r
            .get(color)
            .copied(),
    };
    if let Some(ConcreteValue::Ref(ptr)) = concrete {
        if !ptr.is_null() {
            return Some(ptr);
        }
    }
    let opref = match &paused_regs {
        Some(regs) => regs.get(color)?,
        None => ctx.registers_r.get(color)?,
    };
    // `history.py` `CONST_NULL` is a `ConstPtr` of the null gcref. A live
    // register that holds that constant is the operand's value — the same
    // box `MIFrame.registers_r` / `get_list_of_active_boxes` and
    // `do_residual_call` `argboxes` read. A kept `LOAD_GLOBAL` `PUSH_NULL`
    // below a nested CALL is that constant, not an unresolved hole.
    if let OpRef::ConstPtr(index) = opref {
        return Some(
            majit_ir::const_ptr_table::resolve(index).as_usize() as pyre_object::PyObjectRef
        );
    }
    let null_is_a_value = null_ref_is_a_value(opref);
    match ctx.trace_ctx.concrete_of_opref(opref) {
        Some(Value::Ref(r))
            if r != majit_ir::GcRef::NO_CONCRETE && (null_is_a_value || !r.is_null()) =>
        {
            Some(r.as_usize() as pyre_object::PyObjectRef)
        }
        _ => None,
    }
}

/// Whether a NULL carried by `opref` is the operand's VALUE rather than a slot
/// whose value is simply unknown.
///
/// An input argument is bound from the real frame when the loop is entered and
/// rebound from the fail args at every guard failure, so a NULL stamped on one
/// is what that operand holds — RPython's `MIFrame.registers_r` entry for a
/// loop input box holds the same null.  `LOAD_FAST_AND_CLEAR` saves an unbound
/// local as exactly that null and leaves it on the operand stack below an
/// inlined comprehension for the whole loop, so a merge point inside the
/// comprehension closes over one.
///
/// Any other box may read back `Ref(0)` while the walk still holds the operand
/// symbolically, which is a different fact and answers false here.
pub(crate) fn null_ref_is_a_value(opref: OpRef) -> bool {
    matches!(opref, OpRef::InputArgRef(_))
}

pub(crate) fn collect_call_stack_overrides<Sym: WalkSym>(
    caller_sym: &Sym,
    ctx: &WalkContext<'_, '_, Sym>,
    call_jitcode_pc: usize,
) -> Option<Vec<(usize, pyre_object::PyObjectRef)>> {
    if caller_sym.jitcode().is_null() {
        return None;
    }
    let jc = unsafe { &*caller_sym.jitcode() };
    if jc.payload.code_ptr.is_null() {
        return None;
    }
    // The CALL byte is interior to its opcode. `pc_first_insn_pos`
    // (`GraphFlattener::serialize_op`) skips `-live-`, so the first_jit
    // predecessor twin of that byte can still name the previous opcode's
    // entry depth / pcdep. `caller_operand_slots` already uses
    // `exact_py_pc_for_jitcode_pc`. The trivia twins are keyed on those
    // emission runs (`py_exact_by_jit_pc`), so a lookup at the CALL names
    // the emitting opcode — the operand stack `handle_regular_call`
    // (`jtransform.py`) leaves in registers after the pops.
    let depth = jc
        .payload
        .depth_trivia_for_jitcode_pc(call_jitcode_pc)
        .or_else(|| jc.payload.depth_for_jitcode_pc_pred(call_jitcode_pc))
        .unwrap_or(0) as usize;
    let pcdep_entries = jc
        .payload
        .pcdep_trivia_for_jitcode_pc(call_jitcode_pc)
        .or_else(|| jc.payload.pcdep_for_jitcode_pc(call_jitcode_pc))
        .unwrap_or_default();
    // Same exact-run coordinate as the depth / pcdep twins.
    // `pcdep_slot_var_resume` records Variables only; `const_ref_slots_at_pc`
    // (via `resolve_const_ref_slot`) holds the Ref constants beside it.
    let const_ref_slots = jc
        .payload
        .const_ref_trivia_for_jitcode_pc(call_jitcode_pc)
        .or_else(|| jc.payload.const_ref_slots_for_jitcode_pc(call_jitcode_pc))
        .unwrap_or_default();
    let nlocals = caller_sym.nlocals();
    let assembled = assemble_call_stack_overrides(
        caller_sym,
        ctx,
        call_jitcode_pc,
        nlocals,
        depth,
        &pcdep_entries,
        &const_ref_slots,
    );
    match assembled {
        Ok(overrides) => Some(overrides),
        Err(AssembleFail::NoShape) => {
            if fbw_debug_abort_enabled() {
                crate::jitcode_dispatch::census_record("CallStack::NoOperandShape");
            }
            None
        }
        Err(AssembleFail::Proof(gap)) => {
            if fbw_debug_abort_enabled() {
                crate::jitcode_dispatch::census_record("CallStack::ProofSlotUnresolved");
                let depth = gap.depth;
                let stack_end = gap.stack_end;
                let proof_slot = gap.proof_slot;
                let pcdep_color = pcdep_entries.iter().find_map(|&(bank, color, slot)| {
                    (bank == 1 && slot as usize == proof_slot).then_some(color)
                });
                let reg = pcdep_color.and_then(|color| ctx.registers_r.get(color as usize));
                let const_has_proof = const_ref_slots
                    .iter()
                    .any(|&(slot, raw)| slot as usize == proof_slot && raw != 0);
                let const_n = const_ref_slots.len();
                let pcdep_n = pcdep_entries.len();
                let stack_pcdep: Vec<(u8, u16, u16)> = pcdep_entries
                    .iter()
                    .copied()
                    .filter(|&(bank, _, slot)| {
                        bank == 1 && (slot as usize) >= nlocals && (slot as usize) < stack_end
                    })
                    .collect();
                eprintln!(
                    "[call-overrides-proof] pc={call_jitcode_pc} nlocals={nlocals} \
                     depth={depth} stack_end={stack_end} proof_slot={proof_slot} \
                     pcdep_color={pcdep_color:?} reg={reg:?} \
                     const_has_proof={const_has_proof} const_n={const_n} pcdep_n={pcdep_n} \
                     stack_pcdep={stack_pcdep:?}"
                );
            }
            None
        }
    }
}

enum AssembleFail {
    NoShape,
    Proof(ProofGap),
}

struct ProofGap {
    depth: usize,
    stack_end: usize,
    proof_slot: usize,
}

/// Record `value` for `slot`.
///
/// A null already stored is the hole `emit_popvalue_ref` leaves while
/// `pcdep_slot_var_resume` / `const_ref_slots_at_pc` still name the
/// opcode-entry owner. With `replace_null`, that owner replaces the hole.
/// A resolved object stays, and a null never replaces one: the virtualizable
/// shadow must not overwrite `PUSH_NULL`'s sentinel.
fn note_stack_override(
    overrides: &mut Vec<(usize, pyre_object::PyObjectRef)>,
    slot: usize,
    value: pyre_object::PyObjectRef,
    replace_null: bool,
) {
    if let Some(existing) = overrides.iter_mut().find(|(present, _)| *present == slot) {
        if replace_null && existing.1.is_null() && !value.is_null() {
            existing.1 = value;
        }
        return;
    }
    overrides.push((slot, value));
}

/// Ref-bank colors `do_residual_call` (`pyjitpl.py`) reads from the MIFrame.
///
/// A shared `dispatch_bytecode` residual names those colors in its `R`
/// varlist. They hold the executed boxes (`execute_and_record` /
/// `ResumeDataBoxReader.decode_box`), including a bridge inputarg, even
/// when the vstack image still has encoder `CONST_NULL`.
fn residual_call_ref_reg_indices<Sym: WalkSym>(
    caller_sym: &Sym,
    call_jitcode_pc: usize,
) -> Option<Vec<usize>> {
    let jc = unsafe { caller_sym.jitcode().as_ref()? };
    let code = jc.payload.jitcode.code.as_slice();
    let op = crate::jitcode_runtime::decode_op_at(code, call_jitcode_pc)?;
    if !op.opname.starts_with("residual_call") {
        return None;
    }
    let mut offset = 0usize;
    for c in op.argcodes.chars() {
        match c {
            'i' | 'c' | 'r' | 'f' => offset += 1,
            'I' | 'F' => {
                let len = *code.get(op.pc + 1 + offset)? as usize;
                offset += 1 + len;
            }
            'R' => {
                let len_pc = op.pc + 1 + offset;
                let len = *code.get(len_pc)? as usize;
                if len_pc + 1 + len > code.len() {
                    return None;
                }
                return Some((0..len).map(|i| code[len_pc + 1 + i] as usize).collect());
            }
            'd' | 'j' => offset += 2,
            'L' => offset += majit_jitcode::jitcode::LABEL_OPERAND_SIZE,
            '>' => break,
            _ => return None,
        }
    }
    None
}

fn bind_ref_color_override<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    color: usize,
    slot: usize,
    overrides: &mut Vec<(usize, pyre_object::PyObjectRef)>,
) {
    if let Some(value) = concrete_ref_for_color(ctx, color) {
        note_stack_override(overrides, slot, value, true);
    } else if let Some(opref) = ctx.registers_r.get(color)
        && crate::state::reconstructed_box_holds_live_ref(ctx.trace_ctx, opref)
        && let Some(majit_ir::Value::Ref(r)) = ctx.trace_ctx.box_value(opref)
    {
        note_stack_override(
            overrides,
            slot,
            r.as_usize() as pyre_object::PyObjectRef,
            true,
        );
    }
}

fn assemble_call_stack_overrides<Sym: WalkSym>(
    caller_sym: &Sym,
    ctx: &WalkContext<'_, '_, Sym>,
    call_jitcode_pc: usize,
    nlocals: usize,
    depth: usize,
    pcdep_entries: &[(u8, u16, u16)],
    const_ref_slots: &[(u16, i64)],
) -> Result<Vec<(usize, pyre_object::PyObjectRef)>, AssembleFail> {
    let stack_end = nlocals + depth;
    if depth == 0 {
        return Ok(Vec::new());
    }
    // A synthetic inline call consumes no Python opcode operands; its
    // continuation is resolved below once the stack overrides are collected.
    let inline_continuation = unsafe { &(*caller_sym.jitcode()).payload }
        .metadata
        .inline_call_continuation(call_jitcode_pc);
    let operand_slots = if inline_continuation.is_some() {
        CallerOperandSlots::Empty
    } else {
        caller_operand_slots(caller_sym, call_jitcode_pc, stack_end).ok_or(AssembleFail::NoShape)?
    };
    let (sentinel_slots, proof_slot): ([Option<usize>; 2], Option<usize>) = match operand_slots {
        CallerOperandSlots::Call {
            null_or_self,
            callable,
        } => ([Some(null_or_self), None], Some(callable)),
        CallerOperandSlots::CallFunctionEx {
            self_or_null,
            kwargs,
            callable,
        } => ([Some(self_or_null), Some(kwargs)], Some(callable)),
        CallerOperandSlots::Operands { deepest } => ([None, None], Some(deepest)),
        CallerOperandSlots::Empty => ([None, None], None),
    };
    let mut overrides = Vec::new();
    if pcdep_entries.is_empty() {
        for slot in nlocals..stack_end {
            if overrides.iter().any(|&(present, _)| present == slot) {
                continue;
            }
            if let Some(value) = concrete_ref_for_color(ctx, slot) {
                overrides.push((slot, value));
            }
        }
    } else {
        for &(bank, color, slot) in pcdep_entries {
            let slot = slot as usize;
            if bank == 1 && slot >= nlocals && slot < stack_end {
                if let Some(value) = concrete_ref_for_color(ctx, color as usize) {
                    // A null already stored is the hole `emit_popvalue_ref`
                    // left, not the opcode-entry owner `pcdep_slot_var_resume`
                    // recorded. `CallStack::ProofSlotUnresolved` declines
                    // `load_attr_fn` on `Attrs.cm(i)` when the hole wins.
                    note_stack_override(&mut overrides, slot, value, true);
                }
            }
        }
    }
    // Use the virtualizable shadow only after the live register/color
    // sources, and only for slots those sources left unresolved.  A mid-opcode
    // shadow stack slot can be NULL because it was not written, while the
    // corresponding live color still holds the value. An unwritten NULL stays
    // unresolved; a stored live NULL is the operand (see the per-slot note).
    let base = ctx
        .trace_ctx
        .virtualizable_info()
        .map(|info| info.num_static_extra_boxes)
        .unwrap_or(0);
    for slot in nlocals..stack_end {
        if overrides.iter().any(|&(present, _)| present == slot) {
            continue;
        }
        if let Some((opref, Value::Ref(value))) = ctx.trace_ctx.virtualizable_entry_at(base + slot)
        {
            // A non-null shadow value is a faithful stack slot. A NULL is the
            // operand's value only when the last `setarrayitem_vable` was a
            // live stack push of `CONST_NULL` (`virtualizable_slot_stored_live_null`,
            // `PUSH_NULL` / `resume.py` `decode_box` `NULLREF` → `CONST_NULL`)
            // or the box itself is an input whose bound value is null
            // (`null_ref_is_a_value`). Any other NULL is an unwritten hole
            // (an unmaterialized `LOAD_CONST`, a pop-clear) and stays ABSENT
            // so the outer-call flush declines rather than resuming over a
            // NULL where a live object belongs. The CALL's own `null_or_self`
            // is still named and synthesized below.
            let live_null = ctx
                .trace_ctx
                .virtualizable_slot_stored_live_null(base + slot);
            if value.as_usize() != 0 {
                overrides.push((slot, value.as_usize() as pyre_object::PyObjectRef));
            } else if live_null || null_ref_is_a_value(opref) {
                overrides.push((slot, std::ptr::null_mut::<u8>() as pyre_object::PyObjectRef));
            }
        }
    }
    // `pcdep_slot_var_resume` records Variables only. A Ref constant on the
    // entry stack is in `const_ref_slots_at_pc` (`resolve_const_ref_slot`).
    // A null hole already stored for the slot is the same mid-opcode clear
    // as above; the entry constant replaces it. A zero raw is the cleared
    // slot, not a value.
    for &(slot, raw) in const_ref_slots {
        let slot = slot as usize;
        if slot < nlocals || slot >= stack_end || raw == 0 {
            continue;
        }
        note_stack_override(&mut overrides, slot, raw as pyre_object::PyObjectRef, true);
    }
    // GET dest colors `emit_popvalue_ref` recorded as `(slot, color)`.
    // Opcode-entry pcdep still names the pre-pop Variables; after the pops
    // those values live in the GET dests (`handle_regular_call`). The table
    // is keyed by compact slot, not by R-varlist position, so extra helper
    // Refs (frame, execution context, code/const) never bind to a stack slot.
    if let Some(jc) = unsafe { caller_sym.jitcode().as_ref() } {
        for &(slot, color) in dest_slot_colors_at_jit_pc(&jc.payload, call_jitcode_pc) {
            let slot = slot as usize;
            if slot < nlocals || slot >= stack_end {
                continue;
            }
            bind_ref_color_override(ctx, color as usize, slot, &mut overrides);
        }
    }
    // `do_residual_call` (`pyjitpl.py`) reads the MIFrame registers the
    // residual names. A bridge inputarg in one of those colors is the
    // executed callable (`execute_and_record` / `ResumeDataBoxReader.decode_box`)
    // even when pcdep colors at the shared residual were never reconstructed.
    if let Some(callable) = match operand_slots {
        CallerOperandSlots::Call { callable, .. }
        | CallerOperandSlots::CallFunctionEx { callable, .. } => Some(callable),
        _ => None,
    } {
        if let Some(regs) = residual_call_ref_reg_indices(caller_sym, call_jitcode_pc) {
            for (i, &reg) in regs.iter().enumerate() {
                let slot = callable + i;
                if slot < nlocals || slot >= stack_end {
                    break;
                }
                bind_ref_color_override(ctx, reg, slot, &mut overrides);
            }
        }
    }
    // A CALL's `[callable, null_or_self, arg0 .. arg_{argc-1}]` operands end at
    // `stack_end`.  The null_or_self slot is the one stack slot no source above
    // can speak for, so synthesize its known null and require the callable
    // immediately below it to prove that reconstruction reached the operand
    // region.  Every other resume shape synthesizes nothing and proves itself
    // with the deepest operand it consumes.
    // Synthetic inline calls carry the paused caller's complete stack in the
    // jitcode-PC metadata (`pyjitpl.py capture_resumedata`). They consume no
    // Python opcode operands. The result is pending until the callee returns.
    if let Some(result_slot) = inline_continuation {
        if let Some(slot) = result_slot {
            overrides.retain(|&(present, _)| present != slot as usize);
            overrides.push((slot as usize, std::ptr::null_mut()));
        }
        return Ok(overrides);
    }
    for sentinel_slot in sentinel_slots.into_iter().flatten() {
        if sentinel_slot >= nlocals
            && !overrides
                .iter()
                .any(|&(present, _)| present == sentinel_slot)
        {
            overrides.push((
                sentinel_slot,
                std::ptr::null_mut::<u8>() as pyre_object::PyObjectRef,
            ));
        }
    }
    // Ref(0) is valid only for the synthesized null_or_self sentinel.  A null
    // proof value means the sparse color reconstruction is incomplete;
    // decline instead of publishing an invalid operand region.
    //
    // An instruction that consumes no operands (`LOAD_GLOBAL`, `LOAD_NAME`,
    // `LOAD_DEREF`, `BUILD_TUPLE 0`, …) is `CallerOperandSlots::Empty`, so
    // `proof_slot` is `None` and there is no operand to prove.
    if let Some(proof_slot) = proof_slot {
        let proof_value = overrides
            .iter()
            .find_map(|&(slot, value)| (slot == proof_slot).then_some(value));
        // A missing callable stays unresolved. `outer_active_boxes` is ordered by
        // liveness color, so its first non-null entry is not the CALL's callable.
        if !matches!(proof_value, Some(value) if !value.is_null()) {
            return Err(AssembleFail::Proof(ProofGap {
                depth,
                stack_end,
                proof_slot,
            }));
        }
    }
    // Report-only: a slot left absent here is what makes the outer-call flush
    // decline, and the consumer can only say "not capturable". Name each source
    // that passed on it so the gap is attributable to one of them.
    if fbw_debug_abort_enabled() {
        for slot in nlocals..stack_end {
            if overrides.iter().any(|&(present, _)| present == slot) {
                continue;
            }
            let pcdep_color = pcdep_entries
                .iter()
                .find_map(|&(bank, color, s)| (bank == 1 && s as usize == slot).then_some(color));
            let shadow = ctx.trace_ctx.virtualizable_entry_at(base + slot).map(
                |(_opref, value)| match value {
                    Value::Ref(r) => r.as_usize(),
                    _ => usize::MAX,
                },
            );
            eprintln!(
                "[call-overrides-absent] slot={slot} nlocals={nlocals} depth={depth} \
                 pcdep_color={pcdep_color:?} shadow={shadow:?} \
                 proof_slot={proof_slot:?}"
            );
        }
    }
    Ok(overrides)
}

/// Floor-fallback CALL shape.
///
/// Used only when `exact_py_pc_for_jitcode_pc` returns `None` and
/// `containing_py_pc_for_jitcode_pc` names an argument-setup opcode. Walk
/// that prefix to the CALL (`range(stop)` is `LOAD_GLOBAL` then `LOAD_FAST`
/// then `CALL`). When the exact owning instruction is known, this walk is
/// not consulted: a helper at a `LOAD_GLOBAL` orgpc is that instruction,
/// even if a CALL follows.
fn call_shape_after_arg_prefix(
    code: &pyre_interpreter::CodeObject,
    mut py_pc: usize,
) -> Option<(usize, usize)> {
    for _ in 0..32 {
        let (instruction, op_arg) = pyre_interpreter::decode_instruction_at(code, py_pc)?;
        match instruction {
            pyre_interpreter::Instruction::Call { argc } => {
                return Some((argc.get(op_arg) as usize, 1));
            }
            pyre_interpreter::Instruction::CallKw { argc } => {
                return Some((argc.get(op_arg) as usize, 2));
            }
            pyre_interpreter::Instruction::LoadGlobal { .. }
            | pyre_interpreter::Instruction::LoadFast { .. }
            | pyre_interpreter::Instruction::LoadFastBorrow { .. }
            | pyre_interpreter::Instruction::LoadFastCheck { .. }
            | pyre_interpreter::Instruction::LoadFastAndClear { .. }
            | pyre_interpreter::Instruction::LoadFastLoadFast { .. }
            | pyre_interpreter::Instruction::LoadFastBorrowLoadFastBorrow { .. }
            | pyre_interpreter::Instruction::LoadConst { .. }
            | pyre_interpreter::Instruction::LoadCommonConstant { .. }
            | pyre_interpreter::Instruction::LoadFromDictOrGlobals { .. }
            | pyre_interpreter::Instruction::LoadSmallInt { .. }
            | pyre_interpreter::Instruction::LoadName { .. }
            | pyre_interpreter::Instruction::LoadDeref { .. }
            | pyre_interpreter::Instruction::PushNull
            | pyre_interpreter::Instruction::Copy { .. }
            | pyre_interpreter::Instruction::Swap { .. }
            | pyre_interpreter::Instruction::ExtendedArg
            | pyre_interpreter::Instruction::Resume { .. }
            | pyre_interpreter::Instruction::Nop
            | pyre_interpreter::Instruction::Cache
            | pyre_interpreter::Instruction::NotTaken => py_pc += 1,
            _ => return None,
        }
    }
    None
}

/// CALL / CALL_KW shape at `py_pc`.
///
/// `exact_owning_instruction` is whether `exact_py_pc_for_jitcode_pc` named
/// this PC. When it did, classify by `instruction` alone. When it did not,
/// the floor may sit on an argument-setup opcode of a later CALL, and
/// `call_shape_after_arg_prefix` walks that prefix.
fn call_shape_at_py_pc(
    code: &pyre_interpreter::CodeObject,
    py_pc: usize,
    instruction: pyre_interpreter::Instruction,
    op_arg: pyre_interpreter::OpArg,
    exact_owning_instruction: bool,
) -> Option<(usize, usize)> {
    match instruction {
        pyre_interpreter::Instruction::Call { argc } => Some((argc.get(op_arg) as usize, 1usize)),
        pyre_interpreter::Instruction::CallKw { argc } => Some((argc.get(op_arg) as usize, 2usize)),
        _ if !exact_owning_instruction => call_shape_after_arg_prefix(code, py_pc),
        _ => None,
    }
}

enum CallerOperandSlots {
    Call {
        null_or_self: usize,
        callable: usize,
    },
    /// `call_function_ex` pops `kwargs_or_null`, `starargs`, `self_or_null`,
    /// `callable`. The two null-capable slots are synthesized when unresolved;
    /// `starargs` is an ordinary operand and is not.
    CallFunctionEx {
        self_or_null: usize,
        kwargs: usize,
        callable: usize,
    },
    /// A shape with no slot to synthesize: the deepest of the operands it
    /// consumes is the proof slot.
    Operands { deepest: usize },
    /// `opcode_load_global` / `opcode_load_name` pop nothing. The operand
    /// region is empty, so reconstruction has no proof slot.
    Empty,
}

/// `do_residual_or_indirect_call` (`pyjitpl.py`) sits on a `residual_call_*`
/// whose Python operands already left the stack
/// (`handle_residual_call` / `emit_live_before_residual_call`). The parent
/// image is leftover-stack only — the same Empty `LOAD_GLOBAL` uses.
fn residual_call_parent_has_empty_operand_region(code: &[u8], call_jitcode_pc: usize) -> bool {
    crate::jitcode_runtime::decode_op_at(code, call_jitcode_pc)
        .is_some_and(|op| op.opname.starts_with("residual_call"))
}

/// Absolute frame slots proving the operand region at `call_jitcode_pc`, for a
/// caller whose operand stack ends at `stack_end`. The CALL forms name
/// their synthetic `null_or_self` sentinel and callable proof; every other
/// shape names only how many operands it consumes, and the deepest of those
/// plays the role the callable plays for CALL. `None` keeps the conservative
/// decline for every resume shape not listed.
///
/// The non-CALL shapes are what an inlined dunder needs: the entry admits a
/// body on the strength of an abort resuming forward past it, and with no arm
/// here that reconstruction answered `None`, so the resume fell back to
/// replaying the loop from its entry. `LOAD_ATTR` / `STORE_ATTR` are the
/// attribute-access half of that — a property accessor, a `__getattr__` hook
/// or a descriptor `__get__` body is reached from one of them, never from a
/// Python-level CALL.  `FORMAT_WITH_SPEC` is the same half for `__format__`:
/// the walker route that inlines a user `__format__` body
/// (`try_walker_inline_format`) reaches this with the f-string opcode as the
/// caller instruction, and with no arm here every one of those bodies passed
/// each of that route's own screens and then lost the caller image, so the
/// body stayed a residual call.  `FORMAT_SIMPLE` is the one-value form
/// (`format_simple` pops TOS).  `POP_JUMP_IF_FALSE` / `POP_JUMP_IF_TRUE` are the truth-test
/// half: `opcode_pop_jump_if` pops one value and calls `truth_value`, and
/// `try_walker_inline_truth_bool` inlines an overriding `__bool__` from that
/// residual.  With no arm `CallStack::NoOperandShape` left the body a residual
/// `Truth`.
///
/// CALL_KW is here for the opposite reason: it IS a Python-level call, and
/// without an arm the seeded inline had no caller image for one, so every
/// keyword call stayed a residual `CallMayForce` with its arguments built on
/// the heap once per execution. `CALL_FUNCTION_EX` is the same call: its
/// entry stack is `[callable, self_or_null, starargs, kwargs_or_null]`
/// (`call_function_ex`), and with no arm `CallStack::NoOperandShape` left
/// `add(*args)` a residual `bh_call_function_ex_fn`.
/// LIST_EXTEND and the other container-building opcodes call their
/// `*_value` helper with the receiver peeked in place, so the operand
/// block is only the popped value(s).
///
/// `UNARY_NEGATIVE` / `UNARY_INVERT` / `UNARY_NOT` / `TO_BOOL` /
/// `CALL_INTRINSIC_1` are the one-value half: `opcode_unary_negative`,
/// `opcode_unary_invert`, `opcode_unary_not`, `to_bool`, and
/// `call_intrinsic_1` each pop that one TOS and the helper (`neg`,
/// `invert`, `not_`, `is_true`, `pos`) is the callee. With no arm
/// `CallStack::NoOperandShape` left `-x` a residual `CallMayForceR`.
/// `IS_OP` / `CONTAINS_OP` are the two-operand compare half (`is_op` /
/// `contains_op`). `STORE_SUBSCR` is the three-operand store
/// (`opcode_store_subscr`).
///
/// `LIST_EXTEND` / `LIST_APPEND` / `SET_ADD` / `SET_UPDATE` / `DICT_UPDATE`
/// pop the TOS value and peek the collection at `oparg - 1`
/// (`pyopcode.py` `LIST_EXTEND` / `LIST_APPEND` / `SET_ADD`). The entry
/// block is that collection plus the popped value, `oparg + 1` slots.
/// `MAP_ADD` pops key and value, then peeks the dict (`map_add`), so the
/// block is `oparg + 2`. With no arm `CallStack::NoOperandShape` left
/// `LIST_EXTEND` a residual `CallMayForce`.
///
/// `LOAD_GLOBAL` / `LOAD_NAME` / `LOAD_DEREF` consume none
/// (`opcode_load_global`, `opcode_load_name`, `load_deref`); count 0 is
/// `CallerOperandSlots::Empty`. `MAKE_FUNCTION` / `FORMAT_SIMPLE` /
/// `CONVERT_VALUE` pop one (`opcode_make_function`, `format_simple`,
/// `convert_value`). `DELETE_SUBSCR` pops two (`delete_subscript`), and so
/// does `SET_FUNCTION_ATTRIBUTE` (`set_function_attribute_with_flag`).
/// `BUILD_TUPLE` / `BUILD_LIST` / `BUILD_SET` / `BUILD_MAP` consume the
/// oparg-sized contiguous TOS block (`opcode_build_tuple`,
/// `opcode_build_list`, `build_set`, `opcode_build_map`).
///
/// Prefer the exact owning instruction. The prefix walk is only the floor
/// fallback: `exact_py_pc_for_jitcode_pc` is `None` and the containing PC
/// is an argument-setup opcode. An exact `LOAD_GLOBAL` is classified as
/// that instruction (`caller_non_call_operand_count` = 0), even when a
/// CALL follows.
///
/// A `residual_call_*` at this jit pc is `do_residual_or_indirect_call`
/// (`pyjitpl.py`): `perform_call` / `newframe` when `bytecode_for_address`
/// hits, else `do_residual_call`. The Python opcode already popped
/// (`handle_residual_call` / `emit_live_before_residual_call`), so an
/// unlisted opcode (`TO_BOOL`, `STORE_SUBSCR`, `BUILD_TUPLE`,
/// `MAKE_FUNCTION`) has no CALL-style proof slot. Numbering the helper
/// (`HelperReturn::CallResult` / `helper_subwalk_level`) still needs a
/// parent image; Empty is that image.
fn caller_operand_slots<Sym: WalkSym>(
    caller_sym: &Sym,
    call_jitcode_pc: usize,
    stack_end: usize,
) -> Option<CallerOperandSlots> {
    let jc = unsafe { caller_sym.jitcode().as_ref()? };
    let code = unsafe { (jc.payload.code_ptr as *const pyre_interpreter::CodeObject).as_ref()? };
    let exact_py_pc = crate::pyjitcode::exact_py_pc_for_jitcode_pc(
        &jc.payload.metadata.py_exact_by_jit_pc,
        call_jitcode_pc,
    )
    .map(|pc| pc as usize);
    let py_pc = exact_py_pc.unwrap_or_else(|| {
        crate::py_coord::containing_py_pc_for_jitcode_pc(&jc.payload.metadata, call_jitcode_pc)
            as usize
    });
    let (instruction, op_arg) = pyre_interpreter::decode_instruction_at(code, py_pc)?;
    // `[callable, null_or_self, arg0 .. arg_{argc-1}]` for CALL, and the
    // keyword-name tuple one slot above that block for CALL_KW: `call_kw`
    // (`eval.rs`) pops the names first and then the identical argument block,
    // so the two shapes differ only in where the stack ends above the
    // arguments, and both name the same synthetic sentinel and callable proof.
    let call_shape = call_shape_at_py_pc(code, py_pc, instruction, op_arg, exact_py_pc.is_some());
    if let Some((argc, slots_above_args)) = call_shape {
        let null_or_self = stack_end.checked_sub(argc + slots_above_args)?;
        return Some(CallerOperandSlots::Call {
            null_or_self,
            callable: null_or_self.checked_sub(1)?,
        });
    }
    // `opcode_load_global` / `opcode_load_name` pop nothing and push the
    // looked-up name (`load_global_checked_value`); LOAD_GLOBAL with the
    // low bit set also pushes a NULL sentinel. The helper's namespace
    // argument is the frame, not a value-stack operand.
    // `execute_jump_backward` pops nothing either: `jump_backward` (`pyopcode.py`
    // `jump_absolute`) reads only the frame and the action ticker.
    if matches!(
        instruction,
        pyre_interpreter::Instruction::LoadGlobal { .. }
            | pyre_interpreter::Instruction::LoadName { .. }
            | pyre_interpreter::Instruction::JumpBackward { .. }
            | pyre_interpreter::Instruction::JumpBackwardNoInterrupt { .. }
    ) {
        return Some(CallerOperandSlots::Empty);
    }
    if matches!(instruction, pyre_interpreter::Instruction::CallFunctionEx) {
        // Entry order, bottom to top: callable, self_or_null, starargs,
        // kwargs_or_null. `stack_end` is one past kwargs.
        let kwargs = stack_end.checked_sub(1)?;
        let self_or_null = stack_end.checked_sub(3)?;
        let callable = self_or_null.checked_sub(1)?;
        return Some(CallerOperandSlots::CallFunctionEx {
            self_or_null,
            kwargs,
            callable,
        });
    }
    let Some(operand_count) = caller_non_call_operand_count(instruction, op_arg) else {
        // `do_residual_or_indirect_call` (`pyjitpl.py`) `perform_call`s a
        // generated helper when `bytecode_for_address` hits. The parent
        // `MIFrame` stays at the residual's trailing `-live-`
        // (`handle_residual_call`); `emit_popvalue` already ran
        // (`emit_live_before_residual_call`). That parent is not a
        // Python CALL, so there is no operand region to prove. Empty is
        // the leftover-stack-only image `LOAD_GLOBAL` uses.
        if residual_call_parent_has_empty_operand_region(
            jc.payload.jitcode.code.as_slice(),
            call_jitcode_pc,
        ) {
            return Some(CallerOperandSlots::Empty);
        }
        if fbw_debug_abort_enabled() {
            let jit_op = crate::jitcode_runtime::decode_op_at(
                jc.payload.jitcode.code.as_slice(),
                call_jitcode_pc,
            )
            .map(|op| op.key)
            .unwrap_or("");
            eprintln!(
                "[caller-operand-shape-absent] instruction={instruction:?} py_pc={py_pc} jit_pc={call_jitcode_pc} jit_op={jit_op}"
            );
        }
        return None;
    };
    // BUILD_SET/BUILD_MAP/BUILD_TUPLE with count 0 pop nothing; no operand slot to prove.
    if operand_count == 0 {
        return Some(CallerOperandSlots::Empty);
    }
    Some(CallerOperandSlots::Operands {
        deepest: stack_end.checked_sub(operand_count)?,
    })
}

/// How many contiguous TOS slots `instruction` consumes, for the
/// `CallerOperandSlots::Operands` proof. `None` is the conservative decline.
/// `op_arg` is the decoded oparg: `BUILD_TUPLE n` and siblings size the
/// block from it.
fn caller_non_call_operand_count(
    instruction: pyre_interpreter::Instruction,
    op_arg: pyre_interpreter::OpArg,
) -> Option<usize> {
    Some(match instruction {
        // `[iterable]` for GET_ITER, `[iterator]` for FOR_ITER, and `[owner]`
        // for the attribute read whose descriptor body is the callee.
        // `stack_end` is `nlocals + depth_at_py_pc` (`depth_for_jitcode_pc_pred`),
        // the depth on entry to the opcode. LOAD_ATTR consumes that one owner
        // either way. The method form's extra `self_or_null` is a result
        // (`load_method` pushes it after the attribute, net +1 in
        // `stack_effects`), not an input. Counting it named the local below
        // the owner, and `collect_call_stack_overrides` declined
        // (`CallStack::ProofSlotUnresolved`) on `Attrs.cm(i)`.
        pyre_interpreter::Instruction::GetIter { .. } => 1,
        pyre_interpreter::Instruction::ForIter { .. } => 2,
        pyre_interpreter::Instruction::LoadAttr { .. } => 1,
        // `[value]`. `opcode_pop_jump_if` pops that one value and then calls
        // `truth_value`. `stack_end` is the depth on entry, so the value is
        // `stack_end - 1`. A second slot named the local below it and
        // `collect_call_stack_overrides` declined
        // (`CallStack::ProofSlotUnresolved`).
        pyre_interpreter::Instruction::PopJumpIfFalse { .. }
        | pyre_interpreter::Instruction::PopJumpIfTrue { .. } => 1,
        // `[value]`. `opcode_unary_negative` / `opcode_unary_invert` /
        // `opcode_unary_not` each pop that one value before the helper
        // (`unary_negative_value` → `neg`, `unary_invert_value` → `invert`,
        // `unary_not_value` → `not_`). `to_bool` (`eval.rs`) pops the same
        // one value and calls `is_true`. `call_intrinsic_1` pops the same
        // one value for UNARY_POSITIVE (`pos`) and the other one-argument
        // intrinsics.
        pyre_interpreter::Instruction::UnaryNegative
        | pyre_interpreter::Instruction::UnaryInvert
        | pyre_interpreter::Instruction::UnaryNot
        | pyre_interpreter::Instruction::ToBool
        | pyre_interpreter::Instruction::CallIntrinsic1 { .. } => 1,
        // `[lhs, rhs]`, and `[value, owner]` for the attribute store whose
        // setter body is the callee — `store_attr_cached` pops the owner
        // first, so `value` is the deeper of the two.
        //
        // `FORMAT_WITH_SPEC` has the same shape: `format_with_spec`
        // (`eval.rs`) pops the spec and then the value, so `value` — the
        // receiver whose `__format__` is dispatched — is the deeper one.
        //
        // `IS_OP` / `CONTAINS_OP` are the same two-operand block: `is_op`
        // (`eval.rs`) pops `b` then `a`; `contains_op` pops haystack then
        // needle.
        pyre_interpreter::Instruction::BinaryOp { .. }
        | pyre_interpreter::Instruction::CompareOp { .. }
        | pyre_interpreter::Instruction::StoreAttr { .. }
        | pyre_interpreter::Instruction::FormatWithSpec
        | pyre_interpreter::Instruction::IsOp { .. }
        | pyre_interpreter::Instruction::ContainsOp { .. } => 2,
        // `[obj, start, stop]`. `binary_slice` pops stop, start, then obj, so
        // `obj` is the deepest of the three. `try_walker_orthodox_binary_slice`
        // inlines each bound's `__index__` from this residual; with no arm
        // `CallStack::NoOperandShape` left the body a residual `BinarySlice`.
        pyre_interpreter::Instruction::BinarySlice => 3,
        // `[value, obj, key]`. `opcode_store_subscr` pops key, obj, then
        // value, so `value` is the deepest of the three.
        pyre_interpreter::Instruction::StoreSubscr => 3,
        // `[global_super, cls, self]`. `load_super_attr_with` pops self,
        // cls, then global_super, so `global_super` is the deepest of the
        // three.
        pyre_interpreter::Instruction::LoadSuperAttr { .. } => 3,
        // No stack operands. `opcode_load_global` / `opcode_load_name` /
        // `load_deref` / `opcode_load_const` each push a looked-up or
        // constant value; `opcode_load_fast_borrow_load_fast_borrow`
        // pushes two locals; `opcode_jump_backward` only sets the next
        // instruction. Count 0 becomes `CallerOperandSlots::Empty`.
        pyre_interpreter::Instruction::LoadGlobal { .. }
        | pyre_interpreter::Instruction::LoadName { .. }
        | pyre_interpreter::Instruction::LoadDeref { .. }
        | pyre_interpreter::Instruction::LoadConst { .. }
        | pyre_interpreter::Instruction::LoadFastBorrowLoadFastBorrow { .. }
        | pyre_interpreter::Instruction::SetupAnnotations
        | pyre_interpreter::Instruction::JumpBackward { .. }
        | pyre_interpreter::Instruction::JumpBackwardNoInterrupt { .. } => 0,
        // `[value]`. `opcode_make_function` pops the code object;
        // `format_simple` / `convert_value` pop the value;
        // `opcode_store_name` / `opcode_store_global` / `opcode_store_fast`
        // pop the stored value. `execute_get_len` peeks TOS and
        // `import_from` peeks the module; both use that one TOS slot as
        // the operand.
        pyre_interpreter::Instruction::MakeFunction
        | pyre_interpreter::Instruction::FormatSimple
        | pyre_interpreter::Instruction::ConvertValue { .. }
        | pyre_interpreter::Instruction::StoreName { .. }
        | pyre_interpreter::Instruction::StoreGlobal { .. }
        | pyre_interpreter::Instruction::StoreFast { .. }
        | pyre_interpreter::Instruction::GetLen
        | pyre_interpreter::Instruction::ImportFrom { .. }
        | pyre_interpreter::Instruction::LoadSpecial { .. }
        | pyre_interpreter::Instruction::LoadFromDictOrGlobals { .. }
        | pyre_interpreter::Instruction::LoadFromDictOrDeref { .. } => 1,
        // `[a, b]`. `call_intrinsic_2` pops two (`prep_reraise_star`);
        // `set_function_typeparams` pops the type params and peeks the
        // function, so entry depth still holds both. `check_eg_match` consumes
        // `[exc, match_type]`; `build_template` consumes `[strings, interpolations]`.
        pyre_interpreter::Instruction::CallIntrinsic2 { .. }
        | pyre_interpreter::Instruction::CheckEgMatch
        | pyre_interpreter::Instruction::BuildTemplate => 2,
        // `[value, expression]` or `[value, expression, format_spec]` when
        // `(oparg & 1) != 0`.
        pyre_interpreter::Instruction::BuildInterpolation { format } => {
            if (format.get(op_arg) & 1) != 0 { 3 } else { 2 }
        }
        // `[obj, key]`. `delete_subscript` pops index then obj.
        // `import_name` pops fromlist then level.
        // `set_function_attribute_with_flag` pops the function then the value.
        pyre_interpreter::Instruction::DeleteSubscr
        | pyre_interpreter::Instruction::SetFunctionAttribute { .. }
        | pyre_interpreter::Instruction::ImportName { .. } => 2,
        // Contiguous TOS of `n` items. `opcode_build_tuple` /
        // `opcode_build_list` / `build_set` each `pop_n`/`dropvalues`
        // that many.
        pyre_interpreter::Instruction::BuildTuple { count }
        | pyre_interpreter::Instruction::BuildList { count }
        | pyre_interpreter::Instruction::BuildSet { count } => count.get(op_arg) as usize,
        // Contiguous TOS of `2 * n` items (`opcode_build_map` `pop_n(size * 2)`).
        pyre_interpreter::Instruction::BuildMap { count } => (count.get(op_arg) as usize) * 2,
        // `[collection, value]`. `list_extend` / `list_append` / `set_add` /
        // `set_update` / `dict_update` / `dict_merge` pop TOS then
        // `peek_at(oparg - 1)` (`eval.rs` `list_extend` / `opcode_list_append`).
        // On entry the collection sits `oparg` below TOS, so the contiguous
        // block is `oparg + 1`. `LIST_EXTEND 1` is `[list, iterable]`.
        pyre_interpreter::Instruction::ListExtend { i }
        | pyre_interpreter::Instruction::ListAppend { i }
        | pyre_interpreter::Instruction::SetAdd { i }
        | pyre_interpreter::Instruction::SetUpdate { i }
        | pyre_interpreter::Instruction::DictUpdate { i }
        | pyre_interpreter::Instruction::DictMerge { i } => (i.get(op_arg) as usize) + 1,
        // `[dict, key, value]`. `map_add` pops value then key, then
        // `peek_at(oparg - 1)` (`eval.rs`).
        pyre_interpreter::Instruction::MapAdd { i } => (i.get(op_arg) as usize) + 2,
        // `[seq]`. `unpack_sequence` pops the sequence then pushes items.
        pyre_interpreter::Instruction::UnpackSequence { .. } => 1,
        _ => return None,
    })
}

#[cfg(test)]
mod caller_operand_slots_tests {
    use super::*;

    /// `CallerOperandSlots::Operands { deepest }` is `stack_end - 1` for a
    /// unary: `opcode_unary_negative` pops that one TOS value.
    #[test]
    fn caller_operand_slots_unary_negative_is_the_tos_value() {
        assert_eq!(
            caller_non_call_operand_count(
                pyre_interpreter::Instruction::UnaryNegative,
                pyre_interpreter::OpArg::NULL,
            ),
            Some(1)
        );
        let stack_end = 8usize;
        assert_eq!(
            stack_end.checked_sub(
                caller_non_call_operand_count(
                    pyre_interpreter::Instruction::UnaryNegative,
                    pyre_interpreter::OpArg::NULL,
                )
                .unwrap()
            ),
            Some(7)
        );
    }

    /// `CallerOperandSlots::Operands { deepest }` is `stack_end - 2` for
    /// `IS_OP`: `is_op` pops `b` then `a`, the contiguous TOS pair.
    #[test]
    fn caller_operand_slots_is_op_is_the_two_tos_values() {
        let instruction = pyre_interpreter::Instruction::IsOp {
            invert: pyre_interpreter::bytecode::Arg::marker(),
        };
        assert_eq!(
            caller_non_call_operand_count(instruction, pyre_interpreter::OpArg::NULL),
            Some(2)
        );
        let stack_end = 8usize;
        assert_eq!(
            stack_end.checked_sub(
                caller_non_call_operand_count(instruction, pyre_interpreter::OpArg::NULL).unwrap()
            ),
            Some(6)
        );
    }

    /// `LOAD_GLOBAL` consumes no stack operands (`opcode_load_global`), so
    /// `deepest == stack_end`.
    #[test]
    fn caller_operand_slots_load_global_consumes_none() {
        let instruction = pyre_interpreter::Instruction::LoadGlobal {
            namei: pyre_interpreter::bytecode::Arg::marker(),
        };
        assert_eq!(
            caller_non_call_operand_count(instruction, pyre_interpreter::OpArg::NULL),
            Some(0)
        );
        let stack_end = 8usize;
        assert_eq!(
            stack_end.checked_sub(
                caller_non_call_operand_count(instruction, pyre_interpreter::OpArg::NULL).unwrap()
            ),
            Some(stack_end)
        );
    }

    /// `LIST_EXTEND 1` is `[list, iterable]`: pop the iterable, then
    /// `peek_at(oparg - 1)` the list (`eval.rs` `list_extend`).
    #[test]
    fn caller_operand_slots_list_extend_is_collection_plus_iterable() {
        let instruction = pyre_interpreter::Instruction::ListExtend {
            i: pyre_interpreter::bytecode::Arg::marker(),
        };
        let op_arg = pyre_interpreter::OpArg::new(1);
        assert_eq!(caller_non_call_operand_count(instruction, op_arg), Some(2));
        let stack_end = 8usize;
        assert_eq!(
            stack_end.checked_sub(caller_non_call_operand_count(instruction, op_arg).unwrap()),
            Some(6)
        );
    }

    /// `BUILD_TUPLE n` consumes `n` contiguous TOS slots
    /// (`opcode_build_tuple` `pop_n(size)`).
    #[test]
    fn caller_operand_slots_build_tuple_consumes_oparg_items() {
        let instruction = pyre_interpreter::Instruction::BuildTuple {
            count: pyre_interpreter::bytecode::Arg::marker(),
        };
        let op_arg = pyre_interpreter::OpArg::new(3);
        assert_eq!(caller_non_call_operand_count(instruction, op_arg), Some(3));
        let stack_end = 8usize;
        assert_eq!(
            stack_end.checked_sub(caller_non_call_operand_count(instruction, op_arg).unwrap()),
            Some(5)
        );
        let empty = pyre_interpreter::OpArg::new(0);
        assert_eq!(caller_non_call_operand_count(instruction, empty), Some(0));
    }

    fn first_instruction_pc(
        code: &pyre_interpreter::CodeObject,
        pred: impl Fn(pyre_interpreter::Instruction) -> bool,
    ) -> Option<usize> {
        (0..code.instructions.len()).find_map(|pc| {
            pyre_interpreter::decode_instruction_at(code, pc)
                .and_then(|(instruction, _)| pred(instruction).then_some(pc))
        })
    }

    fn nested_function_code(src: &str) -> pyre_interpreter::CodeObject {
        let module = pyre_interpreter::compile_exec(src).expect("compile");
        module
            .constants
            .iter()
            .find_map(|constant| match constant {
                pyre_interpreter::bytecode::ConstantData::Code { code } => {
                    Some(pyre_interpreter::nested_code(code).clone())
                }
                _ => None,
            })
            .expect("source should contain a function")
    }

    /// `range(stop)` is `LOAD_GLOBAL` then `LOAD_FAST` then `CALL`. The prefix
    /// walk finds that CALL only as the floor fallback; an exact `LOAD_GLOBAL`
    /// is classified as consuming no operands.
    #[test]
    fn caller_operand_slots_exact_load_global_is_not_the_later_call() {
        let code = nested_function_code("def f(stop):\n    return range(stop)\n");
        let load_global_pc = first_instruction_pc(&code, |instruction| {
            matches!(
                instruction,
                pyre_interpreter::Instruction::LoadGlobal { .. }
            )
        })
        .expect("range(stop) starts with LOAD_GLOBAL");
        let call_pc = first_instruction_pc(&code, |instruction| {
            matches!(instruction, pyre_interpreter::Instruction::Call { .. })
        })
        .expect("range(stop) ends with CALL");
        let (load_instruction, load_op_arg) =
            pyre_interpreter::decode_instruction_at(&code, load_global_pc).unwrap();
        let (call_instruction, call_op_arg) =
            pyre_interpreter::decode_instruction_at(&code, call_pc).unwrap();
        let expected = match call_instruction {
            pyre_interpreter::Instruction::Call { argc } => {
                Some((argc.get(call_op_arg) as usize, 1usize))
            }
            _ => unreachable!("call_pc is CALL"),
        };
        assert_eq!(call_shape_after_arg_prefix(&code, load_global_pc), expected);
        assert_eq!(
            call_shape_at_py_pc(&code, load_global_pc, load_instruction, load_op_arg, true,),
            None
        );
        assert_eq!(
            call_shape_at_py_pc(&code, load_global_pc, load_instruction, load_op_arg, false,),
            expected
        );
        assert_eq!(
            caller_non_call_operand_count(load_instruction, load_op_arg),
            Some(0)
        );
        assert_eq!(
            call_shape_at_py_pc(&code, call_pc, call_instruction, call_op_arg, true),
            expected
        );
    }
}

/// Name the live color that refused a caller image.
///
/// The liveness pass below DEMANDS a concrete for every color live at the
/// resume pc and answers `None` for the whole image when one is missing.  That
/// `None` surfaces far downstream as `[s2-build-decline] ... parent.blackhole
/// None (capture missing)`, which cannot say which bank, which color, or
/// whether the shadow was merely too short — and which is printed only when a
/// multi-frame build was actually attempted, so counting it undercounts the
/// refusals tenfold.  Reporting at the refusal itself, a sweep of 524 fixtures
/// found 21 declines across 10 fixtures, every one of them a ref color whose
/// shadow held the untracked `Null` sentinel.  Gated like the rest of the
/// walk's build reporting.
fn report_caller_image_decline<T: std::fmt::Debug>(
    jitcode_index: u32,
    call_jit_pc: usize,
    bank: char,
    color: usize,
    shadow_len: usize,
    got: Option<T>,
) {
    if !fbw_debug_abort_enabled() {
        return;
    }
    let why = if color >= shadow_len {
        "color past the end of the walk's shadow"
    } else {
        "shadow holds a different concrete kind"
    };
    eprintln!(
        "[fbw-blackhole] caller image DECLINED jitcode_index={jitcode_index} \
         call_jit_pc={call_jit_pc} bank={bank} live_color={color} \
         shadow_len={shadow_len} ({why}) got={got:?}"
    );
}

/// Ref-bank addendum to [`report_caller_image_decline`]: name the box the
/// declining color holds and whether the recorded producer could still supply
/// its value.
///
/// The innermost-frame fill (`residual_call.rs`, `build_single_frame_miframe`'s
/// `live.ref_` loop) meets the same situation and does not decline on it. It
/// carries two refinements this site lacks: a live color whose register holds
/// no box at all is SKIPPED, because a `-live-` set is the union over the paths
/// INTO its coordinate and the walk took one of them; and a color whose shadow
/// is the untracked `Null` sentinel is recovered through
/// `TraceCtx::recover_ref_value`, which replays a `GetfieldGcR` producer chain.
///
/// Which of the two would have applied — or neither — is what separates a
/// decline that is a missing refinement from one where the value is genuinely
/// lost, so print it rather than infer it.
fn report_caller_image_ref_box<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>, color: usize) {
    if !fbw_debug_abort_enabled() {
        return;
    }
    let opref = ctx.registers_r.get(color);
    let box_is_none = opref.map(|o| o.is_none()).unwrap_or(true);
    let recovered = opref
        .filter(|o| !o.is_none())
        .and_then(|o| ctx.trace_ctx.recover_ref_value(o, 8))
        .is_some();
    eprintln!(
        "[fbw-blackhole] caller image ref detail live_color={color} box={opref:?} \
         box_is_none={box_is_none} recoverable={recovered}"
    );
}

/// Python `MIFrame` paused under a transparent helper. The helper's own
/// banks are a different jitcode; the portal or inlined Python callee
/// below any helper levels holds the caller (`pyjitpl.py` keeps that
/// frame while the looked-inside body runs). A numbered helper on top
/// has `live == None`; `last_inline().paused_live()` would miss the
/// Python banks `bind_paused_caller_regs` stored.
pub(crate) fn paused_python_live<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Option<crate::jitcode_dispatch::LiveFrameRegs> {
    if !ctx.fbw_mode.transparent_helper_subwalk {
        return None;
    }
    ctx.session
        .borrow()
        .last_non_helper()
        .and_then(|frame| frame.paused_live())
}

/// Re-read a paused caller's blackhole image from its rooted register shadow.
///
/// `compute_inline_caller_frame` copies `getref_base` (`blackhole.py`
/// `_copy_data_from_miframe` reads `MIFrame.registers_r`) into a Rust
/// `Vec`. Seeding the callee then records ops (`history.py` `record` →
/// `_record_op`) and a minor can run before the image is a
/// `walk_session_roots` root. The collector updates the box and
/// `walk_frame_state_roots` updates `concrete_registers_r`; it does not
/// update that `Vec`. Publishing the copy writes the pre-move address.
pub(in crate::jitcode_dispatch) fn refresh_paused_parent_blackhole(parent: &mut InlineParentFrame) {
    let Some(state) = parent.frame_state.as_ref() else {
        return;
    };
    let data = state.borrow();
    let Some(blackhole) = parent.blackhole.as_ref() else {
        return;
    };
    for (color, value) in &blackhole.ref_values {
        if let Some(ConcreteValue::Ref(live)) = data.concrete_registers_r.get(*color).copied()
            && !live.is_null()
        {
            value.set(live);
        }
    }
}

/// Forward captured parent Ref banks immediately before they become MIFrames.
pub(in crate::jitcode_dispatch) fn refresh_framestack_parent_blackholes(
    framestack: &mut [InlineFrame],
) {
    for frame in framestack {
        for parent in &mut frame.parents {
            refresh_paused_parent_blackhole(parent);
        }
    }
}

/// Re-read the paused caller's concrete image immediately before
/// [`super::InlineFrameGuard`] publishes it. See
/// [`refresh_paused_parent_blackhole`].
pub(in crate::jitcode_dispatch) fn refresh_paused_parent_concretes<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    parent: &mut InlineParentFrame,
) {
    refresh_paused_parent_blackhole(parent);
    // Nested Python callers leave `call_stack_overrides` empty: their operand
    // stack is reconstructed from the sym-less banks, and filling it here
    // would publish slots the original capture deliberately omitted.
    // A helper level on `framestack` is not that caller; the portal CALL
    // that entered the helper still needs its BinarySlice `[obj, start, stop]`
    // image (`caller_operand_slots`).
    if ctx.session.borrow().last_python_inline().is_some() {
        return;
    }
    let Some(call_pc) = parent.call_jitcode_pc else {
        return;
    };
    let sym_ptr = ctx.fbw_mode.snapshot_sym;
    if sym_ptr.is_null() {
        return;
    }
    let caller_sym = unsafe { &*sym_ptr };
    if caller_sym.jitcode().is_null() {
        return;
    }
    // A paused helper's CALL pc is not a coordinate in the portal
    // snapshot. Mixing the two is `CallStack::NoOperandShape` at a
    // `LoadSmallInt` that happens to share the helper's byte offset.
    let snapshot_index = unsafe { (*caller_sym.jitcode()).index as u32 };
    if snapshot_index != parent.jitcode_index {
        return;
    }
    if let Some(overrides) = collect_call_stack_overrides(caller_sym, ctx, call_pc) {
        parent.call_stack_overrides = frame_ref_cells(overrides);
    }
}

/// Re-read every parent image a helper level holds immediately before it
/// is published. Guards and array stores between `helper_subwalk_level`
/// and `enter_helper_level` can minor-collect, and the level is not a
/// `walk_session_roots` root until then.
pub(in crate::jitcode_dispatch) fn refresh_helper_level<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    level: &mut HelperLevel,
) {
    for parent in &mut level.parents {
        refresh_paused_parent_concretes(ctx, parent);
    }
    if let HelperCallEntry::Frame(entry) = &mut level.call_entry {
        refresh_paused_parent_concretes(ctx, entry);
    }
}

/// Forwarded addresses only: `walk_session_roots` already traces a
/// pending level, and `push_frame` has no `WalkContext`.
pub(in crate::jitcode_dispatch) fn refresh_helper_level_blackhole(level: &mut HelperLevel) {
    for parent in &mut level.parents {
        refresh_paused_parent_blackhole(parent);
    }
    if let HelperCallEntry::Frame(entry) = &mut level.call_entry {
        refresh_paused_parent_blackhole(entry);
    }
}

fn capture_inline_parent_blackhole<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    jitcode_index: u32,
    call_jit_pc: usize,
) -> Option<std::rc::Rc<InlineParentBlackhole>> {
    let pjc = crate::state::pyjitcode_for_jitcode_index(jitcode_index as i32)?;
    let call = decode_op_at(&pjc.jitcode.code, call_jit_pc)?;
    let result_bank = call.result_argcode();
    let result_color = (result_bank != 'v')
        .then(|| pjc.jitcode.code.get(call.next_pc.checked_sub(1)?).copied())
        .flatten()
        .map(usize::from);
    capture_inline_parent_blackhole_with_pjc(
        ctx,
        jitcode_index,
        call_jit_pc,
        &pjc,
        call.next_pc,
        result_bank,
        result_color,
    )
}

fn capture_inline_parent_blackhole_with_pjc<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    jitcode_index: u32,
    call_jit_pc: usize,
    pjc: &crate::pyjitcode::PyJitCode,
    call_next_pc: usize,
    result_bank: char,
    result_color: Option<usize>,
) -> Option<std::rc::Rc<InlineParentBlackhole>> {
    let owned_live;
    let live: &crate::state::FrameLivenessRegIndices = if let Some(cached) = pjc
        .op_marker_facts_at(call_next_pc)
        .and_then(|m| m.liveness_reg_indices.get())
    {
        cached.as_ref()
    } else {
        owned_live = crate::state::frame_liveness_reg_indices_cached(
            jitcode_index as i32,
            i32::try_from(call_next_pc).ok()?,
        );
        owned_live.as_ref()
    };
    // `_copy_data_from_miframe` (`blackhole.py`) copies the WHOLE
    // bank — `range(num_regs_i/r/f())` — filtering only on "the MIFrame has a
    // box here", never on liveness.  Each bank below therefore runs twice: the
    // liveness pass, and then a sweep that seeds every remaining color the walk
    // happens to have a concrete for.
    //
    // The liveness pass DEMANDS a concrete for every color live at `resume_pc`
    // that HAS a box, and refuses the whole image when it cannot produce one.
    // Upstream's bank is allocated to `num_regs_*()` and its only skip is a
    // `None` / `MissingValue` box, so a color whose box is genuinely absent is
    // the one case that may go unset here too: a `-live-` set is the union over
    // the paths INTO its coordinate and this walk took one of them.  Everything
    // else — a color past the end of the walk's shorter bank, or a real box
    // whose concrete is the untracked sentinel or the wrong type — is a bank
    // this walk cannot answer for, and the sweep below re-tests the same
    // condition, so skipping would leave a live color unset and hand the
    // interpreter a NULL in a live slot.
    //
    // Seeding only the live subset is unsound the moment the drive leaves the
    // straight line: the blackhole runs on to a `jit_merge_point` whose own
    // live set is generally LARGER (a loop-carried value defined in the
    // prologue and not rewritten in the body is dead at a mid-body pc but live
    // at the header).  Those colors read back NULL, and a NULL in a live
    // operand-stack slot faults the interpreter.  The innermost frame already
    // gets this treatment; a caller frame is no different.
    //
    // The sweep cannot introduce a stale value: a color the drive rewrites is
    // overwritten before any read, and one it does not rewrite still holds what
    // the walk observed here, which is what a merge reached without an
    // intervening definition expects.  Colors with no concrete stay unset,
    // exactly as an absent upstream box does.  Nor can a swept color turn a
    // usable image into a declined one: `num_regs_*()` is upstream's own bound
    // and never exceeds the `num_regs_and_consts_*()` bank the replay indexes,
    // so the replay's out-of-range refusal stays out of reach.
    // How many colors each sweep adds beyond the live set is the one number
    // that says whether the caller banks were actually sparse here.  Report-only,
    // gated on `fbw_debug_abort_enabled` like the rest of the walk's build
    // reporting, so a build without the flag pays three counter bumps and one
    // predictable branch.
    //
    // A missing live table is an empty live pass, not a declined capture:
    // the sweep still fills remaining concretes.
    let mut swept = [0usize; 3];
    let paused = paused_python_live(ctx);
    let paused_regs_i = paused.as_ref().map(|live| live.registers_i.clone());
    let paused_regs_r = paused.as_ref().map(|live| live.registers_r.clone());
    let paused_regs_f = paused.as_ref().map(|live| live.registers_f.clone());
    let paused_state_borrow = paused.as_ref().map(|live| live.frame_state().borrow());
    let ctx_state_borrow = if paused_state_borrow.is_none() {
        Some(ctx.frame_state.borrow())
    } else {
        None
    };
    let concrete_r_slice: &[ConcreteValue] = match (&paused_state_borrow, &ctx_state_borrow) {
        (Some(s), _) => &s.concrete_registers_r,
        (_, Some(s)) => &s.concrete_registers_r,
        _ => &[],
    };
    let registers_i = paused_regs_i.as_ref().unwrap_or(ctx.registers_i);
    let registers_r = paused_regs_r.as_ref().unwrap_or(ctx.registers_r);
    let registers_f = paused_regs_f.as_ref().unwrap_or(ctx.registers_f);
    let mut int_values = Vec::with_capacity(pjc.jitcode.num_regs_i());
    let mut int_seeded: smallvec::SmallVec<[bool; 64]> =
        smallvec::smallvec![false; pjc.jitcode.num_regs_i()];
    for &color in &live.int {
        let color = color as usize;
        if result_bank == 'i' && result_color == Some(color) {
            continue;
        }
        let got = if paused_regs_i.is_some() {
            registers_i
                .get(color)
                .and_then(|op| match ctx.trace_ctx.concrete_of_opref(op) {
                    Some(majit_ir::Value::Int(value)) => Some(ConcreteValue::Int(value)),
                    _ => None,
                })
        } else {
            ctx.concrete_registers_i.get(color).copied()
        };
        let value = match got {
            Some(ConcreteValue::Int(value)) => value,
            // No box at this color: `_copy_data_from_miframe` leaves the
            // register unset rather than refusing the image.
            _ if registers_i.get(color) == Some(OpRef::NONE) => continue,
            // A real box (or a color past the walk's shorter bank) the shadow
            // cannot answer for.  The sweep re-tests the same condition, so
            // skipping would leave this live color NULL.
            _ => {
                report_caller_image_decline(
                    jitcode_index,
                    call_jit_pc,
                    'i',
                    color,
                    if paused_regs_i.is_some() {
                        registers_i.len()
                    } else {
                        ctx.concrete_registers_i.len()
                    },
                    got,
                );
                return None;
            }
        };
        int_values.push((color, value));
        if let Some(seeded) = int_seeded.get_mut(color) {
            *seeded = true;
        }
    }
    for color in 0..pjc.jitcode.num_regs_i() {
        if int_seeded[color] || (result_bank == 'i' && result_color == Some(color)) {
            continue;
        }
        let concrete = if paused_regs_i.is_some() {
            registers_i
                .get(color)
                .and_then(|op| match ctx.trace_ctx.concrete_of_opref(op) {
                    Some(majit_ir::Value::Int(value)) => Some(ConcreteValue::Int(value)),
                    _ => None,
                })
        } else {
            ctx.concrete_registers_i.get(color).copied()
        };
        if let Some(ConcreteValue::Int(value)) = concrete {
            int_values.push((color, value));
            swept[0] += 1;
        }
    }

    let mut ref_values = Vec::with_capacity(pjc.jitcode.num_regs_r());
    let mut ref_seeded: smallvec::SmallVec<[bool; 64]> =
        smallvec::smallvec![false; pjc.jitcode.num_regs_r()];
    for &color in &live.ref_ {
        let color = color as usize;
        if result_bank == 'r' && result_color == Some(color) {
            continue;
        }
        // `concrete_registers_r` is the color-indexed shadow of `registers_r`:
        // it is allocated to `num_regs_r + constants_r.len()` and every walker
        // handler writes `concrete_registers_r[dst]` in lock-step with
        // `registers_r[dst]`.  `semantic_ref_slot_for_reg_color` maps a color
        // to a `locals_cells_stack_w` slot, which is what
        // `restore_guard_failure_values` needs to call `set_local_at` /
        // `set_stack_at` on a concrete PyFrame — a different index space.
        // Reading the shadow through it stamped whatever register happened to
        // live at the slot's number.
        let got = concrete_r_slice.get(color).copied();
        let ref_shadow_len = concrete_r_slice.len();
        let value = match got {
            Some(ConcreteValue::Ref(value)) => value,
            // The shadow holds `ConcreteValue::Null`, the walker's UNTRACKED
            // sentinel rather than a proven Python null: `write_ref_reg` stamps
            // it for every op whose result the walk records without observing
            // (field reads, residual calls).  The innermost-frame fill
            // (`residual_call.rs`, `build_single_frame_miframe`'s `live.ref_`
            // loop) meets the same two situations and answers them without
            // refusing the image; this site is the one copy that never received
            // those answers.
            _ => {
                let opref = registers_r.get(color);
                match opref {
                    // No box at this color at all.  A `-live-` set is the union
                    // over the paths INTO its coordinate and the walk took one
                    // of them, so the color can be live at the coordinate and
                    // undefined on the path actually walked.  Leave it unset,
                    // exactly as `_copy_data_from_miframe`
                    // (`blackhole.py`) leaves a `None` box unset —
                    // refusing here discards the whole image over a register
                    // nothing on this path will read.
                    Some(o) if o.is_none() => continue,
                    // The shadow never held this color's concrete, but the
                    // recorded producer still can: `recover_ref_value` walks a
                    // `GetfieldGcR` chain back to a value the walk did observe
                    // and rereads the field.
                    Some(o) => match ctx.trace_ctx.recover_ref_value(o, 8) {
                        Some(majit_ir::Value::Ref(gc)) => gc.0 as pyre_object::PyObjectRef,
                        _ => {
                            // A real box whose concrete cannot be recovered
                            // is not an absent `None`.  `_copy_data_from_miframe`
                            // skips only missing boxes; `build_single_frame_miframe`
                            // declines this same unrecoverable live color.
                            drop(ctx_state_borrow);
                            report_caller_image_decline(
                                jitcode_index,
                                call_jit_pc,
                                'r',
                                color,
                                ref_shadow_len,
                                got,
                            );
                            report_caller_image_ref_box(ctx, color);
                            return None;
                        }
                    },
                    None => {
                        // Color past the walk's `registers_r` bank, which
                        // upstream's always-allocated `num_regs_r()` bank has
                        // no counterpart for.  That is a bank this walk cannot
                        // answer for, not an absent box, so refuse.
                        drop(ctx_state_borrow);
                        report_caller_image_decline(
                            jitcode_index,
                            call_jit_pc,
                            'r',
                            color,
                            ref_shadow_len,
                            got,
                        );
                        report_caller_image_ref_box(ctx, color);
                        return None;
                    }
                }
            }
        };
        ref_values.push((color, value));
        if let Some(seeded) = ref_seeded.get_mut(color) {
            *seeded = true;
        }
    }
    for color in 0..pjc.jitcode.num_regs_r() {
        if ref_seeded[color] || (result_bank == 'r' && result_color == Some(color)) {
            continue;
        }
        // `ConcreteValue::Null` is the walker's "unknown" sentinel rather than a
        // proven Python null, so it seeds nothing.
        let concrete = concrete_r_slice.get(color).copied();
        if let Some(ConcreteValue::Ref(value)) = concrete {
            ref_values.push((color, value));
            swept[1] += 1;
        }
    }

    let mut float_values = Vec::with_capacity(pjc.jitcode.num_regs_f());
    let mut float_seeded: smallvec::SmallVec<[bool; 32]> =
        smallvec::smallvec![false; pjc.jitcode.num_regs_f()];
    for &color in &live.float {
        let color = color as usize;
        if result_bank == 'f' && result_color == Some(color) {
            continue;
        }
        let got = registers_f.get(color);
        let opref = match got {
            // `_copy_data_from_miframe` skips a missing float box.
            Some(opref) if opref == OpRef::NONE => continue,
            Some(opref) => opref,
            // Color past the walk's `registers_f` bank: the same refusal as
            // the two banks above.
            None => {
                report_caller_image_decline(
                    jitcode_index,
                    call_jit_pc,
                    'f',
                    color,
                    registers_f.len(),
                    got,
                );
                return None;
            }
        };
        float_values.push((color, opref));
        if let Some(seeded) = float_seeded.get_mut(color) {
            *seeded = true;
        }
    }
    // Floats keep their OpRefs and resolve at force time, and the consumer
    // DECLINES the whole image on one that is not a stamped Float — so unlike
    // the two concrete banks, the sweep resolves here and carries only the
    // colors that already have a Float.  A swept color is opportunistic; it
    // must not be able to turn a usable image into a declined one.
    for color in 0..pjc.jitcode.num_regs_f() {
        if float_seeded[color] || (result_bank == 'f' && result_color == Some(color)) {
            continue;
        }
        let Some(opref) = registers_f.get(color) else {
            continue;
        };
        if opref == OpRef::NONE {
            continue;
        }
        if matches!(
            ctx.trace_ctx.concrete_of_opref(opref),
            Some(majit_ir::Value::Float(_))
        ) {
            float_values.push((color, opref));
            swept[2] += 1;
        }
    }

    if fbw_debug_abort_enabled() {
        eprintln!(
            "[fbw-blackhole] caller image jitcode_index={jitcode_index} \
             resume_pc={call_next_pc} banks={}/{}/{} swept={}/{}/{}",
            int_values.len(),
            ref_values.len(),
            float_values.len(),
            swept[0],
            swept[1],
            swept[2],
        );
    }

    Some(std::rc::Rc::new(InlineParentBlackhole {
        resume_pc: call_next_pc,
        int_values,
        ref_values: frame_ref_cells(ref_values),
        float_values,
    }))
}

/// Return the exact JitCode coordinate at which a paused caller continues
/// after an inlined residual call.
///
/// RPython's `MIFrame.pc` remains immediately after the call instruction
/// while the callee runs.  Preserve that shape here: blackhole return setup
/// walks backward from this coordinate to recover the call's destination
/// register.  Advancing to a later semantic-fallthrough marker skips the
/// intervening `live` / virtualizable synchronization instructions and makes
/// that backward walk read an unrelated operand byte.
pub(crate) fn inline_call_return_marker(
    pjc: &crate::pyjitcode::PyJitCode,
    call_jit_pc: usize,
) -> Option<usize> {
    let marker =
        crate::jitcode_runtime::decode_op_at(pjc.jitcode.code.as_slice(), call_jit_pc)?.next_pc;
    pjc.jitcode
        .can_decode_live_vars(marker, crate::state::op_live())
        .then_some(marker)
}

/// `get_list_of_active_boxes(in_a_call=True)` (`pyjitpl.py`): the call's
/// result register `self.bytecode[self.pc - 1]` is not defined yet, so it
/// reads as `CONST_FALSE` / `CONST_NULL` / `CONST_FZERO` in its
/// `_result_argcode` bank. `banks` is `[int, ref, float]`. Returns the box
/// the walk keeps there, for [`restore_in_a_call_result`].
pub(crate) fn clear_in_a_call_result(
    trace_ctx: &mut TraceCtx,
    banks: [&RegisterBank; 3],
    result_register: Option<(char, usize)>,
) -> Option<(usize, usize, OpRef)> {
    let (bank, color) = result_register?;
    let (index, cleared) = match bank {
        'i' => {
            let cleared = trace_ctx.const_int(0);
            super::assert_int_bank_box(cleared, "in_a_call");
            (0, cleared)
        }
        'r' => {
            let cleared = trace_ctx.const_ref(pyre_object::PY_NULL as i64);
            super::assert_ref_bank_box(cleared, "in_a_call");
            (1, cleared)
        }
        'f' => (2, trace_ctx.const_float(0)),
        _ => return None,
    };
    let saved = banks[index].get(color)?;
    banks[index].set(color, cleared);
    Some((index, color, saved))
}

/// Put back the box [`clear_in_a_call_result`] displaced: the walk, unlike
/// the paused `MIFrame`, keeps reading the caller's registers.
pub(crate) fn restore_in_a_call_result(
    banks: [&RegisterBank; 3],
    saved: Option<(usize, usize, OpRef)>,
) {
    if let Some((index, color, saved)) = saved {
        match index {
            0 => super::assert_int_bank_box(saved, "in_a_call"),
            1 => super::assert_ref_bank_box(saved, "in_a_call"),
            _ => {}
        }
        banks[index].set(color, saved);
    }
}

pub(crate) fn compute_inline_caller_frame<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_jit_pc: usize,
) -> Result<InlineParentFrame, InlineCallerFrameDecline> {
    // #68 nested multiframe: when an inlined callee is already active
    // (the framestack has a top level), the immediate caller of THIS
    // call is that intermediate callee (a sym-less sub-jitcode), not the
    // top-level `fbw_mode.snapshot_sym`.  Compute its paused frame from that
    // jitcode (index / liveness / resume tables via its `PyJitCode`), reading the
    // boxes from the caller's live register banks (`ctx.registers_*`, which ARE
    // the intermediate callee's banks here) via the sym-less
    // `collect_callee_active_boxes`.  The stack is empty for a top-level
    // caller, falling through to the `fbw_mode.snapshot_sym` path below.
    // Helper levels (`w_code == 0`) sit on `framestack` for capture
    // (`enter_helper_level`). They are not Python `MIFrame`s:
    // `ensure_jitcode_index` on that null code is `Unavail::Nested/NoJitcodeIndex`.
    // Walk past them (`last_python_inline`) so a nested `__index__` inside
    // `binary_slice_values_inner` pauses the BINARY_SLICE CALL
    // (`descroperation.py get_and_call_function` / `pyjitpl.py capture_resumedata`).
    let caller_code = ctx
        .session
        .borrow()
        .last_python_inline()
        .map(|frame| frame.w_code);
    if let Some(caller_code) = caller_code {
        return compute_nested_inline_caller_frame(ctx, call_jit_pc, caller_code);
    }
    let caller_sym_ptr = ctx.fbw_mode.snapshot_sym;
    if caller_sym_ptr.is_null() {
        return Err(unavail("Unavail::Top/NoSym"));
    }
    // SAFETY: set for the lifetime of the top-level `dispatch_via_miframe`;
    // read-only access to immutable layout fields.
    let caller_sym = unsafe { &*caller_sym_ptr };
    if caller_sym.jitcode().is_null() {
        return Err(unavail("Unavail::Top/NoJitCode"));
    }
    let jc = unsafe { &*caller_sym.jitcode() };
    if jc.payload.code_ptr.is_null() || !jc.payload.is_populated() {
        return Err(unavail("Unavail::Top/NotPopulated"));
    }
    let jitcode_index = jc.index as u32;
    let code_ptr = jc.payload.code_ptr;
    let compute_facts = || -> Option<crate::pyjitcode::InlineCallerCallFacts> {
        let call =
            crate::jitcode_runtime::decode_op_at(jc.payload.jitcode.code.as_slice(), call_jit_pc)?;
        let call_is_void = call.result_argcode() == 'v';
        let call_py =
            crate::py_coord::containing_py_pc_for_jitcode_pc(&jc.payload.metadata, call_jit_pc)
                as usize;
        let code = unsafe { &*code_ptr };
        if pcmap_afterresidual_audit_enabled() {
            let legacy = crate::pyjitpl::semantic_fallthrough_pc(code, call_py) as u32;
            if let Some(ft) = jc
                .payload
                .after_residual_fallthrough_py_pc_for_jitcode_pc(call_jit_pc)
            {
                assert_eq!(
                    ft, legacy,
                    "PYRE_PCMAP_AFTERRESIDUAL_AUDIT: inline-caller fallthrough-py twin diverged at jit_pc {call_jit_pc}"
                );
            }
        }
        let fallthrough_py_pc =
            crate::pyjitpl::resume_py_pc_after_python_call(code, call_py) as u32;
        let resume_marker_jit_pc = helper_parent_call_live(&jc.payload, call_jit_pc);
        let depth_trivia = resume_marker_jit_pc.and_then(|marker| {
            jc.payload
                .depth_trivia_for_jitcode_pc(marker)
                .map(|depth| depth as usize)
        });
        let call_result_register = resume_marker_jit_pc
            .map_or(super::CallResultRegister::Unknown, |marker| {
                super::call_result_register_in(&jc.payload.jitcode.code, marker)
            });
        Some(crate::pyjitcode::InlineCallerCallFacts {
            call_is_void,
            call_next_pc: call.next_pc,
            call_py: call_py as u32,
            fallthrough_py_pc,
            resume_marker_jit_pc,
            depth_trivia,
            call_result_register,
        })
    };
    let facts = if let Some(slot) = jc.payload.op_marker_facts_at(call_jit_pc) {
        *slot.inline_caller_call_facts.get_or_init(compute_facts)
    } else {
        compute_facts()
    };
    let (
        fallthrough_py_pc,
        resume_marker_jit_pc,
        call_is_void,
        call_next_pc_opt,
        call_py_opt,
        call_result_register,
        depth_read,
    ) = match facts {
        Some(f) => (
            f.fallthrough_py_pc,
            f.resume_marker_jit_pc,
            f.call_is_void,
            Some(f.call_next_pc),
            Some(f.call_py),
            f.call_result_register,
            match f.resume_marker_jit_pc {
                Some(_) => f.depth_trivia,
                None => {
                    let raw = || {
                        crate::liveness::liveness_for(code_ptr)
                            .depth_at_py_pc()
                            .get(f.fallthrough_py_pc as usize)
                            .map(|&depth| depth as usize)
                    };
                    if jc.payload.depth_after_residual_populated() {
                        let depth = jc
                            .payload
                            .depth_after_residual_for_jitcode_pc(call_jit_pc)
                            .map(|depth| depth as usize);
                        if pcmap_afterresidual_audit_enabled() {
                            assert_eq!(
                                depth.unwrap_or(0),
                                raw().unwrap_or(0),
                                "PYRE_PCMAP_AFTERRESIDUAL_AUDIT: inline-caller after-residual depth twin diverged at jit_pc {call_jit_pc} (py {})",
                                f.fallthrough_py_pc
                            );
                        }
                        depth
                    } else {
                        raw()
                    }
                }
            },
        ),
        None => {
            let call_py =
                crate::py_coord::containing_py_pc_for_jitcode_pc(&jc.payload.metadata, call_jit_pc)
                    as usize;
            let code = unsafe { &*code_ptr };
            let fallthrough = crate::pyjitpl::resume_py_pc_after_python_call(code, call_py) as u32;
            let marker = helper_parent_call_live(&jc.payload, call_jit_pc);
            let depth = match marker {
                Some(m) => jc
                    .payload
                    .depth_trivia_for_jitcode_pc(m)
                    .map(|depth| depth as usize),
                None => {
                    let raw = || {
                        crate::liveness::liveness_for(code_ptr)
                            .depth_at_py_pc()
                            .get(fallthrough as usize)
                            .map(|&depth| depth as usize)
                    };
                    if jc.payload.depth_after_residual_populated() {
                        jc.payload
                            .depth_after_residual_for_jitcode_pc(call_jit_pc)
                            .map(|depth| depth as usize)
                    } else {
                        raw()
                    }
                }
            };
            (
                fallthrough,
                marker,
                false,
                None,
                Some(call_py as u32),
                super::CallResultRegister::Unknown,
                depth,
            )
        }
    };
    let _ = fallthrough_py_pc;
    let depth = depth_read.unwrap_or(0);
    // A source with no entry for this coordinate defaults to zero, and that
    // default is the only zero this cannot trust. A source that ANSWERS zero
    // states an empty operand stack, which is what a call leaving no result
    // behind resumes with — `STORE_ATTR`'s setter body is that shape, popping
    // both operands and pushing nothing. Keep declining the defaulted zero.
    if depth == 0 && !call_is_void && depth_read.is_none() {
        return Err(unavail("Unavail::Top/DepthZero"));
    }
    // The JitCode banks already hold every live box
    // (`get_list_of_active_boxes(in_a_call=True)`); a missing Python
    // operand shape is not a missing live value, so the paused caller is
    // built from those banks at its post-call pc with no overrides.
    let call_stack_overrides =
        collect_call_stack_overrides(caller_sym, ctx, call_jit_pc).unwrap_or_default();
    let result_register = super::residual_call::parent_call_result_color(
        unsafe { &(*caller_sym.jitcode()).payload },
        call_jit_pc,
    );
    let paused = paused_python_live(ctx);
    let paused_regs_r = paused.as_ref().map(|live| live.registers_r.clone());
    let paused_regs_i = paused.as_ref().map(|live| live.registers_i.clone());
    let paused_regs_f = paused.as_ref().map(|live| live.registers_f.clone());
    let registers_r = paused_regs_r.as_ref().unwrap_or(ctx.registers_r);
    let registers_i = paused_regs_i.as_ref().unwrap_or(ctx.registers_i);
    let registers_f = paused_regs_f.as_ref().unwrap_or(ctx.registers_f);
    let caller_state = paused.as_ref().map(|live| live.frame_state().clone());
    let banks = [registers_i, registers_r, registers_f];
    let saved = clear_in_a_call_result(ctx.trace_ctx, banks, result_register);
    // Keep the caller at the immediate post-call `-live-`, matching the
    // paused `MIFrame.pc` used by RPython and the blackhole return ABI.
    let caller_liveness_word = match resume_marker_jit_pc {
        Some(m) => m as i32,
        None => majit_ir::resumedata::NO_JITCODE_PC,
    };
    let boxes = collect_outer_active_boxes(
        caller_sym,
        ctx.trace_ctx,
        registers_i,
        registers_r,
        registers_f,
        jitcode_index,
        caller_liveness_word,
        caller_liveness_word,
        OuterActiveBoxesEntryTwin::Trivia,
    );
    restore_in_a_call_result(banks, saved);
    let blackhole = if let Some(call_next_pc) = call_next_pc_opt {
        let (res_bank, res_color) = match result_register {
            Some((b, c)) => (b, Some(c)),
            None => ('v', None),
        };
        capture_inline_parent_blackhole_with_pjc(
            ctx,
            jitcode_index,
            call_jit_pc,
            &jc.payload,
            call_next_pc,
            res_bank,
            res_color,
        )
    } else {
        capture_inline_parent_blackhole(ctx, jitcode_index, call_jit_pc)
    };
    let result_slot = match resume_marker_jit_pc {
        Some(marker) => {
            if let Some(live) = jc
                .payload
                .op_marker_facts_at(marker)
                .and_then(|m| m.liveness_reg_indices.get())
            {
                match call_result_register {
                    super::CallResultRegister::Void => CallResultSlot::Dead,
                    super::CallResultRegister::Unknown => CallResultSlot::Unknown,
                    super::CallResultRegister::Reg(bank, color) => {
                        if boxes.len() != live.int.len() + live.ref_.len() + live.float.len() {
                            CallResultSlot::Unknown
                        } else {
                            let (offset, colors) = match bank {
                                'i' => (0, &live.int),
                                'r' => (live.int.len(), &live.ref_),
                                'f' => (live.int.len() + live.ref_.len(), &live.float),
                                _ => (0, &live.int),
                            };
                            if matches!(bank, 'i' | 'r' | 'f') {
                                match colors.iter().position(|&c| c as usize == color) {
                                    Some(pos) => CallResultSlot::At(offset + pos),
                                    None => CallResultSlot::Dead,
                                }
                            } else {
                                CallResultSlot::Unknown
                            }
                        }
                    }
                }
            } else {
                CallResultSlot::Unknown
            }
        }
        None => CallResultSlot::Unknown,
    };
    let mut frame = InlineParentFrame::from(InlineParentFrameData {
        jitcode_index,
        call_jitcode_pc: Some(call_jit_pc),
        helper_entry_call_pc: None,
        resume_pc: resume_marker_jit_pc,
        call_stack_overrides: frame_ref_cells(call_stack_overrides),
        blackhole,
        resume_coord: ParentResumeCoord::CallFallthrough(call_jit_pc),
        resume_marker_jit_pc,
        boxes,
        registers_r: None,
        registers_i: None,
        registers_f: None,
        frame_state: None,
        caller_py_pc: call_py_opt,
        result_slot,
    })
    .attach_live_caller(
        registers_r,
        registers_i,
        registers_f,
        caller_state.as_ref().unwrap_or(&ctx.frame_state),
    );
    if frame.caller_py_pc.is_none() {
        frame = frame.with_caller_py_pc(jitcode_index, call_jit_pc);
    }
    Ok(frame)
}

/// Paused-caller-frame computation for a NESTED multiframe inline (#68): the
/// immediate caller is an intermediate inlined callee (`caller_code`), a
/// sym-less sub-jitcode whose live boxes are in `ctx.registers_*` (this `ctx`
/// IS that callee's sub-walk).  Mirror of the top-level
/// [`compute_inline_caller_frame`] body but keyed on `caller_code`'s own
/// `PyJitCode` instead of `fbw_mode.snapshot_sym`, and reading boxes via the
/// sym-less [`collect_callee_active_boxes`] (no portal-vable shadow to fold).
pub(crate) fn compute_nested_inline_caller_frame<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_jit_pc: usize,
    caller_code: usize,
) -> Result<InlineParentFrame, InlineCallerFrameDecline> {
    let jitcode_index = crate::state::ensure_jitcode_index(caller_code as *const ())
        .ok_or_else(|| unavail("Unavail::Nested/NoJitcodeIndex"))? as u32;
    let pjc = crate::state::pyjitcode_for_jitcode_index(jitcode_index as i32)
        .ok_or_else(|| unavail("Unavail::Nested/NoPjc"))?;
    if !pjc.is_populated() || pjc.code_ptr.is_null() {
        return Err(unavail("Unavail::Nested/NotPopulated"));
    }
    let resume_marker_jit_pc = helper_parent_call_live(&pjc, call_jit_pc);
    let call_is_void =
        crate::jitcode_runtime::decode_op_at(pjc.jitcode.code.as_slice(), call_jit_pc)
            .is_some_and(|op| op.result_argcode() == 'v');
    let fallthrough_py_after_call = || unsafe {
        let call_py =
            crate::py_coord::containing_py_pc_for_jitcode_pc(&pjc.metadata, call_jit_pc) as usize;
        let code = &*pjc.code_ptr;
        crate::pyjitpl::resume_py_pc_after_python_call(code, call_py) as u32
    };
    // The call result is the top operand-stack slot only when it remains live
    // at the return point; a call whose value is immediately discarded can
    // resume with depth zero.
    //
    // `None` is "this source has no entry for the coordinate", which is not
    // the same statement as a source answering zero — see the decline below.
    let depth_read: Option<usize> = match resume_marker_jit_pc {
        Some(marker) => pjc
            .depth_trivia_for_jitcode_pc(marker)
            .map(|depth| depth as usize),
        None => {
            let raw = || {
                let fallthrough_py_pc = fallthrough_py_after_call();
                crate::liveness::liveness_for(pjc.code_ptr)
                    .depth_at_py_pc()
                    .get(fallthrough_py_pc as usize)
                    .map(|&depth| depth as usize)
            };
            if pjc.depth_after_residual_populated() {
                let depth = pjc
                    .depth_after_residual_for_jitcode_pc(call_jit_pc)
                    .map(|depth| depth as usize);
                if pcmap_afterresidual_audit_enabled() {
                    assert_eq!(
                        depth.unwrap_or(0),
                        raw().unwrap_or(0),
                        "PYRE_PCMAP_AFTERRESIDUAL_AUDIT: nested inline-caller after-residual depth twin diverged at jit_pc {call_jit_pc}"
                    );
                }
                depth
            } else {
                raw()
            }
        }
    };
    let depth = depth_read.unwrap_or(0);
    // Only the defaulted zero is untrusted; a source answering zero states an
    // empty operand stack — see the top-level sibling.
    if depth == 0 && !call_is_void && depth_read.is_none() {
        return Err(unavail("Unavail::Nested/DepthZero"));
    }
    let result_register = super::residual_call::parent_call_result_color(&pjc, call_jit_pc);
    // A transparent helper's `ctx.registers_*` are the helper jitcode.
    // The paused Python `MIFrame` (`bind_paused_caller_regs`) is the
    // caller `compute_inline_caller_frame` must snapshot
    // (`pyjitpl.py` keeps that frame while the looked-inside body runs).
    let paused = paused_python_live(ctx);
    let paused_regs_r = paused.as_ref().map(|live| live.registers_r.clone());
    let paused_regs_i = paused.as_ref().map(|live| live.registers_i.clone());
    let paused_regs_f = paused.as_ref().map(|live| live.registers_f.clone());
    let registers_r = paused_regs_r.as_ref().unwrap_or(ctx.registers_r);
    let registers_i = paused_regs_i.as_ref().unwrap_or(ctx.registers_i);
    let registers_f = paused_regs_f.as_ref().unwrap_or(ctx.registers_f);
    let caller_state = paused.as_ref().map(|live| live.frame_state().clone());
    let banks = [registers_i, registers_r, registers_f];
    let saved = clear_in_a_call_result(ctx.trace_ctx, banks, result_register);
    // Keep the caller at the immediate post-call `-live-`, matching the
    // paused `MIFrame.pc` used by RPython and the blackhole return ABI.
    // Without a marker there is no coordinate to encode against, so the
    // sentinel declines the caller frame.
    let caller_liveness_word = match resume_marker_jit_pc {
        Some(m) => m as i32,
        None => majit_ir::resumedata::NO_JITCODE_PC,
    };
    // A loop-header `-live-` can name colors the sub-walk never wrote
    // (`OpRef::NONE`). Recover them from this frame's slot shadow so
    // `collect_callee_active_boxes` does not abort. Skip the pending call
    // result: `get_list_of_active_boxes` (`pyjitpl.py`) clears that color
    // while the call is in flight. Snapshot-local only: do not write the
    // recovered colours into the live banks (`generate_guard(resumepc=orgpc)`
    // later reads those banks at the jump's own `-live-`).
    let skip_result = result_register.and_then(|(bank, color)| (bank == 'r').then_some(color));
    let recovered_regs_r = recover_callee_none_ref_colors(
        ctx,
        &registers_r.to_vec(),
        &pjc,
        jitcode_index as i32,
        caller_liveness_word,
        skip_result,
    );
    let boxes = collect_callee_active_boxes(
        registers_i,
        recovered_regs_r.as_slice(),
        registers_f,
        jitcode_index,
        call_jit_pc,
        caller_liveness_word,
    );
    restore_in_a_call_result(banks, saved);
    let boxes = match boxes {
        Ok(b) => b,
        Err(_) => return Err(unavail("Unavail::Nested/BoxesErr")),
    };
    // #343 depth-2 operand flush.  `emit_new_pyframe_inline_with_params` seeds
    // this inlined-callee frame's `locals_cells_stack_w` virtual array with LOCALS
    // only; its live operand-stack slots live in the register file and are never
    // written back into the frame array.  When a guard fires inside a NESTED
    // inline (this frame is the paused MIDDLE caller), the multi-frame snapshot
    // captures this frame virtual and numbers its array — an unwritten operand
    // slot numbers to `NULLREF`, which `reconstruct_inline_recipe`
    // (state.rs, semantic-slot-ordered `arr[k]` read) decodes to a
    // concrete-NULL Ref box.  The reconstructed middle would then consume that
    // hole at its next residual.  Materialize the live
    // operand boxes into the frame array now — at the point we pause this frame to
    // enter the nested inline — mirroring the locals seed at `helpers.rs`
    // (`virtualizable.py` write_boxes writes the frame's field boxes into
    // its array when it is forced).  Only NON-pending operand slots are written;
    // the top slot is the not-yet-produced nested-call result, delivered on resume
    // (`pending_result_abs_slot`), so the decoder skips it and so do we.  Emitting
    // here (before the nested callee's body walk) — not at capture — places the
    // stores ahead of every in-callee guard, so `_number_virtuals` reads the
    // populated array when it numbers those guards' resume data.
    // A void call leaves no pending result, so every operand slot is a
    // sibling (`get_list_of_active_boxes` clears only the `_result_argcode`
    // bank's register).
    let pending_result = pjc
        .metadata
        .inline_call_continuation(call_jit_pc)
        .map(|slot| slot.map(usize::from))
        .unwrap_or_else(|| {
            (!call_is_void && depth > 0).then(|| {
                let code = unsafe { &*pjc.code_ptr };
                code.varnames.len() + pyre_interpreter::pyframe::ncells(code) + depth - 1
            })
        });
    let result_slots = usize::from(pending_result.is_some());
    if resume_marker_jit_pc.is_some() {
        if caller_liveness_word != majit_ir::resumedata::NO_JITCODE_PC && depth > result_slots {
            let (frame_reg, _) = crate::state::portal_red_regs_at(jitcode_index as i32);
            let Some(frame_red) = (frame_reg != u16::MAX)
                .then(|| registers_r.get(frame_reg as usize))
                .flatten()
                .filter(|&r| r != OpRef::NONE)
            else {
                return Err(unavail("Unavail::Nested/NoFrameRed"));
            };
            // `gen_store_back_in_vable` reads the array with
            // `GETFIELD_GC_R`; the heapcache answers it when it can.
            {
                let locals_array =
                    crate::state::frame_locals_cells_stack_array(ctx.trace_ctx, frame_red);
                // The operand stack starts behind the cell and free variable
                // slots (`PyFrame._stack_start`), the same base
                // `reconstruct_inline_recipe` decodes the array with.
                let code = unsafe { &*pjc.code_ptr };
                let nlocals = code.varnames.len() + pyre_interpreter::pyframe::ncells(code);
                // `depth` is the operand-stack depth at the CALL return point;
                // a call with a result leaves it pending in the top slot.
                let pending_top_slot = pending_result;
                // No Python coordinate here. This slot used to carry
                // `resume_marker_jit_pc`, which `inline_call_return_marker`
                // mints as `decode_op_at(..).next_pc` — a JitCode byte offset,
                // not a Python PC. It gates the block above and nothing else.
                let maps = crate::state::bridge_semantic_maps_at_with_jitcode_pc(
                    jitcode_index as i32,
                    None,
                    caller_liveness_word,
                );
                let array_descr = crate::state::pyobject_gcarray_descr();
                // Heapcache array-element key = the virtualizable info's array
                // item descr, matching the seed store at `helpers.rs`.
                let item_descr_index = ctx
                    .trace_ctx
                    .virtualizable_info()
                    .map(|info| info.array_item_descr(0).index())
                    .unwrap_or_else(|| array_descr.index());
                // Live Ref colors at the CALL return coordinate, same enumeration
                // as `collect_callee_active_boxes`.
                let banks = crate::state::frame_liveness_reg_indices_cached(
                    jitcode_index as i32,
                    caller_liveness_word,
                );
                for &color in &banks.ref_ {
                    let Some(operand) = registers_r.get(color as usize) else {
                        continue;
                    };
                    if operand == OpRef::NONE {
                        continue;
                    }
                    // `gen_store_back_in_vable` stores every array position;
                    // a COPY shape maps one register to several of them.
                    for slot in crate::state::semantic_ref_slots_for_reg_color(
                        nlocals,
                        depth,
                        &maps.pcdep_entries,
                        color as usize,
                    ) {
                        // Locals are already seeded; the pending result slot is
                        // delivered on resume — only sibling operands need the flush.
                        if slot < nlocals || Some(slot) == pending_top_slot {
                            continue;
                        }
                        let idx = ctx.trace_ctx.const_int(slot as i64);
                        // pyjitpl.py `gen_store_back_in_vable`
                        // escape flush uses the standard recorded store path.
                        ctx.trace_ctx
                            .profiler()
                            .count_ops(OpCode::SetarrayitemGc, majit_metainterp::counters::OPS);
                        ctx.trace_ctx.profiler().count_ops(
                            OpCode::SetarrayitemGc,
                            majit_metainterp::counters::RECORDED_OPS,
                        );
                        ctx.trace_ctx.record_op_with_descr(
                            OpCode::SetarrayitemGc,
                            &[locals_array, idx, operand],
                            array_descr.clone(),
                        );
                        ctx.trace_ctx.heapcache_setarrayitem(
                            locals_array,
                            idx,
                            item_descr_index,
                            operand,
                        );
                    }
                }
            }
        }
    }
    Ok(InlineParentFrame::from(InlineParentFrameData {
        jitcode_index,
        call_jitcode_pc: Some(call_jit_pc),
        helper_entry_call_pc: None,
        resume_pc: resume_marker_jit_pc,
        call_stack_overrides: Vec::new(),
        blackhole: capture_inline_parent_blackhole(ctx, jitcode_index, call_jit_pc),
        resume_coord: ParentResumeCoord::CallFallthrough(call_jit_pc),
        resume_marker_jit_pc,
        boxes,
        registers_r: None,
        registers_i: None,
        registers_f: None,
        frame_state: None,
        caller_py_pc: None,
        result_slot: CallResultSlot::Unknown,
    })
    .attach_live_caller(
        registers_r,
        registers_i,
        registers_f,
        caller_state.as_ref().unwrap_or(&ctx.frame_state),
    )
    .with_caller_py_pc(jitcode_index, call_jit_pc))
}

/// Fill [`InlineParentFrame::result_slot`] from the post-call `-live-`
/// (`call_result_slot`, `blackhole.py` `_setup_return_value_*`).
#[inline]
fn with_call_result_slot(mut frame: InlineParentFrame) -> InlineParentFrame {
    if frame.result_slot == CallResultSlot::Unknown
        && let Some(pc) = frame.resume_marker_jit_pc
    {
        frame.result_slot = super::call_result_slot(frame.jitcode_index, pc, frame.boxes.len());
    }
    frame
}

/// `(post-call -live- pc, result register)` of the helper CALL at
/// `call_jit_pc`, cached on the op's marker facts.
fn helper_parent_call_info(
    pjc: &crate::pyjitcode::PyJitCode,
    call_jit_pc: usize,
) -> Option<(usize, Option<(char, usize)>, super::CallResultRegister)> {
    let compute = || {
        let marker = helper_parent_call_live(pjc, call_jit_pc)?;
        Some((
            marker,
            super::residual_call::parent_call_result_color(pjc, call_jit_pc),
            super::call_result_register_in(&pjc.jitcode.code, marker),
        ))
    };
    match pjc.op_marker_facts_at(call_jit_pc) {
        Some(facts) => *facts.helper_parent_call_info.get_or_init(compute),
        None => compute(),
    }
}

/// Pause a looked-inside helper at its CALL into a nested helper
/// from that helper's own register banks.
///
/// `capture_inline_parent_blackhole` would snapshot the Python banks
/// (`paused_python_live`); this caller is the helper's own jitcode, so the
/// live helper banks go on `attach_live_caller` and `blackhole` stays empty.
/// `build_parent_miframe` rebuilds that `MIFrame` from those banks.
pub(crate) fn paused_helper_caller_frame_from_banks(
    _trace_ctx: &mut TraceCtx,
    jitcode_index: usize,
    call_jit_pc: usize,
    registers_i: &RegisterBank,
    registers_r: &RegisterBank,
    registers_f: &RegisterBank,
    frame_state: &WalkFrameState,
) -> Result<InlineParentFrame, InlineCallerFrameDecline> {
    let resume_marker_jit_pc = crate::state::with_jitcode_payload_at(jitcode_index as i32, |pjc| {
        if pjc.jitcode.code.is_empty() {
            return Err(unavail("Unavail::PausedHelper/Empty"));
        }
        helper_parent_call_info(pjc, call_jit_pc)
            .map(|(marker, ..)| marker)
            .ok_or_else(|| unavail("Unavail::PausedHelper/NoMarker"))
    })
    .ok_or_else(|| unavail("Unavail::PausedHelper/NoPjc"))??;
    // `MIFrame.setup_call` retains the banks. Only
    // `get_list_of_active_boxes(in_a_call=True)` decodes liveness, when
    // `capture_resumedata` first needs this paused caller.
    Ok(InlineParentFrame::from(InlineParentFrameData {
        jitcode_index: jitcode_index as u32,
        call_jitcode_pc: Some(call_jit_pc),
        helper_entry_call_pc: None,
        resume_pc: Some(resume_marker_jit_pc),
        call_stack_overrides: Vec::new(),
        blackhole: None,
        resume_coord: ParentResumeCoord::CallFallthrough(call_jit_pc),
        resume_marker_jit_pc: Some(resume_marker_jit_pc),
        boxes: Vec::new(),
        registers_r: None,
        registers_i: None,
        registers_f: None,
        frame_state: None,
        caller_py_pc: None,
        result_slot: CallResultSlot::Unknown,
    })
    .attach_live_caller(registers_r, registers_i, registers_f, frame_state)
    .defer_boxes())
}

impl InlineParentFrame {
    fn materialize_boxes(&mut self) -> Result<(), DispatchError> {
        // This caller is resuming. `MIFrame.setup` gives its next pause a
        // fresh `parent_snapshot`, including when the call has no result.
        self.0.memo.invalidate();
        if self.0.deferred_boxes {
            let boxes = self.active_boxes()?.to_vec();
            self.boxes = boxes;
            if let Some(pc) = self.resume_marker_jit_pc {
                self.result_slot = call_result_slot(self.jitcode_index, pc, self.boxes.len());
            }
        }
        Ok(())
    }

    pub(super) fn paused_result_slot(&self) -> CallResultSlot {
        if !self.0.deferred_boxes {
            return self.result_slot;
        }
        match (self.resume_marker_jit_pc, self.active_boxes()) {
            (Some(pc), Ok(boxes)) => call_result_slot(self.jitcode_index, pc, boxes.len()),
            _ => CallResultSlot::Unknown,
        }
    }

    fn defer_boxes(mut self) -> Self {
        std::rc::Rc::get_mut(&mut self.0)
            .expect("new paused frame")
            .deferred_boxes = true;
        self
    }

    fn active_boxes(&self) -> Result<&[OpRef], DispatchError> {
        if !self.0.deferred_boxes {
            return Ok(&self.boxes);
        }
        self.0
            .captured_boxes
            .get_or_init(|| {
                struct InCall<'a> {
                    bank: &'a RegisterBank,
                    result: Option<usize>,
                    zero: OpRef,
                }
                impl super::register_bank::RegisterValues for InCall<'_> {
                    fn len(&self) -> usize {
                        self.bank.len()
                    }
                    fn get_box(&self, index: usize) -> Option<OpRef> {
                        if self.result == Some(index) && index < self.bank.len() {
                            Some(self.zero)
                        } else {
                            self.bank.get(index)
                        }
                    }
                }
                let pc = self
                    .call_jitcode_pc
                    .ok_or(DispatchError::callee_inline_unsupported(0))?;
                let fail = || DispatchError::GuardResumeCoordinateUnavailable { pc };
                let pjc = crate::state::pyjitcode_for_jitcode_index(self.jitcode_index as i32)
                    .ok_or_else(fail)?;
                let result = helper_parent_call_info(&pjc, pc).and_then(|(_, result, _)| result);
                let bank = |bank, kind, zero| InCall {
                    bank,
                    result: result.filter(|(k, _)| *k == kind).map(|(_, color)| color),
                    zero,
                };
                collect_callee_active_boxes(
                    &bank(
                        self.registers_i.as_ref().ok_or_else(fail)?,
                        'i',
                        OpRef::const_int(0),
                    ),
                    &bank(
                        self.registers_r.as_ref().ok_or_else(fail)?,
                        'r',
                        OpRef::const_ptr(majit_ir::GcRef::NULL),
                    ),
                    &bank(
                        self.registers_f.as_ref().ok_or_else(fail)?,
                        'f',
                        OpRef::const_float(0.0),
                    ),
                    self.jitcode_index,
                    pc,
                    self.resume_marker_jit_pc.ok_or_else(fail)? as i32,
                )
            })
            .as_ref()
            .map(|boxes| boxes.as_slice())
            .map_err(Clone::clone)
    }
}

impl majit_metainterp::recorder::SnapshotFrameSource for InlineParentFrame {
    type Error = DispatchError;
    fn snapshot_coordinate(&self) -> Result<(u32, u32), DispatchError> {
        self.0
            .coordinate
            .get_or_init(|| parent_resume_pc_word(self))
            .map(|pc| (self.jitcode_index, pc))
            .ok_or(DispatchError::GuardResumeCoordinateUnavailable {
                pc: self.resume_pc.unwrap_or(0),
            })
    }
    fn snapshot_boxes(&self) -> Result<&[OpRef], DispatchError> {
        let boxes = self.active_boxes()?;
        let pc = self.snapshot_coordinate()?.1;
        let expected = crate::state::frame_value_count_at(self.jitcode_index as i32, pc as i32);
        if boxes.len() == expected {
            return Ok(boxes);
        }
        if expected == 0 && crate::state::jitcode_is_transparent_helper(self.jitcode_index as i32) {
            return Ok(&[]);
        }
        Err(DispatchError::GuardResumeCoordinateUnavailable { pc: pc as usize })
    }
    fn parent_snapshot(&self) -> &majit_metainterp::recorder::ParentSnapshotMemo {
        &self.0.memo
    }
}

struct ActiveSnapshotFrame<'a> {
    coordinate: (u32, u32),
    boxes: &'a [OpRef],
    memo: majit_metainterp::recorder::ParentSnapshotMemo,
}

impl majit_metainterp::recorder::SnapshotFrameSource for ActiveSnapshotFrame<'_> {
    type Error = DispatchError;
    fn snapshot_coordinate(&self) -> Result<(u32, u32), DispatchError> {
        Ok(self.coordinate)
    }
    fn snapshot_boxes(&self) -> Result<&[OpRef], DispatchError> {
        Ok(self.boxes)
    }
    fn parent_snapshot(&self) -> &majit_metainterp::recorder::ParentSnapshotMemo {
        &self.memo
    }
}

/// Pause the enclosing numbered helper at the CALL entry of a nested
/// CalleePrologue / Converted helper.
///
/// `call_trace` / `gettrace` return void; numbering them as a dest-write
/// section would `_setup_return_value_*` that void into the CALL dest
/// (`HelperReturn::CalleePrologue`). A guard inside the prologue resumes
/// at this CALL and re-executes it (`HelperResume::CallEntry`). The marker
/// is the last `-live-` before the CALL, never the trailing after-call live
/// (`handle_residual_call` dest not yet written).
fn compute_paused_helper_call_entry_frame<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_jit_pc: usize,
    ret: HelperReturn,
) -> Result<InlineParentFrame, InlineCallerFrameDecline> {
    let Some(jitcode_index) = ctx.fbw_mode.transparent_helper_jitcode_index else {
        return Err(unavail("Unavail::PausedHelper/NoIndex"));
    };
    let Some(pjc) = crate::state::pyjitcode_for_jitcode_index(jitcode_index as i32) else {
        return Err(unavail("Unavail::PausedHelper/NoPjc"));
    };
    if pjc.jitcode.code.is_empty() {
        return Err(unavail("Unavail::PausedHelper/Empty"));
    }
    let op_live = crate::state::op_live();
    let resume_marker_jit_pc =
        super::specialize::collapsed_resume_marker_for_helper(&pjc, call_jit_pc, ret)
            .or_else(|| last_live_before(&pjc, 0, call_jit_pc))
            .filter(|&marker| pjc.jitcode.can_decode_live_vars(marker, op_live))
            .ok_or_else(|| unavail("Unavail::PausedHelper/NoMarker"))?;
    let boxes = collect_callee_active_boxes(
        ctx.registers_i,
        ctx.registers_r,
        ctx.registers_f,
        jitcode_index as u32,
        call_jit_pc,
        resume_marker_jit_pc as i32,
    )
    .map_err(|_| unavail("Unavail::PausedHelper/BoxesErr"))?;
    Ok(InlineParentFrame::from(InlineParentFrameData {
        jitcode_index: jitcode_index as u32,
        call_jitcode_pc: Some(call_jit_pc),
        helper_entry_call_pc: None,
        resume_pc: Some(resume_marker_jit_pc),
        call_stack_overrides: Vec::new(),
        blackhole: None,
        resume_coord: ParentResumeCoord::CallFallthrough(call_jit_pc),
        resume_marker_jit_pc: Some(resume_marker_jit_pc),
        boxes,
        registers_r: None,
        registers_i: None,
        registers_f: None,
        frame_state: None,
        caller_py_pc: None,
        result_slot: CallResultSlot::Unknown,
    })
    .attach_live_caller(
        ctx.registers_r,
        ctx.registers_i,
        ctx.registers_f,
        &ctx.frame_state,
    ))
}

/// Pause the enclosing helper at its CALL into a nested helper.
pub(crate) fn compute_paused_helper_caller_frame<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_jit_pc: usize,
) -> Result<InlineParentFrame, InlineCallerFrameDecline> {
    let Some(jitcode_index) = ctx.fbw_mode.transparent_helper_jitcode_index else {
        return Err(unavail("Unavail::PausedHelper/NoIndex"));
    };
    paused_helper_caller_frame_from_banks(
        ctx.trace_ctx,
        jitcode_index,
        call_jit_pc,
        ctx.registers_i,
        ctx.registers_r,
        ctx.registers_f,
        &ctx.frame_state,
    )
}

/// A resume section `rebuild_from_resumedata` can turn back into a Python
/// frame. The codeless slot 0 (and constructor tails) have no `CodeObject`.
pub(crate) fn jitcode_index_names_python_code(jitcode_index: u32) -> bool {
    crate::state::jitcode_names_python_code(jitcode_index as i32)
}

/// After-call `-live-` of `call_jit_pc`, the parent coordinate a numbered
/// helper chain returns into with `_setup_return_value_*`.
///
/// `Transformer.handle_residual_call` / `handle_regular_call` emit that
/// marker immediately after the call. `MIFrame.get_list_of_active_boxes`
/// (`in_a_call=True`) resumes every non-top frame there;
/// `BlackholeInterpreter._setup_return_value_*` writes
/// `code[position-1]`, the call's dest. Never the CALL pc: an adjacent
/// pre-call `-live-` makes `can_decode_live_vars(call_pc)` true, and
/// `code[call_pc-1]` is then a liveness-offset byte. Never the pre-call
/// live (`handle_regular_indirect_call` fold-guard resume).
pub(crate) fn helper_parent_call_live(
    pjc: &crate::pyjitcode::PyJitCode,
    call_jit_pc: usize,
) -> Option<usize> {
    inline_call_return_marker(pjc, call_jit_pc)
}

/// Capture the current inlined Python frame at a translated helper call's
/// entry boundary.
///
/// [`HelperReturn::Converted`] / [`HelperReturn::CalleePrologue`] helpers
/// have no `MIFrame` for the conversion (`pyframe.py execute_frame`
/// `call_trace` is void and not the CALL's result). A guard rebuilds this
/// Python caller at the CALL and re-executes the call.
/// [`HelperReturn::CallResult`] numbers the helper instead
/// (`capture_resumedata`); this frame is only the CALL-entry fallback of a
/// numbered level (`HelperCallEntry`). The caller still needs its own
/// concrete blackhole image: without it the multi-frame conversion declines
/// and the helper-local abort pc can escape into an outer frame's
/// coordinate space.
pub(crate) fn compute_inline_helper_call_entry_frame<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_jit_pc: usize,
    ret: HelperReturn,
) -> Result<InlineParentFrame, InlineCallerFrameDecline> {
    compute_inline_helper_call_entry_frame_with(ctx, call_jit_pc, ret, false)
}

/// Guard-time CALL-entry image: `ctx` is the helper walk, so the Python
/// caller's banks are [`paused_python_live`], not `ctx.registers_*`.
/// [`helper_subwalk_level`] still uses [`compute_inline_helper_call_entry_frame`].
fn compute_collapsed_helper_call_entry_frame<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_jit_pc: usize,
    ret: HelperReturn,
) -> Result<InlineParentFrame, InlineCallerFrameDecline> {
    compute_inline_helper_call_entry_frame_with(ctx, call_jit_pc, ret, true)
}

fn compute_inline_helper_call_entry_frame_with<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_jit_pc: usize,
    ret: HelperReturn,
    from_paused_python: bool,
) -> Result<InlineParentFrame, InlineCallerFrameDecline> {
    // `w_code == 0` is a helper already on the framestack. It has no PyCode.
    // `rebuild_from_resumedata` does not look one up either: it indexes the
    // jitcode `MetaInterp.newframe` is already executing, which this frame's
    // `InlineParentFrame.jitcode_index` holds (the resume word captured at the
    // helper CALL). `ensure_jitcode_index` on that null code binds the
    // codeless slot 0, and a bridge walk then enters the helper body at pc 0.
    // A deeper helper with an empty parent list walks out to that same frame.
    // A real PyCode still takes the lookup below, unless that lookup is the
    // codeless slot — a bridge callee's `w_code` is the live wrapper, and the
    // jitcode `newframe` was given is `InlineCalleeConsts.jitcode_index`.
    let (held_helper_parent, helper_level, stored_jitcode_index) = {
        let (helper_level, helper_frames) = {
            let session = ctx.session.borrow();
            let helper_level = session.last_inline().is_some_and(|frame| frame.w_code == 0);
            let helper_frames: Vec<(bool, usize, Vec<InlineParentFrame>)> = if helper_level {
                session
                    .framestack
                    .iter()
                    .rev()
                    .map(|frame| (frame.is_portal, frame.w_code, frame.parents.clone()))
                    .collect()
            } else {
                Vec::new()
            };
            (helper_level, helper_frames)
        };
        // Session borrow ends before jitcode_index_names_python_code: that
        // callee can reach a collection, and walk_session_roots borrows the
        // session mutably.
        let mut held = None;
        let mut stored = None;
        if helper_level {
            for (is_portal, w_code, parents) in helper_frames {
                if is_portal {
                    break;
                }
                if let Some(parent) = parents
                    .iter()
                    .rev()
                    .find(|parent| jitcode_index_names_python_code(parent.jitcode_index))
                {
                    held = Some(parent.clone());
                    stored = Some(parent.jitcode_index);
                    break;
                }
                if w_code != 0 {
                    break;
                }
            }
        }
        if stored.is_none() {
            stored = ctx
                .inline_callee_consts
                .map(|consts| consts.jitcode_index)
                .filter(|index| *index >= 0 && jitcode_index_names_python_code(*index as u32))
                .map(|index| index as u32);
        }
        (held, helper_level, stored)
    };
    // Guard-time collapse must not publish that leftover: it is the
    // dest-cleared after-CALL image (`get_list_of_active_boxes(in_a_call=True)`).
    // Rebuild the CALL-entry from the paused Python banks below.
    if let Some(held) = held_helper_parent
        && !from_paused_python
    {
        return Ok(held);
    }
    let caller_code = ctx.session.borrow().last_inline().map(|frame| frame.w_code);
    let (jitcode_index, pjc) = if helper_level || caller_code.is_some() {
        let looked_up = caller_code.and_then(|caller_code| {
            if caller_code == 0 {
                return None;
            }
            let index = crate::state::ensure_jitcode_index(caller_code as *const ())? as u32;
            jitcode_index_names_python_code(index).then_some(index)
        });
        // Helper level and a bridge callee both already know the jitcode
        // `newframe` is executing. The `w_code` lookup answers the codeless
        // slot there; keep the stored index.
        let jitcode_index = if helper_level {
            stored_jitcode_index.or(looked_up)
        } else {
            looked_up.or(stored_jitcode_index)
        }
        .ok_or_else(|| unavail("Unavail::Helper/NoJitcodeIndex"))?;
        let pjc = crate::state::pyjitcode_for_jitcode_index(jitcode_index as i32)
            .ok_or_else(|| unavail("Unavail::Helper/NoPjc"))?;
        (jitcode_index, pjc)
    } else {
        let caller_sym_ptr = ctx.fbw_mode.snapshot_sym;
        if caller_sym_ptr.is_null() {
            return Err(unavail("Unavail::Helper/NoSym"));
        }
        // SAFETY: `snapshot_sym` is installed for the lifetime of the
        // full-body walk and only its immutable JitCode payload is read here.
        let caller_sym = unsafe { &*caller_sym_ptr };
        if caller_sym.jitcode().is_null() {
            return Err(unavail("Unavail::Helper/NoJitCode"));
        }
        let jc = unsafe { &*caller_sym.jitcode() };
        (jc.index as u32, jc.payload.clone())
    };
    if !pjc.is_populated() || pjc.code_ptr.is_null() {
        return Err(unavail("Unavail::Helper/NotPopulated"));
    }
    // CallResult collapse, and Converted / CalleePrologue of an opcode
    // that already popped, re-execute from the after-pops `-live-`
    // (`collapsed_resume_marker_for_helper` / `get_list_of_active_boxes`
    // at `pc = self.pc - SIZE_LIVE_OP`). The opcode-start twin
    // (`collapsed_parent_resume_marker`) re-runs those pops on the NULL
    // slots `_opimpl_setarrayitem_vable` already wrote. Other Converted
    // helpers keep opcode-start so they re-pop.
    // `run_orthodox_helper_subwalk` picks the same marker for
    // `outer_resume_marker_jit_pc`.
    let resume_marker_jit_pc =
        super::specialize::collapsed_resume_marker_for_helper(&pjc, call_jit_pc, ret)
            .ok_or_else(|| unavail("Unavail::Helper/NoResumeMarker"))?;
    let after_pops = ret == HelperReturn::CallResult
        || super::specialize::helper_parent_call_already_popped(&pjc, call_jit_pc);
    // Guard-time `ctx.registers_*` are the helper jitcode. The paused Python
    // `MIFrame` (`bind_paused_caller_regs`) is the caller this CALL-entry
    // image must snapshot (`pyjitpl.py` keeps that frame while the
    // looked-inside body runs).
    let paused = if from_paused_python {
        paused_python_live(ctx)
    } else {
        None
    };
    // The CALL-entry image belongs to the paused Python caller. Without it
    // the guard-time banks are the helper's own (`pyjitpl.py` reads each
    // `MIFrame`'s registers), so decline instead of mixing frames.
    if from_paused_python && paused.is_none() {
        return Err(unavail("Unavail::Helper/NoPausedCaller"));
    }
    let paused_regs_r = paused.as_ref().map(|live| live.registers_r.clone());
    let paused_regs_i = paused.as_ref().map(|live| live.registers_i.clone());
    let paused_regs_f = paused.as_ref().map(|live| live.registers_f.clone());
    let registers_r = paused_regs_r.as_ref().unwrap_or(ctx.registers_r);
    let registers_i = paused_regs_i.as_ref().unwrap_or(ctx.registers_i);
    let registers_f = paused_regs_f.as_ref().unwrap_or(ctx.registers_f);
    let caller_state = paused.as_ref().map(|live| live.frame_state().clone());
    let boxes = if caller_code.is_some() {
        let result_register = super::residual_call::parent_call_result_color(&pjc, call_jit_pc);
        let skip_result = result_register.and_then(|(bank, color)| (bank == 'r').then_some(color));
        // The paused Python `MIFrame` is read as bound at helper entry;
        // `CalleeLocalsShadow` on this walk's frame state belongs to the
        // helper side, so only the walked frame's own banks are filled.
        let recovered_regs_r = if paused.is_some() {
            registers_r.to_vec()
        } else {
            recover_callee_none_ref_colors(
                ctx,
                &ctx.registers_r.to_vec(),
                &pjc,
                jitcode_index as i32,
                resume_marker_jit_pc as i32,
                skip_result,
            )
        };
        collect_callee_active_boxes(
            registers_i,
            recovered_regs_r.as_slice(),
            registers_f,
            jitcode_index,
            call_jit_pc,
            resume_marker_jit_pc as i32,
        )
        .map_err(|_| unavail("Unavail::Helper/BoxesErr"))?
    } else {
        let caller_sym_ptr = ctx.fbw_mode.snapshot_sym;
        // SAFETY: checked non-null above and valid for this full-body walk.
        let caller_sym = unsafe { &*caller_sym_ptr };
        let entry_word = if after_pops {
            resume_marker_jit_pc as i32
        } else {
            call_jit_pc as i32
        };
        collect_outer_active_boxes(
            caller_sym,
            ctx.trace_ctx,
            registers_i,
            registers_r,
            registers_f,
            jitcode_index,
            resume_marker_jit_pc as i32,
            entry_word,
            OuterActiveBoxesEntryTwin::Plain,
        )
    };
    Ok(InlineParentFrame::from(InlineParentFrameData {
        jitcode_index,
        call_jitcode_pc: None,
        helper_entry_call_pc: Some(call_jit_pc),
        resume_pc: Some(resume_marker_jit_pc),
        call_stack_overrides: Vec::new(),
        blackhole: capture_inline_parent_blackhole(ctx, jitcode_index, call_jit_pc),
        resume_coord: ParentResumeCoord::Backxlat(resume_marker_jit_pc),
        resume_marker_jit_pc: Some(resume_marker_jit_pc),
        boxes,
        registers_r: None,
        registers_i: None,
        registers_f: None,
        frame_state: None,
        caller_py_pc: None,
        result_slot: CallResultSlot::Unknown,
    })
    .attach_live_caller(
        registers_r,
        registers_i,
        registers_f,
        caller_state.as_ref().unwrap_or(&ctx.frame_state),
    )
    .with_caller_py_pc(jitcode_index, call_jit_pc))
}

/// A transparent helper level to push on `framestack` for a helper sub-walk.
pub(crate) struct HelperLevel {
    pub(crate) parents: Vec<InlineParentFrame>,
    pub(crate) resume: HelperResume,
    pub(crate) call_entry: HelperCallEntry,
    /// Length of the argument array the helper is entered with, when the
    /// call site knows it (a generated gateway wrapper).
    pub(crate) entry_array_len: Option<usize>,
    /// Recorder `_index` at the CALL that entered this level, stamped by
    /// [`enter_helper_level`] from `Trace.get_trace_position`.
    pub(crate) entry_trace_index: u32,
}

/// Python-portal level a nested generator resume computed, held while the
/// explicit driver is active so `walk_session_roots` forwards `w_code` /
/// `concrete_frame` / parents until `push_frame` publishes the same
/// `MIFrame` (`MetaInterp.newframe` / `perform_call`).
pub(crate) struct PendingPortalLevel {
    pub(crate) w_code: usize,
    pub(crate) is_being_profiled: bool,
    pub(crate) recursion_greenkey: bool,
    pub(crate) parents: Vec<InlineParentFrame>,
    pub(crate) entry_trace_index: u32,
    /// Generator `PyFrame` this portal executes. Re-read through
    /// `walk_session_roots` across a collection between stash and
    /// `push_frame`; `InlineConcreteFrameGuard` then holds the
    /// `OwnerRootGuard`.
    pub(crate) concrete_frame: usize,
    /// Canonical portal activation [`note_inline_subwalk_start`] opened.
    /// Nested `SubWalkSuspended` must not close it (`perform_call` /
    /// `ChangeFrame` keeps the new `MIFrame` until `finishframe` /
    /// `popframe`).
    pub(crate) jd_no: Option<usize>,
}

impl HelperLevel {
    fn section(caller: InlineParentFrame, call_entry: HelperCallEntry) -> Self {
        HelperLevel {
            parents: vec![caller],
            resume: HelperResume::Section,
            call_entry,
            entry_array_len: None,
            entry_trace_index: 0,
        }
    }

    fn nested_section(caller: InlineParentFrame) -> Self {
        Self::section(caller, HelperCallEntry::Unavailable)
    }

    fn call_entry(caller: InlineParentFrame) -> Self {
        HelperLevel {
            parents: vec![caller],
            resume: HelperResume::CallEntry,
            call_entry: HelperCallEntry::Unavailable,
            entry_array_len: None,
            entry_trace_index: 0,
        }
    }

    fn unresumable() -> Self {
        HelperLevel {
            parents: Vec::new(),
            resume: HelperResume::Unresumable,
            call_entry: HelperCallEntry::Unavailable,
            entry_array_len: None,
            entry_trace_index: 0,
        }
    }
}

/// Publish the CALL image a helper sub-walk resumes through.
///
/// A nested helper's byte offset is not a coordinate in the Python jitcode.
/// Keep the outermost Python CALL (`entry_py_pc`, `outer_jitcode_index`,
/// `outer_active_boxes`, `outer_resume_marker_jit_pc`) so a portal entered
/// from inside the helper still names that call (`ResumeDataLoopMemo.number`
/// section 0 / `rebuild_from_resumedata`).
pub(crate) fn publish_helper_outer_call_image<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    call_site_marker: Option<usize>,
    outer_jitcode_index: u32,
    call_site_active: Vec<OpRef>,
    saved_entry: EntryPyPc,
    saved_oji: u32,
    saved_active: &[OpRef],
    numbered_call_result: bool,
) {
    if !ctx.fbw_mode.inline_subwalk && !numbered_call_result {
        // Portal banks are still live. Converted helpers do not push a
        // `HelperLevel`, so capture the CALL image here for a later
        // helper→portal `perform_call` (`capture_resumedata` section 0).
        // A numbered `CallResult` helper already holds that paused
        // caller as `HelperLevel::section` (`pyjitpl.py` `newframe` /
        // `capture_resumedata`); the synthetic parent would collapse a
        // guard to the CALL.
        let captured = compute_inline_caller_frame(ctx, op_pc)
            .ok()
            .map(with_call_result_slot);
        ctx.session.borrow_mut().helper_outer_call_parent = captured;
    }
    if !(ctx.fbw_mode.inline_subwalk && matches!(saved_entry, EntryPyPc::Jit(_))) {
        ctx.entry_py_pc = EntryPyPc::Jit(op_pc);
    }
    let keep_portal_boxes = ctx.fbw_mode.inline_subwalk
        && matches!(saved_entry, EntryPyPc::Jit(_))
        && !crate::state::jitcode_is_transparent_helper(saved_oji as i32)
        && !saved_active.is_empty();
    if keep_portal_boxes {
        ctx.frame_state.borrow_mut().outer_active_boxes = saved_active.to_vec();
        return;
    }
    ctx.outer_resume_marker_jit_pc = call_site_marker;
    ctx.outer_jitcode_index = outer_jitcode_index;
    ctx.frame_state.borrow_mut().outer_active_boxes = call_site_active;
}

/// The helper level to push when the current walk enters a helper at
/// `call_jit_pc`, or `None` when its guards keep the enclosing resume.
///
/// `capture_resumedata` numbers one section per `MIFrame`: the caller paused
/// past its call (`get_list_of_active_boxes(in_a_call=True)`), then the
/// helper. That holds only when every helper level below is numbered too and
/// the helper's return is the call's result. A result-bearing helper whose
/// caller cannot pause past the call declines the descent (`perform_call` /
/// `newframe` never push a helper `MIFrame` without a paused caller). An
/// inlined Python caller that cannot pause past the call (or whose return is
/// not the call's result) falls through to CallEntry; an `Err` there declines
/// the descent. Converted / CalleePrologue resume at the CALL entry because
/// they have not run. A helper under a numbered helper that cannot be numbered
/// is pushed as [`HelperResume::Unresumable`] so its guards are refused rather
/// than numbered at the enclosing helper's position.
/// A Converted helper under a numbered chain is [`HelperResume::CallEntry`]
/// at that CALL; a CalleePrologue helper there pushes no level.
pub(crate) fn helper_subwalk_level<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    call_jit_pc: usize,
    ret: HelperReturn,
) -> Result<Option<HelperLevel>, InlineCallerFrameDecline> {
    if ctx.fbw_mode.transparent_helper_subwalk {
        let chain = ctx.session.borrow().helper_chain();
        return Ok(match chain {
            HelperChain::Numbered => {
                // `pyframe.py execute_frame` has no JitCode. A callee
                // prologue (`executioncontext.py call_trace` /
                // `gettrace`) under a numbered helper — `space.index`
                // looking inside `__index__` from `get_and_call_function`
                // — must not become `Unresumable`. That refuses every
                // `jit.promote(w_tracefunc)` guard (`callee_inline_unsupported`)
                // and aborts the enclosing loop. Skip the level so guards
                // number the enclosing chain and resume at the CALL
                // (`HelperReturn::CalleePrologue` / `HelperResume::CallEntry`;
                // `pyjitpl.py` `_opimpl_inline_call1`).
                if ret == HelperReturn::CalleePrologue {
                    None
                } else if ret.resumes_at_call_entry() {
                    Some(
                        compute_paused_helper_call_entry_frame(ctx, call_jit_pc, ret)
                            .ok()
                            .map_or_else(HelperLevel::unresumable, HelperLevel::call_entry),
                    )
                } else {
                    Some(
                        compute_paused_helper_caller_frame(ctx, call_jit_pc)
                            .ok()
                            .map_or_else(HelperLevel::unresumable, HelperLevel::nested_section),
                    )
                }
            }
            HelperChain::NoHelper | HelperChain::Collapsed | HelperChain::Unresumable => None,
        });
    }
    if !ret.resumes_at_call_entry() {
        // The helper return is the call's result, so `pyjitpl.py`
        // `perform_call` / `newframe` makes it its own `MIFrame` on
        // `metainterp.framestack`. `capture_resumedata` numbers every
        // framestack frame. If the caller cannot pause past the call,
        // decline the descent: looking inside and then resuming at the
        // CALL re-runs the helper's effects. A paused caller with no dest
        // also declines here, before any helper store.
        match compute_inline_caller_frame(ctx, call_jit_pc) {
            Ok(caller) => {
                let caller = with_call_result_slot(caller);
                if caller.result_slot == CallResultSlot::Unknown {
                    return Err(unavail("Unavail::CallResult/UnknownSlot"));
                }
                let call_entry = if ctx.fbw_mode.inline_subwalk {
                    compute_inline_helper_call_entry_frame(ctx, call_jit_pc, ret)
                        .map_or(HelperCallEntry::Unavailable, |f| {
                            HelperCallEntry::Frame(Box::new(f))
                        })
                } else {
                    HelperCallEntry::CallerBoundary
                };
                return Ok(Some(HelperLevel::section(caller, call_entry)));
            }
            Err(e) if !ctx.fbw_mode.inline_subwalk => return Err(e),
            Err(_) => {}
        }
    }
    if !ctx.fbw_mode.inline_subwalk {
        // Converted / CalleePrologue have not run, so the portal resumes
        // at its CALL boundary (`entry_py_pc`). A helper whose return is
        // not the call's result takes the same path. `pyjitpl.py
        // capture_resumedata` numbers only the frames already on
        // `metainterp.framestack`. A residual helper does not push one;
        // a looked-inside helper that paused its caller is the Section
        // returned above (`compute_inline_caller_frame`). Result-bearing
        // roots already returned a section or declined above.
        return Ok(None);
    }
    compute_inline_helper_call_entry_frame(ctx, call_jit_pc, ret).map(|caller| {
        Some(HelperLevel {
            parents: vec![caller],
            resume: HelperResume::CallEntry,
            call_entry: HelperCallEntry::Unavailable,
            entry_array_len: None,
            entry_trace_index: 0,
        })
    })
}

/// Number a Converted helper's own guard from the SubWalkDriver MIFrames.
///
/// Converted portal-root helpers do not push `HelperLevel`, so
/// `helper_chain` stays `NoHelper` and the guard would collapse to the
/// Python CALL (`publish_helper_outer_call_image`). That CALL re-runs
/// `__index__` after the helper has already executed it. The driver still
/// holds those helpers as `MIFrame`s; `capture_resumedata` /
/// `ResumeDataLoopMemo.number` numbers every framestack level, so the
/// snapshot is the portal CALL image, the paused driver ancestors, and
/// this helper at the guard. No `HelperLevel` is pushed.
/// Journal mark of the outermost live helper, taken at the CALL that
/// entered the chain (`range(...)` / `space.index`). Nested helpers
/// (`compute_range_length`) stamp a later mark, after a helper-reached
/// `__index__` store; using that later mark would CALL-collapse and
/// re-run the store (`blackhole.py` `convert_and_run_from_pyjitpl`).
fn outermost_helper_journal_mark<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Option<FbwEffectJournalMark> {
    let session = ctx.session.borrow();
    if let Some(mark) = session
        .framestack
        .iter()
        .rev()
        .take_while(|frame| frame.is_helper_level())
        .last()
        .map(|frame| frame.entry_journal_mark)
    {
        return Some(mark);
    }
    drop(session);
    super::inline_call::outermost_paused_driver_helper_journal_mark(ctx)
        .or(ctx.fbw_mode.transparent_helper_journal_at_entry)
}

/// Heap-writing odometer of the outermost live helper, taken at the CALL
/// that entered the chain (`range(...)` / `space.index`). Nested helpers
/// (`compute_range_length`) stamp a later count, after a helper-reached
/// residual; using that later count would CALL-collapse and re-run the
/// residual (`blackhole.py` `convert_and_run_from_pyjitpl`).
fn outermost_helper_heap_writing_at_entry<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Option<usize> {
    let session = ctx.session.borrow();
    if let Some(n) = session
        .framestack
        .iter()
        .rev()
        .take_while(|frame| frame.is_helper_level())
        .last()
        .map(|frame| frame.entry_heap_writing_effects)
    {
        return Some(n);
    }
    drop(session);
    super::inline_call::outermost_paused_driver_helper_heap_writing_at_entry(ctx)
        .or(ctx.fbw_mode.transparent_helper_heap_writing_at_entry)
}

/// `store_attr_direct` bumps the executed odometer without a list/cell
/// journal entry. CALL-entry collapse re-applies that store
/// (`capture_converted_driver_helper_guard`; `functional.py` `__index__`).
/// A declined residual (`fbw_mark_unjournaled_effect`) recorded since `mark`
/// counts as well: it stays on the trace and compiled code runs it before
/// the guard.
fn helper_unjournaled_effect_since(mark: FbwEffectJournalMark) -> bool {
    unjournaled_effect_between(mark, fbw_effect_journal_mark())
}

/// [`helper_unjournaled_effect_since`] against an already taken sample.
fn unjournaled_effect_between(mark: FbwEffectJournalMark, now: FbwEffectJournalMark) -> bool {
    let journaled = now.journaled_since(mark);
    let executed = now.executed.saturating_sub(mark.executed);
    now.stores > mark.stores || executed > journaled || now.declined > mark.declined
}

/// True when a heap-writing residual, a journaled live-heap effect, or an
/// unjournaled store has run since the CALL that entered the outermost
/// helper (published on `session.framestack`, or driver-held) to this
/// guard, or when the walk holds a recorded residual it declined to
/// execute (`fbw_mark_unjournaled_effect`). CALL-entry collapse would
/// re-execute that CALL (`pyjitpl.py` `MetaInterp.capture_resumedata`;
/// `blackhole.py` `convert_and_run_from_pyjitpl`), and compiled code runs
/// every recorded residual before the guard fails.
/// `helper_unjournaled_effect_since` counts declined residuals since the
/// helper entry. A missing mark cannot prove the interval effect-free, so
/// the caller refuses the guard.
fn helper_guard_effect_since_call<Sym: WalkSym>(ctx: &WalkContext<'_, '_, Sym>) -> bool {
    let Some(mark) = outermost_helper_journal_mark(ctx) else {
        return true;
    };
    let Some(heap_at_entry) = outermost_helper_heap_writing_at_entry(ctx) else {
        return true;
    };
    if fbw_heap_writing_effect_count() != heap_at_entry {
        return true;
    }
    let now = fbw_effect_journal_mark();
    now.journaled_since(mark) != 0 || unjournaled_effect_between(mark, now)
}

/// Innermost paused Python frame at the CALL entry of the helper this
/// guard was recorded in. `pyjitpl.py` `get_list_of_active_boxes(in_a_call=True)`
/// dest-cleared leftovers are valid only when a deeper section exists
/// (`blackhole.py` `_setup_return_value_r`). A missing helper section
/// therefore resumes at the CALL entry so the blackhole re-executes the CALL.
fn collapse_helper_guard_to_call_entry_frames<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
) -> Result<Vec<InlineParentFrame>, DispatchError> {
    let refused = DispatchError::OrthodoxSubWalkTraceUnsupported {
        pc: op_pc,
        symbolic: 0,
    };
    let (stored_entry, mut frames, call_jit_pc) =
        {
            let session = ctx.session.borrow();
            let helper_levels = session
                .framestack
                .iter()
                .rev()
                .take_while(|frame| frame.is_helper_level())
                .count();
            let outer_index = session.framestack.len() - helper_levels;
            let stored_entry = session.framestack.get(outer_index).and_then(|outer| {
                match &outer.helper_call_entry {
                    HelperCallEntry::Frame(entry) => Some(entry.clone()),
                    HelperCallEntry::CallerBoundary | HelperCallEntry::Unavailable => None,
                }
            });
            let helper_parent_call_pc = session.framestack.get(outer_index).and_then(|outer| {
                outer
                    .parents
                    .iter()
                    .rev()
                    .find_map(|parent| parent.call_jitcode_pc)
            });
            let frames = framestack_resume_parent_frames(&session.framestack[..outer_index]);
            let call_jit_pc = stored_entry
                .as_ref()
                .and_then(|entry| entry.call_jitcode_pc)
                .or(helper_parent_call_pc)
                .or(match ctx.entry_py_pc {
                    EntryPyPc::Jit(pc) => Some(pc),
                    EntryPyPc::Py(_) => None,
                });
            (stored_entry, frames, call_jit_pc)
        };
    if let Some(entry) = stored_entry.filter(|entry| !innermost_python_in_a_call_leftover(entry)) {
        frames.push(*entry);
        return Ok(frames);
    }
    let Some(call_jit_pc) = call_jit_pc else {
        if fbw_debug_abort_enabled() {
            eprintln!("[looked-inside-guard] collapse-no-call-pc op_pc={op_pc}");
        }
        return Err(refused);
    };
    let entry = match compute_collapsed_helper_call_entry_frame(
        ctx,
        call_jit_pc,
        ctx.fbw_mode.helper_return,
    ) {
        Ok(entry) => entry,
        Err(_) => {
            if fbw_debug_abort_enabled() {
                eprintln!("[looked-inside-guard] collapse-unavail op_pc={op_pc}");
            }
            return Err(refused);
        }
    };
    frames.push(entry);
    Ok(frames)
}

fn capture_converted_driver_helper_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    after_residual_call: bool,
    scope: &GuardCaptureScope,
    parent_frames: &[InlineParentFrame],
) -> bool {
    if !ctx.fbw_mode.transparent_helper_subwalk || !super::inline_call::subwalk_driver_is_active() {
        return false;
    }
    // A Python inline with a complete parent chain already numbers through
    // `walker_capture_multi_frame_inline_snapshot`. Stealing those guards
    // (helpers inside `__index__`) rewrites bound failargs. This path is
    // only the Converted CALL-entry collapse: `n_parents == 0` while the
    // driver still holds the helper MIFrames.
    if walker_inline_guard_resumes_in_callee(ctx) {
        return false;
    }
    // CALL-entry re-runs the helper (`resume_in_blackhole`). A list store
    // (`fbw_store_journal_root`, `calls[0] += 1`) or a STORE_ATTR fold
    // (`store_attr_direct`, `self.n += 1`) would apply twice. Bound's
    // `__index__` is a pure load; its executed-effect delta is the cell/gc
    // journal of W_Range setfields (`fbw_gc_store_journal_push`) and must
    // keep the CALL-entry snapshot (stable failargs). A declined residual
    // (`fbw_mark_unjournaled_effect`) stays recorded and also runs before
    // the guard.
    let Some(mark) = outermost_helper_journal_mark(ctx) else {
        return false;
    };
    if !helper_unjournaled_effect_since(mark) {
        return false;
    }
    let Ok(innermost) = helper_innermost_resume_frame(
        ctx,
        op_pc,
        after_residual_call,
        scope,
        ctx.live_after_jit_pc,
        None,
    ) else {
        return false;
    };
    let mut frames = parent_frames.to_vec();
    let has_python_section = frames
        .iter()
        .any(|frame| jitcode_index_names_python_code(frame.jitcode_index));
    if !has_python_section {
        if let Some(portal) = super::inline_call::portal_parent_from_helper_outer(ctx) {
            frames.insert(0, portal);
        }
    }
    super::inline_call::insert_paused_driver_helper_parents(ctx, &mut frames);
    frames.push(innermost);
    if !frames
        .iter()
        .any(|frame| jitcode_index_names_python_code(frame.jitcode_index))
    {
        return false;
    }
    walker_capture_transparent_helper_snapshot(ctx, op_pc, frames, scope.guard_stamp).is_ok()
}

/// How a guard inside a numbered helper chain resumes.
pub(crate) enum NumberedHelperGuard {
    /// The frames to number, outermost-first.
    Frames(Vec<InlineParentFrame>),
    /// The root portal's CALL boundary.
    CallerBoundary,
}

fn python_resume_frame(frame: &InlineParentFrame) -> bool {
    crate::state::pyjitcode_for_jitcode_index(frame.jitcode_index as i32)
        .is_some_and(|pjc| !pjc.code_ptr.is_null())
}

/// `capture_resumedata` (`pyjitpl.py`): a parent `MIFrame.pc` is the `-live-`
/// immediately after its call, and its boxes are
/// `get_list_of_active_boxes(in_a_call=True)` there.
/// `blackhole.py` `handle_exception_in_frame` skips that `-live-` and takes
/// the `catch_exception` that `flatten.py` `insert_exits` / AfterCanraiseNormal
/// emitted for the call.
///
/// Converted helper entry (`compute_inline_helper_call_entry_frame`) stores
/// the opcode-start `-live-` (`collapsed_parent_resume_marker`) so a
/// success-path guard re-executes the CALL. Exception resume of that same
/// image would skip that leading `-live-` onto the call itself and miss the
/// trailing catch. Recollect `get_list_of_active_boxes(in_a_call=True)` from
/// this frame's paused Python banks at the post-call marker. The portal
/// uses `collect_outer_active_boxes` (`compute_inline_caller_frame`); an
/// inlined callee uses `collect_callee_active_boxes`
/// (`compute_nested_inline_caller_frame`). The innermost Python parent
/// reads the MIFrame bound at helper entry; an ancestor keeps its own
/// banks. Holes stay holes: filling them from `CalleeLocalsShadow` mixes
/// the inlined callee onto the caller. A box-count miss refuses the
/// snapshot rather than keeping a different pc.
pub(super) fn parent_frame_at_call_return<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    mut frame: InlineParentFrame,
    paused: Option<&LiveFrameRegs>,
    use_outer: bool,
) -> Result<InlineParentFrame, DispatchError> {
    let from_call_entry = frame.call_jitcode_pc.is_none() && frame.helper_entry_call_pc.is_some();
    let Some(call_pc) = frame.call_jitcode_pc.or(frame.helper_entry_call_pc) else {
        return Ok(frame);
    };
    let Some(pjc) = crate::state::pyjitcode_for_jitcode_index(frame.jitcode_index as i32) else {
        if from_call_entry {
            return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc });
        }
        return Ok(frame);
    };
    if pjc.code_ptr.is_null() {
        if from_call_entry {
            return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc });
        }
        return Ok(frame);
    }
    let Some(marker) = inline_call_return_marker(&pjc, call_pc) else {
        if from_call_entry {
            return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc });
        }
        return Ok(frame);
    };
    if frame.resume_marker_jit_pc == Some(marker) {
        return Ok(frame);
    }
    let (registers_i, registers_r, registers_f) = match paused {
        Some(live) => (&live.registers_i, &live.registers_r, &live.registers_f),
        None => {
            let Some(registers_i) = frame.registers_i.as_ref() else {
                return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc });
            };
            let Some(registers_r) = frame.registers_r.as_ref() else {
                return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc });
            };
            let Some(registers_f) = frame.registers_f.as_ref() else {
                return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc });
            };
            (registers_i, registers_r, registers_f)
        }
    };
    let result_register = super::residual_call::parent_call_result_color(&pjc, call_pc);
    let banks = [registers_i, registers_r, registers_f];
    let saved = clear_in_a_call_result(ctx.trace_ctx, banks, result_register);
    let boxes = if use_outer {
        let caller_sym_ptr = ctx.fbw_mode.snapshot_sym;
        if caller_sym_ptr.is_null() {
            restore_in_a_call_result(banks, saved);
            return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc });
        }
        // SAFETY: `snapshot_sym` is installed for the lifetime of the
        // full-body walk; only immutable layout fields are read here.
        let caller_sym = unsafe { &*caller_sym_ptr };
        Ok(collect_outer_active_boxes(
            caller_sym,
            ctx.trace_ctx,
            registers_i,
            registers_r,
            registers_f,
            frame.jitcode_index,
            marker as i32,
            marker as i32,
            OuterActiveBoxesEntryTwin::Trivia,
        ))
    } else {
        collect_callee_active_boxes(
            registers_i,
            registers_r,
            registers_f,
            frame.jitcode_index,
            call_pc,
            marker as i32,
        )
    };
    restore_in_a_call_result(banks, saved);
    let boxes =
        boxes.map_err(|_| DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc })?;
    let expected = crate::state::frame_value_count_at(frame.jitcode_index as i32, marker as i32);
    if boxes.len() != expected {
        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc });
    }
    frame.call_jitcode_pc = Some(call_pc);
    frame.helper_entry_call_pc = None;
    frame.resume_coord = ParentResumeCoord::CallFallthrough(call_pc);
    frame.resume_marker_jit_pc = Some(marker);
    frame.resume_pc = Some(marker);
    frame.boxes = boxes;
    let frame = with_call_result_slot(frame);
    if from_call_entry && frame.result_slot == CallResultSlot::Unknown {
        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: call_pc });
    }
    Ok(frame)
}

/// Innermost Python leftover after a CALL (`get_list_of_active_boxes`
/// `in_a_call=True`): dest is CONST_NULL and nothing deeper will
/// `_setup_return_value_r` into it.
fn innermost_python_in_a_call_leftover(frame: &InlineParentFrame) -> bool {
    if !python_resume_frame(frame) {
        return false;
    }
    if !matches!(frame.resume_coord, ParentResumeCoord::CallFallthrough(_)) {
        return false;
    }
    match frame.paused_result_slot() {
        CallResultSlot::At(idx) => frame
            .boxes
            .get(idx)
            .copied()
            .is_some_and(opref_is_null_const_ptr),
        CallResultSlot::Unknown | CallResultSlot::Dead => false,
    }
}

/// Resume frames for a looked-inside helper that is on this walk.
///
/// `capture_resumedata` numbers every `MIFrame` on `metainterp.framestack`.
/// The live helper is that innermost frame; a residual call is not. Outermost
/// is a Python frame so the virtualizable stays on the portal
/// (`consume_vable_info`). Live parent helpers that `helper_subwalk_level`
/// left unpublished (`Ok(None)` under a portal) still sit on the sub-walk
/// driver; they are numbered between the Python caller and the innermost
/// section the way `capture_resumedata` numbers every `MIFrame`.
///
/// `call_entry_parent` is whether a missing Python parent may fall back to
/// `compute_inline_helper_call_entry_frame` (the caller at the CALL entry).
/// A normal return writes into `registers[code[position-1]]` of a caller
/// paused after the CALL (`blackhole.py _setup_return_value_*`,
/// `pyjitpl.py MIFrame.get_list_of_active_boxes(in_a_call=True)`), so that
/// fallback is only for exception-guard numbering.
fn looked_inside_helper_resume_frames<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    after_residual_call: bool,
    scope: &GuardCaptureScope,
    parent_frames: Vec<InlineParentFrame>,
    call_entry_parent: bool,
) -> Result<Vec<InlineParentFrame>, DispatchError> {
    let live_after_jit_pc = ctx.live_after_jit_pc;
    let innermost = helper_innermost_resume_frame(
        ctx,
        op_pc,
        after_residual_call,
        scope,
        live_after_jit_pc,
        None,
    )?;
    let mut live_helpers = unpublished_ancestor_helper_resume_frames(ctx, op_pc)?;
    live_helpers.push(innermost);
    let mut frames = if parent_frames.first().is_some_and(python_resume_frame) {
        parent_frames
    } else {
        // `run_orthodox_helper_subwalk` stamps `EntryPyPc::Jit(op_pc)` when the
        // parent is the portal; general helper entry does the same. A leftover
        // `Py` coordinate is the CALL's resume marker (`outer_resume_marker_jit_pc`).
        let call_jit_pc = match ctx.entry_py_pc {
            EntryPyPc::Jit(pc) => pc,
            EntryPyPc::Py(_) => ctx
                .outer_resume_marker_jit_pc
                .ok_or(DispatchError::callee_inline_unsupported(op_pc))?,
        };
        // A caller re-executing its CALL and a callee returning into a
        // paused CALL are different frame states (`rebuild_from_resumedata`).
        let caller = compute_inline_caller_frame(ctx, call_jit_pc);
        let caller = if call_entry_parent {
            caller.or_else(|_| {
                compute_inline_helper_call_entry_frame(ctx, call_jit_pc, HelperReturn::CallResult)
            })
        } else {
            caller
        };
        let python = caller.map_err(|_| DispatchError::callee_inline_unsupported(op_pc))?;
        let mut frames = vec![python];
        frames.extend(parent_frames);
        frames
    };
    // `last_inline` during a helper walk is the helper (`w_code == 0`), so
    // `compute_inline_caller_frame` takes the nested path and declines.
    // Converted entry then stores the opcode-start `-live-`. Exception
    // resume numbers that parent at the post-call `-live-`
    // (`capture_resumedata`). `bind_paused_caller_regs` writes the Python
    // MIFrame below the helper chain; `paused_python_live` reads
    // `framestack.last()`, which is the helper itself (`live: None`).
    let paused = {
        let session = ctx.session.borrow();
        session
            .framestack
            .iter()
            .rev()
            .find(|frame| !frame.is_helper_level())
            .and_then(|frame| frame.paused_live())
    };
    let portal_jc = {
        let ptr = ctx.fbw_mode.snapshot_sym;
        if ptr.is_null() {
            None
        } else {
            let jc = unsafe { (*ptr).jitcode() };
            if jc.is_null() {
                None
            } else {
                Some(unsafe { (*jc).index as u32 })
            }
        }
    };
    let first_portal = portal_jc.and_then(|idx| {
        frames
            .iter()
            .position(|frame| python_resume_frame(frame) && frame.jitcode_index == idx)
    });
    let innermost_python = frames.iter().rposition(python_resume_frame);
    for (i, frame) in frames.iter_mut().enumerate() {
        let paused = innermost_python
            .filter(|&idx| idx == i)
            .and(paused.as_ref());
        let use_outer = first_portal == Some(i);
        *frame = parent_frame_at_call_return(ctx, frame.clone(), paused, use_outer)?;
    }
    // `capture_resumedata` numbers each `MIFrame` once
    // (`_ensure_parent_resumedata`). Paused-caller helper images that
    // duplicate the live helper sections are dropped before those
    // sections are appended.
    drop_duplicate_helper_images(&mut frames, &live_helpers);
    frames.extend(live_helpers);
    Ok(frames)
}

/// Assemble the numbered helper frames at `op_pc` and whether they are
/// runnable: `capture_resumedata` can number the helper section at this
/// guard, so the blackhole resumes inside the helper rather than at the
/// CALL that entered it.
fn numbered_helper_runnable_frames<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    after_residual_call: bool,
    scope: &GuardCaptureScope,
    mut parent_frames: Vec<InlineParentFrame>,
    live_after_jit_pc: usize,
    pending_result: Option<(char, usize)>,
) -> Result<
    (
        Vec<InlineParentFrame>,
        bool,                 /* runnable */
        bool,                 /* python_chain_complete */
        Option<(bool, bool)>, /* (sections_have_markers, trailing_blocker) */
    ),
    DispatchError,
> {
    let innermost = helper_innermost_resume_frame(
        ctx,
        op_pc,
        after_residual_call,
        scope,
        live_after_jit_pc,
        pending_result,
    )?;
    drop_duplicate_helper_images(&mut parent_frames, std::slice::from_ref(&innermost));
    parent_frames.push(innermost);
    // `capture_resumedata` numbers every frame on `framestack`. A Python
    // inline level below the helper levels that holds no paused-caller image
    // (a straight-line callee) has no section here, so numbering would skip
    // it. Such a guard takes the caller-boundary collapse that
    // `walker_inline_guard_resumes_in_callee` gives the same Python level.
    let python_chain_complete = {
        let session = ctx.session.borrow();
        // `skip_while(is_helper_level)` only drops a helper prefix. A
        // helper-reached Python frame on top stops that skip, then
        // ancestor helpers with empty `.parents` made the chain look
        // incomplete. Helpers are numbered from the live helper section
        // (`helper_innermost_resume_frame` / `capture_resumedata`); only
        // Python callees need a paused-caller image
        // (`pyjitpl.py` `MIFrame.perform_call`).
        session
            .framestack
            .iter()
            .filter(|frame| !frame.is_portal && !frame.is_helper_level())
            .all(|frame| !frame.parents.is_empty())
    };
    // `capture_resumedata` numbers every frame on `framestack`. A
    // `GUARD_NO_EXCEPTION` failure is `blackhole.py
    // handle_exception_in_frame`: skip `-live-`, jump to this frame's
    // `catch_exception`, else reraise to the parent. Success-path
    // `helper_resume_reaches_blocker` would collapse to the Python CALL
    // and leave the residual exception pending there. The looked-inside
    // helper is already on `parent_frames`; a residual call is not.
    // A Python level below with no paused-caller image makes
    // `python_chain_complete` false (straight-line inline). Exception
    // resume still has to number this helper; CALL-collapse is what
    // lets `check_truediv`'s `except OverflowError` steal the residual.
    // Reported as runnable so numbered_helper_guard_resume takes NumberedHelperGuard::Frames.
    if after_residual_call {
        // `GUARD_NO_EXCEPTION` numbers the helper so `catch_exception`
        // runs (`blackhole.py` `handle_exception_in_frame`). A seated pc
        // that can reach `abort` cannot be numbered (`bhimpl_abort`);
        // fall through to CALL-entry / refuse like any other unlowered
        // helper (`call.py` `guess_call_kind`).
        let abort_reachable = parent_frames.iter().any(|frame| {
            crate::state::jitcode_is_transparent_helper(frame.jitcode_index as i32)
                && frame.resume_marker_jit_pc.is_some_and(|pc| {
                    helper_resume_can_reach_abort(frame.jitcode_index as usize, pc)
                })
        });
        if !abort_reachable {
            return Ok((parent_frames, true, python_chain_complete, None));
        }
    }
    // Helper-section markers only — not the portal parent's. A helper
    // whose resume can reach a blackhole blocker collapses to CALL-entry
    // unless a heap write already ran, in which case the guard is refused.
    let (sections_have_markers, any_blocker, trailing_blocker) =
        numbered_helper_sections_blocker_free(ctx, &parent_frames);
    Ok((
        parent_frames,
        python_chain_complete && sections_have_markers && !any_blocker,
        python_chain_complete,
        Some((sections_have_markers, trailing_blocker)),
    ))
}

/// Marker and blocker facts for every helper section in `parent_frames`.
///
/// The innermost is last, numbered at its resume pc. A later plain guard
/// runs this same scan (`numbered_helper_runnable_frames` with
/// `after_residual_call=false`).
///
/// The trailing window is the helper-section suffix of `parent_frames`,
/// paired with the innermost framestack helper levels; a Python caller
/// (code object jitcode) is never a trailing section.
fn numbered_helper_sections_blocker_free<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    parent_frames: &[InlineParentFrame],
) -> (
    bool, /* markers */
    bool, /* any_blocker */
    bool, /* trailing_blocker */
) {
    let helper_suffix = parent_frames
        .iter()
        .rev()
        .take_while(|frame| !crate::state::jitcode_is_python_code(frame.jitcode_index as i32))
        .count();
    let (helper_level_count, helper_entry_array_lens, has_last_exc_value) = {
        let session = ctx.session.borrow();
        let helper_level_count = session
            .framestack
            .iter()
            .rev()
            .take_while(|frame| frame.is_helper_level())
            .count();
        let helper_entry_array_lens: smallvec::SmallVec<[Option<usize>; 8]> = session
            .framestack
            .iter()
            .rev()
            .take_while(|frame| frame.is_helper_level())
            .map(|level| level.helper_entry_array_len)
            .collect();
        (
            helper_level_count,
            helper_entry_array_lens,
            session.last_exc_value.is_some(),
        )
    };
    // Session borrow ends before helper_resume_reaches_blocker: that callee can
    // reach a collection, and walk_session_roots borrows the session mutably.
    let trailing = helper_suffix.min(helper_level_count);
    let split = parent_frames.len() - trailing;
    let mut sections_have_markers = true;
    let mut ancestor_blocker = false;
    let mut trailing_blocker = false;
    // Innermost section (`helper_innermost_resume_frame`): `resume_marker_jit_pc`.
    // Every other helper section and every outer transparent-helper frame:
    // CALL `next_pc` (`paused_parent_resume_pc`). `None` is a section with
    // no resume coordinate. `_setup_return_value_*` (`blackhole.py`) writes
    // `code[position-1]`, so a paused parent sits at that CALL `next_pc`.
    let innermost = parent_frames.len().saturating_sub(1);
    let section_resume_pc = |frame: &InlineParentFrame, is_innermost: bool| {
        if is_innermost {
            frame.resume_marker_jit_pc
        } else {
            crate::state::pyjitcode_for_jitcode_index(frame.jitcode_index as i32).and_then(|pjc| {
                crate::jitcode_dispatch::residual_call::paused_parent_resume_pc(
                    frame.call_jitcode_pc,
                    frame.resume_marker_jit_pc,
                    &pjc.jitcode.code,
                )
            })
        }
    };
    // `pyjitpl.py` `MetaInterp.handle_guard_failure` /
    // `capture_resumedata` numbers every live `MIFrame`;
    // `resume.py` `rebuild_from_resumedata` restores that chain;
    // `blackhole.py` `handle_exception_in_frame` continues a paused
    // caller at its `catch_exception`. Tracing records a residual only
    // when it reaches it (`finishframe_exception` then
    // `opimpl_residual_call_*`); `bhimpl_catch_exception` is a no-op
    // fallthrough and `bhimpl_goto_if_not*` takes one arm.
    // A trailing blocker is a residual the blackhole cannot resolve
    // (`reject_unresolved_call`), so numbering is refused and the
    // guard collapses to CALL-entry. CFG from a CALL live seeded
    // `catch_exception L` and counted `zip_two_tuple_first_stopped`
    // behind `goto_if_not strict` (`W_Zip.next_w`) as unavoidable
    // even though that arm is not taken at trace time. Success-path
    // remaining body still has to see a residual after a `goto_if`
    // the blackhole takes (`kwargs_dict_abort_resumes_at_the_call`).
    let exception_resume = ctx.fbw_mode.carrier_resume && has_last_exc_value;
    let carrier_resume = ctx.fbw_mode.carrier_resume;
    // Exception-resume non-innermost: `blackhole.py`
    // `handle_exception_in_frame` jumps to `catch_exception`; scan
    // from that target. A carrier FBW (`pyjitpl.py`
    // `MetaInterp.handle_guard_failure`) has already taken the
    // recorded arm. Must-execute is only the CALL `-live-`
    // (`bhimpl_catch_exception` fallthrough): CFG-seeding that catch
    // counted `zip_two_tuple_first_stopped` behind `goto_if_not
    // strict` (`W_Zip.next_w`) as unavoidable. A type-guard
    // `goto_if*` in a later helper still uses CFG so a residual on
    // the other arm stays a trailing blocker (`heapq.py` `heapify`
    // FOR_ITER). A non-carrier tracing abort still runs past those
    // guards, so SuccessRemaining keeps a residual after a `goto_if`
    // as a trailing blocker (`kwargs_dict_abort_resumes_at_the_call`).
    // `operation_error_match_stop_iteration_mro` is a native
    // `bhimpl_inline_call_*` (`jit_fnaddr.rs` `cpa1!`), so both
    // `goto_if_not` arms of `zip_two_tuple_first_stopped` stay
    // blocker-free without narrowing this scan to the taken arm.
    let mut check = |frame: &InlineParentFrame,
                     i: usize,
                     entry_array_len: Option<usize>,
                     trailing: bool| {
        match section_resume_pc(frame, i == innermost) {
            Some(pc) => {
                let blocked = if trailing {
                    let innermost_section = i == innermost;
                    if exception_resume && !innermost_section {
                        match helper_section_catch_target(frame.jitcode_index as i32, pc as i32) {
                            Some(catch) => helper_resume_must_execute_reaches_blocker(
                                frame.jitcode_index as usize,
                                catch,
                                entry_array_len,
                            ),
                            None => false,
                        }
                    } else if carrier_resume {
                        // Must-execute only at a CALL `-live-` (`bhimpl_catch_exception`
                        // fallthrough). A type-guard `goto_if*` keeps CFG so a
                        // residual on the other arm stays a trailing blocker
                        // (`helper_resume_carrier_section_reaches_blocker` /
                        // `capture_resumedata`).
                        helper_resume_carrier_section_reaches_blocker(
                            frame.jitcode_index as usize,
                            pc,
                            entry_array_len,
                        )
                    } else {
                        helper_resume_success_remaining_reaches_blocker(
                            frame.jitcode_index as usize,
                            pc,
                            entry_array_len,
                        )
                    }
                } else if exception_resume {
                    helper_resume_must_execute_reaches_blocker(
                        frame.jitcode_index as usize,
                        pc,
                        entry_array_len,
                    )
                } else {
                    helper_resume_reaches_blocker(frame.jitcode_index as usize, pc, entry_array_len)
                };
                if blocked {
                    if trailing {
                        trailing_blocker = true;
                    } else {
                        ancestor_blocker = true;
                    }
                }
            }
            None => {
                sections_have_markers = false;
                if trailing {
                    trailing_blocker = true;
                } else {
                    ancestor_blocker = true;
                }
            }
        }
    };
    // Transparent-helper ancestors below the trailing helper levels also run their continuation in the blackhole (`blackhole.py` `_resume_mainloop` runs every recorded frame), so they are checked like the trailing sections.
    for (i, frame) in parent_frames[..split].iter().enumerate() {
        if crate::state::jitcode_is_transparent_helper(frame.jitcode_index as i32) {
            check(frame, i, None, false);
        }
    }
    for (i, (frame, helper_entry_array_len)) in parent_frames[split..]
        .iter()
        .zip(helper_entry_array_lens[..trailing].iter().rev())
        .enumerate()
    {
        check(frame, split + i, *helper_entry_array_len, true);
    }
    // A carrier walk already rebuilt every captured `MIFrame`
    // (`resume.py` `rebuild_from_resumedata`; `pyjitpl.py`
    // `prepare_resume_from_failure`). Ancestor helpers sit in this
    // level's `.parents` rather than as their own framestack levels
    // (`drive_bridge_frame_subwalk` pending tails), so their CALL
    // pcs look like blockers even though `blackhole.py`
    // `_setup_return_value_*` already consumed them. The trailing
    // zip is the live innermost helper.
    let any_blocker = if ctx.fbw_mode.carrier_resume {
        trailing_blocker
    } else {
        ancestor_blocker || trailing_blocker
    };
    (sections_have_markers, any_blocker, trailing_blocker)
}

/// True when the active numbered helper chain has already executed an
/// unrewindable effect (heap-writing residual, journaled heap write, or
/// helper unjournaled effect) since its outermost helper level was
/// entered, so CALL-entry collapse is forbidden.
pub(crate) fn numbered_helper_chain_has_effect(session: &WalkSession) -> bool {
    let helper_levels = session
        .framestack
        .iter()
        .rev()
        .take_while(|frame| frame.is_helper_level())
        .count();
    let outer_index = session.framestack.len() - helper_levels;
    let Some(outer) = session.framestack.get(outer_index) else {
        return false;
    };
    if fbw_heap_writing_effect_count() != outer.entry_heap_writing_effects {
        return true;
    }
    let now = fbw_effect_journal_mark();
    // `store_attr_direct` (`self.n += 1` in `__index__`) bumps the
    // executed odometer and not the list/cell journals
    // (`capture_converted_driver_helper_guard`). The portal `outer`
    // mark also contains that body's own stores (`stop.value = i % 7`);
    // the outermost helper's mark is taken at the `range(...)` CALL,
    // after those, so a pure-load `__index__` still CALL-collapses
    // (`functional.py` `compute_range_length` emptiness). A store
    // inside the helper-reached callee is past that CALL
    // (`pyjitpl.py` `capture_resumedata`; `blackhole.py`
    // `convert_and_run_from_pyjitpl` copies `MIFrame.pc`).
    now.journaled_since(outer.entry_journal_mark) != 0
        || unjournaled_effect_between(outer.entry_journal_mark, now)
}

/// Resume of a guard at `op_pc` inside a numbered helper chain:
/// `parent_frames` plus the innermost helper section at the guard.
///
/// `capture_resumedata` numbers every `MIFrame` (`resume.py`
/// `ResumeDataLoopMemo.number`). The blackhole runs each helper section
/// from its resume pc to its return, and `reject_unresolved_call` bails
/// at a residual it cannot resolve. CALL-entry collapse
/// ([`HelperCallEntry`]) re-runs the call: it is used when a section has
/// no resume marker, or when a marked section can reach such a residual
/// ([`helper_resume_reaches_blocker`]). Collapse is refused once a
/// heap-writing residual or a journaled live-heap effect has executed
/// since the level was entered, and so is a blocker section then (the
/// guard is refused).
pub(crate) fn numbered_helper_guard_resume<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    after_residual_call: bool,
    scope: &GuardCaptureScope,
    parent_frames: Vec<InlineParentFrame>,
) -> Result<NumberedHelperGuard, DispatchError> {
    let live_after_jit_pc = ctx.live_after_jit_pc;
    let (parent_frames, runnable, python_chain_complete, blocker_facts) =
        numbered_helper_runnable_frames(
            ctx,
            op_pc,
            after_residual_call,
            scope,
            parent_frames,
            live_after_jit_pc,
            None,
        )?;
    if after_residual_call || runnable {
        if !after_residual_call && fbw_debug_abort_enabled() {
            eprintln!("[numbered-helper-guard] frames op_pc={op_pc}");
        }
        return Ok(NumberedHelperGuard::Frames(parent_frames));
    }
    let refused = DispatchError::OrthodoxSubWalkTraceUnsupported {
        pc: op_pc,
        symbolic: 0,
    };
    let (chain_has_effect, outer_index) = {
        let session = ctx.session.borrow();
        let helper_levels = session
            .framestack
            .iter()
            .rev()
            .take_while(|frame| frame.is_helper_level())
            .count();
        let outer_index = session.framestack.len() - helper_levels;
        if session.framestack.get(outer_index).is_none() {
            return Err(refused);
        }
        (numbered_helper_chain_has_effect(&session), outer_index)
    };
    if chain_has_effect {
        // The residual already ran. CALL-entry collapse would re-enter
        // the Python CALL and run the callback twice (`blackhole.py`
        // `convert_and_run_from_pyjitpl` copies `MIFrame.pc`). Forward
        // `capture_resumedata` still numbers the live helper
        // (`pyjitpl.py`). A carrier walk that numbers a blocked
        // innermost remaining body is `bhimpl_cast_ptr_to_int`.
        // A declined residual (`fbw_mark_unjournaled_effect`) is recorded
        // and runs in compiled code before the guard as well.
        let (sections_have_markers, trailing_blocker) = blocker_facts.unwrap_or_else(|| {
            let (m, _, t) = numbered_helper_sections_blocker_free(ctx, &parent_frames);
            (m, t)
        });
        // `_establish_nullity` `generate_guard(GUARD_NONNULL, resumepc=orgpc)`:
        // the trailing_blocker is the not-taken arm of `goto_if_not_ptr_iszero`
        // after a recorded may-force residual. Number the live helper anyway.
        let nullity_guard = matches!(
            ctx.trace_ctx.last_guard_opcode(),
            Some(OpCode::GuardNonnull | OpCode::GuardIsnull)
        );
        if python_chain_complete
            && sections_have_markers
            && (nullity_guard || !(ctx.fbw_mode.carrier_resume && trailing_blocker))
        {
            return Ok(NumberedHelperGuard::Frames(parent_frames));
        }
        if fbw_debug_abort_enabled() {
            eprintln!(
                "[numbered-helper-guard] refuse op_pc={op_pc} carrier={} \
                 trailing_blocker={trailing_blocker} nullity={nullity_guard}",
                ctx.fbw_mode.carrier_resume
            );
        }
        return Err(refused);
    }
    if fbw_debug_abort_enabled() {
        eprintln!("[numbered-helper-guard] collapse op_pc={op_pc} runnable={runnable}");
    }
    let session = ctx.session.borrow();
    let Some(outer) = session.framestack.get(outer_index) else {
        return Err(refused);
    };
    match &outer.helper_call_entry {
        HelperCallEntry::Unavailable => Err(refused),
        HelperCallEntry::CallerBoundary => Ok(NumberedHelperGuard::CallerBoundary),
        HelperCallEntry::Frame(entry) => {
            let mut frames: Vec<InlineParentFrame> =
                framestack_resume_parent_frames(&session.framestack[..outer_index]);
            frames.push((**entry).clone());
            Ok(NumberedHelperGuard::Frames(frames))
        }
    }
}

/// The paused callers of the numbered transparent helper this walk is inside.
/// `None` when a guard here could not number the helper's own section.
fn numbered_helper_parents<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Option<Vec<InlineParentFrame>> {
    if !(ctx.fbw_mode.inline_subwalk && ctx.fbw_mode.transparent_helper_subwalk)
        || ctx.session.borrow().helper_chain() != HelperChain::Numbered
        || !ctx.trace_ctx.vable_snapshot_buildable()
    {
        return None;
    }
    let parent_frames = framestack_resume_parent_frames(&ctx.session.borrow().framestack);
    // Same Python-portal check `walker_capture_transparent_helper_snapshot`
    // makes on the outermost numbered section.
    parent_frames
        .first()
        .is_some_and(python_resume_frame)
        .then_some(parent_frames)
}

/// Whether the blackhole can run what is left of the numbered helper chain
/// once a residual that cannot raise has returned to `post_call_pc`.
///
/// `do_residual_call` (`pyjitpl.py`) records no guard after such a call, and
/// `handle_residual_call` (`jtransform.py`) emits no `-live-` for one, so
/// there is no section to number at `post_call_pc`: a later abort continues
/// from the live registers (`_copy_data_from_miframe`), and a later guard has
/// its own `-live-`. Only the remaining bodies matter.
pub(crate) fn helper_continues_after_call<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    post_call_pc: usize,
) -> bool {
    let Some(mut frames) = numbered_helper_parents(ctx) else {
        return false;
    };
    let Some(jitcode_index) = ctx.fbw_mode.transparent_helper_jitcode_index else {
        return false;
    };
    let innermost = helper_section_at(jitcode_index as u32, post_call_pc, Vec::new());
    drop_duplicate_helper_images(&mut frames, std::slice::from_ref(&innermost));
    frames.push(innermost);
    let (sections_have_markers, any_blocker, _) =
        numbered_helper_sections_blocker_free(ctx, &frames);
    sections_have_markers && !any_blocker
}

/// True when a may-force residual at `op_pc` inside a numbered transparent
/// helper will have its post-call `GUARD_NOT_FORCED` / `GUARD_NO_EXCEPTION`
/// take [`NumberedHelperGuard::Frames`] through the `runnable` condition,
/// and every helper section those later guards would number is
/// blocker-free ([`numbered_helper_sections_blocker_free`]).
///
/// The decline in `try_execute_residual_call_via_executor_inner` is a
/// pre-check: it must agree with the capture that follows the recorded call
/// (`capture_resumedata` on the helper `MIFrame`), or the callback runs
/// twice. A later plain guard (`after_residual_call=false`) runs
/// [`helper_resume_reaches_blocker`] on every numbered section; refusing
/// it after the callback has executed rewinds that Python code
/// (`RDict::ll_keyhash_custom` / `ll_keyeq_custom`). Admission therefore requires the
/// same scan now. The innermost section is the helper at `post_call_pc`;
/// its remaining-body scan, and the whole-body callee summaries
/// [`helper_resume_reaches_blocker`] consults, cover every helper the
/// remaining body can still enter.
///
/// Note: callable `inline_call_*` callees run natively in the blackhole
/// (`bhimpl_inline_call_*`), so `numbered_helper_sections_blocker_free`
/// counts only their possible effect. The walker preserves that invariant
/// dynamically in `run_inline_call_subwalk` by residualizing any published
/// callee whose own body reaches a resume blocker once the numbered chain
/// has executed an unrewindable effect.
///
/// `post_call_pc` is the residual's next jitcode pc — the same value
/// the later `ctx.live_after_jit_pc = op.next_pc` assigns before those
/// guards are captured — so this numbers the helper section at the
/// post-call `-live-` (`do_residual_call` captures with `MIFrame.pc`
/// already there). `pending_result` is the destination
/// `make_result_of_lastop` (`pyjitpl.py`) writes after the call; the real
/// capture in [`numbered_helper_guard_resume`] passes `None`. Any `Err` is
/// false. Reads the walk; does not write the trace or session.
pub(crate) fn helper_may_force_resumes_in_frame<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    post_call_pc: usize,
    pending_result: Option<(char, usize)>,
) -> bool {
    let Some(parent_frames) = numbered_helper_parents(ctx) else {
        return false;
    };
    // Scope `walker_capture_snapshot_for_last_guard` builds for the
    // `GUARD_NOT_FORCED` after a recorded `CALL_MAY_FORCE_*`: default, then
    // `residual_call_catch_resume` because that guard opcode is in the
    // after-residual family (`walker_capture_snapshot_for_last_guard_scoped`).
    let scope = GuardCaptureScope {
        residual_call_catch_resume: true,
        ..GuardCaptureScope::default()
    };
    match numbered_helper_runnable_frames(
        ctx,
        op_pc,
        /*after_residual_call=*/ true,
        &scope,
        parent_frames,
        post_call_pc,
        pending_result,
    ) {
        Ok((frames, runnable, _, _)) => {
            let (sections_have_markers, any_blocker, _) =
                numbered_helper_sections_blocker_free(ctx, &frames);
            runnable && sections_have_markers && !any_blocker
        }
        Err(_) => false,
    }
}

/// Trailing `-live-` after a helper CALL.
///
/// `jtransform.py` `handle_regular_call` / `handle_residual_call` emit
/// `[inline_call|residual_call, -live-]`. After `_get_opimpl_method`
/// decodes the CALL, `MIFrame.pc` sits on that trailing marker
/// (`pyjitpl.py` `MIFrame.perform_call`). That is the
/// `after_residual_call=True` coordinate (`get_list_of_active_boxes`
/// `pc = self.pc`). A plain guard must not adopt it
/// ([`helper_plain_guard_resume_pc`]).
#[cfg(test)]
pub(crate) fn helper_call_trailing_live(payload: &crate::PyJitCode, op_pc: usize) -> Option<usize> {
    let call = crate::jitcode_runtime::decode_op_at(payload.jitcode.code.as_slice(), op_pc)?;
    if !crate::jitcode_runtime::is_python_call_jit_op(call.opname) {
        return None;
    }
    inline_call_return_marker(payload, op_pc)
        .or_else(|| trailing_live_marker(payload, op_pc))
        .filter(|&pc| {
            payload
                .jitcode
                .can_decode_live_vars(pc, crate::state::op_live())
        })
}

/// Resume pc for a plain (`after_residual_call=false`) guard inside a helper.
///
/// `generate_guard(resumepc=orgpc)` / `capture_resumedata` (`pyjitpl.py`)
/// keep the guard on the op it belongs to. `get_list_of_active_boxes`
/// then reads the `-live-` immediately before that op
/// (`pc = self.pc - SIZE_LIVE_OP`). A CALL often has ops between the last
/// `-live-` and the CALL (`new_array_clear` / `setarrayitem_gc` then
/// `inline_call` in `get_and_call_function`); `jitcode.py`
/// `get_live_vars_info` would `_missing_liveness` at the CALL itself.
/// The last `-live-` at or before the CALL is the same sticky
/// `live_before_jit_pc` the Python path already publishes for `GuardValue`
/// (`walker_capture_snapshot_for_last_guard_impl`). Blackhole starts there
/// and runs forward through the still-unexecuted CALL (`blackhole.py`
/// `_copy_data_from_miframe`). The CALL's trailing `-live-` is the
/// `after_residual_call=True` coordinate; using it would skip the
/// unexecuted call (`pyjitpl.py` `generate_guard(resumepc=orgpc)`).
pub(crate) fn helper_plain_guard_resume_pc(
    payload: &crate::PyJitCode,
    op_pc: usize,
) -> Option<usize> {
    let op_live = crate::state::op_live();
    let adjacent = plain_guard_resume_jitcode_pc(payload, op_pc);
    if adjacent >= 0 {
        let pc = adjacent as usize;
        if pc <= op_pc && payload.jitcode.can_decode_live_vars(pc, op_live) {
            return Some(pc);
        }
    }
    live_marker_at_or_before(payload, op_pc)
        .filter(|&pc| pc <= op_pc && payload.jitcode.can_decode_live_vars(pc, op_live))
}

/// Whether a plain guard at `op_pc` has a resume coordinate in the helper
/// this walk is inside. Reads the walk; does not write the trace or session.
pub(crate) fn helper_plain_guard_resumes_in_frame<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
) -> bool {
    helper_innermost_resume_frame(
        ctx,
        op_pc,
        /*after_residual_call=*/ false,
        &GuardCaptureScope::default(),
        usize::MAX,
        None,
    )
    .is_ok()
}

/// Innermost helper section at the guard's own jitcode coordinate.
///
/// Same coordinate rule as the Python path: `carried_resume_jit_pc`, else
/// `after_residual_resume_jitcode_pc`, else
/// [`helper_plain_guard_resume_pc`]. Box count must equal
/// `frame_value_count_at`, minus the pending result slot when the
/// admission probe omits it.
fn helper_innermost_resume_frame<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    after_residual_call: bool,
    scope: &GuardCaptureScope,
    live_after_jit_pc: usize,
    pending_result: Option<(char, usize)>,
) -> Result<InlineParentFrame, DispatchError> {
    let Some(jitcode_index) = ctx.fbw_mode.transparent_helper_jitcode_index else {
        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
    };
    let Some(pjc) = crate::state::pyjitcode_for_jitcode_index(jitcode_index as i32) else {
        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
    };
    if pjc.jitcode.code.is_empty() {
        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
    }
    let helper_jitcode_pc: usize = if let Some(carried) = scope.carried_resume_jit_pc {
        carried
    } else if after_residual_call {
        after_residual_resume_jitcode_pc(&pjc, op_pc, None, live_after_jit_pc)
            .ok_or(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc })?
    } else {
        helper_plain_guard_resume_pc(&pjc, op_pc)
            .ok_or(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc })?
    };
    if !pjc
        .jitcode
        .can_decode_live_vars(helper_jitcode_pc, crate::state::op_live())
    {
        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
    }
    // `do_residual_call` (`pyjitpl.py`) writes the result with
    // `make_result_of_lastop` after the call. The admission probe omits
    // that not-yet-produced slot from the post-call live window.
    let (boxes, skipped_pending_result) = collect_callee_active_boxes_excluding(
        ctx.registers_i,
        ctx.registers_r,
        ctx.registers_f,
        jitcode_index as u32,
        op_pc,
        helper_jitcode_pc as i32,
        pending_result,
    )?;
    let expected =
        crate::state::frame_value_count_at(jitcode_index as i32, helper_jitcode_pc as i32)
            - usize::from(skipped_pending_result);
    if boxes.len() != expected {
        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
    }
    Ok(helper_section_at(
        jitcode_index as u32,
        helper_jitcode_pc,
        boxes,
    ))
}

/// The section of a helper `MIFrame` whose pc is `pc`.
fn helper_section_at(jitcode_index: u32, pc: usize, boxes: Vec<OpRef>) -> InlineParentFrame {
    InlineParentFrame::from(InlineParentFrameData {
        jitcode_index,
        call_jitcode_pc: None,
        helper_entry_call_pc: None,
        resume_pc: Some(pc),
        call_stack_overrides: Vec::new(),
        blackhole: None,
        resume_coord: ParentResumeCoord::Backxlat(pc),
        resume_marker_jit_pc: Some(pc),
        boxes,
        registers_r: None,
        registers_i: None,
        registers_f: None,
        frame_state: None,
        caller_py_pc: None,
        result_slot: CallResultSlot::Unknown,
    })
}

/// Live boxes for one paused parent at the pc the snapshot will publish.
///
/// `ResumeDataLoopMemo.number` writes `jitcode_index, pc, [tagged...]` and
/// `rebuild_from_numbering` splits that stream with `frame_value_count_at`
/// at the same pc. `frame.boxes` is the image the caller-frame constructor
/// collected with the pending call result nulled
/// (`MIFrame.get_list_of_active_boxes`, `in_a_call`); the paused banks hold
/// the restored register, so they are not re-read here. An image whose
/// length disagrees with the decoder's count is refused, so a parent cannot
/// donate a tagged value into the next frame header.
fn boxes_matching_resume_liveness<'a>(
    frame: &'a InlineParentFrame,
    pc_word: u32,
    op_pc: usize,
) -> Result<&'a [OpRef], DispatchError> {
    let expected = crate::state::frame_value_count_at(frame.jitcode_index as i32, pc_word as i32);
    // No box is invented for a slot the image does not hold: a section of
    // the wrong length cannot be numbered, so the guard is not recorded.
    let boxes = frame.active_boxes()?;
    if boxes.len() != expected {
        // A helper whose live-vars table has no row at this word still
        // carries the `in_a_call` image collected at pause. An empty
        // expected count must not donate those boxes into the next
        // section header (`ResumeDataLoopMemo.number`).
        let helper = crate::state::jitcode_is_transparent_helper(frame.jitcode_index as i32);
        if helper && expected == 0 {
            return Ok(&[]);
        }
        return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
    }
    Ok(boxes)
}

/// `typeobject.py W_TypeObject.descr_call` after `get_and_call_args`:
/// `opimpl_jit_merge_point` records `CALL_ASSEMBLER` while `descr_call` is
/// still the current frame, so `capture_resumedata` (`pyjitpl.py`) includes
/// that level with `__init__`'s result already written. A force resumes there,
/// runs the None check, and returns `w_newobject`. Pyre's walker synthesises
/// the type call, so this capture plants `ctor_continuation`'s assembler
/// resume above the callers with both boxes live. The instance is not in the
/// caller's dest yet: the tail's `ref_return` writes it.
fn walker_capture_constructor_assembler_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    instance: OpRef,
    init_result: OpRef,
    caller: Option<InlineParentFrame>,
) -> Result<(), DispatchError> {
    let tail = super::ctor_continuation_assembler_parent_frame(instance, init_result)
        .ok_or(DispatchError::callee_inline_unsupported(op_pc))?;
    walker_capture_assembler_continuation_guard(ctx, op_pc, tail, caller)
}

/// Operator-tail residual after the inlined dunder has returned: the tail's
/// after-call `-live-` names the residual answer, as `MIFrame.execute_varargs`
/// writes it before capturing `GUARD_NO_EXCEPTION` (pyjitpl.py). A failing
/// `GUARD_EXCEPTION` carries the exception and the blackhole continues from
/// that coordinate (`descroperation.py` `len` after `_len`: `index` then
/// `_check_len_result`). Resume at the first `-live-` would re-run the tail
/// helper; resume at the caller's CALL would re-enter the dunder.
fn walker_capture_operator_tail_after_call_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    tail: crate::operator_continuation::OperatorTail,
    mut caller: InlineParentFrame,
    answer: OpRef,
) -> Result<(), DispatchError> {
    let after_call = crate::operator_continuation::after_call_pc(tail)
        .ok_or(DispatchError::callee_inline_unsupported(op_pc))?;
    let mut tail_frame = super::operator_continuation_parent_frame(tail, &[])
        .ok_or(DispatchError::callee_inline_unsupported(op_pc))?;
    tail_frame.resume_pc = Some(after_call);
    tail_frame.resume_coord = ParentResumeCoord::Backxlat(after_call);
    tail_frame.resume_marker_jit_pc = Some(after_call);
    tail_frame.boxes = vec![answer];
    tail_frame.result_slot = call_result_slot(tail_frame.jitcode_index, after_call, 1);
    refresh_paused_parent_blackhole(&mut caller);
    let mut parent_frames = {
        let session = ctx.session.borrow();
        framestack_resume_parent_frames(&session.framestack)
    };
    parent_frames.push(caller);
    parent_frames.push(tail_frame);
    walker_capture_transparent_helper_snapshot(ctx, op_pc, parent_frames, GuardStampTarget::LastOp)
}

/// `generator.py GeneratorOrCoroutine._send_ex` after `_invoke_execute_frame`:
/// `opimpl_jit_merge_point` records `CALL_ASSEMBLER` in the `_send_ex` frame
/// (`finishframe` popped only the recursive portal). A force resumes there,
/// runs `frame_finished_execution`, and either yields the portal result or
/// collapses a finished frame to null. Pyre's walker synthesises `_send_ex`,
/// so this capture plants `send_ex_continuation`'s assembler resume above
/// the FOR_ITER caller with the portal result in the pending slot.
fn walker_capture_send_ex_assembler_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    generator: OpRef,
    pending: OpRef,
    caller: Option<InlineParentFrame>,
) -> Result<(), DispatchError> {
    let Some(mut tail) = super::send_ex_continuation_parent_frame(generator) else {
        return Err(DispatchError::callee_inline_unsupported(op_pc));
    };
    match tail.boxes.first_mut() {
        Some(slot) => *slot = pending,
        None => return Err(DispatchError::callee_inline_unsupported(op_pc)),
    }
    walker_capture_assembler_continuation_guard(ctx, op_pc, tail, caller)
}

/// Paused callers, then a synthesised assembler-resume tail as the innermost
/// parent. Constructor and send_ex `CALL_ASSEMBLER` share this capture:
/// `do_recursive_call` records the call in the frame that `finishframe`
/// left on top (`pyjitpl.py` `opimpl_jit_merge_point`).
pub(crate) fn walker_capture_assembler_continuation_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    tail: InlineParentFrame,
    caller: Option<InlineParentFrame>,
) -> Result<(), DispatchError> {
    let mut parent_frames = {
        let session = ctx.session.borrow();
        framestack_resume_parent_frames(&session.framestack)
    };
    // `capture_resumedata` walks every `MetaInterp.framestack` entry.
    // The constructor path passes the rooted `InlineParentFrame` taken
    // before `InlineFrameGuard` dropped `__init__`; flattening `.parents`
    // alone omits that current session frame. A walk without one still
    // asks `compute_inline_caller_frame`.
    if let Some(mut caller) = caller {
        refresh_paused_parent_blackhole(&mut caller);
        parent_frames.push(caller);
    } else {
        match compute_inline_caller_frame(ctx, op_pc) {
            Ok(mut caller) => {
                refresh_paused_parent_blackhole(&mut caller);
                parent_frames.push(caller);
            }
            Err(_) if ctx.fbw_mode.snapshot_sym.is_null() => {}
            Err(_) => return Err(DispatchError::callee_inline_unsupported(op_pc)),
        }
    }
    parent_frames.push(tail);
    walker_capture_transparent_helper_snapshot(ctx, op_pc, parent_frames, GuardStampTarget::LastOp)
}

/// Resume word of a paused parent, including a helper whose `-live-` is
/// not a Python `pc_map` startpoint (`capture_resumedata` still numbers
/// every `framestack` frame). `resolve_resume_pc_with_jitcode_pc` is the
/// Python path; a helper falls back to the carried marker itself.
fn parent_resume_pc_word(frame: &InlineParentFrame) -> Option<u32> {
    let word = frame
        .resume_marker_jit_pc
        .or(frame.resume_pc)
        .map(|m| m as i32)
        .unwrap_or(majit_ir::resumedata::NO_JITCODE_PC);
    let payload = crate::state::pyjitcode_for_jitcode_index(frame.jitcode_index as i32)?;
    if let Some(offset) = payload.resolve_resume_pc_with_jitcode_pc(word, crate::state::op_live()) {
        return Some(offset as u32);
    }
    if word < 0 {
        return None;
    }
    let helper = payload.code_ptr.is_null()
        || crate::state::jitcode_is_transparent_helper(frame.jitcode_index as i32);
    helper.then_some(word as u32)
}

/// Number a helper-guard snapshot: paused callers outermost-first, then
/// the helper itself when the caller appended that innermost section.
///
/// `parent_frames` is the whole framestack's paused levels flattened in
/// order, so a level that ran between two frames arrives already at its own
/// depth — `descr_call`'s tail, held on the `__init__` frame that owns it,
/// reaches here as `[caller, tail, __init__]` without this path inserting
/// anything. Nothing here may re-position a level relative to the innermost
/// callee; a helper descent is not that callee's depth. The outermost
/// section must name a Python `CodeObject`: a helper-only numbering would
/// make the helper the vable portal frame (`rebuild_from_resumedata`).
/// The framestack a guard captures once `finishframe` popped the callee: the
/// paused callers, the innermost with `result` in the slot
/// `make_result_of_lastop` writes (`pyjitpl.py do_residual_call`, which
/// records `GUARD_NOT_FORCED` after it). A deopt resumes in the caller past
/// its call instead of re-entering the callee the call already ran.
fn walker_capture_finished_callee_snapshot<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    result: OpRef,
) -> Result<(), DispatchError> {
    let mut parent_frames = finished_callee_parent_frames(ctx)
        .ok_or(DispatchError::callee_inline_unsupported(op_pc))?;
    if let Some(caller) = parent_frames.last_mut()
        && let CallResultSlot::At(idx) = caller.result_slot
    {
        caller.boxes[idx] = result;
    }
    walker_capture_transparent_helper_snapshot(ctx, op_pc, parent_frames, GuardStampTarget::LastOp)
}

/// The paused callers [`walker_capture_finished_callee_snapshot`] captures,
/// or `None` when the innermost one does not say where its call's result
/// goes.
pub(crate) fn finished_callee_parent_frames<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
) -> Option<Vec<InlineParentFrame>> {
    let mut parent_frames = {
        let session = ctx.session.borrow();
        framestack_resume_parent_frames(&session.framestack)
    };
    let caller = parent_frames.last_mut()?;
    caller.materialize_boxes().ok()?;
    if caller.result_slot == CallResultSlot::Unknown {
        if super::fbw_debug_abort_enabled() {
            eprintln!(
                "[fbw-finished-callee] result slot unknown: jitcode={} marker={:?}",
                caller.jitcode_index, caller.resume_marker_jit_pc
            );
        }
        return None;
    }
    if !ctx.trace_ctx.vable_snapshot_buildable() {
        return None;
    }
    Some(parent_frames)
}

/// `opencoder.py` `_ensure_parent_resumedata` numbers each `framestack`
/// `MIFrame` once. `sections` are the live helper `MIFrame`s (outermost
/// ancestor first, innermost last). Paused-caller images stop at the last
/// numbered caller, so the trailing helper images match a prefix of
/// `sections`; drop that suffix of images (and a numbered innermost image).
/// Outer images stay.
pub(crate) fn drop_parent_images_of_live_helper_sections(
    parents: &mut Vec<InlineParentFrame>,
    sections: &[(u32, u32, u32, Vec<OpRef>)],
    is_transparent_helper: impl Fn(u32) -> bool,
) {
    let Some(inner) = sections.last() else {
        return;
    };
    if parents.last().is_some_and(|last| {
        is_transparent_helper(last.jitcode_index) && last.jitcode_index == inner.0
    }) {
        parents.pop();
    }
    let start = parents
        .iter()
        .rposition(|p| !is_transparent_helper(p.jitcode_index))
        .map_or(0, |i| i + 1);
    let images = &parents[start..];
    let drop_n = (1..=images.len().min(sections.len()))
        .rev()
        .find(|&n| {
            images[images.len() - n..]
                .iter()
                .zip(&sections[..n])
                .all(|(p, s)| p.jitcode_index == s.0)
        })
        .unwrap_or(0);
    parents.truncate(parents.len() - drop_n);
}

fn drop_duplicate_helper_images(parents: &mut Vec<InlineParentFrame>, live: &[InlineParentFrame]) {
    let sections: Vec<(u32, u32, u32, Vec<OpRef>)> = live
        .iter()
        .map(|frame| (frame.jitcode_index, 0, 0, Vec::new()))
        .collect();
    drop_parent_images_of_live_helper_sections(parents, &sections, |i| {
        crate::state::jitcode_is_transparent_helper(i as i32)
    });
}

fn walker_capture_transparent_helper_snapshot<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    mut parent_frames: Vec<InlineParentFrame>,
    guard_stamp: GuardStampTarget,
) -> Result<(), DispatchError> {
    if parent_frames.is_empty() || !ctx.trace_ctx.vable_snapshot_buildable() {
        return Err(DispatchError::callee_inline_unsupported(op_pc));
    }
    // `pyjitpl.py` `get_list_of_active_boxes(in_a_call=True)` dest-cleared
    // leftovers are valid only when a deeper section exists
    // (`blackhole.py` `_setup_return_value_r`). An innermost leftover
    // publishes NULL as the CALL dest. Collapse to the CALL entry so
    // the blackhole re-executes the CALL; refuse when that image cannot
    // be built without replaying a helper-reached effect.
    if parent_frames
        .last()
        .is_some_and(innermost_python_in_a_call_leftover)
    {
        let refused = DispatchError::OrthodoxSubWalkTraceUnsupported {
            pc: op_pc,
            symbolic: 0,
        };
        if ctx.fbw_mode.transparent_helper_subwalk && !helper_guard_effect_since_call(ctx) {
            if fbw_debug_abort_enabled() {
                eprintln!("[looked-inside-guard] collapse op_pc={op_pc}");
            }
            parent_frames = collapse_helper_guard_to_call_entry_frames(ctx, op_pc)?;
            if parent_frames
                .last()
                .is_some_and(innermost_python_in_a_call_leftover)
            {
                if fbw_debug_abort_enabled() {
                    eprintln!("[looked-inside-guard] collapse-leftover op_pc={op_pc}");
                }
                return Err(refused);
            }
        } else {
            if fbw_debug_abort_enabled() {
                eprintln!("[looked-inside-guard] refuse op_pc={op_pc}");
            }
            return Err(refused);
        }
    }
    // A helper-only chain would publish the helper as the jitdriver
    // virtualizable (`consume_vable_info`). Keep that on a Python portal.
    // A Python framestack with no helper levels — including a test skeleton
    // whose `code_ptr` is null — is the same path as main and does not
    // apply this. `walker_capture_snapshot_for_last_guard_impl` already
    // treats `!transparent_helper_subwalk` as `HelperChain::NoHelper`.
    let helper_chain = if ctx.fbw_mode.transparent_helper_subwalk {
        ctx.session.borrow().helper_chain()
    } else {
        HelperChain::NoHelper
    };
    if helper_chain != HelperChain::NoHelper
        && !parent_frames.first().is_some_and(|outer| {
            crate::state::jitcode_has_nonnull_code_ptr(outer.jitcode_index as i32)
        })
    {
        return Err(DispatchError::callee_inline_unsupported(op_pc));
    }
    // `capture_resumedata` snapshots `virtualizable_boxes` as
    // `_opimpl_setfield_vable` / `write_box_at` left them; the blackhole
    // re-executes from the guard and writes the arm's own vsd
    // (`bhimpl_setfield_vable_i`).
    // `capture_resumedata` numbers every `MetaInterp.framestack` level in one
    // `ResumeDataLoopMemo` pass (`resume.py` `number`). Each section's tagged
    // values are the live boxes at that frame's published pc, so the length
    // agrees with `get_current_position_info` / `frame_value_count_at` when
    // cranelift rebuilds the numbering. A stored `in_a_call` image whose
    // length differs from that window refuses the capture.
    if guard_resume_pc_probe_enabled() {
        let mut frames: Vec<(u32, u32, u32, &[OpRef])> = Vec::with_capacity(parent_frames.len());
        for frame in &parent_frames {
            let pc_word = match parent_resume_pc_word(frame) {
                Some(word) => word,
                None => {
                    return Err(DispatchError::GuardResumeCoordinateUnavailable { pc: op_pc });
                }
            };
            let py_pc = if crate::state::jitcode_is_transparent_helper(frame.jitcode_index as i32)
                || crate::state::pyjitcode_for_jitcode_index(frame.jitcode_index as i32)
                    .is_some_and(|pjc| pjc.code_ptr.is_null())
            {
                u32::MAX
            } else if matches!(frame.resume_coord, ParentResumeCoord::CallFallthrough(_)) {
                resolve_parent_resume_py_pc(frame)
                    .unwrap_or(forward_snapshot_py_pc(frame.jitcode_index, pc_word)?)
            } else {
                forward_snapshot_py_pc(frame.jitcode_index, pc_word)?
            };
            let boxes = boxes_matching_resume_liveness(frame, pc_word, op_pc)?;
            frames.push((frame.jitcode_index, pc_word, py_pc, boxes));
        }
        let names: Vec<String> = frames
            .iter()
            .map(|(jitcode_index, pc_word, py_pc, boxes)| {
                let pjc = crate::state::pyjitcode_for_jitcode_index(*jitcode_index as i32);
                let jc_name = pjc
                    .as_ref()
                    .map(|p| p.jitcode.name().to_string())
                    .unwrap_or_default();
                let (opname, pred) = pjc
                    .as_ref()
                    .map(|p| {
                        let slice = p.jitcode.code.as_slice();
                        let here = crate::jitcode_runtime::decode_op_at(slice, *pc_word as usize)
                            .map(|op| op.opname.to_string())
                            .unwrap_or_else(|| "-".into());
                        let pred = crate::jitcode_runtime::decoded_ops(slice)
                            .find(|op| op.next_pc == *pc_word as usize)
                            .map(|op| op.opname.to_string())
                            .unwrap_or_else(|| "-".into());
                        (here, pred)
                    })
                    .unwrap_or_else(|| ("-".into(), "-".into()));
                format!(
                    "{jc_name}@{pc_word}/{opname}<{pred}/py={py_pc}/n={}",
                    boxes.len()
                )
            })
            .collect();
        eprintln!(
            "[guard-pc] helper-frames op_pc={op_pc} n={} [{}]",
            frames.len(),
            names.join(" | ")
        );
    }
    let mut scratch = CaptureScratch::take(ctx.session);
    fill_vable_vref_into(ctx.trace_ctx, &mut scratch.vable, &mut scratch.vref);
    match guard_stamp {
        GuardStampTarget::LastOp => ctx.trace_ctx.capture_snapshot_for_last_guard_from_frames(
            &parent_frames,
            &scratch.vable,
            &scratch.vref,
        ),
    }
}

/// A post-return guard on an inlined operator dunder's result.
///
/// `descroperation.py` checks the box AFTER the call, in the caller
/// level (`format` `isinstance_w`, `len` `_check_len_result`, `is_true`
/// bool-ness, `binop_impl` last-arm NotImplemented). The compiled pin must
/// resume in `OperatorTail` with the result as the tail's pending return
/// (`_setup_return_value_r`), not at the caller's CALL / FORMAT_WITH_SPEC /
/// BINARY_OP `op.pc` — that coordinate re-runs the dunder. Every guard on
/// the dunder result before the destination write goes through this helper.
pub(crate) fn walker_emit_operator_tail_result_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    tail: crate::operator_continuation::OperatorTail,
    caller: &InlineParentFrame,
    result: OpRef,
    opcode: OpCode,
    args: &[OpRef],
    receiver: Option<OpRef>,
) -> Result<(), DispatchError> {
    let subject = args.first().copied();
    if subject.is_some_and(|arg| arg.is_constant()) {
        if opcode == OpCode::GuardClass
            && let Some(subject) = subject
        {
            ctx.trace_ctx.heap_cache_mut().class_now_known(subject);
        }
        return Ok(());
    }
    // `MIFrame.opimpl_guard_class` records nothing when `is_class_known`.
    // A prior pin already proved `ob_type`, so repeating `GuardClass` is
    // dead weight and would mark the class known before a later typed
    // unbox, suppressing that helper's tagged-pointer test.
    if opcode == OpCode::GuardClass
        && let Some(subject) = subject
        && ctx.trace_ctx.heap_cache().is_class_known(subject)
    {
        return Ok(());
    }
    stamp_guard_value_concrete(ctx.trace_ctx, opcode, args);
    ctx.trace_ctx.record_guard(opcode, args);
    if opcode == OpCode::GuardClass
        && let Some(subject) = subject
    {
        ctx.trace_ctx.heap_cache_mut().class_now_known(subject);
    }
    census_record("OperatorTailResultGuard");
    if fbw_debug_abort_enabled() {
        eprintln!(
            "[operator-tail-result-guard] tail={} opcode={opcode:?}",
            tail.name()
        );
    }
    walker_capture_operator_tail_result_guard(ctx, op_pc, tail, caller.clone(), result, receiver)
}

/// Snapshot the last guard at `tail`'s resume `-live-`, with the first call's
/// result as the pending return, below `caller` paused past its opcode.
fn walker_capture_operator_tail_result_guard<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    op_pc: usize,
    tail: crate::operator_continuation::OperatorTail,
    mut caller: InlineParentFrame,
    result: OpRef,
    receiver: Option<OpRef>,
) -> Result<(), DispatchError> {
    refresh_paused_parent_blackhole(&mut caller);
    let mut tail_frame = super::operator_continuation_parent_frame(tail, receiver.as_slice())
        .ok_or(DispatchError::callee_inline_abort(op_pc, true))?;
    // r0 is the dunder result. Format keeps the receiver in boxes[1].
    // TypeCallNew keeps the `(w_type, *args)` tuple; BinopLast keeps the
    // `(lhs, rhs, w_op_tag)` operand tuple.
    tail_frame.boxes[0] = result;
    // `capture_resumedata` walks every `MetaInterp.framestack` entry.
    // `walker_capture_transparent_helper_snapshot` takes the same
    // outermost-first chain: enclosing paused parents, then the immediate
    // caller, then the operator tail. When FORMAT_WITH_SPEC / len / bool
    // sits inside an already-inlined Python callee, dropping the portal
    // and other ancestors would resume without that callee's caller.
    let mut parent_frames = {
        let session = ctx.session.borrow();
        framestack_resume_parent_frames(&session.framestack)
    };
    parent_frames.push(caller);
    parent_frames.push(tail_frame);
    walker_capture_transparent_helper_snapshot(ctx, op_pc, parent_frames, GuardStampTarget::LastOp)
}

/// Emit a multi-frame inline guard snapshot (#68): the inlined callee's OWN
/// (top/innermost) frame built from the live sub-walk register banks, plus the
/// pre-computed paused caller frame(s) on the walk framestack. Frame
/// order is OUTERMOST-FIRST (`recorder.rs` / `build_resumed_frames`
/// `eval.rs`): the parent chain followed by the callee top frame.  The
/// stale doc on `capture_snapshot_for_last_guard_multi_frame_with_vable_vref`
/// claiming `frames[0]=top` is wrong — the function writes frames verbatim.
pub(crate) fn walker_capture_multi_frame_inline_snapshot<Sym: WalkSym>(
    ctx: &mut WalkContext<'_, '_, Sym>,
    callee_op_pc: usize,
    after_residual_call: bool,
    parent_frames: Vec<InlineParentFrame>,
    scope: GuardCaptureScope,
    // The `_nonstandard_virtualizable` promote guard is not the last recorded op
    // (`emit_force_virtualizable` records GETFIELD_GC / PTR_NE / COND_CALL after
    // it), so its caller stamps the resume position on the last *guard* op.
    // Straight-line / branch inline guards ARE the last op and pass `LastOp`.
    guard_stamp: GuardStampTarget,
) -> Result<(), DispatchError> {
    if ctx.fbw_mode.transparent_helper_subwalk {
        // `pyjitpl.py` `MetaInterp.capture_resumedata` / `opencoder.py`
        // `Trace.capture_resumedata` number every `MIFrame`, including the
        // innermost executing helper. A CallResult helper is numbered with
        // paused callers plus live helper sections
        // (`looked_inside_helper_resume_frames`, `call_entry_parent=false`):
        // `blackhole.py` `_setup_return_value_r` fills the CALL dest from
        // the helper section.
        // A CALL-entry parent (`Backxlat`) keeps the CALL-entry image because
        // the parent walk owns the conversion, e.g.
        // `binary_slice_values_inner` → `w_str_from_storage_and_length`,
        // `W_ListObject.descr_pop` around `w_list_pop_end_inner`.
        // A `Converted` / `CalleePrologue` return, a converted driver ancestor or a
        // `call_entry_helper_chain` walk is not the CALL's result
        // (`unpublished_helper_resumes_at_call_entry`), as in the NoHelper arm.
        let parent_frames = if !unpublished_helper_resumes_at_call_entry(ctx) {
            match looked_inside_helper_resume_frames(
                ctx,
                callee_op_pc,
                after_residual_call,
                &scope,
                parent_frames.clone(),
                false,
            ) {
                Ok(frames) => frames,
                Err(err) => {
                    if fbw_debug_abort_enabled() {
                        eprintln!(
                            "[looked-inside-guard] frames-err site=multiFrame op_pc={callee_op_pc} err={err:?}"
                        );
                    }
                    parent_frames
                }
            }
        } else {
            parent_frames
        };
        return walker_capture_transparent_helper_snapshot(
            ctx,
            callee_op_pc,
            parent_frames,
            guard_stamp,
        );
    }
    if !ctx.trace_ctx.vable_snapshot_buildable() {
        return Err(DispatchError::GuardSnapshotVableUntyped { pc: callee_op_pc });
    }
    // Callee (top/innermost) frame: map the guard's jitcode pc to the callee's
    // own Python pc, read liveness from the live sub-walk register banks.
    let callee_w_code = ctx
        .session
        .borrow()
        .framestack
        .last()
        .map(|frame| frame.w_code);
    let Some(callee_w_code) = callee_w_code else {
        return Err(DispatchError::callee_inline_unsupported(callee_op_pc));
    };
    // A continuation level has no Python code object. Its jitcode index is the
    // one the sub-walk was entered with (`InlineCalleeConsts`).
    let callee_jitcode_index = if callee_w_code == 0 {
        ctx.inline_callee_consts
            .as_ref()
            .map(|consts| consts.jitcode_index)
            .filter(|index| *index >= 0)
    } else {
        crate::state::ensure_jitcode_index(callee_w_code as *const ())
    };
    let Some(callee_jitcode_index) = callee_jitcode_index else {
        return Err(DispatchError::callee_inline_unsupported(callee_op_pc));
    };
    let Some(callee_pjc) = crate::state::pyjitcode_for_jitcode_index(callee_jitcode_index) else {
        return Err(DispatchError::callee_inline_unsupported(callee_op_pc));
    };
    if callee_pjc.jitcode.code.is_empty()
        || (!callee_pjc.code_ptr.is_null() && !callee_pjc.is_populated())
    {
        return Err(DispatchError::callee_inline_unsupported(callee_op_pc));
    }
    // Mirror of the single-frame path: the callee (top) frame always carries
    // the resume-marker twin for its requested resume coordinate. For guards,
    // the callee payload supplies the resume-marker twin: after-residual
    // guards use the fallthrough twin and retain the sentinel on a miss,
    // while plain guards retain the raw `callee_op_pc` on a miss. A branch
    // guard's `callee_op_pc` is already the jump's `-live-`
    // (`generate_guard(resumepc=orgpc)`). Computed before box collection so
    // encoder liveness and decoder resume use the same coordinate.
    // `GuardCaptureScope::carried_resume_jit_pc` is already the post-call
    // `-live-` (`pyjitpl.py` `generate_guard` / `capture_resumedata`,
    // `after_residual_call=True`, `resumepc=-1` leaves `MIFrame.pc` after
    // the call). `resume_marker_for_jitcode_pc` is the opcode-start
    // `-live-`; resuming there re-executes the call from the `in_a_call`
    // image whose operands `get_list_of_active_boxes` has cleared.
    let callee_jitcode_pc: i32 = if let Some(carried) = scope.carried_resume_jit_pc {
        carried as i32
    } else {
        match after_residual_call {
            true => after_residual_resume_jitcode_pc(
                &callee_pjc,
                callee_op_pc,
                None,
                ctx.live_after_jit_pc,
            )
            .map(|m| m as i32)
            .unwrap_or(majit_ir::resumedata::NO_JITCODE_PC),
            // `get_list_of_active_boxes` (`pyjitpl.py`): a plain guard reads
            // `pc = self.pc - SIZE_LIVE_OP`. A branch guard's `callee_op_pc`
            // is already that `-live-` (`generate_guard(resumepc=orgpc)`);
            // [`plain_guard_resume_jitcode_pc`] keeps it instead of walking
            // three bytes earlier onto the opcode-start twin.
            false => plain_guard_resume_jitcode_pc(&callee_pjc, callee_op_pc),
        }
    };
    let mf_diag = fbw_mf_diag_enabled();
    let recipe_resultcolor_audit = pcmap_recipe_resultcolor_audit_enabled();
    if (mf_diag || recipe_resultcolor_audit) && !callee_pjc.code_ptr.is_null() {
        let callee_py_pc = unsafe {
            let code = &*callee_pjc.code_ptr;
            let mut py = crate::py_coord::containing_py_pc_for_jitcode_pc(
                &callee_pjc.metadata,
                callee_op_pc,
            );
            py = skip_python_trivia_forward(code, py as usize) as u32;
            if after_residual_call {
                py = crate::pyjitpl::semantic_fallthrough_pc(code, py as usize) as u32;
            }
            py
        };
        if recipe_resultcolor_audit {
            // The snapshot selects this native resume coordinate below. For
            // non-branch captures, its marker construction already applies
            // the same trivia (and, after a residual call, semantic
            // fallthrough) transform as the diagnostic inversion above.
            let (site, native_marker) = match after_residual_call {
                true => (
                    "mf_callee_inversion_after_residual",
                    callee_pjc.after_residual_marker_for_jitcode_pc(callee_op_pc),
                ),
                false => (
                    "mf_callee_inversion_plain",
                    callee_pjc.resume_marker_for_jitcode_pc(callee_op_pc),
                ),
            };
            pcmap_recipe_resultcolor_audit_probe(site, "fire");
            let verdict = match native_marker {
                Some(marker) => {
                    let native_py = crate::py_coord::containing_py_pc_for_jitcode_pc(
                        &callee_pjc.metadata,
                        marker,
                    ) as usize;
                    if native_py == callee_py_pc as usize {
                        "eq"
                    } else {
                        "di"
                    }
                }
                None => "native_miss",
            };
            pcmap_recipe_resultcolor_audit_probe(site, verdict);
        }
        if mf_diag {
            let pcdep = callee_pjc
                .pcdep_for_jitcode_pc(callee_op_pc)
                .unwrap_or_default();
            let depth = callee_pjc
                .depth_for_jitcode_pc_pred(callee_op_pc)
                .unwrap_or(0);
            // Read the coordinate the box collection below actually uses, not
            // the raw `callee_op_pc`; and read it through the
            // decline-reporting form, since the lossy query maps an
            // unresolvable coordinate and a genuinely empty window onto the
            // same all-empty result.
            let resolved = crate::state::try_frame_liveness_reg_indices_by_bank_at_with_jitcode_pc(
                callee_jitcode_index as i32,
                callee_jitcode_pc,
            );
            let window = if resolved.is_some() {
                "resolved"
            } else {
                "UNRESOLVED"
            };
            let banks = resolved.unwrap_or_default();
            eprintln!(
                "[fbw-mf-diag] callee jc={callee_jitcode_index} op_pc={callee_op_pc} \
             py_pc={callee_py_pc} after_residual={after_residual_call} depth={depth} \
             pcdep_color_slots={pcdep:?}"
            );
            // The color→slot inversion must be read at the same coordinate as
            // the banks above; `pcdep` at the raw `callee_op_pc` can name a
            // different set, which is what makes a live color look unmapped.
            let coord_pcdep = usize::try_from(callee_jitcode_pc)
                .ok()
                .and_then(|coord| callee_pjc.pcdep_for_jitcode_pc(coord))
                .unwrap_or_default();
            eprintln!(
                "[fbw-mf-diag]   live banks: i={:?} r={:?} f={:?} coord={callee_jitcode_pc} \
                 window={window} coord_pcdep={coord_pcdep:?}",
                banks.int, banks.ref_, banks.float,
            );
            for &c in &banks.ref_ {
                eprintln!(
                    "[fbw-mf-diag]   regs_r[{c}] = {:?}",
                    ctx.registers_r.get(c as usize)
                );
            }
            for &c in &banks.int {
                eprintln!(
                    "[fbw-mf-diag]   regs_i[{c}] = {:?}",
                    ctx.registers_i.get(c as usize)
                );
            }
            if !callee_pjc.code_ptr.is_null() {
                let code = unsafe { &*callee_pjc.code_ptr };
                let lo = callee_py_pc.saturating_sub(3);
                for py in lo..callee_py_pc + 5 {
                    if let Some((instr, arg)) =
                        pyre_interpreter::decode_instruction_at(code, py as usize)
                    {
                        let mark = if py == callee_py_pc {
                            " <== resume"
                        } else {
                            ""
                        };
                        eprintln!("[fbw-mf-diag]   py{py}: {instr:?} arg={arg:?}{mark}");
                    }
                }
            }
        }
    }
    // `MIFrame.registers_r` is the live color bank, but a reconstructed
    // carrier frame also owns the semantic locals/stack image from which that
    // bank was rebuilt.  A post-call liveness marker can conservatively carry
    // a color whose current bank value is NONE (adjacent `-live-` union); map
    // that color back to this callee's OWN frame slot and source the box from
    // its frame-local shadow.  This is the inline-frame counterpart of
    // `collect_outer_active_boxes`' virtualizable-slot recovery, and preserves
    // the one-red-frame-per-MIFrame shape instead of falling back to the root.
    let mut recovered_regs_r = ctx.registers_r.to_vec();
    let stack_base = if callee_pjc.code_ptr.is_null() {
        0
    } else {
        let code = unsafe { &*callee_pjc.code_ptr };
        crate::state::callee_layout_for_call_assembler(code).0
    };
    let maps =
        crate::state::bridge_semantic_maps_from_jitcode_pc(callee_jitcode_index, callee_jitcode_pc);
    if recovered_regs_r.iter().any(|value| value.is_none()) && !callee_pjc.code_ptr.is_null() {
        if let Some(shadow) = ctx.frame_state.borrow().callee_shadow.as_ref() {
            fill_none_refs_from_callee_slots(
                &mut recovered_regs_r,
                stack_base,
                maps.stack_depth_at_pc,
                &maps.pcdep_entries,
                &shadow.opref,
                None,
            );
        }
    }
    // `pyjitpl.py setup_call` seeds the callee's frame red
    // (`interp_jit.py` `reds = ['frame', 'ec']`). `resume.py
    // consume_one_section` writes `portal_frame_reg` from the section
    // `-live-` R-bank. A color the sub-walk left NONE is that same box.
    {
        let (portal_frame_reg, _) = crate::state::portal_red_regs_at(callee_jitcode_index);
        if portal_frame_reg != u16::MAX {
            let idx = portal_frame_reg as usize;
            if idx < recovered_regs_r.len() && recovered_regs_r[idx].is_none() {
                if let Some(shadow) = ctx.frame_state.borrow().callee_shadow.as_ref() {
                    if !shadow.frame_box.is_none() {
                        recovered_regs_r[idx] = shadow.frame_box;
                    }
                }
            }
        }
    }
    // `get_list_of_active_boxes` (`pyjitpl.py`) reads `registers_r` at the
    // resume `-live-`. The inlined callee is not the virtualizable owner, so
    // the live set is this bank after the callee-shadow recovery above.
    let callee_boxes = collect_callee_active_boxes(
        ctx.registers_i,
        &recovered_regs_r,
        ctx.registers_f,
        callee_jitcode_index as u32,
        callee_op_pc,
        callee_jitcode_pc,
    )?;

    let top = ActiveSnapshotFrame {
        coordinate: (callee_jitcode_index as u32, callee_jitcode_pc as u32),
        boxes: &callee_boxes,
        memo: Default::default(),
    };
    let mut sources: Vec<
        &dyn majit_metainterp::recorder::SnapshotFrameSource<Error = DispatchError>,
    > = parent_frames
        .iter()
        .map(|frame| {
            frame as &dyn majit_metainterp::recorder::SnapshotFrameSource<Error = DispatchError>
        })
        .collect();
    sources.push(&top);
    let (vable, vref) = ctx.trace_ctx.build_snapshot_vable_vref_boxes();
    ctx.trace_ctx
        .capture_snapshot_for_last_guard_from_frames(&sources, &vable, &vref)
}

/// Fill `OpRef::NONE` holes from the callee slot shadow.
///
/// Returns a snapshot-local copy of `registers_r`. Does not write the
/// recovered colours into the live banks: a later branch guard's
/// `collect_outer_active_boxes` reads those banks at the jump's own
/// `-live-` (`generate_guard(resumepc=orgpc)`).
fn recover_callee_none_ref_colors<Sym: WalkSym>(
    ctx: &WalkContext<'_, '_, Sym>,
    registers_r: &[OpRef],
    pjc: &crate::PyJitCode,
    jitcode_index: i32,
    carried_jitcode_pc: i32,
    skip_color: Option<usize>,
) -> Vec<OpRef> {
    let mut recovered = registers_r.to_vec();
    if carried_jitcode_pc == majit_ir::resumedata::NO_JITCODE_PC
        || !recovered.iter().any(|value| value.is_none())
    {
        return recovered;
    }
    let maps =
        crate::state::bridge_semantic_maps_from_jitcode_pc(jitcode_index, carried_jitcode_pc);
    let nlocals = if pjc.code_ptr.is_null() {
        0
    } else {
        let code = unsafe { &*pjc.code_ptr };
        crate::state::callee_layout_for_call_assembler(code).0
    };
    let shadow_opref = ctx
        .frame_state
        .borrow()
        .callee_shadow
        .as_ref()
        .map(|shadow| shadow.opref.clone())
        .unwrap_or_default();
    fill_none_refs_from_callee_slots(
        &mut recovered,
        nlocals,
        maps.stack_depth_at_pc,
        &maps.pcdep_entries,
        &shadow_opref,
        skip_color,
    );
    recovered
}

/// Fill liveness-active Ref colors the sub-walk left as `OpRef::NONE`.
///
/// RPython reads `MIFrame.registers_r` directly (`get_list_of_active_boxes`).
/// pyre's inlined callee keeps locals in `CalleeLocalsShadow` (slot-indexed);
/// map each hole through `pcdep` onto that per-frame store and write the
/// existing recorded box into the color. Does not emit IR: the boxes
/// already sit on the trace.
pub(crate) fn fill_none_refs_from_callee_slots(
    registers_r: &mut [OpRef],
    nlocals: usize,
    stack_depth: usize,
    pcdep: &[(u8, u16, u16)],
    shadow_opref: &std::collections::HashMap<i64, OpRef>,
    skip_color: Option<usize>,
) -> usize {
    let mut filled = 0;
    for (color, value) in registers_r.iter_mut().enumerate() {
        if skip_color == Some(color) || !value.is_none() {
            continue;
        }
        let Some(slot) =
            crate::state::semantic_ref_slot_for_reg_color(nlocals, stack_depth, pcdep, color)
        else {
            continue;
        };
        if let Some(&slot_value) = shadow_opref.get(&(slot as i64))
            && !slot_value.is_none()
            && slot_value.ty() == Some(majit_ir::Type::Ref)
        {
            *value = slot_value;
            filled += 1;
        }
    }
    filled
}
