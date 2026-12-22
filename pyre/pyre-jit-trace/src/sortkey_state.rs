//! jd7 (`sortkey_jmp`) symbolic + `JitState` scaffolding.
//!
//! listobject.py
//! `sortkey_jmp = JitDriver(greens=['strategy_type','tp'], reds='auto',
//! name='_compute_keys_for_sorting')`
//! drives `sortkey_portal`.

use std::sync::LazyLock;

use majit_ir::{GcRef, GreenKey, GreenType, OpRef, Type, Value};
use majit_metainterp::{JitArgKind, JitCodeSym, JitDriverStaticData, JitState};

use crate::jitcode_runtime::CompiledJitDriver;
use crate::state::{PyreEnv, PyreMeta};
use pyre_object::PyObjectRef;

pub const SORTKEY_PORTAL_KEY: &str = "builtins::sortkey_portal";
pub const SORTKEY_JD_INDEX: usize = 7;

/// The driver's static data record, resolved once
/// (`split_graph_and_record_jitdriver` / `jitdriver_sd`).
pub fn sortkey_driver() -> &'static CompiledJitDriver {
    static DRIVER: LazyLock<&'static CompiledJitDriver> = LazyLock::new(|| {
        crate::jitcode_runtime::compiled_jit_driver_for_key(SORTKEY_PORTAL_KEY)
            .unwrap_or_else(|| panic!("missing compiled JIT driver `{SORTKEY_PORTAL_KEY}`"))
    });
    *DRIVER
}

/// Marker extras after the greens:
/// `sortkey_jmp.jit_merge_point(strategy_type, tp, i, list_w, w_callable)`.
///
/// The marker's explicit red operands are this port's declaration of which
/// live variable is which. `jtransform.py` `autodetect_jit_markers_redvars`
/// rewrites them; `warmspot.py` `make_args_specification` consumes that
/// list. Seeders permute this declaration through `red_marker_positions`.
pub const SORTKEY_MARKER_REDS: [(&'static str, Type); 3] = [
    ("i", Type::Int),
    ("list_w", Type::Ref),
    ("w_callable", Type::Ref),
];

/// jd7 symbolic state at the `sortkey_jmp` merge point.
///
/// listobject.py names the greens `strategy_type` and `tp` and `reds='auto'`
/// the loop locals `i`, `list_w`, `w_callable`.
pub struct SortkeySym {
    pub i: OpRef,
    pub list_w: OpRef,
    pub w_callable: OpRef,
}

impl JitCodeSym for SortkeySym {
    fn total_slots(&self) -> usize {
        0
    }
    fn loop_header_pc(&self) -> usize {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(SORTKEY_PORTAL_KEY)
            .expect("jd7 portal jitcode must be registered");
        crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname == "jit_merge_point")
            .expect("jd7 portal body must contain a jit_merge_point")
            .pc
    }

    fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
        // pyjitpl.py `opimpl_jit_merge_point` → `reached_loop_header(greenboxes, redboxes)`:
        // the boxes held by the merge point's red registers, in rewritten
        // list order (`handle_jit_marker__jit_merge_point` / `make_three_lists`).
        let recorded = sortkey_recorded_reds();
        assert_eq!(
            redboxes.len(),
            recorded.len(),
            "sortkey merge-point red count, got {redboxes:?}"
        );
        for ((name, ty), (op, got_ty)) in recorded.iter().zip(redboxes) {
            assert_eq!(*got_ty, *ty, "sortkey red `{name}`");
            match *name {
                "i" => self.i = *op,
                "list_w" => self.list_w = *op,
                "w_callable" => self.w_callable = *op,
                other => panic!("unknown sortkey marker red `{other}`"),
            }
        }
    }
}

pub struct SortkeyJitState {
    pub strategy_type: PyObjectRef,
    pub tp: PyObjectRef,
}

pub fn sortkey_green_key(strategy_type: PyObjectRef, tp: PyObjectRef) -> GreenKey {
    GreenKey::with_types(
        vec![strategy_type as i64, tp as i64],
        vec![GreenType::Ref, GreenType::Ref],
    )
}

/// `listobject.py` `greens=['strategy_type','tp']` — two Ref greens.
pub const SORTKEY_GREEN_TYPES: [GreenType; 2] = [GreenType::Ref, GreenType::Ref];

/// Hash of the jd7 greens `(strategy_type, tp)`.
#[inline]
pub fn sortkey_green_hash(strategy_type: PyObjectRef, tp: PyObjectRef) -> u64 {
    majit_metainterp::green_key_hash_typed(&[strategy_type as i64, tp as i64], &SORTKEY_GREEN_TYPES)
}

/// `warmstate.py JitCell.get_jitcell`: resolve once and carry the cell key.
///
/// `JitCell.get_jitcell(*greenargs)` compares the live greens in place, so
/// this builds no [`GreenKey`]. Function-entry uses the same
/// `resolve_cell_key_with_greenargs` door (`eval.rs`
/// `tick_function_entry_from_portal`).
#[inline]
pub fn sortkey_resolved_cell_key(
    warm: &majit_metainterp::warmstate::WarmEnterState,
    strategy_type: PyObjectRef,
    tp: PyObjectRef,
) -> u64 {
    let greenargs = [strategy_type as i64, tp as i64];
    let hash = sortkey_green_hash(strategy_type, tp);
    warm.resolve_cell_key_with_greenargs(hash, &greenargs, &SORTKEY_GREEN_TYPES)
}

fn sortkey_recorded_reds() -> Vec<(&'static str, Type)> {
    crate::jitcode_runtime::compiled_reds(SORTKEY_PORTAL_KEY, &SORTKEY_MARKER_REDS)
}

fn sortkey_marker_boxes(sym: &SortkeySym) -> [(OpRef, Type); 3] {
    [
        (sym.i, SORTKEY_MARKER_REDS[0].1),
        (sym.list_w, SORTKEY_MARKER_REDS[1].1),
        (sym.w_callable, SORTKEY_MARKER_REDS[2].1),
    ]
}

fn sortkey_sym_from_recorded() -> SortkeySym {
    let mut i = None;
    let mut list_w = None;
    let mut w_callable = None;
    for (slot, (name, ty)) in sortkey_recorded_reds().into_iter().enumerate() {
        let op = OpRef::input_arg_typed(slot as u32, ty);
        match name {
            "i" => i = Some(op),
            "list_w" => list_w = Some(op),
            "w_callable" => w_callable = Some(op),
            other => panic!("unknown sortkey marker red `{other}`"),
        }
    }
    SortkeySym {
        i: i.expect("sortkey marker red `i`"),
        list_w: list_w.expect("sortkey marker red `list_w`"),
        w_callable: w_callable.expect("sortkey marker red `w_callable`"),
    }
}

/// Reds in rewritten merge-point order, from marker extras.
pub fn sortkey_live_values(i: i64, list_w: PyObjectRef, w_callable: PyObjectRef) -> Vec<Value> {
    crate::jitcode_runtime::permute_marker_reds_on(
        sortkey_driver(),
        &[
            Value::Int(i),
            Value::Ref(GcRef(list_w as usize)),
            Value::Ref(GcRef(w_callable as usize)),
        ],
    )
}

/// Trace `red_args` in rewritten slot order.
pub fn sortkey_trace_red_args(
    i: i64,
    list_w: PyObjectRef,
    w_callable: PyObjectRef,
) -> Vec<(JitArgKind, OpRef, i64)> {
    let live = sortkey_live_values(i, list_w, w_callable);
    sortkey_recorded_reds()
        .into_iter()
        .enumerate()
        .map(|(slot, (_, ty))| {
            (
                JitArgKind::from_type(ty).expect("sortkey red is I/R/F"),
                OpRef::input_arg_typed(slot as u32, ty),
                crate::jitcode_runtime::red_value_word(&live[slot]),
            )
        })
        .collect()
}

/// Retry `red_args` after `set_redboxes`: loop-carried OpRefs in recorded
/// order, concrete words from `live`.
pub fn sortkey_trace_red_args_from_sym(
    sym: &SortkeySym,
    live: &[Value],
) -> Vec<(JitArgKind, OpRef, i64)> {
    crate::jitcode_runtime::permute_marker_reds_on(sortkey_driver(), &sortkey_marker_boxes(sym))
        .into_iter()
        .zip(live)
        .map(|((op, ty), value)| {
            (
                JitArgKind::from_type(ty).expect("sortkey red is I/R/F"),
                op,
                crate::jitcode_runtime::red_value_word(value),
            )
        })
        .collect()
}

/// CRN I/R banks → marker extras `(i, list_w, w_callable)`.
///
/// `jitexc.py` `ContinueRunningNormally` carries kind banks;
/// `warmspot.py` `handle_jitexception` walks the rewritten marker list.
pub fn sortkey_portal_refs(ints: &[i64], refs: &[i64]) -> (i64, PyObjectRef, PyObjectRef) {
    let driver = sortkey_driver();
    let live = crate::jitcode_runtime::compiled_red_values_from_kind_banks_on(driver, ints, refs);
    let marker = crate::jitcode_runtime::marker_reds_from_recorded_on(driver, &live);
    let ref_at = |idx: usize| match marker.get(idx) {
        Some(Some(Value::Ref(GcRef(ptr)))) => *ptr as PyObjectRef,
        other => panic!("sortkey marker red {idx}, got {other:?}"),
    };
    let i = match marker.get(0) {
        Some(Some(Value::Int(v))) => *v,
        Some(None) | None => 0,
        other => panic!("sortkey marker red 0, got {other:?}"),
    };
    (i, ref_at(1), ref_at(2))
}

impl SortkeyJitState {
    pub fn sortkey_driver_descriptor() -> JitDriverStaticData {
        let mut sd = JitDriverStaticData::new(
            vec![("strategy_type", Type::Ref), ("tp", Type::Ref)],
            sortkey_recorded_reds(),
        );
        sd.name = "_compute_keys_for_sorting".into();
        sd.no_loop_header = true;
        sd.frame_value_count_fn = Some(crate::state::build_time_frame_value_count_at);
        sd
    }
}

impl JitState for SortkeyJitState {
    type Meta = PyreMeta;
    type Sym = SortkeySym;
    type Env = PyreEnv;

    fn build_meta(&self, header_pc: usize, env: &Self::Env) -> Self::Meta {
        let _ = (header_pc, env);
        PyreMeta {
            num_locals: 0,
            ns_len: 0,
            namespace_dependent: false,
            valuestackdepth: 0,
            array_capacity: 0,
            trace_extra_reds: 0,
            has_virtualizable: false,
            slot_types: Vec::new(),
        }
    }
    fn extract_live(&mut self, meta: &Self::Meta) -> Vec<i64> {
        let _ = meta;
        Vec::new()
    }
    fn create_sym(meta: &Self::Meta, header_pc: usize) -> Self::Sym {
        let _ = (meta, header_pc);
        sortkey_sym_from_recorded()
    }
    fn is_compatible(&self, meta: &Self::Meta) -> bool {
        let _ = meta;
        true
    }
    fn restore(&mut self, meta: &Self::Meta, values: &[i64]) {
        let _ = (meta, values);
    }
    fn collect_jump_args(sym: &Self::Sym) -> Vec<OpRef> {
        crate::jitcode_runtime::permute_marker_reds_on(sortkey_driver(), &sortkey_marker_boxes(sym))
            .into_iter()
            .map(|(op, _)| op)
            .collect()
    }
    fn validate_close(sym: &Self::Sym, meta: &Self::Meta) -> bool {
        let _ = (sym, meta);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyre_object::PY_NULL;

    /// Extracted `sortkey_portal` merge-point banks (`red_i=[i]`,
    /// `red_r=[list_w, w_callable]`). Shim arity is greens + recorded reds
    /// (`warmspot.py` `make_args_specification`).
    #[test]
    fn jd7_build_time_descrs_resolve_through_global_pool() {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(SORTKEY_PORTAL_KEY)
            .expect("jd7's extracted main JitCode must be registered");
        let merge_points: Vec<_> = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .filter(|op| op.opname == "jit_merge_point")
            .collect();
        assert_eq!(merge_points.len(), 1);
        let banks =
            majit_metainterp::decode_jit_merge_point_banks(&canonical.code, merge_points[0].pc);
        assert_eq!(banks.green_i.len(), 0);
        assert_eq!(banks.green_r.len(), 2);
        assert_eq!(banks.green_f.len(), 0);
        assert_eq!(
            banks.red_i.len(),
            1,
            "live `i`; red_i={:?} red_r={:?}",
            banks.red_i,
            banks.red_r
        );
        assert_eq!(
            banks.red_r.len(),
            2,
            "list_w, w_callable; red_i={:?} red_r={:?}",
            banks.red_i,
            banks.red_r
        );
        assert_eq!(banks.red_f.len(), 0);
        let recorded = sortkey_recorded_reds();
        let sd = SortkeyJitState::sortkey_driver_descriptor();
        assert_eq!(
            sd.greens().len() + recorded.len(),
            5,
            "shim arity: 2 greens + recorded reds {recorded:?}"
        );
        assert_eq!(sd.reds().len(), recorded.len());
    }

    #[test]
    fn sortkey_set_redboxes_updates_collect_jump_args() {
        // pyjitpl.py `opimpl_jit_merge_point` reads the live `%I`/`%R`
        // boxes and `reached_loop_header` / `compile_loop` uses
        // `live_arg_boxes = greenboxes + redboxes`. The CloseLoop JUMP is
        // `collect_jump_args`, so `set_redboxes` must replace the portal
        // InputArgs with the loop-carried values the body just wrote.
        let mut sym = SortkeyJitState::create_sym(
            &SortkeyJitState {
                strategy_type: PY_NULL,
                tp: PY_NULL,
            }
            .build_meta(0, &PyreEnv),
            0,
        );
        let before = SortkeyJitState::collect_jump_args(&sym);
        let recorded = sortkey_recorded_reds();
        let i1 = OpRef::input_arg_typed(14, Type::Int);
        let list1 = OpRef::input_arg_typed(15, Type::Ref);
        let updated: Vec<(OpRef, Type)> = recorded
            .iter()
            .zip(&before)
            .map(|((name, ty), op)| {
                let next = match *name {
                    "i" => i1,
                    "list_w" => list1,
                    _ => *op,
                };
                (next, *ty)
            })
            .collect();
        JitCodeSym::set_redboxes(&mut sym, &updated);
        let after = SortkeyJitState::collect_jump_args(&sym);
        for ((name, old), new) in recorded.iter().zip(&before).zip(&after) {
            match name.0 {
                "i" => assert_eq!(*new, i1),
                "list_w" => assert_eq!(*new, list1),
                _ => assert_eq!(new, old),
            }
        }
    }
}
