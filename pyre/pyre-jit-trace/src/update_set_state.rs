//! jd8 (`set.update` / `_update_from_iterable`) symbolic + `JitState` scaffolding.
//!
//! `setobject.py`
//! `update_set_driver = JitDriver(greens=['tp', 'strategy'],
//! reds='auto', name='update_set')`
//! drives `_update_from_iterable`. Declared greens here are `(strategy, tp)`
//! because `strategy` is an Int and `decode_hp_hint_args` wants ints first.
//! This module supplies the eighth-driver types for the generic LLBC
//! meta-tracer, via [`UpdateSetJitState`]'s [`JitState`] implementation.
//!
//! * [`UpdateSetSym`] — the extracted `reds='auto'` of the split portal:
//!   `w_iter`, `w_set`, `w_item`, and `wrap_hash_error`.
//!   `split_portal` copies the loop to `update_set_portal_portal`.
//! * [`UpdateSetJitState`] — `Meta = PyreMeta`, `Sym = UpdateSetSym`,
//!   `Env = PyreEnv`.
//!
//! `strategy` is an Int green: the address of `W_SetObject.strategy`
//! (`&'static SetStrategyRef`). `tp` is a Ref (`iterator_greenkey`).
//! Upstream's greens are `['tp', 'strategy']`.

use std::sync::LazyLock;

use majit_ir::{GcRef, GreenKey, GreenType, OpRef, Type, Value};
use majit_metainterp::{JitArgKind, JitCodeSym, JitDriverStaticData, JitState};

use crate::jitcode_runtime::CompiledJitDriver;
use crate::state::{PyreEnv, PyreMeta};
use pyre_object::{PY_NULL, PyObjectRef};

/// Registered main-jitcode key after `split_portal` copies the loop.
pub const UPDATE_SET_PORTAL_KEY: &str = "objspace::std::setobject::update_set_portal_portal";

/// `jitdrivers_sd` index of `update_set_driver`: registered right
/// after `sortkey_jmp` (`jitdriver_sd.index`).
pub const UPDATE_SET_JD_INDEX: usize = 8;

/// The driver's static data record, resolved once
/// (`split_graph_and_record_jitdriver` / `jitdriver_sd`).
pub fn update_set_driver() -> &'static CompiledJitDriver {
    static DRIVER: LazyLock<&'static CompiledJitDriver> = LazyLock::new(|| {
        let driver = crate::jitcode_runtime::compiled_jit_driver_for_key(UPDATE_SET_PORTAL_KEY)
            .unwrap_or_else(|| panic!("missing compiled JIT driver `{UPDATE_SET_PORTAL_KEY}`"));
        assert_eq!(
            driver.red_marker_positions.as_ref().map(Vec::len),
            Some(4),
            "update_set red_marker_positions length"
        );
        driver
    });
    *DRIVER
}

/// Marker extras after the greens:
/// `update_set_driver.jit_merge_point(strategy, tp, w_iter, w_set, w_item, wrap_hash_error)`.
///
/// The marker's explicit red operands are this port's declaration of which
/// live variable is which. `jtransform.py` `autodetect_jit_markers_redvars`
/// rewrites them; `warmspot.py` `make_args_specification` consumes that
/// list. Seeders permute this declaration through `red_marker_positions`.
pub const UPDATE_SET_MARKER_REDS: [(&'static str, Type); 4] = [
    ("w_iter", Type::Ref),
    ("w_set", Type::Ref),
    ("w_item", Type::Ref),
    ("wrap_hash_error", Type::Int),
];

/// jd8 symbolic state at the `update_set_driver` merge point.
///
/// `setobject.py` `reds='auto'` names the Python objects `w_set` and
/// `w_iter` and the live `w_item`, plus `wrap_hash_error`.
pub struct UpdateSetSym {
    /// `setobject.py` `jit_merge_point(tp=tp)` green.
    pub tp: PyObjectRef,
    /// `setobject.py` `jit_merge_point(strategy=w_set.strategy)` green.
    pub strategy: i64,
    /// Iterator drained by the portal (`w_iter`).
    pub w_iter: OpRef,
    /// Set being updated (`w_set`).
    pub w_set: OpRef,
    /// Live item to add (`w_item`).
    pub w_item: OpRef,
    /// `wrap_hash_error` as 0/1 (`_update_from_iterable`).
    pub wrap_hash_error: OpRef,
}

impl JitCodeSym for UpdateSetSym {
    fn total_slots(&self) -> usize {
        0
    }

    fn loop_header_pc(&self) -> usize {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(UPDATE_SET_PORTAL_KEY)
            .expect("jd8 portal jitcode must be registered");
        crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname == "jit_merge_point")
            .expect("jd8 portal body must contain a jit_merge_point")
            .pc
    }

    fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
        // pyjitpl.py `opimpl_jit_merge_point` → `reached_loop_header(greenboxes, redboxes)`:
        // the boxes held by the merge point's red registers, in rewritten
        // list order (`handle_jit_marker__jit_merge_point` / `make_three_lists`).
        let recorded = update_set_recorded_reds();
        assert_eq!(
            redboxes.len(),
            recorded.len(),
            "update_set merge-point red count, got {redboxes:?}"
        );
        for ((name, ty), (op, got_ty)) in recorded.iter().zip(redboxes) {
            assert_eq!(*got_ty, *ty, "update_set red `{name}`");
            match *name {
                "w_iter" => self.w_iter = *op,
                "w_set" => self.w_set = *op,
                "w_item" => self.w_item = *op,
                "wrap_hash_error" => self.wrap_hash_error = *op,
                other => panic!("unknown update_set marker red `{other}`"),
            }
        }
    }
}

/// jd8 `JitState`: reuses [`PyreMeta`] and the empty [`PyreEnv`], driving
/// [`UpdateSetSym`]. Novable, so the meta carries no virtualizable payload.
pub struct UpdateSetJitState {
    /// The merge-point Ref green pinned for this driver activation.
    pub tp: PyObjectRef,
    /// The merge-point Int green pinned for this driver activation.
    pub strategy: i64,
}

/// Declared greens `(strategy, tp)` — Int then Ref.
/// Upstream `greens=['tp', 'strategy']`; `strategy` is an Int here.
pub const UPDATE_SET_GREEN_TYPES: [GreenType; 2] = [GreenType::Int, GreenType::Ref];

/// jd8 greens `(strategy, tp)` as a `GreenKey`.
/// Upstream `greens=['tp', 'strategy']`; `strategy` is an Int here.
pub fn update_set_green_key(strategy: i64, tp: PyObjectRef) -> GreenKey {
    GreenKey::with_types(vec![strategy, tp as i64], UPDATE_SET_GREEN_TYPES)
}

/// Hash of the jd8 greens `(strategy, tp)`.
#[inline]
pub fn update_set_green_hash(strategy: i64, tp: PyObjectRef) -> u64 {
    majit_metainterp::green_key_hash_typed(&[strategy, tp as i64], &UPDATE_SET_GREEN_TYPES)
}

fn update_set_recorded_reds() -> Vec<(&'static str, Type)> {
    crate::jitcode_runtime::compiled_reds(UPDATE_SET_PORTAL_KEY, &UPDATE_SET_MARKER_REDS)
}

fn update_set_marker_boxes(sym: &UpdateSetSym) -> [(OpRef, Type); 4] {
    [
        (sym.w_iter, UPDATE_SET_MARKER_REDS[0].1),
        (sym.w_set, UPDATE_SET_MARKER_REDS[1].1),
        (sym.w_item, UPDATE_SET_MARKER_REDS[2].1),
        (sym.wrap_hash_error, UPDATE_SET_MARKER_REDS[3].1),
    ]
}

fn update_set_sym_from_recorded() -> UpdateSetSym {
    let mut w_iter = None;
    let mut w_set = None;
    let mut w_item = None;
    let mut wrap_hash_error = None;
    for (slot, (name, ty)) in update_set_recorded_reds().into_iter().enumerate() {
        let op = OpRef::input_arg_typed(slot as u32, ty);
        match name {
            "w_iter" => w_iter = Some(op),
            "w_set" => w_set = Some(op),
            "w_item" => w_item = Some(op),
            "wrap_hash_error" => wrap_hash_error = Some(op),
            other => panic!("unknown update_set marker red `{other}`"),
        }
    }
    UpdateSetSym {
        tp: PY_NULL,
        strategy: 0,
        w_iter: w_iter.expect("update_set marker red `w_iter`"),
        w_set: w_set.expect("update_set marker red `w_set`"),
        w_item: w_item.expect("update_set marker red `w_item`"),
        wrap_hash_error: wrap_hash_error.expect("update_set marker red `wrap_hash_error`"),
    }
}

/// Reds in rewritten merge-point order, from marker extras.
pub fn update_set_live_values(
    w_iter: PyObjectRef,
    w_set: PyObjectRef,
    w_item: PyObjectRef,
    wrap_hash_error: i64,
) -> Vec<Value> {
    crate::jitcode_runtime::permute_marker_reds_on(
        update_set_driver(),
        &[
            Value::Ref(GcRef(w_iter as usize)),
            Value::Ref(GcRef(w_set as usize)),
            Value::Ref(GcRef(w_item as usize)),
            Value::Int(wrap_hash_error),
        ],
    )
}

/// Trace `red_args` in rewritten slot order.
pub fn update_set_trace_red_args(
    w_iter: PyObjectRef,
    w_set: PyObjectRef,
    w_item: PyObjectRef,
    wrap_hash_error: i64,
) -> Vec<(JitArgKind, OpRef, i64)> {
    let live = update_set_live_values(w_iter, w_set, w_item, wrap_hash_error);
    update_set_recorded_reds()
        .into_iter()
        .enumerate()
        .map(|(slot, (_, ty))| {
            (
                JitArgKind::from_type(ty).expect("update_set red is I/R/F"),
                OpRef::input_arg_typed(slot as u32, ty),
                crate::jitcode_runtime::red_value_word(&live[slot]),
            )
        })
        .collect()
}

/// Retry `red_args` after `set_redboxes`: loop-carried OpRefs in recorded
/// order, concrete words from `live`.
pub fn update_set_trace_red_args_from_sym(
    sym: &UpdateSetSym,
    live: &[Value],
) -> Vec<(JitArgKind, OpRef, i64)> {
    crate::jitcode_runtime::permute_marker_reds_on(
        update_set_driver(),
        &update_set_marker_boxes(sym),
    )
    .into_iter()
    .zip(live)
    .map(|((op, ty), value)| {
        (
            JitArgKind::from_type(ty).expect("update_set red is I/R/F"),
            op,
            crate::jitcode_runtime::red_value_word(value),
        )
    })
    .collect()
}

/// CRN I/R banks → marker extras `(w_iter, w_set, w_item, wrap_hash_error)`.
///
/// `jitexc.py` `ContinueRunningNormally` carries kind banks;
/// `warmspot.py` `handle_jitexception` walks the rewritten marker list.
pub fn update_set_portal_args(
    ints: &[i64],
    refs: &[i64],
) -> (PyObjectRef, PyObjectRef, PyObjectRef, i64) {
    let driver = update_set_driver();
    let live = crate::jitcode_runtime::compiled_red_values_from_kind_banks_on(driver, ints, refs);
    let marker = crate::jitcode_runtime::marker_reds_from_recorded_on(driver, &live);
    let ref_at = |idx: usize| match marker.get(idx) {
        Some(Some(Value::Ref(GcRef(ptr)))) => *ptr as PyObjectRef,
        other => panic!("update_set marker red {idx}, got {other:?}"),
    };
    let wrap_hash_error = match marker.get(3) {
        Some(Some(Value::Int(v))) => *v,
        Some(None) | None => 0,
        other => panic!("update_set marker red 3, got {other:?}"),
    };
    (ref_at(0), ref_at(1), ref_at(2), wrap_hash_error)
}

impl UpdateSetJitState {
    /// jd8 (`update_set_driver`) portal descriptor.
    /// Declared greens `(strategy, tp)`, `reds='auto'`.
    /// Upstream `greens=['tp', 'strategy']`; `strategy` is an Int here.
    /// The extracted body names `w_iter`, `w_set`, `w_item`, and
    /// `wrap_hash_error`.
    pub fn update_set_driver_descriptor() -> JitDriverStaticData {
        let mut sd = JitDriverStaticData::new(
            vec![("strategy", Type::Int), ("tp", Type::Ref)],
            update_set_recorded_reds(),
        );
        // setobject.py update_set_driver = jit.JitDriver(name='update_set', ...)
        sd.name = "update_set".into();
        // setobject.py `update_set_driver` = reds='auto', only a
        // `jit_merge_point` in the `while True` drain (no `can_enter_jit`, no
        // `loop_header`). warmspot.py rewrite_can_enter_jits leaves `no_loop_header` at its
        // `True` default for such a driver, so `opimpl_jit_merge_point`
        // (pyjitpl.py) auto-adds the loop header unconditionally.
        sd.no_loop_header = true;
        sd.frame_value_count_fn = Some(crate::state::build_time_frame_value_count_at);
        sd
    }
}

impl JitState for UpdateSetJitState {
    type Meta = PyreMeta;
    type Sym = UpdateSetSym;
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
        update_set_sym_from_recorded()
    }

    fn is_compatible(&self, meta: &Self::Meta) -> bool {
        let _ = meta;
        true
    }

    fn restore(&mut self, meta: &Self::Meta, values: &[i64]) {
        let _ = (meta, values);
    }

    fn collect_jump_args(sym: &Self::Sym) -> Vec<OpRef> {
        crate::jitcode_runtime::permute_marker_reds_on(
            update_set_driver(),
            &update_set_marker_boxes(sym),
        )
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
    use majit_jitcode::jitcode::BhDescr;
    use majit_metainterp::{JitCode, RuntimeBhDescr};

    #[test]
    fn jd8_build_time_descrs_resolve_through_global_pool() {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(UPDATE_SET_PORTAL_KEY)
            .expect("jd8's extracted main JitCode must be registered");
        let merge_points: Vec<_> = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .filter(|op| op.opname == "jit_merge_point")
            .collect();
        assert_eq!(merge_points.len(), 1);
        let banks =
            majit_metainterp::decode_jit_merge_point_banks(&canonical.code, merge_points[0].pc);
        assert_eq!(
            banks.green_i.len(),
            1,
            "extracted portal carries strategy as a green Int"
        );
        assert_eq!(banks.green_r.len(), 1);
        assert_eq!(banks.green_f.len(), 0);
        assert_eq!(
            banks.red_i.len(),
            1,
            "extracted portal carries wrap_hash_error as a red Int"
        );
        assert_eq!(
            banks.red_r.len(),
            3,
            "extracted portal carries w_iter, w_set, w_item as red Refs"
        );
        assert_eq!(banks.red_f.len(), 0);

        crate::jitcode_runtime::install_global_build_descr_pool();
        let jitcode = JitCode::from_canonical((*canonical).clone());
        assert!(jitcode.exec.descrs.is_empty());

        let dump = canonical.dump();
        for needle in [
            "shadow_stack_get",
            "shadow_stack_set",
            "shadow_stack_len",
            "push_roots",
            "pin_roots",
            "pin_root",
        ] {
            assert!(
                !dump.contains(needle),
                "jd8 portal jitcode dump still names {needle}:\n{dump}"
            );
        }

        let inline = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname.starts_with("inline_call_"))
            .expect("jd8 body has an inline call");
        let callee_idx = canonical.code[inline.pc + 1] as usize
            | ((canonical.code[inline.pc + 2] as usize) << 8);
        assert!(
            jitcode
                .descr_at(callee_idx)
                .and_then(RuntimeBhDescr::as_jitcode)
                .is_some(),
            "inline_call callee must resolve to a JitCode through the global pool"
        );

        let n = crate::jitcode_runtime::all_descrs().len();
        assert!(n > 0, "build_time descr pool must be non-empty");
        let mut jitcodes = 0usize;
        let mut calls = 0usize;
        for i in 0..n {
            let d = jitcode
                .descr_at(i)
                .expect("every global build-time descr slot must resolve");
            if d.as_jitcode().is_some() {
                jitcodes += 1;
            }
            if matches!(d.as_bh_descr(), Some(BhDescr::Call { .. })) {
                calls += 1;
            }
        }
        assert!(jitcodes > 0, "pool must resolve inline-call callees");
        assert!(calls > 0, "pool must resolve residual-call descrs");
    }
}
