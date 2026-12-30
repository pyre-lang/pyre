//! jd5 (`filter_jitdriver`) symbolic + `JitState` scaffolding.
//!
//! `functional.py`
//! `filter_jitdriver = JitDriver(name='filter',
//! greens=['reverse', 'callable_greenkey', 'greenkey'], reds='auto')`
//! drives `_filter_jitdriver`. Declared greens here are
//! `(reverse, callable_greenkey, greenkey)`. This module supplies the
//! fifth-driver types for the generic LLBC meta-tracer, via [`FilterJitState`]'s
//! [`JitState`] implementation.
//!
//! * [`FilterSym`] — the extracted `reds='auto'` of the split portal:
//!   `w_iterable` and `w_predicate`.
//!   `split_portal` copies the loop to `filter_jitdriver_portal_portal`.
//! * [`FilterJitState`] — `Meta = PyreMeta`, `Sym = FilterSym`, `Env = PyreEnv`.
//!
//! `reverse` is an Int green. `callable_greenkey` and `greenkey` are Refs.

use std::sync::LazyLock;

use majit_ir::{GcRef, GreenKey, GreenType, OpRef, Type, Value};
use majit_metainterp::{JitArgKind, JitCodeSym, JitDriverStaticData, JitState};

use crate::jitcode_runtime::CompiledJitDriver;
use crate::state::{PyreEnv, PyreMeta};
use pyre_object::{PY_NULL, PyObjectRef};

/// Registered main-jitcode key after `split_portal` copies the loop.
pub const FILTER_PORTAL_KEY: &str = "baseobjspace::filter_jitdriver_portal_portal";

/// `jitdrivers_sd` index of `filter_jitdriver`: registered right after
/// `_do_extend_jitdriver` (`jitdriver_sd.index`).
pub const FILTER_JD_INDEX: usize = 5;

/// The driver's static data record, resolved once
/// (`split_graph_and_record_jitdriver` / `jitdriver_sd`).
pub fn filter_driver() -> &'static CompiledJitDriver {
    static DRIVER: LazyLock<&'static CompiledJitDriver> = LazyLock::new(|| {
        let driver = crate::jitcode_runtime::compiled_jit_driver_for_key(FILTER_PORTAL_KEY)
            .unwrap_or_else(|| panic!("missing compiled JIT driver `{FILTER_PORTAL_KEY}`"));
        assert_eq!(
            driver.red_marker_positions.as_ref().map(Vec::len),
            Some(2),
            "filter red_marker_positions length"
        );
        driver
    });
    *DRIVER
}

/// Marker extras after the greens:
/// `filter_jitdriver.jit_merge_point(reverse, callable_greenkey, greenkey, w_iterable, w_predicate)`.
///
/// The marker's explicit red operands are this port's declaration of which
/// live variable is which. `jtransform.py` `autodetect_jit_markers_redvars`
/// rewrites them; `warmspot.py` `make_args_specification` consumes that
/// list. Seeders permute this declaration through `red_marker_positions`.
pub const FILTER_MARKER_REDS: [(&'static str, Type); 2] =
    [("w_iterable", Type::Ref), ("w_predicate", Type::Ref)];

/// jd5 symbolic state at the `filter_jitdriver` merge point.
///
/// `functional.py` `reds='auto'` names the Python objects `w_iterable`
/// and `w_predicate`.
pub struct FilterSym {
    /// `functional.py` `jit_merge_point(reverse=reverse)`.
    pub reverse: i64,
    /// `functional.py` `jit_merge_point(callable_greenkey=...)`.
    pub callable_greenkey: PyObjectRef,
    /// `functional.py` `jit_merge_point(greenkey=greenkey)`.
    pub greenkey: PyObjectRef,
    /// Iterator drained by the portal (`w_iterable`).
    pub w_iterable: OpRef,
    /// Predicate, or null for `filter(None, it)` (`w_predicate`).
    pub w_predicate: OpRef,
}

impl JitCodeSym for FilterSym {
    fn total_slots(&self) -> usize {
        0
    }

    fn loop_header_pc(&self) -> usize {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(FILTER_PORTAL_KEY)
            .expect("jd5 portal jitcode must be registered");
        crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname == "jit_merge_point")
            .expect("jd5 portal body must contain a jit_merge_point")
            .pc
    }

    fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
        // pyjitpl.py `opimpl_jit_merge_point` → `reached_loop_header(greenboxes, redboxes)`:
        // the boxes held by the merge point's red registers, in rewritten
        // list order (`handle_jit_marker__jit_merge_point` / `make_three_lists`).
        let recorded = filter_recorded_reds();
        assert_eq!(
            redboxes.len(),
            recorded.len(),
            "filter merge-point red count, got {redboxes:?}"
        );
        for ((name, ty), (op, got_ty)) in recorded.iter().zip(redboxes) {
            assert_eq!(*got_ty, *ty, "filter red `{name}`");
            match *name {
                "w_iterable" => self.w_iterable = *op,
                "w_predicate" => self.w_predicate = *op,
                other => panic!("unknown filter marker red `{other}`"),
            }
        }
    }
}

/// jd5 `JitState`: reuses [`PyreMeta`] and the empty [`PyreEnv`], driving
/// [`FilterSym`]. Novable, so the meta carries no virtualizable payload.
pub struct FilterJitState {
    /// The merge-point Int green pinned for this driver activation.
    pub reverse: i64,
    /// The merge-point Ref green for the predicate's pycode or type.
    pub callable_greenkey: PyObjectRef,
    /// The merge-point Ref green pinned for this driver activation.
    pub greenkey: PyObjectRef,
}

/// `functional.py` `greens=['reverse', 'callable_greenkey', 'greenkey']`.
pub const FILTER_GREEN_TYPES: [GreenType; 3] = [GreenType::Int, GreenType::Ref, GreenType::Ref];

/// jd5 greens `(reverse, callable_greenkey, greenkey)` as a `GreenKey`
/// (`functional.py` `greens=['reverse', 'callable_greenkey', 'greenkey']`).
pub fn filter_green_key(
    reverse: i64,
    callable_greenkey: PyObjectRef,
    greenkey: PyObjectRef,
) -> GreenKey {
    GreenKey::with_types(
        vec![reverse, callable_greenkey as i64, greenkey as i64],
        FILTER_GREEN_TYPES,
    )
}

/// Hash of the jd5 greens `(reverse, callable_greenkey, greenkey)`.
#[inline]
pub fn filter_green_hash(
    reverse: i64,
    callable_greenkey: PyObjectRef,
    greenkey: PyObjectRef,
) -> u64 {
    majit_metainterp::green_key_hash_typed(
        &[reverse, callable_greenkey as i64, greenkey as i64],
        &FILTER_GREEN_TYPES,
    )
}

fn filter_recorded_reds() -> Vec<(&'static str, Type)> {
    crate::jitcode_runtime::compiled_reds(FILTER_PORTAL_KEY, &FILTER_MARKER_REDS)
}

fn filter_marker_boxes(sym: &FilterSym) -> [(OpRef, Type); 2] {
    [
        (sym.w_iterable, FILTER_MARKER_REDS[0].1),
        (sym.w_predicate, FILTER_MARKER_REDS[1].1),
    ]
}

fn filter_sym_from_recorded() -> FilterSym {
    let mut w_iterable = None;
    let mut w_predicate = None;
    for (slot, (name, ty)) in filter_recorded_reds().into_iter().enumerate() {
        let op = OpRef::input_arg_typed(slot as u32, ty);
        match name {
            "w_iterable" => w_iterable = Some(op),
            "w_predicate" => w_predicate = Some(op),
            other => panic!("unknown filter marker red `{other}`"),
        }
    }
    FilterSym {
        reverse: 0,
        callable_greenkey: PY_NULL,
        greenkey: PY_NULL,
        w_iterable: w_iterable.expect("filter marker red `w_iterable`"),
        w_predicate: w_predicate.expect("filter marker red `w_predicate`"),
    }
}

/// Reds in rewritten merge-point order, from marker extras.
pub fn filter_live_values(w_iterable: PyObjectRef, w_predicate: PyObjectRef) -> Vec<Value> {
    crate::jitcode_runtime::permute_marker_reds_on(
        filter_driver(),
        &[
            Value::Ref(GcRef(w_iterable as usize)),
            Value::Ref(GcRef(w_predicate as usize)),
        ],
    )
}

/// Trace `red_args` in rewritten slot order.
pub fn filter_trace_red_args(
    w_iterable: PyObjectRef,
    w_predicate: PyObjectRef,
) -> Vec<(JitArgKind, OpRef, i64)> {
    let live = filter_live_values(w_iterable, w_predicate);
    filter_recorded_reds()
        .into_iter()
        .enumerate()
        .map(|(slot, (_, ty))| {
            (
                JitArgKind::from_type(ty).expect("filter red is I/R/F"),
                OpRef::input_arg_typed(slot as u32, ty),
                crate::jitcode_runtime::red_value_word(&live[slot]),
            )
        })
        .collect()
}

/// Retry `red_args` after `set_redboxes`: loop-carried OpRefs in recorded
/// order, concrete words from `live`.
pub fn filter_trace_red_args_from_sym(
    sym: &FilterSym,
    live: &[Value],
) -> Vec<(JitArgKind, OpRef, i64)> {
    crate::jitcode_runtime::permute_marker_reds_on(filter_driver(), &filter_marker_boxes(sym))
        .into_iter()
        .zip(live)
        .map(|((op, ty), value)| {
            (
                JitArgKind::from_type(ty).expect("filter red is I/R/F"),
                op,
                crate::jitcode_runtime::red_value_word(value),
            )
        })
        .collect()
}

/// CRN I/R banks → marker extras `(w_iterable, w_predicate)`.
///
/// `jitexc.py` `ContinueRunningNormally` carries kind banks;
/// `warmspot.py` `handle_jitexception` walks the rewritten marker list.
pub fn filter_portal_args(ints: &[i64], refs: &[i64]) -> (PyObjectRef, PyObjectRef) {
    let driver = filter_driver();
    let live = crate::jitcode_runtime::compiled_red_values_from_kind_banks_on(driver, ints, refs);
    let marker = crate::jitcode_runtime::marker_reds_from_recorded_on(driver, &live);
    let ref_at = |idx: usize| match marker.get(idx) {
        Some(Some(Value::Ref(GcRef(ptr)))) => *ptr as PyObjectRef,
        other => panic!("filter marker red {idx}, got {other:?}"),
    };
    (ref_at(0), ref_at(1))
}

impl FilterJitState {
    /// jd5 (`filter_jitdriver`) portal descriptor.
    /// `functional.py` `greens=['reverse', 'callable_greenkey', 'greenkey'], reds='auto'`.
    /// The extracted body names `w_iterable` and `w_predicate`.
    pub fn filter_driver_descriptor() -> JitDriverStaticData {
        let mut sd = JitDriverStaticData::new(
            vec![
                ("reverse", Type::Int),
                ("callable_greenkey", Type::Ref),
                ("greenkey", Type::Ref),
            ],
            filter_recorded_reds(),
        );
        // functional.py filter_jitdriver = jit.JitDriver(name='filter', ...)
        sd.name = "filter".into();
        // functional.py `filter_jitdriver` = reds='auto', only a
        // `jit_merge_point` in the `while True` skip (no `can_enter_jit`, no
        // `loop_header`). warmspot.py rewrite_can_enter_jits leaves `no_loop_header` at its
        // `True` default for such a driver, so `opimpl_jit_merge_point`
        // (pyjitpl.py) auto-adds the loop header unconditionally.
        sd.no_loop_header = true;
        sd.frame_value_count_fn = Some(crate::state::build_time_frame_value_count_at);
        sd
    }
}

impl JitState for FilterJitState {
    type Meta = PyreMeta;
    type Sym = FilterSym;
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
        filter_sym_from_recorded()
    }

    fn is_compatible(&self, meta: &Self::Meta) -> bool {
        let _ = meta;
        true
    }

    fn restore(&mut self, meta: &Self::Meta, values: &[i64]) {
        let _ = (meta, values);
    }

    fn collect_jump_args(sym: &Self::Sym) -> Vec<OpRef> {
        crate::jitcode_runtime::permute_marker_reds_on(filter_driver(), &filter_marker_boxes(sym))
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
    fn set_redboxes_follows_the_live_value_order() {
        // pyjitpl.py `opimpl_jit_merge_point` reads the live `%I`/`%R`
        // boxes and `reached_loop_header` / `compile_loop` uses
        // `live_arg_boxes = greenboxes + redboxes`. The CloseLoop JUMP is
        // `collect_jump_args`, so `set_redboxes` must replace the portal
        // InputArgs with the loop-carried values the body just wrote.
        let meta = FilterJitState {
            reverse: 0,
            callable_greenkey: PY_NULL,
            greenkey: PY_NULL,
        }
        .build_meta(0, &PyreEnv);
        let mut sym = FilterJitState::create_sym(&meta, 0);
        let recorded = filter_recorded_reds();
        let redboxes: Vec<(OpRef, Type)> = recorded
            .iter()
            .enumerate()
            .map(|(i, (_, ty))| (OpRef::input_arg_typed(10 + i as u32, *ty), *ty))
            .collect();
        JitCodeSym::set_redboxes(&mut sym, &redboxes);
        assert_eq!(
            FilterJitState::collect_jump_args(&sym),
            redboxes.iter().map(|(op, _)| *op).collect::<Vec<_>>(),
        );
    }

    /// jd5's extracted main JitCode carries an empty per-jitcode `exec.descrs`;
    /// its `d`/`j` argcodes resolve through the shared global build-time descr
    /// pool (`ensure_finish_setup` -> `JitCode::descr_at`),
    /// mirroring RPython's single shared `Assembler.descrs`. This checks that
    /// resolution wiring — not the full trace walk, which executes each
    /// residual (`self.next`, the predicate call) for real and so needs the live
    /// runtime with patched fn-addresses (a later activation slice), not a bare
    /// unit test.
    #[test]
    fn jd5_build_time_descrs_resolve_through_global_pool() {
        let _test_gil = crate::TestGilGuard::acquire();
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(FILTER_PORTAL_KEY)
            .expect("jd5's extracted main JitCode must be registered");
        let merge_points: Vec<_> = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .filter(|op| op.opname == "jit_merge_point")
            .collect();
        assert_eq!(merge_points.len(), 1);
        let banks =
            majit_metainterp::decode_jit_merge_point_banks(&canonical.code, merge_points[0].pc);
        assert_eq!(
            banks.green_i.len(),
            1,
            "extracted portal carries reverse as a green Int"
        );
        assert_eq!(
            banks.green_r.len(),
            2,
            "extracted portal carries callable_greenkey and greenkey as green Refs"
        );
        assert_eq!(banks.green_f.len(), 0);
        assert_eq!(banks.red_i.len(), 0, "extracted portal carries no red Ints");
        assert_eq!(
            banks.red_r.len(),
            2,
            "extracted portal carries w_iterable, w_predicate as red Refs"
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
                "jd5 portal jitcode dump still names {needle}:\n{dump}"
            );
        }

        let inline = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname.starts_with("inline_call_"))
            .expect("jd5 body has an inline call");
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
        assert!(n > 0, "build-time descr pool must be non-empty");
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
