//! jd4 (`list._do_extend_from_iterable` / `_do_extend_jitdriver`) symbolic +
//! `JitState` scaffolding.
//!
//! `listobject.py`
//! `_do_extend_jitdriver = JitDriver(greens=['strategy_type', 'greenkey'],
//! reds='auto', name='list__do_extend_from_iterable')`
//! drives `_do_extend_from_iterable`. Declared greens here are
//! `(strategy_type, greenkey)`. This module supplies the fourth-driver
//! types for the generic LLBC meta-tracer, via [`ExtendJitState`]'s
//! [`JitState`] implementation.
//!
//! * [`ExtendSym`] — the extracted `reds='auto'` of the split portal:
//!   `w_iterator`, `w_list`, and `i`.
//!   `split_portal` copies the loop to `list_extend_portal_portal`.
//! * [`ExtendJitState`] — `Meta = PyreMeta`, `Sym = ExtendSym`,
//!   `Env = PyreEnv`.
//!
//! `strategy_type` is an Int green. Upstream `type(w_list.strategy)` is the
//! strategy class object (a Ref). pyre's `ListStrategy` is a `#[repr(u8)]`
//! enum, so the discriminant is the green; `ListStrategy::class_name`
//! keeps the printable spelling.

use std::sync::LazyLock;

use majit_ir::{GcRef, GreenKey, GreenType, OpRef, Type, Value};
use majit_metainterp::{JitArgKind, JitCodeSym, JitDriverStaticData, JitState};

use crate::jitcode_runtime::CompiledJitDriver;
use crate::state::{PyreEnv, PyreMeta};
use pyre_object::{PY_NULL, PyObjectRef};

/// Registered main-jitcode key after `split_portal` copies the loop.
pub const LIST_EXTEND_PORTAL_KEY: &str = "type_methods::list_extend_portal_portal";

/// `jitdrivers_sd` index of `_do_extend_jitdriver`: registered right
/// after `tuple.hash` (`jitdriver_sd.index`).
pub const LIST_EXTEND_JD_INDEX: usize = 4;

/// The driver's static data record, resolved once
/// (`split_graph_and_record_jitdriver` / `jitdriver_sd`).
pub fn list_extend_driver() -> &'static CompiledJitDriver {
    static DRIVER: LazyLock<&'static CompiledJitDriver> = LazyLock::new(|| {
        let driver = crate::jitcode_runtime::compiled_jit_driver_for_key(LIST_EXTEND_PORTAL_KEY)
            .unwrap_or_else(|| panic!("missing compiled JIT driver `{LIST_EXTEND_PORTAL_KEY}`"));
        assert_eq!(
            driver.red_marker_positions.as_ref().map(Vec::len),
            Some(3),
            "list_extend red_marker_positions length"
        );
        driver
    });
    *DRIVER
}

/// Marker extras after the greens:
/// `_do_extend_jitdriver.jit_merge_point(strategy_type, greenkey, w_iterator, w_list, i)`.
///
/// The marker's explicit red operands are this port's declaration of which
/// live variable is which. `jtransform.py` `autodetect_jit_markers_redvars`
/// rewrites them; `warmspot.py` `make_args_specification` consumes that
/// list. Seeders permute this declaration through `red_marker_positions`.
pub const LIST_EXTEND_MARKER_REDS: [(&'static str, Type); 3] = [
    ("w_iterator", Type::Ref),
    ("w_list", Type::Ref),
    ("i", Type::Int),
];

/// jd4 symbolic state at the `_do_extend_jitdriver` merge point.
///
/// `listobject.py` `reds='auto'` names the Python objects `w_list` and
/// `w_iterator` and the count `i`.
pub struct ExtendSym {
    /// `listobject.py` `jit_merge_point(strategy_type=type(w_list.strategy))`.
    pub strategy_type: i64,
    /// `listobject.py` `jit_merge_point(greenkey=greenkey)` green.
    pub greenkey: PyObjectRef,
    /// Iterator drained by the portal (`w_iterator`).
    pub w_iterator: OpRef,
    /// List being extended (`w_list`).
    pub w_list: OpRef,
    /// Loop-carried append count (`listobject.py` `i`).
    pub i: OpRef,
}

impl JitCodeSym for ExtendSym {
    fn total_slots(&self) -> usize {
        0
    }

    fn loop_header_pc(&self) -> usize {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(LIST_EXTEND_PORTAL_KEY)
            .expect("jd4 portal jitcode must be registered");
        crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname == "jit_merge_point")
            .expect("jd4 portal body must contain a jit_merge_point")
            .pc
    }

    fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
        // pyjitpl.py `opimpl_jit_merge_point` → `reached_loop_header(greenboxes, redboxes)`:
        // the boxes held by the merge point's red registers, in rewritten
        // list order (`handle_jit_marker__jit_merge_point` / `make_three_lists`).
        let recorded = list_extend_recorded_reds();
        assert_eq!(
            redboxes.len(),
            recorded.len(),
            "list_extend merge-point red count, got {redboxes:?}"
        );
        for ((name, ty), (op, got_ty)) in recorded.iter().zip(redboxes) {
            assert_eq!(*got_ty, *ty, "list_extend red `{name}`");
            match *name {
                "w_iterator" => self.w_iterator = *op,
                "w_list" => self.w_list = *op,
                "i" => self.i = *op,
                other => panic!("unknown list_extend marker red `{other}`"),
            }
        }
    }
}

/// jd4 `JitState`: reuses [`PyreMeta`] and the empty [`PyreEnv`], driving
/// [`ExtendSym`]. Novable, so the meta carries no virtualizable payload.
pub struct ExtendJitState {
    /// The merge-point Int green pinned for this driver activation.
    pub strategy_type: i64,
    /// The merge-point Ref green pinned for this driver activation.
    pub greenkey: PyObjectRef,
}

/// `listobject.py` `greens=['strategy_type', 'greenkey']` — Int then Ref.
pub const LIST_EXTEND_GREEN_TYPES: [GreenType; 2] = [GreenType::Int, GreenType::Ref];

/// jd4 greens `(strategy_type, greenkey)` as a `GreenKey`
/// (`listobject.py` `greens=['strategy_type', 'greenkey']`).
pub fn list_extend_green_key(strategy_type: i64, greenkey: PyObjectRef) -> GreenKey {
    GreenKey::with_types(
        vec![strategy_type, greenkey as i64],
        LIST_EXTEND_GREEN_TYPES,
    )
}

/// Hash of the jd4 greens `(strategy_type, greenkey)`.
#[inline]
pub fn list_extend_green_hash(strategy_type: i64, greenkey: PyObjectRef) -> u64 {
    majit_metainterp::green_key_hash_typed(
        &[strategy_type, greenkey as i64],
        &LIST_EXTEND_GREEN_TYPES,
    )
}

fn list_extend_recorded_reds() -> Vec<(&'static str, Type)> {
    crate::jitcode_runtime::compiled_reds(LIST_EXTEND_PORTAL_KEY, &LIST_EXTEND_MARKER_REDS)
}

fn list_extend_marker_boxes(sym: &ExtendSym) -> [(OpRef, Type); 3] {
    [
        (sym.w_iterator, LIST_EXTEND_MARKER_REDS[0].1),
        (sym.w_list, LIST_EXTEND_MARKER_REDS[1].1),
        (sym.i, LIST_EXTEND_MARKER_REDS[2].1),
    ]
}

fn list_extend_sym_from_recorded() -> ExtendSym {
    let mut w_iterator = None;
    let mut w_list = None;
    let mut i = None;
    for (slot, (name, ty)) in list_extend_recorded_reds().into_iter().enumerate() {
        let op = OpRef::input_arg_typed(slot as u32, ty);
        match name {
            "w_iterator" => w_iterator = Some(op),
            "w_list" => w_list = Some(op),
            "i" => i = Some(op),
            other => panic!("unknown list_extend marker red `{other}`"),
        }
    }
    ExtendSym {
        strategy_type: 0,
        greenkey: PY_NULL,
        w_iterator: w_iterator.expect("list_extend marker red `w_iterator`"),
        w_list: w_list.expect("list_extend marker red `w_list`"),
        i: i.expect("list_extend marker red `i`"),
    }
}

/// Reds in rewritten merge-point order, from marker extras.
pub fn list_extend_live_values(w_iterator: PyObjectRef, w_list: PyObjectRef, i: i64) -> Vec<Value> {
    crate::jitcode_runtime::permute_marker_reds_on(
        list_extend_driver(),
        &[
            Value::Ref(GcRef(w_iterator as usize)),
            Value::Ref(GcRef(w_list as usize)),
            Value::Int(i),
        ],
    )
}

/// Trace `red_args` in rewritten slot order.
pub fn list_extend_trace_red_args(
    w_iterator: PyObjectRef,
    w_list: PyObjectRef,
    i: i64,
) -> Vec<(JitArgKind, OpRef, i64)> {
    let live = list_extend_live_values(w_iterator, w_list, i);
    list_extend_recorded_reds()
        .into_iter()
        .enumerate()
        .map(|(slot, (_, ty))| {
            (
                JitArgKind::from_type(ty).expect("list_extend red is I/R/F"),
                OpRef::input_arg_typed(slot as u32, ty),
                crate::jitcode_runtime::red_value_word(&live[slot]),
            )
        })
        .collect()
}

/// Retry `red_args` after `set_redboxes`: loop-carried OpRefs in recorded
/// order, concrete words from `live`.
pub fn list_extend_trace_red_args_from_sym(
    sym: &ExtendSym,
    live: &[Value],
) -> Vec<(JitArgKind, OpRef, i64)> {
    crate::jitcode_runtime::permute_marker_reds_on(
        list_extend_driver(),
        &list_extend_marker_boxes(sym),
    )
    .into_iter()
    .zip(live)
    .map(|((op, ty), value)| {
        (
            JitArgKind::from_type(ty).expect("list_extend red is I/R/F"),
            op,
            crate::jitcode_runtime::red_value_word(value),
        )
    })
    .collect()
}

/// CRN I/R banks → marker extras `(w_iterator, w_list, i)`.
///
/// `jitexc.py` `ContinueRunningNormally` carries kind banks;
/// `warmspot.py` `handle_jitexception` walks the rewritten marker list.
pub fn list_extend_portal_args(ints: &[i64], refs: &[i64]) -> (PyObjectRef, PyObjectRef, i64) {
    let driver = list_extend_driver();
    let live = crate::jitcode_runtime::compiled_red_values_from_kind_banks_on(driver, ints, refs);
    let marker = crate::jitcode_runtime::marker_reds_from_recorded_on(driver, &live);
    let ref_at = |idx: usize| match marker.get(idx) {
        Some(Some(Value::Ref(GcRef(ptr)))) => *ptr as PyObjectRef,
        other => panic!("list_extend marker red {idx}, got {other:?}"),
    };
    let i = match marker.get(2) {
        Some(Some(Value::Int(v))) => *v,
        other => panic!("list_extend marker red 2, got {other:?}"),
    };
    (ref_at(0), ref_at(1), i)
}

impl ExtendJitState {
    /// jd4 (`_do_extend_jitdriver`) portal descriptor.
    /// `listobject.py` `greens=['strategy_type', 'greenkey'], reds='auto'`.
    /// The extracted body names `w_iterator`, `w_list`, and `i`.
    pub fn list_extend_driver_descriptor() -> JitDriverStaticData {
        let mut sd = JitDriverStaticData::new(
            vec![("strategy_type", Type::Int), ("greenkey", Type::Ref)],
            crate::jitcode_runtime::compiled_reds(LIST_EXTEND_PORTAL_KEY, &LIST_EXTEND_MARKER_REDS),
        );
        // listobject.py _do_extend_jitdriver = jit.JitDriver(name='list__do_extend_from_iterable', ...)
        sd.name = "list__do_extend_from_iterable".into();
        // listobject.py `_do_extend_jitdriver` = reds='auto', only a
        // `jit_merge_point` in the `while True` drain (no `can_enter_jit`, no
        // `loop_header`). warmspot.py rewrite_can_enter_jits leaves `no_loop_header` at its
        // `True` default for such a driver, so `opimpl_jit_merge_point`
        // (pyjitpl.py) auto-adds the loop header unconditionally.
        sd.no_loop_header = true;
        sd.frame_value_count_fn = Some(crate::state::build_time_frame_value_count_at);
        sd
    }
}

impl JitState for ExtendJitState {
    type Meta = PyreMeta;
    type Sym = ExtendSym;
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
        list_extend_sym_from_recorded()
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
            list_extend_driver(),
            &list_extend_marker_boxes(sym),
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
    fn set_redboxes_follows_the_live_value_order() {
        // pyjitpl.py `opimpl_jit_merge_point` reads the live `%I`/`%R`
        // boxes and `reached_loop_header` / `compile_loop` uses
        // `live_arg_boxes = greenboxes + redboxes`. The CloseLoop JUMP is
        // `collect_jump_args`, so `set_redboxes` must replace the portal
        // InputArgs with the loop-carried values the body just wrote.
        let meta = ExtendJitState {
            strategy_type: 0,
            greenkey: PY_NULL,
        }
        .build_meta(0, &PyreEnv);
        let mut sym = ExtendJitState::create_sym(&meta, 0);
        let recorded = list_extend_recorded_reds();
        let redboxes: Vec<(OpRef, Type)> = recorded
            .iter()
            .enumerate()
            .map(|(i, (_, ty))| (OpRef::input_arg_typed(10 + i as u32, *ty), *ty))
            .collect();
        JitCodeSym::set_redboxes(&mut sym, &redboxes);
        assert_eq!(
            ExtendJitState::collect_jump_args(&sym),
            redboxes.iter().map(|(op, _)| *op).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn jd4_build_time_descrs_resolve_through_global_pool() {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(LIST_EXTEND_PORTAL_KEY)
            .expect("jd4's extracted main JitCode must be registered");
        let merge_points: Vec<_> = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .filter(|op| op.opname == "jit_merge_point")
            .collect();
        assert_eq!(merge_points.len(), 1);
        let banks =
            majit_metainterp::decode_jit_merge_point_banks(&canonical.code, merge_points[0].pc);
        assert_eq!(
            banks.green_i.len(),
            1,
            "extracted portal carries strategy_type as a green Int"
        );
        assert_eq!(banks.green_r.len(), 1);
        assert_eq!(banks.green_f.len(), 0);
        assert_eq!(
            banks.red_i.len(),
            1,
            "extracted portal carries i as a red Int"
        );
        assert_eq!(
            banks.red_r.len(),
            2,
            "extracted portal carries w_iterator, w_list as red Refs"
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
                "jd4 portal jitcode dump still names {needle}:\n{dump}"
            );
        }

        let inline = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname.starts_with("inline_call_"))
            .expect("jd4 body has an inline call");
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
