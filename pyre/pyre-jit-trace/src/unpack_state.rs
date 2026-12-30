//! jd1 (`unpackiterable_driver`) symbolic + `JitState` scaffolding.
//!
//! `baseobjspace.py`
//! `unpackiterable_driver = JitDriver(greens=['greenkey'], reds='auto',
//! name='unpackiterable')`
//! drives `_unpackiterable_unknown_length`. Declared greens here are
//! `(greenkey)`. This module supplies the second-driver types for the generic
//! LLBC meta-tracer, via [`UnpackJitState`]'s [`JitState`] implementation.
//!
//! * [`UnpackSym`] — the extracted `reds='auto'` of the split portal:
//!   `w_iterator` and `items`.
//!   `split_portal` copies the loop to `unpackiterable_portal_portal`.
//! * [`UnpackJitState`] — `Meta = PyreMeta`, `Sym = UnpackSym`,
//!   `Env = PyreEnv`.
//!
//! `greenkey` is a Ref (`iterator_greenkey`).

use std::sync::LazyLock;

use majit_ir::{GcRef, GreenKey, GreenType, OpRef, Type, Value};
use majit_metainterp::{JitArgKind, JitCodeSym, JitDriverStaticData, JitState};

use crate::jitcode_runtime::CompiledJitDriver;
use crate::state::{PyreEnv, PyreMeta};
use pyre_object::{PY_NULL, PyObjectRef};

/// Registered main-jitcode key after `split_portal` copies the loop.
pub const UNPACKITERABLE_PORTAL_KEY: &str = "baseobjspace::unpackiterable_portal_portal";

/// `jitdrivers_sd` index of `unpackiterable_driver`: registered right
/// after the Python portal (`jitdriver_sd.index`).
pub const UNPACKITERABLE_JD_INDEX: usize = 1;

/// The driver's static data record, resolved once
/// (`split_graph_and_record_jitdriver` / `jitdriver_sd`).
pub fn unpackiterable_driver() -> &'static CompiledJitDriver {
    static DRIVER: LazyLock<&'static CompiledJitDriver> = LazyLock::new(|| {
        let driver = crate::jitcode_runtime::compiled_jit_driver_for_key(UNPACKITERABLE_PORTAL_KEY)
            .unwrap_or_else(|| panic!("missing compiled JIT driver `{UNPACKITERABLE_PORTAL_KEY}`"));
        assert_eq!(
            driver.red_marker_positions.as_ref().map(Vec::len),
            Some(2),
            "unpackiterable red_marker_positions length"
        );
        driver
    });
    *DRIVER
}

/// Marker extras after the greens:
/// `unpackiterable_driver.jit_merge_point(greenkey, w_iterator, items)`.
///
/// The marker's explicit red operands are this port's declaration of which
/// live variable is which. `jtransform.py` `autodetect_jit_markers_redvars`
/// rewrites them; `warmspot.py` `make_args_specification` consumes that
/// list. Seeders permute this declaration through `red_marker_positions`.
pub const UNPACKITERABLE_MARKER_REDS: [(&'static str, Type); 2] =
    [("w_iterator", Type::Ref), ("items", Type::Ref)];

/// jd1 symbolic state at the `unpackiterable_driver` merge point.
///
/// `baseobjspace.py` `reds='auto'` names the Python objects `w_iterator`
/// and `items`.
pub struct UnpackSym {
    /// `baseobjspace.py` `jit_merge_point(greenkey=greenkey)` green.
    pub greenkey: PyObjectRef,
    /// Iterator drained by the portal (`w_iterator`).
    pub w_iterator: OpRef,
    /// List being filled (`items`).
    pub items: OpRef,
}

impl JitCodeSym for UnpackSym {
    fn total_slots(&self) -> usize {
        0
    }

    fn loop_header_pc(&self) -> usize {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(UNPACKITERABLE_PORTAL_KEY)
            .expect("jd1 portal jitcode must be registered");
        crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname == "jit_merge_point")
            .expect("jd1 portal body must contain a jit_merge_point")
            .pc
    }

    fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
        // pyjitpl.py `opimpl_jit_merge_point` → `reached_loop_header(greenboxes, redboxes)`:
        // the boxes held by the merge point's red registers, in rewritten
        // list order (`handle_jit_marker__jit_merge_point` / `make_three_lists`).
        let recorded = unpackiterable_recorded_reds();
        assert_eq!(
            redboxes.len(),
            recorded.len(),
            "unpackiterable merge-point red count, got {redboxes:?}"
        );
        for ((name, ty), (op, got_ty)) in recorded.iter().zip(redboxes) {
            assert_eq!(*got_ty, *ty, "unpackiterable red `{name}`");
            match *name {
                "w_iterator" => self.w_iterator = *op,
                "items" => self.items = *op,
                other => panic!("unknown unpackiterable marker red `{other}`"),
            }
        }
    }
}

/// jd1 `JitState`: reuses [`PyreMeta`] and the empty [`PyreEnv`], driving
/// [`UnpackSym`]. Novable, so the meta carries no virtualizable payload.
pub struct UnpackJitState {
    /// The merge-point Ref green pinned for this driver activation.
    pub greenkey: PyObjectRef,
}

/// Declared greens `(greenkey)` — one Ref.
/// Upstream `greens=['greenkey']`.
pub const UNPACKITERABLE_GREEN_TYPES: [GreenType; 1] = [GreenType::Ref];

/// jd1 greens `(greenkey)` as a `GreenKey`.
/// Upstream `greens=['greenkey']`.
pub fn unpackiterable_green_key(greenkey: PyObjectRef) -> GreenKey {
    GreenKey::with_types(vec![greenkey as i64], UNPACKITERABLE_GREEN_TYPES)
}

/// Hash of the jd1 greens `(greenkey)`.
#[inline]
pub fn unpackiterable_green_hash(greenkey: PyObjectRef) -> u64 {
    majit_metainterp::green_key_hash_typed(&[greenkey as i64], &UNPACKITERABLE_GREEN_TYPES)
}

fn unpackiterable_recorded_reds() -> Vec<(&'static str, Type)> {
    crate::jitcode_runtime::compiled_reds(UNPACKITERABLE_PORTAL_KEY, &UNPACKITERABLE_MARKER_REDS)
}

fn unpackiterable_marker_boxes(sym: &UnpackSym) -> [(OpRef, Type); 2] {
    [
        (sym.w_iterator, UNPACKITERABLE_MARKER_REDS[0].1),
        (sym.items, UNPACKITERABLE_MARKER_REDS[1].1),
    ]
}

fn unpackiterable_sym_from_recorded() -> UnpackSym {
    let mut w_iterator = None;
    let mut items = None;
    for (slot, (name, ty)) in unpackiterable_recorded_reds().into_iter().enumerate() {
        let op = OpRef::input_arg_typed(slot as u32, ty);
        match name {
            "w_iterator" => w_iterator = Some(op),
            "items" => items = Some(op),
            other => panic!("unknown unpackiterable marker red `{other}`"),
        }
    }
    UnpackSym {
        greenkey: PY_NULL,
        w_iterator: w_iterator.expect("unpackiterable marker red `w_iterator`"),
        items: items.expect("unpackiterable marker red `items`"),
    }
}

/// Reds in rewritten merge-point order, from marker extras.
pub fn unpackiterable_live_values(w_iterator: PyObjectRef, items: PyObjectRef) -> Vec<Value> {
    crate::jitcode_runtime::permute_marker_reds_on(
        unpackiterable_driver(),
        &[
            Value::Ref(GcRef(w_iterator as usize)),
            Value::Ref(GcRef(items as usize)),
        ],
    )
}

/// Trace `red_args` in rewritten slot order.
pub fn unpackiterable_trace_red_args(
    w_iterator: PyObjectRef,
    items: PyObjectRef,
) -> Vec<(JitArgKind, OpRef, i64)> {
    let live = unpackiterable_live_values(w_iterator, items);
    unpackiterable_recorded_reds()
        .into_iter()
        .enumerate()
        .map(|(slot, (_, ty))| {
            (
                JitArgKind::from_type(ty).expect("unpackiterable red is I/R/F"),
                OpRef::input_arg_typed(slot as u32, ty),
                crate::jitcode_runtime::red_value_word(&live[slot]),
            )
        })
        .collect()
}

/// Retry `red_args` after `set_redboxes`: loop-carried OpRefs in recorded
/// order, concrete words from `live`.
pub fn unpackiterable_trace_red_args_from_sym(
    sym: &UnpackSym,
    live: &[Value],
) -> Vec<(JitArgKind, OpRef, i64)> {
    crate::jitcode_runtime::permute_marker_reds_on(
        unpackiterable_driver(),
        &unpackiterable_marker_boxes(sym),
    )
    .into_iter()
    .zip(live)
    .map(|((op, ty), value)| {
        (
            JitArgKind::from_type(ty).expect("unpackiterable red is I/R/F"),
            op,
            crate::jitcode_runtime::red_value_word(value),
        )
    })
    .collect()
}

/// CRN I/R banks → marker extras `(w_iterator, items)`.
///
/// `jitexc.py` `ContinueRunningNormally` carries kind banks;
/// `warmspot.py` `handle_jitexception` walks the rewritten marker list.
pub fn unpackiterable_portal_args(ints: &[i64], refs: &[i64]) -> (PyObjectRef, PyObjectRef) {
    let driver = unpackiterable_driver();
    let live = crate::jitcode_runtime::compiled_red_values_from_kind_banks_on(driver, ints, refs);
    let marker = crate::jitcode_runtime::marker_reds_from_recorded_on(driver, &live);
    let ref_at = |idx: usize| match marker.get(idx) {
        Some(Some(Value::Ref(GcRef(ptr)))) => *ptr as PyObjectRef,
        other => panic!("unpackiterable marker red {idx}, got {other:?}"),
    };
    (ref_at(0), ref_at(1))
}

impl UnpackJitState {
    /// jd1 (`unpackiterable_driver`) portal descriptor.
    /// Declared greens `(greenkey)`, `reds='auto'`.
    /// Upstream `greens=['greenkey']`.
    /// The extracted body names `w_iterator` and `items`.
    pub fn unpackiterable_driver_descriptor() -> JitDriverStaticData {
        let mut sd = JitDriverStaticData::new(
            vec![("greenkey", Type::Ref)],
            unpackiterable_recorded_reds(),
        );
        // baseobjspace.py unpackiterable_driver = jit.JitDriver(name='unpackiterable', ...)
        sd.name = "unpackiterable".into();
        // baseobjspace.py `unpackiterable_driver` = reds='auto', only a
        // `jit_merge_point` in the `while True` drain (no `can_enter_jit`, no
        // `loop_header`). warmspot.py rewrite_can_enter_jits leaves `no_loop_header` at its
        // `True` default for such a driver, so `opimpl_jit_merge_point`
        // (pyjitpl.py) auto-adds the loop header unconditionally.
        sd.no_loop_header = true;
        sd.frame_value_count_fn = Some(crate::state::build_time_frame_value_count_at);
        sd
    }
}

impl JitState for UnpackJitState {
    type Meta = PyreMeta;
    type Sym = UnpackSym;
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
        unpackiterable_sym_from_recorded()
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
            unpackiterable_driver(),
            &unpackiterable_marker_boxes(sym),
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
    use majit_ir::GreenKey;
    use majit_jitcode::jitcode::BhDescr;
    use majit_metainterp::warmstate::WarmEnterState;
    use majit_metainterp::{JitCode, RuntimeBhDescr};

    #[test]
    fn set_redboxes_follows_the_live_value_order() {
        // pyjitpl.py `opimpl_jit_merge_point` reads the live `%I`/`%R`
        // boxes and `reached_loop_header` / `compile_loop` uses
        // `live_arg_boxes = greenboxes + redboxes`. The CloseLoop JUMP is
        // `collect_jump_args`, so `set_redboxes` must replace the portal
        // InputArgs with the loop-carried values the body just wrote.
        let meta = UnpackJitState { greenkey: PY_NULL }.build_meta(0, &PyreEnv);
        let mut sym = UnpackJitState::create_sym(&meta, 0);
        let recorded = unpackiterable_recorded_reds();
        let redboxes: Vec<(OpRef, Type)> = recorded
            .iter()
            .enumerate()
            .map(|(i, (_, ty))| (OpRef::input_arg_typed(10 + i as u32, *ty), *ty))
            .collect();
        JitCodeSym::set_redboxes(&mut sym, &redboxes);
        assert_eq!(
            UnpackJitState::collect_jump_args(&sym),
            redboxes.iter().map(|(op, _)| *op).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn unpackiterable_green_key_matches_descriptor_green_args_spec() {
        let p = 0x51ED as PyObjectRef;
        let jd1 = UnpackJitState::unpackiterable_driver_descriptor();
        assert_eq!(
            unpackiterable_green_key(p),
            GreenKey::with_types(vec![p as i64], jd1.green_args_spec()),
        );
    }

    #[test]
    fn unpackiterable_resolve_jit_cell_reads_the_warmstate_it_is_handed() {
        let portal = WarmEnterState::new(1039);
        let jd1 = WarmEnterState::new(1039);
        let greenkey = 0x51ED as PyObjectRef;
        let typed = unpackiterable_green_key(greenkey);
        let hash = typed.get_uhash();
        let squatter = colliding_squatter_key(&typed);
        assert_eq!(squatter.get_uhash(), hash);
        assert_ne!(squatter, typed);
        {
            let pin = majit_metainterp::GreenRefPin::pin(&squatter);
            let mut live = pin.live_clone(&squatter);
            jd1.disable_noninlinable_function_for_key(&pin, &mut live);
        }
        let minted = {
            let pin = majit_metainterp::GreenRefPin::pin(&typed);
            let mut live = pin.live_clone(&typed);
            jd1.ensure_cell_key(&pin, &mut live)
        };
        assert_ne!(
            minted, hash,
            "the squatter keeps the raw hash; the typed cell is minted"
        );
        let greenargs = [greenkey as i64];
        assert_eq!(
            jd1.resolve_jit_cell(hash, &greenargs, &UNPACKITERABLE_GREEN_TYPES)
                .cell_key(),
            Some(minted),
            "jd1 comparekey walks to the typed cell"
        );
        assert_eq!(
            portal
                .resolve_jit_cell(hash, &greenargs, &UNPACKITERABLE_GREEN_TYPES)
                .cell_key(),
            None,
            "portal slot 0 has no unpackiterable cell for these greens"
        );
    }

    fn colliding_squatter_key(typed: &GreenKey) -> GreenKey {
        use majit_ir::{GREEN_UHASH_MULT, GREEN_UHASH_SEED, green_uhash_step};
        let hash = typed.get_uhash();
        let mut inverse: u64 = 1;
        for _ in 0..6 {
            inverse =
                inverse.wrapping_mul(2u64.wrapping_sub(GREEN_UHASH_MULT.wrapping_mul(inverse)));
        }
        let first = 1i64;
        let prefix = green_uhash_step(GREEN_UHASH_SEED, GreenType::Int, first);
        GreenKey::new(vec![first, (prefix ^ hash.wrapping_mul(inverse)) as i64])
    }

    /// jd1's extracted main JitCode carries an empty per-jitcode `exec.descrs`;
    /// its `d`/`j` argcodes resolve through the shared global build-time descr
    /// pool (`ensure_finish_setup` -> `JitCode::descr_at`),
    /// mirroring RPython's single shared `Assembler.descrs`. This checks that
    /// resolution wiring — not the full trace walk, which executes each
    /// residual (`self.next`, `items.append`) for real and so needs the live
    /// runtime with patched fn-addresses (a later activation slice), not a bare
    /// unit test.
    #[test]
    fn jd1_build_time_descrs_resolve_through_global_pool() {
        let _test_gil = crate::TestGilGuard::acquire();
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(UNPACKITERABLE_PORTAL_KEY)
            .expect("jd1's extracted main JitCode must be registered");
        let merge_points: Vec<_> = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .filter(|op| op.opname == "jit_merge_point")
            .collect();
        assert_eq!(merge_points.len(), 1);
        let banks =
            majit_metainterp::decode_jit_merge_point_banks(&canonical.code, merge_points[0].pc);
        assert_eq!(banks.green_i.len(), 0);
        assert_eq!(banks.green_r.len(), 1);
        assert_eq!(banks.green_f.len(), 0);
        assert_eq!(banks.red_i.len(), 0, "extracted portal carries no red Ints");
        assert_eq!(
            banks.red_r.len(),
            2,
            "extracted portal carries w_iterator, items as red Refs"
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
                "jd1 portal jitcode dump still names {needle}:\n{dump}"
            );
        }

        let inline = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname.starts_with("inline_call_"))
            .expect("jd1 body has an inline call");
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
