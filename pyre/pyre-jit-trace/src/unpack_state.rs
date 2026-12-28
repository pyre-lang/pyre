//! Dormant jd1 (`unpackiterable_driver`) symbolic + `JitState` scaffolding.
//!
//! `baseobjspace.py`
//! `unpackiterable_driver = JitDriver(greens=['greenkey'], reds='auto', ...)`
//! drives the unknown-length unpack loop `unpackiterable_portal`
//! (`baseobjspace.py`, merge at `:1012`). This module supplies the
//! *dormant* second-driver types for the generic LLBC meta-tracer, via
//! [`UnpackJitState`]'s [`JitState`] implementation, without touching jd0's
//! `state.rs`:
//!
//! * [`UnpackSym`] — the extracted `reds='auto'` state of the Rust portal:
//!   `save_point`, `root_base`, and `items_slot`.
//! * [`UnpackJitState`] — `Meta = PyreMeta`, `Sym = UnpackSym`, `Env = PyreEnv`.
//!
//! Dormant means gated, not unbuilt: the descriptor builder, its second
//! `register_jitdriver_sd` registration in `build_jit_driver_pair`, the
//! merge-point invocation (`eval.rs drive_unpack_iterable_trace`) and the
//! blackhole entry (`pyre_jit::eval::resume_in_blackhole`) all exist.  What
//! keeps them off the hot path is `PYRE_JD1`, which is opt-in because pyre
//! drives jd1 through the same `MetaInterp.tracing` slot as the bytecode
//! portal — see `eval.rs jd1_experiment_enabled` for why that is not yet
//! RPython's independent second driver.

use majit_ir::{GreenKey, GreenType, OpRef, Type, Value};
use majit_metainterp::{JitCodeSym, JitDriverStaticData, JitState};

use crate::state::{PyreEnv, PyreMeta};
use pyre_object::{PY_NULL, PyObjectRef};

/// jd1 symbolic state carried across the `unpackiterable_driver` back-edge.
///
/// `baseobjspace.py` `reds='auto'` names the Python objects `w_iterator`
/// and `items`.  The extracted Rust portal cannot: there is no RPython GC
/// transform to keep those objects as traced locals, so they live on the
/// shadow stack and `reds='auto'` names `save_point`, `root_base`, and
/// `items_slot`.  Binding the objects as merge-point reds rematerializes
/// the slots after the marker and silently declines `try_fuse_drain_match`
/// (`front/result_exc.rs`), leaving `StopIteration` / `PyErrorKind::eq`
/// residuals.  JUMP / enter must match the extracted banks.
///
/// Convergence: an RPython-style GC transform that keeps `w_iterator` /
/// `items` as traced locals, so `reds='auto'` names them without a
/// shadow-stack pin and the drain fusion still sees
/// `next(shadow_stack_get(root_base))` as the last op of its block.
pub struct UnpackSym {
    /// baseobjspace.py jit_merge_point(greenkey=greenkey) green.
    pub greenkey: PyObjectRef,
    /// RootScope save_point word (`push_roots` length).
    pub save_point: OpRef,
    /// Shadow-stack slot of the pinned iterator.
    pub root_base: OpRef,
    /// Shadow-stack slot of the pinned `items` list (`root_base + 1`).
    pub items_slot: OpRef,
}

impl JitCodeSym for UnpackSym {
    fn total_slots(&self) -> usize {
        0
    }

    fn loop_header_pc(&self) -> usize {
        // The `jit_merge_point` byte offset shifts with the extracted drain
        // body's op layout (e.g. how the `unpackiterable_driver` receiver read
        // lowers), so discover it rather than hardcode.  The drain loop carries
        // exactly one merge point (`baseobjspace.py`, no `can_enter_jit`).
        let canonical =
            crate::jitcode_runtime::portal_jitcode_for_key("baseobjspace::unpackiterable_portal")
                .expect("jd1 portal jitcode must be registered");
        crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname == "jit_merge_point")
            .expect("jd1 drain body must contain a jit_merge_point")
            .pc
    }

    fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
        // pyjitpl.py opimpl_jit_merge_point → reached_loop_header redboxes
        if let Some(&(op, _)) = redboxes.first() {
            self.save_point = op;
        }
        if let Some(&(op, _)) = redboxes.get(1) {
            self.root_base = op;
        }
        if let Some(&(op, _)) = redboxes.get(2) {
            self.items_slot = op;
        }
    }
}

/// jd1 `JitState`: reuses [`PyreMeta`] (the "shape of the traced code") and the
/// empty [`PyreEnv`], driving [`UnpackSym`]. Novable, so the meta carries no
/// virtualizable payload and no extra reds.
pub struct UnpackJitState {
    /// The merge-point green pinned for this driver activation.
    pub greenkey: PyObjectRef,
}

/// Portal pin layout at the merge-point hook, in bank order:
/// `(save_point, root_base, items_slot)`.
///
/// The portal pins three objects (`w_iterator`, `items`, `greenkey`) after
/// `push_roots`, so the iterator slot is `len - 3`. `save_point == root_base`
/// because `pin_roots` runs immediately after `push_roots`. Call this only
/// while those three pins are still the top of the stack.
/// `drive_unpack_iterable_trace` captures the value before
/// `ResidualExceptionScope::park`; park roots a standing exception off
/// the LIFO stack, as [`majit_metainterp::blackhole::GuardExcRoot`] does.
pub fn jd1_root_base() -> (i64, i64, i64) {
    let root_base = pyre_object::gc_roots::shadow_stack_len().saturating_sub(3) as i64;
    (root_base, root_base, root_base + 1)
}

/// Loop-carried reds in merge-point bank order (red I, then red R).
///
/// `unpackiterable_portal` does `push_roots` then `pin_roots` of the three
/// objects with nothing in between, so the `RootScope` save point equals
/// `root_base`. The extracted merge names that word as a third red Int.
pub fn jd1_live_values_at(root_base: i64) -> Vec<Value> {
    let save_point = root_base;
    vec![
        Value::Int(save_point),
        Value::Int(root_base),
        Value::Int(root_base + 1),
    ]
}

/// `jitdrivers_sd` index of `unpackiterable_driver`: registered right
/// after the Python portal (`jitdriver_sd.index`).
pub const UNPACKITERABLE_JD_INDEX: usize = 1;

/// `baseobjspace.py` `greens=['greenkey']` — one Ref green.
pub const UNPACKITERABLE_GREEN_TYPES: [GreenType; 1] = [GreenType::Ref];

/// jd1 greens `(greenkey)` as a `GreenKey`
/// (`baseobjspace.py` `greens=['greenkey']`).
pub fn unpackiterable_green_key(greenkey: PyObjectRef) -> GreenKey {
    GreenKey::with_types(vec![greenkey as i64], UNPACKITERABLE_GREEN_TYPES)
}

/// Hash of the jd1 greens `(greenkey)`.
#[inline]
pub fn unpackiterable_green_hash(greenkey: PyObjectRef) -> u64 {
    majit_metainterp::green_key_hash_typed(&[greenkey as i64], &UNPACKITERABLE_GREEN_TYPES)
}

/// `warmstate.py JitCell.get_jitcell`: resolve the cell once for the door.
///
/// `JitCell.get_jitcell(*greenargs)` compares the live greens in place, so
/// this builds no [`GreenKey`]. The caller hashes first and passes the greens
/// re-read from their pin, because hashing a ref can collect
/// (`incminimark.py _find_shadow`).
#[inline]
pub fn unpackiterable_resolve_jit_cell(
    warm: &majit_metainterp::warmstate::WarmEnterState,
    hash: u64,
    greenkey: PyObjectRef,
) -> majit_metainterp::warmstate::ResolvedJitCell {
    let greenargs = [greenkey as i64];
    warm.resolve_jit_cell(hash, &greenargs, &UNPACKITERABLE_GREEN_TYPES)
}

impl UnpackJitState {
    /// jd1 (`unpackiterable_driver`) portal descriptor.
    /// `baseobjspace.py` `greens=['greenkey'], reds='auto'`. The extracted
    /// body names `save_point`, `root_base`, and `items_slot`.
    pub fn unpackiterable_driver_descriptor() -> JitDriverStaticData {
        // The three reds are locals of the portal, not marker operands, so the order is the detected one and is asserted by the unit test only by kind.
        let mut sd = JitDriverStaticData::new(
            vec![("greenkey", Type::Ref)],
            vec![
                ("save_point", Type::Int),
                ("root_base", Type::Int),
                ("items_slot", Type::Int),
            ],
        );
        // baseobjspace.py unpackiterable_driver = jit.JitDriver(name='unpackiterable', ...)
        sd.name = "unpackiterable".into();
        // baseobjspace.py `unpackiterable_driver` = reds='auto', only a
        // `jit_merge_point` in the `while True` drain (no `can_enter_jit`, no
        // `loop_header`). warmspot.py rewrite_can_enter_jits leaves `no_loop_header` at its
        // `True` default for such a driver, so `opimpl_jit_merge_point`
        // (pyjitpl.py) auto-adds the loop header unconditionally — the
        // first trace closes the loop on the `goto` back-edge instead of
        // unrolling the whole drain to the StopIteration finish.
        sd.no_loop_header = true;
        // Guard metadata decodes `-live-` from `MetaInterpStaticData.jitcodes`.
        // The callback name stays so this driver does not move in the same patch.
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
        // The live reds are the tracer's InputArgs, not interpreter-frame
        // values; the dormant driver holds no concrete frame to project them
        // from.
        let _ = meta;
        Vec::new()
    }

    fn create_sym(meta: &Self::Meta, header_pc: usize) -> Self::Sym {
        let _ = (meta, header_pc);
        UnpackSym {
            greenkey: PY_NULL,
            save_point: OpRef::input_arg_typed(0, Type::Int),
            root_base: OpRef::input_arg_typed(1, Type::Int),
            items_slot: OpRef::input_arg_typed(2, Type::Int),
        }
    }

    fn is_compatible(&self, meta: &Self::Meta) -> bool {
        // Single novable shape per greenkey.
        let _ = meta;
        true
    }

    fn restore(&mut self, meta: &Self::Meta, values: &[i64]) {
        // No interpreter frame to restore into; the reds live in the compiled
        // loop's registers.
        let _ = (meta, values);
    }

    fn collect_jump_args(sym: &Self::Sym) -> Vec<OpRef> {
        vec![sym.save_point, sym.root_base, sym.items_slot]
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
        let save_point = OpRef::input_arg_typed(10, Type::Int);
        let root_base = OpRef::input_arg_typed(11, Type::Int);
        let items_slot = OpRef::input_arg_typed(12, Type::Int);
        JitCodeSym::set_redboxes(
            &mut sym,
            &[
                (save_point, Type::Int),
                (root_base, Type::Int),
                (items_slot, Type::Int),
            ],
        );
        assert_eq!(
            UnpackJitState::collect_jump_args(&sym),
            vec![save_point, root_base, items_slot],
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
        let mut jd1 = WarmEnterState::new(1039);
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
        assert_eq!(
            unpackiterable_resolve_jit_cell(&jd1, hash, greenkey).cell_key(),
            Some(minted),
            "jd1 comparekey walks to the typed cell"
        );
        assert_eq!(
            unpackiterable_resolve_jit_cell(&portal, hash, greenkey).cell_key(),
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
        let canonical =
            crate::jitcode_runtime::portal_jitcode_for_key("baseobjspace::unpackiterable_portal")
                .expect("jd1's extracted main JitCode must be registered");
        // The extracted body is the walkable unpack loop: exactly one merge
        // point, whose byte offset depends on the drain body's op layout
        // (`UnpackSym::loop_header_pc` discovers it rather than hardcoding).
        let merge_points: Vec<_> = crate::jitcode_runtime::decoded_ops(&canonical.code)
            .filter(|op| op.opname == "jit_merge_point")
            .collect();
        assert_eq!(merge_points.len(), 1);
        let banks =
            majit_metainterp::decode_jit_merge_point_banks(&canonical.code, merge_points[0].pc);
        assert_eq!(banks.green_i.len(), 0);
        assert_eq!(banks.green_r.len(), 1);
        assert_eq!(banks.green_f.len(), 0);
        assert_eq!(
            banks.red_i.len(),
            3,
            "extracted portal carries RootScope save_point, root_base, and items_slot as red Ints"
        );
        assert_eq!(
            banks.red_r.len(),
            0,
            "extracted portal carries no object red; RootScope is its save_point Int"
        );
        assert_eq!(banks.red_f.len(), 0);

        crate::state::ensure_finish_setup();
        let jitcode = JitCode::from_canonical((*canonical).clone());
        // A build-time jitcode has no per-jitcode descr pool; every resolution
        // below therefore exercises the global fallback in `descr_at`.
        assert!(jitcode.exec.descrs.is_empty());

        // jd1's first inline-call names its callee in the leading 2-byte `d`
        // operand; `descr_at` must map it to a JitCode through the global
        // pool. Every `inline_call_*` spelling puts `d` first (`dR>r`,
        // `dIR`, `dIRF>f`, ...), so the family is what this reads -- the body
        // currently inlines `drain_append_at` as `inline_call_ir_v/dIR`.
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

        // Every slot in the shared pool resolves, and it carries both the
        // JitCode (inline-call) and Call (residual-call) descr families the jd1
        // loop body reads back via `descr_at` — the residual-call descr read
        // that previously panicked on the empty per-jitcode pool.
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
