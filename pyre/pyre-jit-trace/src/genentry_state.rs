//! jd2 (`generatorentry_driver`) symbolic + `JitState` scaffolding.
//!
//! `generator.py` `generatorentry_driver = jit.JitDriver(greens=['pycode'],
//! reds=['gen', 'w_arg'], get_printable_location=..., name='generatorentry')`
//! drives `send_ex` for a generator body `should_not_inline` refuses to
//! inline (two or more yields). `split_portal` copies the loop to
//! `generatorentry_portal_portal` and leaves the original as the runner
//! stub, so the registered main jitcode is that copy.
//!
//! * [`GenEntrySym`] — the merge-point banks of the portal: `gen`, `w_arg`.
//! * [`GenEntryJitState`] — `Meta = PyreMeta`, `Sym = GenEntrySym`, `Env = PyreEnv`.

use majit_ir::{GcRef, GreenKey, GreenType, OpRef, Type, Value};
use majit_metainterp::{JitCodeSym, JitDriverStaticData, JitState};

use crate::state::{PyreEnv, PyreMeta};
use pyre_object::{PY_NULL, PyObjectRef};

/// Registered main-jitcode key after `split_portal` copies the loop.
pub const GENENTRY_PORTAL_KEY: &str = "baseobjspace::generatorentry_portal_portal";

/// jd2 symbolic state at the `generatorentry_driver` merge point.
///
/// `generator.py` names the reds `gen` and `w_arg`; both are object
/// references, so the extracted banks are two ref registers.
pub struct GenEntrySym {
    /// `jit_merge_point(pycode=...)` green.
    pub pycode: PyObjectRef,
    /// The generator being resumed (`gen=self`).
    pub r#gen: OpRef,
    /// The value sent in (`w_arg`; `w_None` for `next`).
    pub w_arg: OpRef,
}

impl JitCodeSym for GenEntrySym {
    fn total_slots(&self) -> usize {
        0
    }

    fn loop_header_pc(&self) -> usize {
        // The marker's byte offset shifts with the extracted portal's op
        // layout, so discover it. The portal carries exactly one merge point
        // (`send_ex` has no `can_enter_jit`).
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(GENENTRY_PORTAL_KEY)
            .expect("jd2 portal jitcode must be registered");
        crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname == "jit_merge_point")
            .expect("jd2 portal body must contain a jit_merge_point")
            .pc
    }

    fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
        // pyjitpl.py opimpl_jit_merge_point → reached_loop_header redboxes
        if let Some(&(op, _)) = redboxes.first() {
            self.r#gen = op;
        }
        if let Some(&(op, _)) = redboxes.get(1) {
            self.w_arg = op;
        }
    }
}

/// jd2 `JitState`: reuses [`PyreMeta`] and the empty [`PyreEnv`], driving
/// [`GenEntrySym`]. Novable: the generator frame is reached through `gen`,
/// not carried as a virtualizable of this driver.
pub struct GenEntryJitState {
    /// The merge-point green pinned for this driver activation.
    pub pycode: PyObjectRef,
}

/// `jitdrivers_sd` index of `generatorentry_driver`.
pub const GENERATORENTRY_JD_INDEX: usize = 2;

/// jd2 greens `(pycode)` as a `GreenKey` (`generator.py` `greens=['pycode']`).
pub fn genentry_green_key(pycode: PyObjectRef) -> GreenKey {
    GreenKey::with_types(vec![pycode as i64], vec![GreenType::Ref])
}

/// Hash of the jd2 greens `(pycode)`.
pub fn genentry_green_hash(pycode: PyObjectRef) -> u64 {
    majit_metainterp::green_key_hash_typed(&[pycode as i64], &[GreenType::Ref])
}

/// `warmstate.py JitCell.get_jitcell` / `_get_jitcell(create=False)`:
/// resolve once and carry the cell key. `None` is a miss: this key owns
/// no cell and its raw bucket hash belongs to a different cell. Readers
/// treat that as a miss; writers call `ensure_cell_key`
/// (`_ensure_jit_cell_at_key` / `jit_cell_at_key`).
pub fn genentry_resolved_cell_key(
    warm: &majit_metainterp::warmstate::WarmEnterState,
    pycode: PyObjectRef,
) -> Option<u64> {
    let pin = majit_metainterp::GreenRefPin::pin_one(pycode as usize);
    let mut live = genentry_green_key(pin.live() as PyObjectRef);
    pin.reload(&mut live);
    warm.cell_key_for(&pin, &live)
}

/// Reds in merge-point bank order (red R: `gen`, `w_arg`).
pub fn genentry_live_values(w_gen: PyObjectRef, w_arg: PyObjectRef) -> Vec<Value> {
    vec![
        Value::Ref(GcRef(w_gen as usize)),
        Value::Ref(GcRef(w_arg as usize)),
    ]
}

impl GenEntryJitState {
    /// jd2 (`generatorentry_driver`) portal descriptor: greens `pycode`,
    /// reds `gen`, `w_arg`, no virtualizable, `no_loop_header` set because
    /// the source has no `can_enter_jit`.
    pub fn generatorentry_driver_descriptor() -> JitDriverStaticData {
        crate::state::PyreJitState::generatorentry_driver_descriptor()
    }
}

impl JitState for GenEntryJitState {
    type Meta = PyreMeta;
    type Sym = GenEntrySym;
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
        // The live reds are the tracer's InputArgs; this driver projects no
        // interpreter frame.
        let _ = meta;
        Vec::new()
    }

    fn create_sym(meta: &Self::Meta, header_pc: usize) -> Self::Sym {
        let _ = (meta, header_pc);
        GenEntrySym {
            pycode: PY_NULL,
            r#gen: OpRef::input_arg_typed(0, Type::Ref),
            w_arg: OpRef::input_arg_typed(1, Type::Ref),
        }
    }

    fn is_compatible(&self, meta: &Self::Meta) -> bool {
        // One novable shape per pycode.
        let _ = meta;
        true
    }

    fn restore(&mut self, meta: &Self::Meta, values: &[i64]) {
        // No interpreter frame to restore into; the reds live in the compiled
        // trace's registers.
        let _ = (meta, values);
    }

    fn collect_jump_args(sym: &Self::Sym) -> Vec<OpRef> {
        vec![sym.r#gen, sym.w_arg]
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
    use majit_metainterp::warmstate::WarmEnterState;

    #[test]
    fn genentry_resolved_cell_key_reads_the_warmstate_it_is_handed() {
        let _test_gil = crate::TestGilGuard::acquire();
        // several_yields CALL_ASSEMBLER and eval.rs genentry_merge_point
        // resolve on jitdrivers_sd[GENERATORENTRY_JD_INDEX].warmstate. A
        // colliding typed squatter occupies the bucket so the genentry cell
        // is minted (cell_key != hash). Portal slot 0 has no such cell, so
        // it still answers the raw hash.
        let portal = WarmEnterState::new(1039);
        let mut jd2 = WarmEnterState::new(1039);
        let pycode = 0x51ED as PyObjectRef;
        let typed = genentry_green_key(pycode);
        let hash = typed.get_uhash();
        // Occupy the production hash with a two-Int squatter so `typed`
        // mints. Same get_uhash, different comparekey (`warmstate.py` fold).
        let squatter = colliding_squatter_key(&typed);
        assert_eq!(squatter.get_uhash(), hash);
        assert_ne!(squatter, typed);
        {
            let pin = majit_metainterp::GreenRefPin::pin(&squatter);
            let mut live = pin.live_clone(&squatter);
            jd2.disable_noninlinable_function_for_key(&pin, &mut live);
        }
        let minted = {
            let pin = majit_metainterp::GreenRefPin::pin(&typed);
            let mut live = pin.live_clone(&typed);
            jd2.ensure_cell_key(&pin, &mut live)
        };
        assert_ne!(
            minted, hash,
            "the squatter keeps the raw hash; the typed cell is minted"
        );
        assert_eq!(
            genentry_resolved_cell_key(&jd2, pycode),
            Some(minted),
            "jd2 comparekey walks to the typed cell"
        );
        assert_eq!(
            genentry_resolved_cell_key(&portal, pycode),
            Some(hash),
            "portal slot 0 has no genentry cell for these greens"
        );
        let mut collision_only = WarmEnterState::new(1039);
        {
            let pin = majit_metainterp::GreenRefPin::pin(&squatter);
            let mut live = pin.live_clone(&squatter);
            collision_only.disable_noninlinable_function_for_key(&pin, &mut live);
        }
        assert_eq!(
            genentry_resolved_cell_key(&collision_only, pycode),
            None,
            "a colliding occupant without this key's cell is a miss"
        );
    }

    /// Two-Int key whose `get_uhash` equals `typed`'s.
    ///
    /// The multiplicative inverse of `GREEN_UHASH_MULT` undoes the last
    /// `green_uhash_step`, so the genentry cell mints a cell key. The
    /// squatter's shape need not match: the cell chain is bucketed by
    /// hash and filtered by `comparekey`.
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

    #[test]
    fn genentry_green_key_matches_descriptor_green_args_spec() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `descend_generatorentry` types the cell as `genentry_green_key(p)`;
        // `recursive_call_inline_or_assembler` builds the same `GreenKey`
        // from `jd.green_args_spec()` (`_green_args_spec` / `pycode`).
        let p = 0x51ED as PyObjectRef;
        let jd2 = GenEntryJitState::generatorentry_driver_descriptor();
        assert_eq!(
            genentry_green_key(p),
            GreenKey::with_types(vec![p as i64], jd2.green_args_spec()),
        );
    }
}
