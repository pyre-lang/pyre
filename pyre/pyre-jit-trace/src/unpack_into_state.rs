//! jd6 (`unpack_into`) symbolic + `JitState` scaffolding.
//!
//! `generator.py` `_create_unpack_into`:
//! `jitdriver = JitDriver(greens=['pycode'], reds='auto', name='unpack_into')`
//! drives `unpack_into_w`. This module supplies the sixth-driver types for
//! the generic LLBC meta-tracer, via [`UnpackIntoJitState`]'s [`JitState`]
//! implementation.
//!
//! * [`UnpackIntoSym`] — the extracted `reds='auto'` of the split portal
//!   in merge-point Int order: `save_point`, `list_slot`, `root_base`.
//!   The source pins `[w_gen, w_list, pycode]`. `split_portal` copies the
//!   loop to `unpack_into_w_portal_portal`.
//! * [`UnpackIntoJitState`] — `Meta = PyreMeta`, `Sym = UnpackIntoSym`,
//!   `Env = PyreEnv`.
//!
//! The interp-level twin `unpack_into` (a `Vec` of `W_Root`) is still a
//! no-op merge point; this slot is `unpack_into_w` only
//! (`listobject.py ListStrategy.extend` / `space.is_generator`).

use majit_ir::{GreenKey, GreenType, OpRef, Type, Value};
use majit_metainterp::{JitCodeSym, JitDriverStaticData, JitState};

use crate::state::{PyreEnv, PyreMeta};
use pyre_object::{PY_NULL, PyObjectRef};

/// Registered main-jitcode key after `split_portal` copies the loop.
pub const UNPACK_INTO_PORTAL_KEY: &str = "baseobjspace::unpack_into_w_portal_portal";

/// `jitdrivers_sd` index of `unpack_into`: registered right after
/// `filter_jitdriver` (`jitdriver_sd.index`).
pub const UNPACK_INTO_JD_INDEX: usize = 6;

/// jd6 symbolic state carried across the `unpack_into` back-edge.
///
/// `generator.py` `reds='auto'` names `self` and `results`. The extracted
/// Rust portal cannot keep those objects as traced locals, so they live
/// on the shadow stack and `reds='auto'` names `save_point`, `list_slot`,
/// and `root_base` in that extracted merge-point order. JUMP / enter must
/// match those banks.
pub struct UnpackIntoSym {
    /// `generator.py` `jit_merge_point(pycode=pycode)` green.
    pub pycode: PyObjectRef,
    /// Shadow-stack slot of the pinned generator.
    pub root_base: OpRef,
    /// Shadow-stack slot of the pinned list (`root_base + 1`).
    pub list_slot: OpRef,
    /// `RootScope.save_point`. Equal to `root_base` in this portal
    /// (`push_roots` then `pin_roots` with nothing in between).
    pub save_point: OpRef,
}

impl JitCodeSym for UnpackIntoSym {
    fn total_slots(&self) -> usize {
        0
    }

    fn loop_header_pc(&self) -> usize {
        let canonical = crate::jitcode_runtime::portal_jitcode_for_key(UNPACK_INTO_PORTAL_KEY)
            .expect("jd6 portal jitcode must be registered");
        crate::jitcode_runtime::decoded_ops(&canonical.code)
            .find(|op| op.opname == "jit_merge_point")
            .expect("jd6 drain body must contain a jit_merge_point")
            .pc
    }

    fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
        // pyjitpl.py opimpl_jit_merge_point → reached_loop_header redboxes
        if let Some(&(op, _)) = redboxes.first() {
            self.save_point = op;
        }
        if let Some(&(op, _)) = redboxes.get(1) {
            self.list_slot = op;
        }
        if let Some(&(op, _)) = redboxes.get(2) {
            self.root_base = op;
        }
    }
}

/// jd6 `JitState`: reuses [`PyreMeta`] and the empty [`PyreEnv`], driving
/// [`UnpackIntoSym`]. Novable, so the meta carries no virtualizable payload.
pub struct UnpackIntoJitState {
    /// The merge-point Ref green pinned for this driver activation.
    pub pycode: PyObjectRef,
}

/// Shadow-stack slot of the generator pinned by `unpack_into_w_portal`.
///
/// The portal pins `[w_gen, w_list, pycode]`. Call this only while those
/// three pins are still the top of the stack.
pub fn jd5_root_base() -> i64 {
    pyre_object::gc_roots::shadow_stack_len().saturating_sub(3) as i64
}

/// Loop-carried reds in merge-point bank order (three Ints).
///
/// Extracted `unpack_into_w_portal_portal` Ints are save_point, list_slot
/// (`root_base + 1`), root_base. `reds='auto'` live-in after the
/// root-bracket strip emits that order; `save_point == root_base` because
/// `pin_roots` follows `push_roots` with nothing in between.
pub fn unpack_into_live_values_at(root_base: i64) -> Vec<Value> {
    vec![
        Value::Int(root_base),
        Value::Int(root_base + 1),
        Value::Int(root_base),
    ]
}

/// `generator.py` `greens=['pycode']` — one Ref green.
pub const UNPACK_INTO_GREEN_TYPES: [GreenType; 1] = [GreenType::Ref];

/// jd6 greens `(pycode)` as a `GreenKey` (`generator.py` `greens=['pycode']`).
pub fn unpack_into_green_key(pycode: PyObjectRef) -> GreenKey {
    GreenKey::with_types(vec![pycode as i64], UNPACK_INTO_GREEN_TYPES)
}

/// Hash of the jd6 greens `(pycode)`.
#[inline]
pub fn unpack_into_green_hash(pycode: PyObjectRef) -> u64 {
    majit_metainterp::green_key_hash_typed(&[pycode as i64], &UNPACK_INTO_GREEN_TYPES)
}

/// `warmstate.py JitCell.get_jitcell`: resolve the cell once for the door.
///
/// `JitCell.get_jitcell(*greenargs)` compares the live greens in place, so
/// this builds no [`GreenKey`].
#[inline]
pub fn unpack_into_resolve_jit_cell(
    warm: &majit_metainterp::warmstate::WarmEnterState,
    pycode: PyObjectRef,
) -> majit_metainterp::warmstate::ResolvedJitCell {
    let greenargs = [pycode as i64];
    let hash = unpack_into_green_hash(pycode);
    warm.resolve_jit_cell(hash, &greenargs, &UNPACK_INTO_GREEN_TYPES)
}

impl UnpackIntoJitState {
    /// jd6 (`unpack_into`) portal descriptor.
    /// `generator.py` `greens=['pycode'], reds='auto', name='unpack_into'`.
    /// The extracted body names `save_point`, `list_slot`, and
    /// `root_base`.
    pub fn unpack_into_driver_descriptor() -> JitDriverStaticData {
        let mut sd = JitDriverStaticData::new(
            vec![("pycode", Type::Ref)],
            vec![
                ("save_point", Type::Int),
                ("list_slot", Type::Int),
                ("root_base", Type::Int),
            ],
        );
        // generator.py jitdriver = jit.JitDriver(name='unpack_into', ...)
        sd.name = "unpack_into".into();
        // generator.py `unpack_into` = reds='auto', only a `jit_merge_point`
        // in the `while True` drain (no `can_enter_jit`, no `loop_header`).
        // warmspot.py rewrite_can_enter_jits leaves `no_loop_header` at its
        // `True` default for such a driver, so `opimpl_jit_merge_point`
        // (pyjitpl.py) auto-adds the loop header unconditionally.
        sd.no_loop_header = true;
        sd.frame_value_count_fn = Some(crate::state::build_time_frame_value_count_at);
        sd
    }
}

impl JitState for UnpackIntoJitState {
    type Meta = PyreMeta;
    type Sym = UnpackIntoSym;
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
        UnpackIntoSym {
            pycode: PY_NULL,
            save_point: OpRef::input_arg_typed(0, Type::Int),
            list_slot: OpRef::input_arg_typed(1, Type::Int),
            root_base: OpRef::input_arg_typed(2, Type::Int),
        }
    }

    fn is_compatible(&self, meta: &Self::Meta) -> bool {
        let _ = meta;
        true
    }

    fn restore(&mut self, meta: &Self::Meta, values: &[i64]) {
        let _ = (meta, values);
    }

    fn collect_jump_args(sym: &Self::Sym) -> Vec<OpRef> {
        vec![sym.save_point, sym.list_slot, sym.root_base]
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
    fn unpack_into_green_key_matches_descriptor_green_args_spec() {
        let p = 0x51ED as PyObjectRef;
        let jd5 = UnpackIntoJitState::unpack_into_driver_descriptor();
        assert_eq!(
            unpack_into_green_key(p),
            GreenKey::with_types(vec![p as i64], jd5.green_args_spec()),
        );
    }

    #[test]
    fn unpack_into_resolve_jit_cell_reads_the_warmstate_it_is_handed() {
        let portal = WarmEnterState::new(1039);
        let mut jd5 = WarmEnterState::new(1039);
        let pycode = 0x51ED as PyObjectRef;
        let typed = unpack_into_green_key(pycode);
        let hash = typed.get_uhash();
        let squatter = colliding_squatter_key(&typed);
        assert_eq!(squatter.get_uhash(), hash);
        assert_ne!(squatter, typed);
        {
            let pin = majit_metainterp::GreenRefPin::pin(&squatter);
            let mut live = pin.live_clone(&squatter);
            jd5.disable_noninlinable_function_for_key(&pin, &mut live);
        }
        let minted = {
            let pin = majit_metainterp::GreenRefPin::pin(&typed);
            let mut live = pin.live_clone(&typed);
            jd5.ensure_cell_key(&pin, &mut live)
        };
        assert_ne!(
            minted, hash,
            "the squatter keeps the raw hash; the typed cell is minted"
        );
        assert_eq!(
            unpack_into_resolve_jit_cell(&jd5, pycode).cell_key(),
            Some(minted),
            "jd6 comparekey walks to the typed cell"
        );
        assert_eq!(
            unpack_into_resolve_jit_cell(&portal, pycode).cell_key(),
            None,
            "portal slot 0 has no unpack_into cell for these greens"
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
}
