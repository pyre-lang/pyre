//! Instruction scheduling and pack management for vectorization.
//!
//! Mirrors RPython's `schedule.py`: pack groups, accumulation tracking,
//! guard analysis, and vector scheduling state.

use majit_ir::operand::Operand;
use majit_ir::{CompileArena, Op, OpCode, OpRc, OpRef, Type};

use crate::jitexc::{NotAProfitableLoop, NotAVectorizeableLoop};
use crate::optimizeopt::dependency::DependencyGraph;
use crate::optimizeopt::renamer::Renamer;
use crate::optimizeopt::vector::{CostModel, VectorLoop};
use indexmap::IndexSet;
pub use majit_backend::vector_ext::{OpRestrict, TypeRestrict, VectorExt, typecast_bytesizes};

/// Resolve an `OpRef` to a producer-bound `Operand` against the supplied
/// producer buffers. A hit binds to the canonical producer `OpRc`
/// (`from_bound_op` → `Operand::Op`, no mint); a miss (inputarg / external /
/// constant) falls back to the position-only / const `from_opref` box.
fn bound_boxref_in(
    r: OpRef,
    buffers: &[&[OpRc]],
    renamer: &mut super::renamer::Renamer,
    arena: &CompileArena,
) -> Operand {
    if r.is_constant() || r.is_none() {
        return Operand::from_opref_in(r, arena);
    }
    if let Some(rc) = buffers
        .iter()
        .flat_map(|b| b.iter())
        .find(|p| p.pos().get() == r)
    {
        return Operand::from_bound_op(rc);
    }
    // No producer in the supplied buffers (e.g. a loop inputarg): bind to a
    // renamer-rooted producer box carrying the same `pos`, never a
    // position-only `Operand::Box`.
    renamer.bound_box(r, arena)
}

/// schedule.py+: A pack is a set of n isomorphic operations that can
/// execute as a single SIMD instruction.
#[derive(Clone, Debug)]
pub struct Pack {
    /// The scalar opcode of the group members.
    pub scalar_opcode: OpCode,
    /// The vector opcode to replace them with.
    pub vector_opcode: OpCode,
    /// Indices into the DepGraph nodes.
    pub members: Vec<usize>,
    /// schedule.py: whether this pack tracks an accumulation (reduction).
    pub is_accumulating: bool,
    /// schedule.py: accumulation argument position (-1 = none).
    pub position: i32,
    /// schedule.py: AccumPack.operator — '+' for INT_ADD, 'g' for guard, None for normal.
    pub operator: Option<char>,
}

impl Pack {
    /// `schedule.py` `Pack.FULL`.
    pub const FULL: i32 = 0;

    /// `schedule.py` `Pack.clone`.
    pub fn clone_with_members(&self, members: Vec<usize>) -> Pack {
        Pack {
            scalar_opcode: self.scalar_opcode,
            vector_opcode: self.vector_opcode,
            members,
            is_accumulating: self.is_accumulating,
            position: self.position,
            operator: self.operator,
        }
    }

    /// `schedule.py` `Pack.pack_load`.
    /// Returns `< 0` underfull, `== 0` full (`Pack::FULL`), `> 0` overloaded.
    pub fn pack_load(
        &self,
        vec_reg_size: i32,
        graph: &DependencyGraph,
        state: &mut VecScheduleState,
        ops: &[OpRc],
    ) -> i32 {
        if self.members.is_empty() {
            return -1;
        }
        let numops = self.members.len() as i32;
        let left = graph.nodes[self.members[0]].op();
        if left.opcode.result_type() == Type::Void {
            if left.opcode.is_primitive_store() {
                let descr = left
                    .getdescr()
                    .expect("primitive store requires ArrayDescr (schedule.py Pack.pack_load)");
                let arr = descr
                    .as_array_descr()
                    .expect("primitive store requires ArrayDescr (schedule.py Pack.pack_load)");
                let bytesize = arr.item_size() as i32;
                return bytesize * numops - vec_reg_size;
            }
            assert!(
                left.opcode.is_guard()
                    && matches!(left.opcode, OpCode::GuardTrue | OpCode::GuardFalse),
                "unsupported void op {:?} in Pack::pack_load (schedule.py Pack.pack_load)",
                left.opcode
            );
            let bytesize = state
                .forwarded_vecinfo_for_ref(left.arg(0).to_opref(), ops)
                .getbytesize() as i32;
            return bytesize * numops - vec_reg_size;
        }
        if left.opcode.is_typecast() {
            let (from_bytesize, to_bytesize, input_bytesize) =
                typecast_bytesizes(left, vec_reg_size, |r| {
                    state.forwarded_vecinfo_for_ref(r, ops)
                });
            if to_bytesize <= from_bytesize {
                return from_bytesize * numops - input_bytesize;
            }
            return to_bytesize * numops - vec_reg_size;
        }
        let bytesize = state.forwarded_vecinfo(left).getbytesize() as i32;
        bytesize * numops - vec_reg_size
    }

    /// `schedule.py` `Pack.is_full`.
    pub fn is_full(
        &self,
        vec_reg_size: i32,
        graph: &DependencyGraph,
        state: &mut VecScheduleState,
        ops: &[OpRc],
    ) -> bool {
        self.pack_load(vec_reg_size, graph, state, ops) == Pack::FULL
    }

    /// `schedule.py` `Pack.clear`.
    pub fn clear(&self, graph: &mut DependencyGraph) {
        for &node_idx in &self.members {
            graph.nodes[node_idx].pack = None;
            graph.nodes[node_idx].pack_position = -1;
        }
    }

    /// `schedule.py` `Pack.update_pack_of_nodes`.
    pub fn update_pack_of_nodes(&self, pack_idx: usize, graph: &mut DependencyGraph) {
        for (i, &node_idx) in self.members.iter().enumerate() {
            graph.nodes[node_idx].pack = Some(pack_idx);
            graph.nodes[node_idx].pack_position = i as i32;
        }
    }

    /// `schedule.py` `Pack.opcount_filling_vector_register` dispatching through
    /// `vector_ext.py` `VectorExt.get_operation_restriction`.
    pub fn opcount_filling_vector_register(
        &self,
        vec_reg_size: i32,
        graph: &DependencyGraph,
        state: &mut VecScheduleState,
        ops: &[OpRc],
    ) -> Result<usize, NotAVectorizeableLoop> {
        let left = graph.nodes[self.members[0]].op();
        let oprestrict = state
            .vector_ext
            .get_operation_restriction(left)
            .map_err(|_| NotAVectorizeableLoop)?;
        Ok(
            oprestrict.opcount_filling_vector_register(left, vec_reg_size, |r| {
                state.forwarded_vecinfo_for_ref(r, ops)
            }),
        )
    }

    /// `schedule.py` `Pack.slice_operations`.
    pub fn slice_operations(
        &self,
        vec_reg_size: i32,
        graph: &DependencyGraph,
        state: &mut VecScheduleState,
        ops: &[OpRc],
    ) -> Result<(Vec<usize>, Vec<usize>), NotAVectorizeableLoop> {
        let count = self.opcount_filling_vector_register(vec_reg_size, graph, state, ops)?;
        assert!(count > 0);
        let oplist = self.members[..count].to_vec();
        let newoplist = self.members[count..].to_vec();
        assert_eq!(newoplist.len() + oplist.len(), self.members.len());
        assert!(!newoplist.is_empty());
        Ok((oplist, newoplist))
    }

    /// `schedule.py` `Pack.split`.
    /// `self_pack_idx` is this pack's index in the caller's pack table; newly
    /// split packs appended to `packlist` are stamped with
    /// `newpack_base_idx + packlist_index`.
    #[allow(clippy::too_many_arguments)]
    pub fn split(
        &mut self,
        self_pack_idx: usize,
        packlist: &mut Vec<Pack>,
        newpack_base_idx: usize,
        vec_reg_size: i32,
        graph: &mut DependencyGraph,
        state: &mut VecScheduleState,
        ops: &[OpRc],
    ) -> Result<(), NotAVectorizeableLoop> {
        let mut current_idx: Option<usize> = None;
        loop {
            let load = match current_idx {
                None => self.pack_load(vec_reg_size, graph, state, ops),
                Some(idx) => packlist[idx].pack_load(vec_reg_size, graph, state, ops),
            };
            if load <= Pack::FULL {
                break;
            }
            let newpack = {
                let pack = match current_idx {
                    None => &mut *self,
                    Some(idx) => &mut packlist[idx],
                };
                let stamp_idx = match current_idx {
                    None => self_pack_idx,
                    Some(idx) => newpack_base_idx + idx,
                };
                pack.clear(graph);
                let (oplist, newoplist) = pack.slice_operations(vec_reg_size, graph, state, ops)?;
                pack.members = oplist;
                pack.update_pack_of_nodes(stamp_idx, graph);
                let left_is_typecast = graph.nodes[pack.members[0]].op().opcode.is_typecast();
                if !left_is_typecast {
                    assert!(pack.is_full(vec_reg_size, graph, state, ops));
                }
                pack.clone_with_members(newoplist)
            };
            let new_load = newpack.pack_load(vec_reg_size, graph, state, ops);
            if new_load >= Pack::FULL {
                packlist.push(newpack);
                current_idx = Some(packlist.len() - 1);
            } else {
                newpack.clear(graph);
                break;
            }
        }
        let stamp_idx = match current_idx {
            None => self_pack_idx,
            Some(idx) => newpack_base_idx + idx,
        };
        let pack = match current_idx {
            None => &*self,
            Some(idx) => &packlist[idx],
        };
        pack.update_pack_of_nodes(stamp_idx, graph);
        Ok(())
    }
}

/// vector.py: Accumulation pack — tracks reduction operations
/// (e.g., `sum += array[i]`) that can be vectorized with horizontal
/// reduction instructions.
#[derive(Clone, Debug)]
/// schedule.py: AccumPack — accumulation (reduction) pack.
pub struct AccumPack {
    /// The scalar opcode of the accumulation (e.g., IntAdd, FloatAdd).
    pub scalar_opcode: OpCode,
    /// schedule.py: operator ('+' for INT_ADD, etc.)
    pub operator: char,
    /// schedule.py: position — which arg of the op is the accumulator.
    pub position: usize,
    /// The initial accumulator value OpRef.
    pub init_value: OpRef,
    /// Indices of the accumulation operations in the loop body.
    pub members: Vec<usize>,
    /// Whether this is a float accumulation.
    pub is_float: bool,
}

/// Accumulation info stored in the accumulation map.
/// schedule.py: `state.accumulation[arg] = pack`
///
/// schedule.py keys `accumulation` by the failarg box and `getleftmostseed`
/// returns a box object; pyre shapes `seed` as a flat `OpRef` and keys
/// `accumulation` by `OpRef`. This is intentional, not a box-identity gap: the
/// seed is always the loop-carried label arg fed through `accumulate_prepare`
/// (schedule.py) — a `FlowValue::Variable` register, never a `Const` —
/// so identity-by-position and identity-by-box coincide (the Const ptr-
/// instability that forces #115 to keep const-namespace tables OpRef-keyed
/// never applies here). The consumer rebinds the producer at emit time
/// (vector.rs `pre_emit_guard_accum`). Box-shaping `seed` is a cosmetic
/// #169/#175 follow-up, not a correctness fix.
#[derive(Clone, Debug)]
pub struct AccumEntry {
    /// schedule.py: getleftmostseed() — first member's arg at `position`.
    pub seed: OpRef,
    /// schedule.py: operator character ('+' etc.)
    pub operator: char,
    /// The original scalar opcode (preserves int/float distinction).
    pub accum_opcode: OpCode,
}

/// vector.py: Guard analysis result — determines which guards can be
/// moved to the loop header (hoisted) to expose more vectorization.
#[derive(Clone, Debug)]
pub struct GuardAnalysis {
    /// Guards that can be hoisted to the loop header.
    pub hoistable: Vec<usize>,
    /// Guards that must remain in the loop body.
    pub body_guards: Vec<usize>,
}

impl GuardAnalysis {
    /// Analyze guards in a loop body for hoistability.
    /// vector.py: analyze_guards()
    /// A guard is hoistable if its arguments are loop-invariant
    /// (not produced by any op in the loop body).
    pub fn analyze(ops: &[Op]) -> Self {
        let mut body_results: indexmap::IndexSet<OpRef> = indexmap::IndexSet::new();
        for op in ops {
            if !op.pos().get().is_none() {
                body_results.insert(op.pos().get());
            }
        }

        let mut hoistable = Vec::new();
        let mut body_guards = Vec::new();

        for (i, op) in ops.iter().enumerate() {
            if !op.opcode.is_guard() {
                continue;
            }
            let all_invariant = op
                .getarglist()
                .iter()
                .all(|arg| !body_results.contains(&arg.to_opref()));
            if all_invariant {
                hoistable.push(i);
            } else {
                body_guards.push(i);
            }
        }

        GuardAnalysis {
            hoistable,
            body_guards,
        }
    }
}

/// schedule.py: State for vector-aware instruction scheduling.
/// Tracks which scalar ops have been mapped to vector ops, handles
/// pack/unpack/expand operations, and manages the output op list.
pub struct VecScheduleState {
    /// Map from scalar OpRef → (index_in_vector, vector OpRef).
    pub box_to_vbox: indexmap::IndexMap<OpRef, (usize, OpRef)>,
    /// Output operations (vector + remaining scalar).
    ///
    /// `Vec<OpRc>` (not `Vec<Op>`): each emitted op is the canonical producer
    /// box for its value, so `create_vec_op` binds a new vector op's args to
    /// the producer `Rc` already in this list (`Operand::from_bound_op`)
    /// rather than minting a position-only `Operand::Box`.
    pub oplist: Vec<OpRc>,
    /// Renamer for SSA fixup during vectorization.
    pub renamer: super::renamer::Renamer,
    /// Cost model for profitability analysis.
    pub costmodel: CostModel,
    /// schedule.py: expanded_map — tracks expanded scalars.
    pub expanded_map: indexmap::IndexMap<OpRef, Vec<(OpRef, i32)>>,
    /// schedule.py: inputargs of the loop label.
    pub inputargs: indexmap::IndexMap<OpRef, ()>,
    /// schedule.py: invariant_vector_vars — vector ops created by expand()
    /// for loop-invariant scalars (constants and inputargs). Populated in
    /// expand() (schedule.py), called from prepare_arguments().
    pub invariant_vector_vars: indexmap::IndexSet<OpRef>,
    /// schedule.py: invariant_oplist — ops to emit before the loop.
    /// `Vec<OpRc>` for the same producer-identity reason as `oplist`.
    pub invariant_oplist: Vec<OpRc>,
    /// schedule.py: accumulation info.
    pub accumulation: indexmap::IndexMap<OpRef, AccumEntry>,
    /// Backend-owned `vector_ext` (`vector_ext.py` `VectorExt`).
    pub vector_ext: VectorExt,
    /// Backend `load_supported_factors` (`llmodel.py` `load_supported_factors`).
    pub load_supported_factors: &'static [i64],
    /// Next OpRef counter for newly created vector ops.
    next_pos: u32,
    /// `schedule.py forwarded_vecinfo(op)` scratch, keyed by full `OpRef`
    /// (InputArg and op namespaces never collide).
    ///
    /// PyPy carries this scheduling scratch in `op._forwarded`
    /// (`vector.py setup_vectorization`) and re-propagates it across its
    /// SINGLE clone path, `copy_resop` (`vector.py`), which COPIES the
    /// already-resolved `VectorizationInfo` — INT_SIGNEXT's bytesize is the
    /// dynamic value of `arg1`, resolved ONCE at setup time
    /// (`resoperation.py`) and thereafter only copied, never recomputed.
    /// pyre cannot store it on `op._forwarded` yet because it has no `copy_resop`
    /// analog: `Op::clone` resets `forwarded` to `None` (resoperation.rs) while
    /// preserving `pos`, and the scheduler reads vecinfo off CLONED ops — the
    /// dependency graph clones every op into its nodes (dependency.rs) and the
    /// unroll/schedule paths clone `loop_.operations`. A clone-reset `forwarded`
    /// would drop the stamp with nothing to re-attach it. The `pos`-keyed cache
    /// is clone-stable (`OpRef`/`pos` survives a clone) and stands in until a
    /// `copy_resop`-equivalent exists.
    ///
    /// `Op.vecinfo` is the SEPARATE permanent carrier: the
    /// `resoperation.py VecOperationNew` datatype/bytesize/signed/count
    /// that survives `copy_and_change`, cleared for non-vector ops by
    /// `vector.py teardown_vectorization`.
    vecinfo_cache: indexmap::IndexMap<OpRef, majit_ir::VectorizationInfo>,
}

impl VecScheduleState {
    pub fn new(start_pos: u32) -> Self {
        Self::new_with_backend(start_pos, VectorExt::with_size(16, false), &[1])
    }

    /// Construct a `VecScheduleState` carrying the backend's `VectorExt` and
    /// `load_supported_factors` (`schedule.py` `VecScheduleState.__init__`).
    pub fn new_with_backend(
        start_pos: u32,
        vector_ext: VectorExt,
        load_supported_factors: &'static [i64],
    ) -> Self {
        VecScheduleState {
            box_to_vbox: indexmap::IndexMap::new(),
            oplist: Vec::new(),
            renamer: super::renamer::Renamer::new(),
            costmodel: CostModel::new(),
            expanded_map: indexmap::IndexMap::new(),
            inputargs: indexmap::IndexMap::new(),
            invariant_vector_vars: indexmap::IndexSet::new(),
            invariant_oplist: Vec::new(),
            accumulation: indexmap::IndexMap::new(),
            vector_ext,
            load_supported_factors,
            next_pos: start_pos,
            vecinfo_cache: indexmap::IndexMap::new(),
        }
    }

    /// `schedule.py` `VecScheduleState._prevent_signext`.
    pub fn prevent_signext(&self, outsize: i32, insize: i32) -> Result<(), NotAProfitableLoop> {
        if insize != outsize && (outsize < 4 || insize < 4) {
            return Err(NotAProfitableLoop);
        }
        Ok(())
    }

    /// vector.py `op.set_forwarded(VectorizationInfo(op))` for one op:
    /// the per-op body that `VectorLoop::setup_vectorization` iterates.
    /// PyPy stores the vecinfo on `op._forwarded`; pyre keeps it in this
    /// scheduler's pos-keyed store.
    ///
    /// `constant_of` reads `arg1.value` for the
    /// `resoperation.py VectorizationInfo.__init__` INT_SIGNEXT branch —
    /// PyPy reads the value off the `ConstInt` instance because
    /// `_args[1]` IS the const.
    pub(crate) fn set_op_forwarded_vecinfo(
        &mut self,
        op: &Op,
        constant_of: &dyn Fn(&Operand) -> Option<i64>,
    ) {
        let info = if op.opcode == OpCode::IntSignext {
            self.int_signext_vecinfo(op, constant_of)
        } else {
            self.vectorization_info_for_op(op)
        };
        self.set_forwarded_vecinfo(op.pos().get(), info);
    }

    /// vector.py teardown_vectorization `op.set_forwarded(None)` for one op: drops the
    /// stored vecinfo, the per-op body of `VectorLoop::teardown_vectorization`.
    pub(crate) fn clear_op_forwarded_vecinfo(&mut self, opref: OpRef) {
        self.vecinfo_cache.swap_remove(&opref);
    }

    /// `resoperation.py VectorizationInfo.__init__` INT_SIGNEXT
    /// branch.  PyPy reads `op.getarg(1).value` off the `ConstInt` object
    /// directly, after `assert isinstance(arg1, history.ConstInt)`. An
    /// unresolvable `arg1` is a malformed INT_SIGNEXT, so this fails fast
    /// (mirroring the `assert`) rather than silently degrading to a
    /// generic vecinfo.
    fn int_signext_vecinfo(
        &self,
        op: &Op,
        constant_of: &dyn Fn(&Operand) -> Option<i64>,
    ) -> majit_ir::VectorizationInfo {
        // resoperation.py `assert isinstance(arg1, history.ConstInt)`.
        let bytesize = constant_of(&op.arg(1)).expect(
            "INT_SIGNEXT arg1 must resolve to a ConstInt (resoperation.py VectorizationInfo.__init__)",
        );
        assert!(
            (i8::MIN as i64..=i8::MAX as i64).contains(&bytesize),
            "INT_SIGNEXT byte size {bytesize} out of VectorizationInfo range"
        );
        let mut info = majit_ir::VectorizationInfo::new();
        info.setinfo('i', bytesize as i8, true);
        info
    }

    fn get_forwarded_vecinfo(&self, opref: OpRef) -> Option<majit_ir::VectorizationInfo> {
        if opref.is_none() || opref.is_constant() {
            return None;
        }
        self.vecinfo_cache.get(&opref).cloned()
    }

    fn set_forwarded_vecinfo(&mut self, opref: OpRef, info: majit_ir::VectorizationInfo) {
        if opref.is_none() || opref.is_constant() {
            return;
        }
        self.vecinfo_cache.insert(opref, info);
    }

    /// schedule.py `forwarded_vecinfo(op)`.
    pub fn forwarded_vecinfo(&mut self, op: &Op) -> majit_ir::VectorizationInfo {
        let opref = op.pos().get();
        if let Some(info) = self.get_forwarded_vecinfo(opref) {
            return info;
        }
        let info = op
            .get_vecinfo()
            .unwrap_or_else(|| self.vectorization_info_for_op(op));
        if !opref.is_constant() {
            self.set_forwarded_vecinfo(opref, info.clone());
        }
        info
    }

    pub fn forwarded_vecinfo_for_ref(
        &mut self,
        opref: OpRef,
        ops: &[OpRc],
    ) -> majit_ir::VectorizationInfo {
        if let Some(info) = self.get_forwarded_vecinfo(opref) {
            return info;
        }
        if let Some(op) = ops
            .iter()
            .chain(self.oplist.iter())
            .chain(self.invariant_oplist.iter())
            .find(|op| op.pos().get() == opref)
            .cloned()
        {
            return self.forwarded_vecinfo(&op);
        }
        let tp = opref.ty().unwrap_or(Type::Int);
        let info = majit_ir::VectorizationInfo::from_type(tp);
        if !opref.is_constant() {
            self.set_forwarded_vecinfo(opref, info.clone());
        }
        info
    }

    /// resoperation.py `VectorizationInfo(op)` for ResOps.
    /// Const/InputArg are handled by the cache miss path in
    /// `forwarded_vecinfo_for_ref` (`VectorizationInfo.from_type`).
    ///
    /// Mirrors PyPy `resoperation.py VectorizationInfo.__init__`.
    /// The `INT_SIGNEXT` branch (`:181-186`) is handled in
    /// `int_signext_vecinfo` at setup time because it needs the
    /// caller-supplied const-pool resolver; once the forwarded vecinfo
    /// cache is stamped, every later lookup hits the cache and never
    /// re-enters this method for INT_SIGNEXT.  A bare miss-path call on
    /// INT_SIGNEXT (e.g. a synthesised op that bypassed setup) falls
    /// through to the typecast branch, which returns `None` for it, and
    /// then to the source-operand pass-through; `setup_vectorization`
    /// stamps every loop INT_SIGNEXT up front, so this residual path is
    /// not reached for real loop bodies.
    fn vectorization_info_for_op(&self, op: &Op) -> majit_ir::VectorizationInfo {
        // resoperation.py:170-180 primitive_array_access branch.
        if op.opcode.is_primitive_array_access_opcode()
            && let Some(descr) = op.getdescr()
            && let Some(arr) = descr.as_array_descr()
            && arr.is_array_of_primitives()
        {
            let datatype = match op.result_type() {
                Type::Int => 'i',
                Type::Float => 'f',
                Type::Ref => 'r',
                Type::Void => 'v',
            };
            let bytesize = arr.item_size() as i8;
            let signed = arr.is_item_signed();
            let mut info = majit_ir::VectorizationInfo::new();
            info.setinfo(datatype, bytesize, signed);
            return info;
        }

        // resoperation.py is_typecast branch (INT_SIGNEXT static
        // gating returns None per `cast_to_bytesize_static`; the dynamic
        // INT_SIGNEXT bytesize is stamped in `int_signext_vecinfo` at
        // setup time and read back through the forwarded vecinfo cache).
        if op.opcode.is_typecast()
            && let Some(bytesize) = op.opcode.cast_to_bytesize_static()
        {
            let (_ft, tt) = op.opcode.cast_types();
            let mut info = majit_ir::VectorizationInfo::new();
            info.setinfo(tt, bytesize as i8, true);
            return info;
        }

        // resoperation.py:192-209 else branch:
        //   type = op.type
        //   signed = type == 'i'
        //   bytesize = -1
        //   if op.numargs() > 0:
        //       i = 0
        //       arg = op.getarg(i)
        //       while arg.is_constant() and i+1 < op.numargs():
        //           i += 1
        //           arg = op.getarg(i)
        //       if not arg.is_constant():
        //           vecinfo = arg.get_forwarded()
        //           if vecinfo is not None and isinstance(vecinfo, VectorizationInfo):
        //               if vecinfo.datatype != '\x00' and vecinfo.bytesize != -1:
        //                   type     = vecinfo.datatype
        //                   signed   = vecinfo.signed
        //                   bytesize = vecinfo.bytesize
        //   if rop.returns_bool_result(op.opnum):
        //       type = 'i'
        //   self.setinfo(type, bytesize, signed)
        let mut tp = op.result_type();
        let mut datatype = match tp {
            Type::Int => 'i',
            Type::Float => 'f',
            Type::Ref => 'r',
            Type::Void => 'v',
        };
        let mut signed = datatype == 'i';
        let mut bytesize: i8 = -1;

        let n = op.num_args();
        if n > 0 {
            let mut i = 0usize;
            let mut arg = op.arg(i);
            while arg.is_constant() && i + 1 < n {
                i += 1;
                arg = op.arg(i);
            }
            if !arg.is_constant()
                && let Some(vinfo) = self.get_forwarded_vecinfo(arg.to_opref())
                && vinfo.datatype != '\x00'
                && vinfo.bytesize != -1
            {
                datatype = vinfo.datatype;
                tp = match datatype {
                    'i' => Type::Int,
                    'f' => Type::Float,
                    'r' => Type::Ref,
                    _ => tp,
                };
                signed = vinfo.signed;
                bytesize = vinfo.bytesize;
            }
        }

        if op.opcode.returns_bool() {
            datatype = 'i';
            tp = Type::Int;
        }
        let _ = tp;

        let mut info = majit_ir::VectorizationInfo::new();
        info.setinfo(datatype, bytesize, signed);
        info
    }

    /// Allocate a fresh typed OpRef for a newly created vector op. The
    /// caller supplies the op's result type (`opcode.result_type()`) so
    /// the returned OpRef carries the proper `Int/Float/Ref/Void`
    /// variant tag.
    pub fn alloc_op_pos(&mut self, tp: Type) -> OpRef {
        let pos = OpRef::op_typed(self.next_pos, tp);
        self.next_pos += 1;
        pos
    }

    /// Resolve an arg `OpRef` to a producer-bound `Operand`.
    ///
    /// vector.py's renamer maps box→box and carries the box objects through
    /// the scheduler. pyre's args are integer positions, so to recover the
    /// producer box we look the position up among the ops already emitted
    /// into `oplist` / `invariant_oplist` (SSA guarantees a producer is
    /// emitted before its consumers). A hit binds to that exact producer
    /// `Rc` (`Operand::from_bound_op` → `Operand::Op`, no mint); a constant
    /// sheds to `Operand::Const`. A miss for a ResOp/InputArg position
    /// (an inputarg, or a scalar not yet emitted as a vector op) is bound
    /// to a renamer-rooted producer box carrying the same `pos`
    /// (`Renamer::bound_box`), so no position-only `Operand::Box` is minted.
    pub fn bound_arg_boxref(&mut self, r: OpRef, arena: &CompileArena) -> Operand {
        if r.is_constant() || r.is_none() {
            return Operand::from_opref_in(r, arena);
        }
        if let Some(rc) = self
            .oplist
            .iter()
            .chain(self.invariant_oplist.iter())
            .find(|op| op.pos().get() == r)
        {
            return Operand::from_bound_op(rc);
        }
        self.renamer.bound_box(r, arena)
    }

    /// Re-bind an op's args to their producer boxes after the renamer has
    /// rewritten them to new positions.
    ///
    /// The renamer (`renamer.rs`) maps old→new positions and, lacking a
    /// producer view, sets each rewritten arg via `from_opref` (a
    /// position-only box). This pass resolves every non-const arg against the
    /// supplied producer buffers and rebinds the hits to the canonical
    /// producer `OpRc` (`from_bound_op`), so no position-only `Operand::Box`
    /// survives for an arg whose producer is in a buffer. Args with no buffer
    /// producer (inputargs / constants) are left as the renamer set them.
    /// Uses `Op::setarg` interior mutability (`&self`).
    pub(crate) fn rebind_op_args_in(op: &Op, buffers: &[&[OpRc]]) {
        for i in 0..op.num_args() {
            let r = op.arg(i).to_opref();
            if r.is_constant() || r.is_none() {
                continue;
            }
            if let Some(rc) = buffers
                .iter()
                .flat_map(|b| b.iter())
                .find(|p| p.pos().get() == r)
            {
                op.setarg(i, Operand::from_bound_op(rc));
            }
        }
        // Also rebind any guard fail_args carried position-only.
        if let Some(mut rebound) = op.getfailargs() {
            let mut changed = false;
            for slot in rebound.iter_mut() {
                let r = slot.to_opref();
                if r.is_constant() || r.is_none() {
                    continue;
                }
                if let Some(rc) = buffers
                    .iter()
                    .flat_map(|b| b.iter())
                    .find(|p| p.pos().get() == r)
                {
                    *slot = Operand::from_bound_op(rc);
                    changed = true;
                }
            }
            if changed {
                op.setfailargs(rebound);
            }
        }
    }

    /// Re-bind against the scheduler's own emitted buffers
    /// (`oplist` / `invariant_oplist`).
    pub fn rebind_op_args(&self, op: &Op) {
        Self::rebind_op_args_in(op, &[&self.oplist, &self.invariant_oplist]);
    }

    /// resoperation.py (VecOperationNew): Create a vector op with
    /// proper VectorizationInfo. All vector helper functions should use this
    /// instead of raw Op::new + register_vec_type.
    pub fn create_vec_op(
        &mut self,
        opcode: OpCode,
        args: &[OpRef],
        datatype: char,
        bytesize: i32,
        signed: bool,
        count: usize,
        arena: &CompileArena,
    ) -> Op {
        let ba: Vec<Operand> = args
            .iter()
            .map(|a| self.bound_arg_boxref(*a, arena))
            .collect();
        let op = Op::new(opcode, &ba);
        op.pos().set(self.alloc_op_pos(opcode.result_type()));
        let mut vinfo = majit_ir::VectorizationInfo::new();
        vinfo.setinfo(datatype, bytesize as i8, signed);
        vinfo.count = count as i16;
        // resoperation.py VecOperationNew.__init__ stores the
        // datatype/bytesize/signed/count on the op object itself; copy_and_change
        // (resoperation.py) propagates them. Cache the same payload
        // on `Op.vecinfo` so the vector shape survives schedule-state teardown.
        op.set_vecinfo(vinfo.clone());
        self.set_forwarded_vecinfo(op.pos().get(), vinfo);
        op
    }

    /// Check if an OpRef refers to a float-type vector op.  The OpRef
    /// variant itself carries the result-type tag (`opcode.result_type()`
    /// at `alloc_op_pos`), mirroring PyPy's `opclasses[opnum].type == 'f'`
    /// gating in `resoperation.py` — no side-table needed.
    pub fn is_float_vector(&self, opref: OpRef) -> bool {
        opref.ty() == Some(Type::Float)
    }

    /// schedule.py: setvector_of_box — record that scalar_op
    /// is at index `idx` in the vector `vecop`.
    pub fn setvector_of_box(&mut self, scalar_op: OpRef, idx: usize, vecop: OpRef) {
        self.box_to_vbox.insert(scalar_op, (idx, vecop));
    }

    /// schedule.py: getvector_of_box — look up which vector
    /// op contains the scalar op.
    pub fn getvector_of_box(&self, scalar_op: OpRef) -> Option<(usize, OpRef)> {
        self.box_to_vbox.get(&scalar_op).copied()
    }

    /// schedule.py: append to output.
    ///
    /// Wraps the finished op into the canonical producer `OpRc` as it enters
    /// `oplist`, so a later `create_vec_op` whose args reference this op's
    /// position binds directly to this `Rc` (`Operand::from_bound_op`) rather
    /// than minting a position-only `Operand::Box`. The producer is adopted
    /// into the compile arena, which owns it for the compile.
    pub fn append_to_oplist(&mut self, op: Op, arena: &CompileArena) {
        let rc = OpRc::new_in(arena, op);
        arena.adopt_op(&rc);
        self.oplist.push(rc);
    }

    /// Append a shared `OpRc` from the dependency graph without cloning away
    /// updates such as `mark_guard`'s descriptor or failargs.
    pub fn append_rc_to_oplist(&mut self, rc: OpRc, arena: &CompileArena) {
        self.renamer.rename_shared(&rc);
        Self::rebind_op_args_in(&rc, &[&self.oplist, &self.invariant_oplist]);
        arena.adopt_op(&rc);
        self.oplist.push(rc);
    }

    /// `schedule.py` `VecScheduleState.pre_emit` guard accumulation stitching.
    pub(crate) fn pre_emit_guard_accum(&self, op: &Op, arena: &CompileArena) {
        if !op.opcode.is_guard() {
            return;
        }
        if let Some(mut new_fa) = op.getfailargs() {
            for (fi, arg) in new_fa.iter_mut().enumerate() {
                if arg.is_none() {
                    continue;
                }
                if let Some(entry) = self.accumulation.get(&arg.to_opref()) {
                    let location = self
                        .getvector_of_box(arg.to_opref())
                        .map(|(_, vec_ref)| vec_ref)
                        .unwrap_or(arg.to_opref());
                    if let Some(descr) = op.getdescr()
                        && let Some(fail_descr) = descr.as_fail_descr()
                    {
                        fail_descr.attach_vector_info(majit_ir::AccumInfo {
                            prev: None,
                            failargs_pos: fi,
                            variable: arg.to_opref(),
                            location,
                            accum_operation: entry.operator,
                            scalar: OpRef::NONE,
                        });
                    }
                    *arg = self
                        .renamer
                        .lookup_box(entry.seed)
                        .unwrap_or_else(|| Operand::bound_from_opref_in(entry.seed, arena));
                }
            }
            op.setfailargs(new_fa);
        }
    }

    /// `schedule.py` `VecScheduleState.ensure_unpacked`.
    pub(crate) fn ensure_unpacked(
        &mut self,
        arg: OpRef,
        seen: &mut IndexSet<OpRef>,
        arena: &CompileArena,
    ) -> Option<OpRef> {
        if arg.is_constant() || seen.contains(&arg) {
            return None;
        }
        let (pos, vec_ref) = self.getvector_of_box(arg)?;
        if self.invariant_vector_vars.contains(&vec_ref) {
            return None;
        }
        if self.accumulation.contains_key(&arg) {
            return None;
        }
        let unpacked = unpack_from_vector(self, vec_ref, pos, 1, arena);
        self.renamer.start_renaming(arg, unpacked, arena);
        seen.insert(unpacked);
        Some(unpacked)
    }

    /// `schedule.py` `VecScheduleState.ensure_args_unpacked`.
    pub(crate) fn ensure_args_unpacked(
        &mut self,
        op: &Op,
        seen: &mut IndexSet<OpRef>,
        arena: &CompileArena,
    ) {
        for j in 0..op.num_args() {
            let arg = op.arg(j).to_opref();
            if let Some(unpacked) = self.ensure_unpacked(arg, seen, arena) {
                op.setarg(j, self.bound_arg_boxref(unpacked, arena));
            }
        }
        if op.opcode.is_guard()
            && let Some(mut fail_args) = op.getfailargs()
        {
            let mut changed = false;
            for arg in fail_args.iter_mut() {
                if arg.is_none() {
                    continue;
                }
                if let Some(unpacked) = self.ensure_unpacked(arg.to_opref(), seen, arena) {
                    *arg = self.bound_arg_boxref(unpacked, arena);
                    changed = true;
                }
            }
            if changed {
                op.setfailargs(fail_args);
            }
        }
    }

    /// `schedule.py` `PackSet.accumulate_prepare` invoked from
    /// `VecScheduleState.prepare`.
    pub fn accumulate_prepare(
        &mut self,
        packset: &super::vector::PackSet,
        ops: &[OpRc],
        arena: &CompileArena,
    ) -> Result<(), VectorizeError> {
        let vec_reg_size = self.vector_ext.vec_size() as i32;
        for pack in &packset.packs {
            if !pack.is_accumulating {
                continue;
            }
            let first_op = &ops[pack.members[0]];
            if first_op.opcode.is_guard() {
                continue;
            }
            let pos = pack.position.max(0) as usize;
            let seed = if pos < first_op.num_args() {
                first_op.arg(pos).to_opref()
            } else {
                OpRef::NONE
            };
            let operator = pack.operator.unwrap_or('+');
            for &member_idx in &pack.members {
                let op = &ops[member_idx];
                if op.opcode.is_guard() {
                    continue;
                }
                self.accumulation.insert(
                    op.pos().get(),
                    AccumEntry {
                        seed,
                        operator,
                        accum_opcode: pack.scalar_opcode,
                    },
                );
            }
            let is_float = first_op.opcode.result_type() == Type::Float;
            if is_float {
                return Err(VectorizeError::NotVectorizeable);
            }
            let datatype = 'i';
            let bytesize: i32 = self.forwarded_vecinfo_for_ref(seed, ops).getbytesize() as i32;
            let count = (vec_reg_size / bytesize) as usize;
            let signed = true;

            let vec_create =
                self.create_vec_op(OpCode::VecI, &[], datatype, bytesize, signed, count, arena);
            let zero_vec = vec_create.pos().get();
            let vec_create = OpRc::new_in(arena, vec_create);
            arena.adopt_op(&vec_create);
            self.invariant_oplist.push(vec_create);

            let xor_op = self.create_vec_op(
                OpCode::VecIntXor,
                &[zero_vec, zero_vec],
                datatype,
                bytesize,
                signed,
                count,
                arena,
            );
            let zeroed_vec = xor_op.pos().get();
            let xor_op = OpRc::new_in(arena, xor_op);
            arena.adopt_op(&xor_op);
            self.invariant_oplist.push(xor_op);

            let zero_const = OpRef::const_int(0);
            let one_const = OpRef::const_int(1);
            let pack_op = self.create_vec_op(
                OpCode::VecPackI,
                &[zeroed_vec, seed, zero_const, one_const],
                datatype,
                bytesize,
                signed,
                count,
                arena,
            );
            let seed_vec = pack_op.pos().get();
            let pack_op = OpRc::new_in(arena, pack_op);
            arena.adopt_op(&pack_op);
            self.invariant_oplist.push(pack_op);

            self.accumulation.insert(
                seed,
                AccumEntry {
                    seed,
                    operator,
                    accum_opcode: pack.scalar_opcode,
                },
            );
            self.setvector_of_box(seed, 0, seed_vec);
            self.renamer.start_renaming(seed, seed_vec, arena);
        }
        Ok(())
    }

    /// `schedule.py` `VecScheduleState.schedule` driven by
    /// `Scheduler::walk_and_emit_result`.
    ///
    /// Mutates the dependency graph's shared `OpRc` nodes in place (no member
    /// cloning), checks `costmodel.profitable()` before `post_schedule` mutates
    /// `loop_`, and returns the graph so the caller retains `index_vars`.
    pub fn schedule(
        &mut self,
        graph: DependencyGraph,
        packset: super::vector::PackSet,
        loop_: &mut VectorLoop,
        arena: &CompileArena,
    ) -> Result<DependencyGraph, VectorizeError> {
        let graph_ops: Vec<OpRc> = graph
            .nodes
            .iter()
            .filter_map(|n| n.op_rc().cloned())
            .collect();
        let mut runner = VecScheduleRunner {
            state: self,
            graph,
            packset,
            graph_ops,
            worklist: Vec::new(),
            seen: IndexSet::new(),
            delayed: Vec::new(),
        };
        runner.prepare(loop_, arena)?;
        Scheduler::new().walk_and_emit_result(&mut runner, arena)?;
        if !runner.state.costmodel.profitable() {
            return Err(VectorizeError::NotProfitable);
        }
        if !runner.delayed.is_empty() {
            let mut delayed = std::mem::take(&mut runner.delayed);
            let mut needs_resolving = IndexSet::new();
            let jump = loop_.jump.clone();
            resolve_delayed_in(
                &mut runner.graph,
                &mut runner.state.oplist,
                &runner.state.invariant_oplist,
                &mut runner.state.renamer,
                &mut runner.seen,
                &mut runner.state.next_pos,
                &mut needs_resolving,
                &mut delayed,
                &jump,
                arena,
            );
            runner.delayed = delayed;
        }
        runner.state.post_schedule(loop_, &mut runner.seen, arena);
        Ok(runner.graph)
    }

    /// schedule.py: remember_args_in_vector — after creating a new
    /// vector from assemble/position, update box_to_vbox for each scalar arg
    /// so future lookups find the correct vector box.
    pub fn remember_args_in_vector(
        &mut self,
        pack: &Pack,
        index: usize,
        vecbox: OpRef,
        ops: &[OpRc],
    ) {
        for (i, &member_idx) in pack.members.iter().enumerate() {
            let op = &ops[member_idx];
            if index >= op.num_args() {
                break;
            }
            let arg = op.arg(index).to_opref();
            // schedule.py:
            //   vecinfo = forwarded_vecinfo(arg)
            //   if i >= vecinfo.count: break
            //   self.setvector_of_box(arg, i, box)
            let vecinfo = self.forwarded_vecinfo_for_ref(arg, ops);
            if (i as i16) >= vecinfo.count {
                break;
            }
            self.setvector_of_box(arg, i, vecbox);
        }
    }

    /// schedule.py: VecScheduleState.post_schedule.
    ///
    /// RPython reads `self.graph.loop`; majit's VecScheduleState holds no
    /// graph/loop field, so the loop is a parameter. `seen` is
    /// threaded in because majit's `ensure_args_unpacked` takes it as an
    /// explicit param (vector.rs); RPython keeps the equivalent state on self.
    pub fn post_schedule(
        &mut self,
        loop_: &mut crate::optimizeopt::vector::VectorLoop,
        seen: &mut indexmap::IndexSet<OpRef>,
        arena: &CompileArena,
    ) {
        // `VecScheduleState::schedule` resolves `runner.delayed` against
        // `loop_.jump` immediately before calling `post_schedule`
        // (`schedule.py` `SchedulerState.post_schedule`).
        self.renamer.rename(&mut loop_.jump); // schedule.py

        // schedule.py
        self.ensure_args_unpacked(&loop_.jump, seen, arena);
        // Rebind the renamed / unpacked jump args to their producers (still in
        // the scheduler's `oplist` / `invariant_oplist` before the moves below).
        self.rebind_op_args(&loop_.jump);

        // schedule.py: loop.operations = self.oplist. In PyPy line 116 runs in
        // the base post_schedule (before 765) but ALIASES self.oplist, so any
        // VecUnpack ops that ensure_args_unpacked (765) appends to self.oplist are
        // visible in loop.operations. Rust's mem::take MOVES (no aliasing), so the
        // take must run AFTER ensure_args_unpacked to capture those unpack ops —
        // otherwise the finalized jump would reference OpRefs with no defining op.
        loop_.operations = std::mem::take(&mut self.oplist);

        // schedule.py
        loop_.prefix = std::mem::take(&mut self.invariant_oplist);

        // schedule.py: if len(invariant_vector_vars) + len(invariant_oplist) > 0.
        // We read `loop_.prefix.len()` because invariant_oplist was just moved into
        // it; RPython aliases the same list object so the length is unchanged.
        if !self.invariant_vector_vars.is_empty() || !loop_.prefix.is_empty() {
            // schedule.py: prefix_label.
            //   args = loop.label.getarglist_copy() + self.invariant_vector_vars
            let mut args = loop_.label.getarglist();
            // invariant_vector_vars is a IndexSet (insertion-ordered re-export of
            // vecmap_rs::VecSet), so iterating reproduces RPython's list-append
            // order. RPython's list may hold dups but expand() only appends fresh
            // boxes, so IndexSet's de-dup is a no-op here. Each invariant var is a
            // vector op now living in `loop_.prefix`; bind to that producer box.
            // Collected first so the per-var bind can take `&mut self.renamer`
            // (the bound-box synthesis for an inputarg-position miss).
            let inv_vars: Vec<OpRef> = self.invariant_vector_vars.iter().copied().collect();
            for r in &inv_vars {
                args.push(bound_boxref_in(
                    *r,
                    &[&loop_.prefix, &loop_.operations],
                    &mut self.renamer,
                    arena,
                ));
            }
            // schedule.py: opnum = loop.label.getopnum();
            //   op = loop.label.copy_and_change(opnum, args).
            // The opcode ("opnum") is unchanged → loop_.label.opcode; descr None
            // means "keep self.descr"; copy_and_change preserves the result `pos`.
            let args_ops: Vec<Operand> = args.to_vec();
            let mut prefix_label =
                loop_
                    .label
                    .copy_and_change(loop_.label.opcode, Some(args_ops.as_slice()), None);
            self.renamer.rename(&mut prefix_label); // schedule.py
            // The producers now live in `loop_.operations` / `loop_.prefix`
            // (oplist/invariant_oplist were moved above); rebind against them.
            Self::rebind_op_args_in(&prefix_label, &[&loop_.operations, &loop_.prefix]);
            loop_.prefix_label = Some(prefix_label); // schedule.py

            // schedule.py: jump.
            let mut args = loop_.jump.getarglist();
            for r in &inv_vars {
                args.push(bound_boxref_in(
                    *r,
                    &[&loop_.prefix, &loop_.operations],
                    &mut self.renamer,
                    arena,
                ));
            }
            let args_ops2: Vec<Operand> = args.to_vec();
            let mut new_jump =
                loop_
                    .jump
                    .copy_and_change(loop_.jump.opcode, Some(args_ops2.as_slice()), None);
            self.renamer.rename(&mut new_jump);
            Self::rebind_op_args_in(&new_jump, &[&loop_.operations, &loop_.prefix]);
            loop_.jump = new_jump;
        }
    }

    // ── schedule.py: expand / find_expanded ──

    /// schedule.py: record that `args` were expanded into `vecop`.
    pub fn record_expansion(&mut self, args: &[OpRef], vecop: OpRef) {
        let mut index: i32 = 0;
        if args.len() == 1 {
            index = -1; // schedule.py: broadcast marker
        }
        for arg in args {
            self.expanded_map
                .entry(*arg)
                .or_default()
                .push((vecop, index));
            index += 1;
        }
    }

    /// schedule.py: find_expanded — look up if `args` have already
    /// been expanded into a vector op.
    pub fn find_expanded(&self, args: &[OpRef]) -> Option<OpRef> {
        if args.len() == 1 {
            // schedule.py: single arg → look for broadcast (index == -1)
            let candidates = self.expanded_map.get(&args[0])?;
            for &(vecop, index) in candidates {
                if index == -1 {
                    return Some(vecop);
                }
            }
            return None;
        }
        // schedule.py: multi-arg → intersect candidates at correct positions.
        // For each arg position i, collect vecops that expanded arg at index i.
        // A vecop is valid only if it appears at every position — intersect.
        let mut possible: indexmap::IndexMap<OpRef, bool> = indexmap::IndexMap::new();
        for (i, arg) in args.iter().enumerate() {
            let expansions = self.expanded_map.get(arg)?;
            // schedule.py: filter by index match AND possible.get(vecop, True)
            let candidates: Vec<OpRef> = expansions
                .iter()
                .filter(|&&(vecop, idx)| {
                    idx == i as i32 && possible.get(&vecop).copied().unwrap_or(true)
                })
                .map(|&(vecop, _)| vecop)
                .collect();
            // schedule.py: invalidate vecops NOT in this position's candidates
            for (k, v) in possible.iter_mut() {
                if !candidates.contains(k) {
                    *v = false;
                }
            }
            // schedule.py: mark surviving candidates as valid
            for vecop in candidates {
                if !possible.contains_key(&vecop) {
                    possible.insert(vecop, true);
                }
            }
            if possible.is_empty() {
                return None;
            }
        }
        possible.iter().find(|(_, v)| **v).map(|(k, _)| *k)
    }

    /// `resoperation.py` `AbstractValue.is_vector` / `VectorOp.is_vector`
    /// for an `OpRef` (and optional bound `Operand`).
    fn is_vector_box(&self, r: OpRef, opnd: Option<&Operand>, ops: &[OpRc]) -> bool {
        if let Some(o) = opnd
            && o.is_vector()
        {
            return true;
        }
        self.oplist
            .iter()
            .chain(self.invariant_oplist.iter())
            .chain(ops.iter())
            .any(|op| op.pos().get() == r && op.is_vector())
    }
}

/// Combined failure mode for `optimize_vector` / `run_optimization`,
/// mirroring vector.py's two `except` arms. Callers convert this
/// back to a "no-vectorize-this-time" decision and replay the original
/// loop ops; the distinction is kept so future passes (e.g. logging or
/// GuardStrengthenOpt) can react differently.
#[derive(Debug)]
pub enum VectorizeError {
    NotVectorizeable,
    NotProfitable,
}

impl From<NotAVectorizeableLoop> for VectorizeError {
    fn from(_: NotAVectorizeableLoop) -> Self {
        VectorizeError::NotVectorizeable
    }
}

impl From<NotAProfitableLoop> for VectorizeError {
    fn from(_: NotAProfitableLoop) -> Self {
        VectorizeError::NotProfitable
    }
}

/// schedule.py: check_if_pack_supported — validate pack constraints.
pub fn check_if_pack_supported(
    state: &mut VecScheduleState,
    pack: &Pack,
    ops: &[OpRc],
) -> Result<(), NotAProfitableLoop> {
    let first_op = &ops[pack.members[0]];
    if first_op.opcode.is_typecast() {
        let (from_bs, to_bs, _) =
            typecast_bytesizes(first_op, 16, |r| state.forwarded_vecinfo_for_ref(r, ops));
        state.prevent_signext(to_bs, from_bs)?;
    }
    // schedule.py: INT_MUL with bytesize 8 or 1 is not profitable
    if first_op.opcode == OpCode::IntMul {
        let vi = state.forwarded_vecinfo(first_op);
        let insize = vi.getbytesize();
        if insize == 8 || insize == 1 {
            return Err(NotAProfitableLoop);
        }
    }
    Ok(())
}

/// schedule.py: unpack_from_vector — extract a scalar from a vector box.
/// Creates a VecUnpack op with the correct type (I or F) based on the
/// vector box's datatype. Mirrors OpHelpers.create_vec_unpack(var.type, ...).
pub fn unpack_from_vector(
    state: &mut VecScheduleState,
    vec_ref: OpRef,
    index: usize,
    count: usize,
    arena: &CompileArena,
) -> OpRef {
    assert!(count > 0);
    let vecinfo = state.forwarded_vecinfo_for_ref(vec_ref, &[]);
    assert!(
        vecinfo.count >= 0 && index + count <= vecinfo.count as usize,
        "unpack_from_vector out of bounds: index={index}, count={count}, vec_count={} (schedule.py unpack_from_vector)",
        vecinfo.count
    );
    let index_const = OpRef::const_int(index as i64);
    let count_const = OpRef::const_int(count as i64);
    let is_float = state.is_float_vector(vec_ref);
    let unpack_opcode = if is_float {
        OpCode::VecUnpackF
    } else {
        OpCode::VecUnpackI
    };
    // schedule.py: forwarded_vecinfo(arg).bytesize/signed
    let (datatype, bytesize, signed) = get_vec_info(state, vec_ref, &[]);
    let unpack_op = state.create_vec_op(
        unpack_opcode,
        &[vec_ref, index_const, count_const],
        datatype,
        bytesize,
        signed,
        count,
        arena,
    );
    let result = unpack_op.pos().get();
    // schedule.py: costmodel.record_vector_unpack
    state.costmodel.record_vector_unpack(is_float, index, count);
    state.append_to_oplist(unpack_op, arena);
    result
}

/// schedule.py: prepare_fail_arguments — process guard failargs
/// for vectorized guard ops, unpacking vector boxes to scalar.
pub fn prepare_fail_arguments(
    state: &mut VecScheduleState,
    pack: &Pack,
    ops: &[OpRc],
    vecop: &mut Op,
    arena: &CompileArena,
) {
    let first_op = &ops[pack.members[0]];
    if !first_op.opcode.is_guard() {
        return;
    }
    if let Some(fail_args) = first_op.guard_fail_args() {
        let mut new_fail_args: majit_ir::resoperation::OpArgVec =
            fail_args.iter().cloned().collect();
        for slot in new_fail_args.iter_mut() {
            let arg = slot.to_opref();
            let (newarg, mapped) = match state.getvector_of_box(arg) {
                Some((_pos, vec_ref)) => (vec_ref, true),
                None => (arg, false),
            };
            let is_vec = if mapped {
                let bound = state.bound_arg_boxref(newarg, arena);
                state.is_vector_box(newarg, Some(&bound), ops)
            } else {
                state.is_vector_box(arg, Some(slot), ops)
            };
            if is_vec {
                // `schedule.py` `prepare_fail_arguments`: unpack any vector failarg
                // (including an already-vector box with no `box_to_vbox` entry,
                // e.g. after accumulation seed renaming).
                let unpacked = unpack_from_vector(state, newarg, 0, 1, arena);
                *slot = state.bound_arg_boxref(unpacked, arena);
            } else if mapped {
                *slot = state.bound_arg_boxref(newarg, arena);
            }
        }
        vecop.setfailargs(new_fail_args);
    }
}

/// `schedule.py` `prepare_arguments` — transform scalar args to vector args
/// according to `oprestrict.argument_restrictions`.
pub fn prepare_arguments(
    state: &mut VecScheduleState,
    oprestrict: &OpRestrict,
    pack: &Pack,
    args: &mut [OpRef],
    ops: &[OpRc],
    arena: &CompileArena,
) -> Result<(), VectorizeError> {
    let restrictions = oprestrict.argument_restrictions();
    for i in 0..args.len() {
        let Some(restrict) = restrictions.get(i).and_then(|r| *r) else {
            continue;
        };
        let arg = args[i];
        let arg_returns_vector = ops
            .iter()
            .chain(state.oplist.iter())
            .chain(state.invariant_oplist.iter())
            .find(|op| op.pos().get() == arg)
            .is_some_and(|op| op.returns_vector());
        if arg_returns_vector {
            let vi = state.forwarded_vecinfo_for_ref(arg, ops);
            restrict
                .check(&vi)
                .map_err(|_| VectorizeError::NotVectorizeable)?;
            continue;
        }
        // schedule.py: check if arg is in a vector box
        if let Some((pos, vecop)) = state.getvector_of_box(arg) {
            // schedule.py: case 1a — reuse existing vector
            args[i] = vecop;
            // schedule.py: case 1c — scattered values
            assemble_scattered_values(state, pack, args, i, ops, arena);
            // schedule.py: case 1d — wrong position in vector
            position_values(state, &restrict, pack, args, i, pos, ops, arena);
            // schedule.py: case 1b — size mismatch (crop)
            crop_vector(state, oprestrict, &restrict, pack, args, i, ops, arena)?;
            let vi = state.forwarded_vecinfo_for_ref(args[i], ops);
            restrict
                .check(&vi)
                .map_err(|_| VectorizeError::NotVectorizeable)?;
        } else {
            // schedule.py: case 2 — not in a vector, expand
            expand(state, pack, args, arg, i, ops, arena);
            let vi = state.forwarded_vecinfo_for_ref(args[i], ops);
            restrict
                .check(&vi)
                .map_err(|_| VectorizeError::NotVectorizeable)?;
        }
    }
    Ok(())
}

/// schedule.py: assemble_scattered_values — when pack members'
/// args at `index` reside in different vector boxes, gather them into one.
pub fn assemble_scattered_values(
    state: &mut VecScheduleState,
    pack: &Pack,
    args: &mut [OpRef],
    index: usize,
    ops: &[OpRc],
    arena: &CompileArena,
) {
    // schedule.py: collect each member's arg at this index
    let mut args_at_index: Vec<OpRef> = pack
        .members
        .iter()
        .map(|&m| {
            let op = &ops[m];
            if index < op.num_args() {
                op.arg(index).to_opref()
            } else {
                args[index]
            }
        })
        .collect();
    // schedule.py: first one is already assigned
    args_at_index[0] = args[index];

    // schedule.py: check which vector boxes these args reside in
    let mut vectors: Vec<(usize, OpRef)> = Vec::new();
    for &a in &args_at_index {
        if let Some((pos, vecop)) = state.getvector_of_box(a)
            && (vectors.is_empty() || vectors.last().map(|v| v.1) != Some(vecop))
        {
            vectors.push((pos, vecop));
        }
    }

    // schedule.py: if scattered across >1 vector, gather
    if vectors.len() > 1 {
        args[index] = gather(state, &vectors, pack.members.len(), ops, arena);
        // schedule.py: remember_args_in_vector
        state.remember_args_in_vector(pack, index, args[index], ops);
    }
}

/// schedule.py: gather — combine multiple vector fragments into one.
/// Uses each fragment's actual lane count (vecinfo.count / newvecinfo.count)
/// to determine insertion position and guard against overfill.
pub fn gather(
    state: &mut VecScheduleState,
    vectors: &[(usize, OpRef)],
    count: usize,
    ops: &[OpRc],
    arena: &CompileArena,
) -> OpRef {
    let (_, mut arg) = vectors[0];
    let mut i = 1;
    while i < vectors.len() {
        let (newarg_pos, newarg) = vectors[i];
        // schedule.py: get actual lane counts from vecinfo
        let arg_count = get_vec_count(state, arg, ops);
        let newarg_count = get_vec_count(state, newarg, ops);
        // schedule.py: guard: combined count must fit in target
        if arg_count + newarg_count <= count {
            // schedule.py: pack newarg into arg at arg's current count
            arg = pack_into_vector(
                state,
                arg,
                arg_count,
                newarg,
                newarg_pos,
                newarg_count,
                ops,
                arena,
            );
        }
        i += 1;
    }
    arg
}

/// Get the lane count of a vector OpRef. Falls back to 1.
fn get_vec_count(state: &mut VecScheduleState, opref: OpRef, ops: &[OpRc]) -> usize {
    state.forwarded_vecinfo_for_ref(opref, ops).count.max(1) as usize
}

/// Get (datatype, bytesize, signed) from a vector OpRef's vecinfo.
/// Falls back to is_float_vector registry + default 8-byte.
fn get_vec_info(state: &mut VecScheduleState, opref: OpRef, ops: &[OpRc]) -> (char, i32, bool) {
    let vi = state.forwarded_vecinfo_for_ref(opref, ops);
    if vi.datatype != '\0' {
        return (vi.datatype, vi.bytesize as i32, vi.signed);
    }
    let is_float = state.is_float_vector(opref);
    if is_float {
        ('f', 8, false)
    } else {
        ('i', 8, true)
    }
}

/// schedule.py: pack_into_vector — insert `src` at position `tidx`
/// in `tgt`, producing a wider vector.
///
/// `tgt = [1,2,3,4,_,_,_,_]`, `src = [5,6,_,_]`
/// `result = [1,2,3,4,5,6,_,_]` (tidx=4, scount=2)
pub fn pack_into_vector(
    state: &mut VecScheduleState,
    tgt: OpRef,
    tidx: usize,
    src: OpRef,
    sidx: usize,
    scount: usize,
    ops: &[OpRc],
    arena: &CompileArena,
) -> OpRef {
    // schedule.py: assert sidx == 0
    debug_assert!(sidx == 0, "pack_into_vector: sidx must be 0, got {}", sidx);
    let is_float = state.is_float_vector(tgt);
    let pack_opcode = if is_float {
        OpCode::VecPackF
    } else {
        OpCode::VecPackI
    };
    let tidx_const = OpRef::const_int(tidx as i64);
    let scount_const = OpRef::const_int(scount as i64);
    // schedule.py: forwarded_vecinfo(tgt).bytesize/signed, newcount
    let tgt_count = get_vec_count(state, tgt, ops);
    let newcount = tgt_count + scount;
    let (datatype, bytesize, signed) = get_vec_info(state, tgt, ops);
    let vecop = state.create_vec_op(
        pack_opcode,
        &[tgt, src, tidx_const, scount_const],
        datatype,
        bytesize,
        signed,
        newcount,
        arena,
    );
    let result = vecop.pos().get();
    state.append_to_oplist(vecop, arena);
    // schedule.py: record cost
    state.costmodel.record_vector_pack(is_float, 0, scount);
    result
}

/// `schedule.py` `position_values` — if an arg is at position != 0
/// in its vector box but needs to be at position 0, unpack it.
pub fn position_values(
    state: &mut VecScheduleState,
    restrict: &TypeRestrict,
    pack: &Pack,
    args: &mut [OpRef],
    index: usize,
    position: usize,
    ops: &[OpRc],
    arena: &CompileArena,
) {
    if position != 0 {
        let arg = args[index];
        let vecinfo = state.forwarded_vecinfo_for_ref(arg, ops);
        let count = restrict.max_input_count(vecinfo.count.max(1) as usize);
        args[index] = unpack_from_vector(state, arg, position, count, arena);
        state.remember_args_in_vector(pack, index, args[index], ops);
    }
}

/// `schedule.py` `crop_vector` — if the vector's element size doesn't
/// match the operation restriction, insert `VEC_INT_SIGNEXT`.
pub fn crop_vector(
    state: &mut VecScheduleState,
    oprestrict: &OpRestrict,
    _restrict: &TypeRestrict,
    pack: &Pack,
    args: &mut [OpRef],
    index: usize,
    ops: &[OpRc],
    arena: &CompileArena,
) -> Result<(), NotAProfitableLoop> {
    let arg = args[index];
    let vecinfo = state.forwarded_vecinfo_for_ref(arg, ops);
    let size = vecinfo.bytesize as i32;
    let left = &ops[pack.members[0]];
    let left_arg_vecinfo = state.forwarded_vecinfo_for_ref(left.arg(index).to_opref(), ops);
    if oprestrict.must_crop_vector(left, index, &left_arg_vecinfo) {
        let newsize = oprestrict.crop_to_size(left, index);
        assert_eq!(
            vecinfo.datatype, 'i',
            "crop_vector requires integer vector arg (schedule.py crop_vector)"
        );
        state.prevent_signext(newsize, size)?;
        let newsize_const = OpRef::const_int(newsize as i64);
        let count = vecinfo.count.max(1) as usize;
        let signext_op = state.create_vec_op(
            OpCode::VecIntSignext,
            &[arg, newsize_const],
            'i',
            newsize,
            vecinfo.signed,
            count,
            arena,
        );
        let result = signext_op.pos().get();
        state.append_to_oplist(signext_op, arena);
        state
            .costmodel
            .record_cast_int(size as usize, newsize as usize, count);
        args[index] = result;
    }
    Ok(())
}

/// schedule.py: expand — broadcast or gather a scalar into a vector box.
///
/// Two cases:
///   1. All pack members use the same arg at position `index` → VecExpand (broadcast)
///   2. Different args per member → Vec + VecPack (gather)
///
/// Loop-invariant expansions (constants and inputargs) go to invariant_oplist
/// and are tracked in invariant_vector_vars.
pub fn expand(
    state: &mut VecScheduleState,
    pack: &Pack,
    args: &mut [OpRef],
    arg: OpRef,
    index: usize,
    ops: &[OpRc],
    arena: &CompileArena,
) {
    // schedule.py: choose target list (invariant vs inline)
    let is_invariant = arg.is_constant() || state.inputargs.contains_key(&arg);

    // schedule.py: check if all pack members have the same arg at `index`
    let all_same = pack.members.iter().all(|&m| {
        let op = &ops[m];
        index < op.num_args() && op.arg(index).to_opref() == arg
    });

    // datatype is `arg.type` per PyPy `OpHelpers.create_vec_expand`
    // (resoperation.py) — opcode dispatch + the resulting
    // vecinfo.datatype both come from the arg being expanded.
    let datatype = match arg.ty().unwrap_or(Type::Void) {
        Type::Int => 'i',
        Type::Float => 'f',
        Type::Ref => 'r',
        Type::Void => 'v',
    };
    let is_float = datatype == 'f';
    let numops = pack.members.len();

    if all_same {
        // schedule.py: VecExpand (broadcast)
        if let Some(existing) = state.find_expanded(&[arg]) {
            args[index] = existing;
            return;
        }
        // schedule.py: bytesize/signed come from the left-most
        // pack op's vecinfo, NOT from `arg` — the pack's element width is
        // the authoritative shape for the broadcast destination.
        //   left = pack.leftmost()
        //   vecinfo = forwarded_vecinfo(left)
        //   vecop = OpHelpers.create_vec_expand(arg, vecinfo.bytesize,
        //                                       vecinfo.signed, pack.numops())
        let left_op = &ops[pack.members[0]];
        let left_info = state.forwarded_vecinfo(left_op);
        let bytesize = left_info.bytesize as i32;
        let signed = left_info.signed;
        let expand_opcode = if is_float {
            OpCode::VecExpandF
        } else {
            OpCode::VecExpandI
        };
        let vecop = state.create_vec_op(
            expand_opcode,
            &[arg],
            datatype,
            bytesize,
            signed,
            numops,
            arena,
        );
        let vecop_pos = vecop.pos().get();
        if is_invariant {
            state.invariant_oplist.push(OpRc::new(vecop));
            state.invariant_vector_vars.insert(vecop_pos);
        } else {
            state.append_to_oplist(vecop, arena);
        }
        state.record_expansion(&[arg], vecop_pos);
        args[index] = vecop_pos;
        return;
    }

    // schedule.py: arg_vecinfo = forwarded_vecinfo(arg)
    //   vecop = OpHelpers.create_vec(arg.type, arg_vecinfo.bytesize,
    //                                arg_vecinfo.signed, pack.opnum())
    // Only the heterogeneous (VecPack/gather) branch uses arg's vecinfo —
    // each pack member contributes its own scalar to the vector, so the
    // arg's element width is the shape source.
    let arg_info = state.forwarded_vecinfo_for_ref(arg, ops);
    let bytesize = arg_info.bytesize as i32;
    let signed = arg_info.signed;

    // schedule.py: VecPack (gather) — heterogeneous args
    let expandargs: Vec<OpRef> = pack
        .members
        .iter()
        .map(|&m| {
            let op = &ops[m];
            if index < op.num_args() {
                op.arg(index).to_opref()
            } else {
                arg
            }
        })
        .collect();

    if let Some(existing) = state.find_expanded(&expandargs) {
        args[index] = existing;
        return;
    }

    // schedule.py: create_vec(datatype, bytesize, signed, count)
    let vec_create_opcode = if is_float { OpCode::VecF } else { OpCode::VecI };
    let vec_create = state.create_vec_op(
        vec_create_opcode,
        &[],
        datatype,
        bytesize,
        signed,
        numops,
        arena,
    );
    let mut current_vec = vec_create.pos().get();
    if is_invariant {
        state.invariant_oplist.push(OpRc::new(vec_create));
    } else {
        state.append_to_oplist(vec_create, arena);
    }

    // schedule.py: pack each member's arg into the vector
    let pack_opcode = if is_float {
        OpCode::VecPackF
    } else {
        OpCode::VecPackI
    };
    for (i, &member_arg) in expandargs.iter().enumerate() {
        let i_const = OpRef::const_int(i as i64);
        let one_const = OpRef::const_int(1);
        // schedule.py: create_vec_pack(type, args, bytesize, signed, count+1)
        let pack_op = state.create_vec_op(
            pack_opcode,
            &[current_vec, member_arg, i_const, one_const],
            datatype,
            bytesize,
            signed,
            i + 2, // schedule.py: vecinfo.count+1 (grows by 1 each iteration)
            arena,
        );
        current_vec = pack_op.pos().get();
        state.costmodel.record_vector_pack(is_float, 0, 1);
        if is_invariant {
            state.invariant_oplist.push(OpRc::new(pack_op));
        } else {
            state.append_to_oplist(pack_op, arena);
        }
    }

    state.record_expansion(&expandargs, current_vec);
    if is_invariant {
        state.invariant_vector_vars.insert(current_vec);
    }
    args[index] = current_vec;
}

/// schedule.py: Turn a pack of scalar ops into a single vector op.
pub fn turn_into_vector(
    state: &mut VecScheduleState,
    pack: &Pack,
    ops: &[OpRc],
    arena: &CompileArena,
) -> Result<(), VectorizeError> {
    if pack.members.is_empty() {
        return Ok(());
    }
    // schedule.py: check_if_pack_supported -> NotAProfitableLoop / failnbail_transformation
    check_if_pack_supported(state, pack, ops)?;
    let count = pack.members.len();
    let first_op = &ops[pack.members[0]];

    // schedule.py: costmodel.record_pack_savings
    let signext_sizes = if first_op.opcode == OpCode::IntSignext {
        let (from_bs, to_bs, _) =
            typecast_bytesizes(first_op, state.vector_ext.vec_size() as i32, |r| {
                state.forwarded_vecinfo_for_ref(r, ops)
            });
        Some((from_bs, to_bs))
    } else {
        None
    };
    state
        .costmodel
        .record_pack_savings(pack, count, signext_sizes);

    let vec_opcode = first_op
        .opcode
        .to_vector()
        .ok_or(VectorizeError::NotVectorizeable)?;

    // `schedule.py` `turn_into_vector`: check_operation -> prepare_arguments.
    let oprestrict = state
        .vector_ext
        .get_operation_restriction(first_op)
        .map_err(|_| VectorizeError::NotVectorizeable)?;
    let mut prescale_ops = Vec::new();
    let mut next_pos = state.next_pos;
    let newargs = oprestrict
        .check_operation(
            first_op,
            state.load_supported_factors,
            |r| state.forwarded_vecinfo_for_ref(r, ops),
            |opcode, lhs, rhs_const| {
                let pos = OpRef::op_typed(next_pos, Type::Int);
                next_pos += 1;
                prescale_ops.push((opcode, lhs, rhs_const, pos));
                pos
            },
        )
        .map_err(|_| VectorizeError::NotVectorizeable)?;
    state.next_pos = next_pos;
    for (opcode, lhs, rhs_const, pos) in prescale_ops {
        let lhs_opnd = state.bound_arg_boxref(lhs, arena);
        let rhs_opnd = Operand::from_opref_in(OpRef::const_int(rhs_const), arena);
        let op = Op::new(opcode, &[lhs_opnd, rhs_opnd]);
        op.pos().set(pos);
        state.append_to_oplist(op, arena);
    }
    let mut args: Vec<OpRef> =
        newargs.unwrap_or_else(|| first_op.getarglist().iter().map(|a| a.to_opref()).collect());
    prepare_arguments(state, &oprestrict, pack, &mut args, ops, arena)?;

    // schedule.py: VecOperation(left.vector, args, left, pack.numops())
    // resoperation.py: copy datatype/bytesize/signed from baseop's vecinfo
    let vi = state.forwarded_vecinfo(first_op);
    let (mut datatype, mut bytesize, signed) = (vi.datatype, vi.bytesize, vi.signed);
    // resoperation.py VecOperation typecast override.
    //   if baseop.is_typecast():
    //       ft, tt = baseop.cast_types()
    //       datatype = tt
    //       bytesize = baseop.cast_to_bytesize()
    // INT_SIGNEXT is excluded by the static-bytesize gate (see
    // TODO in `vectorization_info_for_op`): the dynamic
    // arg1.value path needs const-pool threading.
    if first_op.opcode.is_typecast()
        && let Some(bs) = first_op.opcode.cast_to_bytesize_static()
    {
        let (_ft, tt) = first_op.opcode.cast_types();
        datatype = tt;
        bytesize = bs as i8;
    }
    let mut vecop = state.create_vec_op(
        vec_opcode,
        &args,
        datatype,
        bytesize as i32,
        signed,
        count,
        arena,
    );
    if let Some(d) = first_op.getdescr() {
        vecop.setdescr(d);
    }

    let vecop_pos = vecop.pos().get();
    // schedule.py: map scalar ops to vector positions
    for (i, &member_idx) in pack.members.iter().enumerate() {
        let op = &ops[member_idx];
        if op.opcode.result_type() == majit_ir::Type::Void {
            continue; // schedule.py: skip void ops
        }
        let scalar_pos = op.pos().get();
        if !scalar_pos.is_none() {
            state.setvector_of_box(scalar_pos, i, vecop_pos);
            // schedule.py: only rename for accumulating packs
            if pack.is_accumulating && !op.opcode.is_guard() {
                state.renamer.start_renaming(scalar_pos, vecop_pos, arena);
            }
        }
    }

    // schedule.py: handle guard failargs
    if first_op.opcode.is_guard() {
        prepare_fail_arguments(state, pack, ops, &mut vecop, arena);
    }

    state.append_to_oplist(vecop, arena);
    assert!(count >= 1); // schedule.py
    Ok(())
}

/// Shared driver interface for `Scheduler` (`SchedulerState` and
/// `VecScheduleState` in `schedule.py`).
pub trait ScheduleDriver {
    fn graph(&self) -> &DependencyGraph;
    fn graph_mut(&mut self) -> &mut DependencyGraph;
    fn worklist(&self) -> &[usize];
    fn worklist_mut(&mut self) -> &mut Vec<usize>;
    fn has_more(&self) -> bool {
        !self.worklist().is_empty()
    }
    fn delay(&self, node_idx: usize) -> bool;
    fn try_emit_or_delay(
        &mut self,
        node_idx: usize,
        arena: &CompileArena,
    ) -> Result<(), VectorizeError>;
}

fn prepare_worklist(graph: &DependencyGraph, worklist: &mut Vec<usize>) {
    for (idx, node) in graph.nodes.iter().enumerate() {
        if node.depends_count() == 0 {
            worklist.insert(0, idx);
        }
    }
}

fn delegate_delay_in(graph: &mut DependencyGraph, node_idx: usize, delayed: &[usize]) {
    if let Some(delayedlist) = graph.nodes[node_idx].delayed.as_mut() {
        for &d in delayed {
            if !delayedlist.contains(&d) {
                delayedlist.push(d);
            }
        }
    } else {
        graph.nodes[node_idx].delayed = Some(delayed.to_vec());
    }
}

fn mark_emitted_graph_in(graph: &mut DependencyGraph, worklist: &mut Vec<usize>, node_idx: usize) {
    let provides: Vec<usize> = graph.nodes[node_idx]
        .provides()
        .iter()
        .map(|dep| dep.to_idx)
        .collect();
    for target_idx in provides {
        graph.remove_edge_to(node_idx, target_idx);
        if !graph.nodes[target_idx].emitted && graph.nodes[target_idx].depends_count() == 0 {
            let target_priority = graph.nodes[target_idx].priority;
            let target_index = graph.nodes[target_idx].getindex();
            let mut inserted = false;
            let mut i: isize = worklist.len() as isize - 1;
            while i >= 0 {
                let cur_idx = worklist[i as usize];
                let c = graph.nodes[cur_idx].priority - target_priority;
                if c < 0 || (c == 0 && target_index < graph.nodes[cur_idx].getindex()) {
                    worklist.insert(i as usize + 1, target_idx);
                    inserted = true;
                    break;
                }
                i -= 1;
            }
            if !inserted {
                worklist.insert(0, target_idx);
            }
        }
    }
    graph.clear_dependencies(node_idx);
    graph.nodes[node_idx].emitted = true;
}

fn delay_emit_in(graph: &mut DependencyGraph, delayed_out: &mut Vec<usize>, node_idx: usize) {
    let mut delayed = graph.nodes[node_idx].delayed.take().unwrap_or_default();
    if !delayed.contains(&node_idx) {
        delayed.push(node_idx);
    }
    let provides: Vec<usize> = graph.nodes[node_idx]
        .provides()
        .iter()
        .map(|dep| dep.to_idx)
        .collect();
    if provides.is_empty() {
        for d in delayed {
            if !delayed_out.contains(&d) {
                delayed_out.push(d);
            }
        }
    } else {
        for target_idx in provides {
            delegate_delay_in(graph, target_idx, &delayed);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_delayed_in(
    graph: &mut DependencyGraph,
    oplist: &mut Vec<OpRc>,
    invariant_oplist: &[OpRc],
    renamer: &mut Renamer,
    seen: &mut IndexSet<OpRef>,
    next_pos: &mut u32,
    needs_resolving: &mut IndexSet<OpRef>,
    delayed: &mut Vec<usize>,
    op: &Op,
    arena: &CompileArena,
) {
    if delayed.is_empty() {
        return;
    }
    let mut args: Vec<OpRef> = op.getarglist().iter().map(|a| a.to_opref()).collect();
    if op.opcode.is_guard()
        && let Some(failargs) = op.getfailargs()
    {
        args.extend(failargs.iter().map(|a| a.to_opref()));
    }
    for arg in args {
        if arg.is_none() || arg.is_constant() || arg.is_input_arg() {
            continue;
        }
        if !seen.contains(&arg) {
            let renamed = renamer.rename_box(arg);
            needs_resolving.insert(renamed);
        }
    }

    let mut i: isize = delayed.len() as isize - 1;
    while i >= 0 {
        let idx = i as usize;
        let node_idx = delayed[idx];
        let Some(node_rc) = graph.nodes[node_idx].op_rc().cloned() else {
            i -= 1;
            if delayed.len() as isize <= i {
                i = delayed.len() as isize - 1;
            }
            continue;
        };
        let op_pos = node_rc.pos().get();
        if needs_resolving.contains(&op_pos) {
            needs_resolving.swap_remove(&op_pos);
            if !seen.contains(&op_pos) {
                // Skip tautological self-entries `IndexVar(op)` inserted by
                // `IntegralForwardModification.get_or_create` for non-linear index ops
                // (`dependency.py` `IndexVar.{is_identity, get_operations}`): calling
                // `get_operations` on a self-identity `IndexVar` yields `[]` and would
                // drop the live op instead of falling through to normal delayed emission.
                if let Some(opindexvar) = graph
                    .index_vars
                    .get(&op_pos)
                    .cloned()
                    .filter(|iv| !(iv.var == op_pos && iv.is_identity()))
                {
                    let reuse = graph
                        .index_vars
                        .iter()
                        .find(|(var, iv)| *iv == &opindexvar && seen.contains(*var))
                        .map(|(var, _)| *var);
                    if let Some(var) = reuse {
                        renamer.start_renaming(op_pos, var, arena);
                    } else if opindexvar.calculated_by(&node_rc) {
                        seen.insert(op_pos);
                        renamer.rename_shared(&node_rc);
                        VecScheduleState::rebind_op_args_in(&node_rc, &[oplist, invariant_oplist]);
                        arena.adopt_op(&node_rc);
                        oplist.push(node_rc);
                    } else {
                        let mut last = op_pos;
                        let new_ops = opindexvar.get_operations_with_pos(
                            OpRef::const_int,
                            || {
                                let p = OpRef::op_typed(*next_pos, Type::Int);
                                *next_pos += 1;
                                p
                            },
                            arena,
                        );
                        for mut operation in new_ops {
                            last = operation.pos().get();
                            renamer.rename(&mut operation);
                            VecScheduleState::rebind_op_args_in(
                                &operation,
                                &[oplist, invariant_oplist],
                            );
                            let rc = OpRc::new_in(arena, operation);
                            arena.adopt_op(&rc);
                            oplist.push(rc);
                        }
                        graph.index_vars.insert(last, opindexvar);
                        renamer.start_renaming(op_pos, last, arena);
                        seen.insert(op_pos);
                        seen.insert(last);
                    }
                } else {
                    resolve_delayed_in(
                        graph,
                        oplist,
                        invariant_oplist,
                        renamer,
                        seen,
                        next_pos,
                        needs_resolving,
                        delayed,
                        &node_rc,
                        arena,
                    );
                    renamer.rename_shared(&node_rc);
                    VecScheduleState::rebind_op_args_in(&node_rc, &[oplist, invariant_oplist]);
                    arena.adopt_op(&node_rc);
                    oplist.push(node_rc);
                    seen.insert(op_pos);
                }
            }
            if let Some(pos) = delayed.iter().position(|&n| n == node_idx) {
                delayed.remove(pos);
            }
        }
        i -= 1;
        if delayed.len() as isize <= i {
            i = delayed.len() as isize - 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pre_emit_delayed_in(
    graph: &mut DependencyGraph,
    oplist: &mut Vec<OpRc>,
    invariant_oplist: &[OpRc],
    renamer: &mut Renamer,
    seen: &mut IndexSet<OpRef>,
    delayed_out: &mut Vec<usize>,
    next_pos: &mut u32,
    orignode_idx: usize,
    pack_first: bool,
    arena: &CompileArena,
) {
    let Some(mut delayed) = graph.nodes[orignode_idx].delayed.take() else {
        return;
    };
    if pack_first && let Some(op) = graph.nodes[orignode_idx].getoperation().cloned() {
        let mut needs_resolving = IndexSet::new();
        resolve_delayed_in(
            graph,
            oplist,
            invariant_oplist,
            renamer,
            seen,
            next_pos,
            &mut needs_resolving,
            &mut delayed,
            &op,
            arena,
        );
    }
    for node_idx in delayed {
        let Some(op_pos) = graph.nodes[node_idx]
            .getoperation()
            .map(|op| op.pos().get())
        else {
            continue;
        };
        if seen.contains(&op_pos) {
            continue;
        }
        let provides: Vec<usize> = graph.nodes[node_idx]
            .provides()
            .iter()
            .map(|dep| dep.to_idx)
            .collect();
        if provides.is_empty() {
            if !delayed_out.contains(&node_idx) {
                delayed_out.push(node_idx);
            }
        } else {
            for target_idx in provides {
                delegate_delay_in(graph, target_idx, &[node_idx]);
            }
        }
    }
}

struct VecScheduleRunner<'a> {
    state: &'a mut VecScheduleState,
    graph: DependencyGraph,
    packset: super::vector::PackSet,
    graph_ops: Vec<OpRc>,
    worklist: Vec<usize>,
    seen: IndexSet<OpRef>,
    delayed: Vec<usize>,
}

impl VecScheduleRunner<'_> {
    fn prepare(&mut self, loop_: &VectorLoop, arena: &CompileArena) -> Result<(), VectorizeError> {
        prepare_worklist(&self.graph, &mut self.worklist);
        self.state
            .accumulate_prepare(&self.packset, &self.graph_ops, arena)?;
        for &r in &loop_.inputargs {
            self.state.inputargs.insert(r, ());
        }
        for arg in loop_.label.getarglist().iter() {
            self.seen.insert(arg.to_opref());
        }
        Ok(())
    }

    fn pre_emit(&mut self, orignode_idx: usize, pack_first: bool, arena: &CompileArena) {
        if let Some(op_rc) = self.graph.nodes[orignode_idx].op_rc() {
            self.state.pre_emit_guard_accum(op_rc, arena);
        }
        pre_emit_delayed_in(
            &mut self.graph,
            &mut self.state.oplist,
            &self.state.invariant_oplist,
            &mut self.state.renamer,
            &mut self.seen,
            &mut self.delayed,
            &mut self.state.next_pos,
            orignode_idx,
            pack_first,
            arena,
        );
    }

    fn mark_emitted(&mut self, node_idx: usize, unpack: bool, arena: &CompileArena) {
        mark_emitted_graph_in(&mut self.graph, &mut self.worklist, node_idx);
        if let Some(op_rc) = self.graph.nodes[node_idx].op_rc().cloned() {
            self.state.renamer.rename_shared(&op_rc);
            if unpack {
                self.state
                    .ensure_args_unpacked(&op_rc, &mut self.seen, arena);
            }
            self.state.rebind_op_args(&op_rc);
        }
    }

    fn delay_emit(&mut self, node_idx: usize, arena: &CompileArena) {
        delay_emit_in(&mut self.graph, &mut self.delayed, node_idx);
        self.mark_emitted(node_idx, true, arena);
    }
}

impl ScheduleDriver for VecScheduleRunner<'_> {
    fn graph(&self) -> &DependencyGraph {
        &self.graph
    }

    fn graph_mut(&mut self) -> &mut DependencyGraph {
        &mut self.graph
    }

    fn worklist(&self) -> &[usize] {
        &self.worklist
    }

    fn worklist_mut(&mut self) -> &mut Vec<usize> {
        &mut self.worklist
    }

    fn delay(&self, node_idx: usize) -> bool {
        let Some(pack_idx) = self.graph.nodes[node_idx].pack else {
            return false;
        };
        let pack = &self.packset.packs[pack_idx];
        if pack.is_accumulating {
            for &member_idx in &pack.members {
                for dep in self.graph.nodes[member_idx].depends() {
                    if self.graph.nodes[dep.to_idx].pack != Some(pack_idx) {
                        return true;
                    }
                }
            }
        } else {
            for &member_idx in &pack.members {
                if self.graph.nodes[member_idx].depends_count() > 0 {
                    return true;
                }
            }
        }
        false
    }

    fn try_emit_or_delay(
        &mut self,
        node_idx: usize,
        arena: &CompileArena,
    ) -> Result<(), VectorizeError> {
        if let Some(pack_idx) = self.graph.nodes[node_idx].pack {
            let pack = self.packset.packs[pack_idx].clone();
            assert!(pack.members.len() > 1);
            for (i, &member_idx) in pack.members.iter().enumerate() {
                self.pre_emit(member_idx, i == 0, arena);
                self.mark_emitted(member_idx, false, arena);
            }
            turn_into_vector(self.state, &pack, &self.graph_ops, arena)?;
            return Ok(());
        }
        if !self.graph.nodes[node_idx].emitted {
            let is_imaginary = self.graph.nodes[node_idx].is_imaginary();
            if !is_imaginary && self.graph.nodes[node_idx].is_pure() {
                self.delay_emit(node_idx, arena);
                return Ok(());
            }
            self.pre_emit(node_idx, true, arena);
            self.mark_emitted(node_idx, true, arena);
            if !is_imaginary {
                let rc = self.graph.nodes[node_idx].op_rc().unwrap().clone();
                self.seen.insert(rc.pos().get());
                self.state.append_rc_to_oplist(rc, arena);
            }
        }
        Ok(())
    }
}

/// `schedule.py` `SchedulerState` — base dependency-graph scheduler that
/// delays pure operations until a consumer (or the closing `JUMP`) requires
/// them, dropping pure operations left dead by guard strengthening.
pub struct SchedulerState {
    pub renamer: Renamer,
    pub graph: DependencyGraph,
    pub oplist: Vec<OpRc>,
    pub worklist: Vec<usize>,
    pub invariant_oplist: Vec<OpRc>,
    pub invariant_vector_vars: Vec<OpRef>,
    pub seen: IndexSet<OpRef>,
    pub delayed: Vec<usize>,
    next_pos: u32,
}

impl SchedulerState {
    /// `schedule.py` `SchedulerState.__init__`.
    pub fn new(graph: DependencyGraph, start_pos: u32) -> Self {
        SchedulerState {
            renamer: Renamer::new(),
            graph,
            oplist: Vec::new(),
            worklist: Vec::new(),
            invariant_oplist: Vec::new(),
            invariant_vector_vars: Vec::new(),
            seen: IndexSet::new(),
            delayed: Vec::new(),
            next_pos: start_pos,
        }
    }

    /// `schedule.py` `SchedulerState.resolve_delayed`.
    pub fn resolve_delayed(
        &mut self,
        needs_resolving: &mut IndexSet<OpRef>,
        delayed: &mut Vec<usize>,
        op: &Op,
        arena: &CompileArena,
    ) {
        resolve_delayed_in(
            &mut self.graph,
            &mut self.oplist,
            &self.invariant_oplist,
            &mut self.renamer,
            &mut self.seen,
            &mut self.next_pos,
            needs_resolving,
            delayed,
            op,
            arena,
        );
    }

    /// `schedule.py` `SchedulerState.append_to_oplist`.
    pub fn append_to_oplist(&mut self, mut op: Op, arena: &CompileArena) {
        self.renamer.rename(&mut op);
        VecScheduleState::rebind_op_args_in(&op, &[&self.oplist, &self.invariant_oplist]);
        let rc = OpRc::new_in(arena, op);
        arena.adopt_op(&rc);
        self.oplist.push(rc);
    }

    /// Append a shared `OpRc` from the dependency graph without cloning away
    /// updates such as `mark_guard`'s descriptor or failargs.
    pub fn append_rc_to_oplist(&mut self, rc: OpRc, arena: &CompileArena) {
        self.renamer.rename_shared(&rc);
        VecScheduleState::rebind_op_args_in(&rc, &[&self.oplist, &self.invariant_oplist]);
        arena.adopt_op(&rc);
        self.oplist.push(rc);
    }

    /// `schedule.py` `SchedulerState.schedule`.
    pub fn schedule(&mut self, loop_: &mut VectorLoop, arena: &CompileArena) {
        self.prepare();
        Scheduler::new().walk_and_emit(self, arena);
        self.post_schedule(loop_, arena);
    }

    /// `schedule.py` `SchedulerState.post_schedule`.
    pub fn post_schedule(&mut self, loop_: &mut VectorLoop, arena: &CompileArena) {
        if !self.delayed.is_empty() {
            let mut delayed = std::mem::take(&mut self.delayed);
            let mut needs_resolving = IndexSet::new();
            let jump = loop_.jump.clone();
            self.resolve_delayed(&mut needs_resolving, &mut delayed, &jump, arena);
            self.delayed = delayed;
        }
        self.renamer.rename(&mut loop_.jump);
        VecScheduleState::rebind_op_args_in(&loop_.jump, &[&self.oplist, &self.invariant_oplist]);
        loop_.operations = std::mem::take(&mut self.oplist);
    }

    /// `schedule.py` `SchedulerState.profitable`.
    pub fn profitable(&self) -> bool {
        true
    }

    /// `schedule.py` `SchedulerState.prepare`.
    pub fn prepare(&mut self) {
        prepare_worklist(&self.graph, &mut self.worklist);
    }

    /// `schedule.py` `SchedulerState.try_emit_or_delay`.
    pub fn try_emit_or_delay(&mut self, node_idx: usize, arena: &CompileArena) {
        let is_imaginary = self.graph.nodes[node_idx].is_imaginary();
        if !is_imaginary && self.graph.nodes[node_idx].is_pure() {
            self.delay_emit(node_idx);
            return;
        }
        self.pre_emit(node_idx, true, arena);
        self.mark_emitted(node_idx);
        if !is_imaginary {
            let rc = self.graph.nodes[node_idx].op_rc().unwrap().clone();
            self.seen.insert(rc.pos().get());
            self.append_rc_to_oplist(rc, arena);
        }
    }

    /// `schedule.py` `SchedulerState.delay_emit`.
    pub fn delay_emit(&mut self, node_idx: usize) {
        delay_emit_in(&mut self.graph, &mut self.delayed, node_idx);
        self.mark_emitted(node_idx);
    }

    /// `schedule.py` `SchedulerState.delegate_delay`.
    pub fn delegate_delay(&mut self, node_idx: usize, delayed: &[usize]) {
        delegate_delay_in(&mut self.graph, node_idx, delayed);
    }

    /// `schedule.py` `SchedulerState.mark_emitted`.
    pub fn mark_emitted(&mut self, node_idx: usize) {
        mark_emitted_graph_in(&mut self.graph, &mut self.worklist, node_idx);
        if let Some(op) = self.graph.nodes[node_idx].op_rc() {
            self.renamer.rename_shared(op);
        }
    }

    /// `schedule.py` `SchedulerState.delay`.
    pub fn delay(&self, _node_idx: usize) -> bool {
        false
    }

    /// `schedule.py` `SchedulerState.has_more`.
    pub fn has_more(&self) -> bool {
        !self.worklist.is_empty()
    }

    /// `schedule.py` `SchedulerState.pre_emit`.
    pub fn pre_emit(&mut self, orignode_idx: usize, pack_first: bool, arena: &CompileArena) {
        pre_emit_delayed_in(
            &mut self.graph,
            &mut self.oplist,
            &self.invariant_oplist,
            &mut self.renamer,
            &mut self.seen,
            &mut self.delayed,
            &mut self.next_pos,
            orignode_idx,
            pack_first,
            arena,
        );
    }
}

impl ScheduleDriver for SchedulerState {
    fn graph(&self) -> &DependencyGraph {
        &self.graph
    }

    fn graph_mut(&mut self) -> &mut DependencyGraph {
        &mut self.graph
    }

    fn worklist(&self) -> &[usize] {
        &self.worklist
    }

    fn worklist_mut(&mut self) -> &mut Vec<usize> {
        &mut self.worklist
    }

    fn delay(&self, node_idx: usize) -> bool {
        SchedulerState::delay(self, node_idx)
    }

    fn try_emit_or_delay(
        &mut self,
        node_idx: usize,
        arena: &CompileArena,
    ) -> Result<(), VectorizeError> {
        SchedulerState::try_emit_or_delay(self, node_idx, arena);
        Ok(())
    }
}

/// `schedule.py` `Scheduler`.
#[derive(Default)]
pub struct Scheduler;

impl Scheduler {
    pub fn new() -> Self {
        Scheduler
    }

    /// `schedule.py` `Scheduler.next`.
    pub fn next<S: ScheduleDriver>(&self, state: &mut S) -> Option<usize> {
        let mut visited = 0;
        while !state.worklist().is_empty() {
            if visited == state.worklist().len() {
                return None;
            }
            let node_idx = state.worklist_mut().pop().unwrap();
            if state.graph().nodes[node_idx].emitted {
                continue;
            }
            if !self.delay(node_idx, state) {
                return Some(node_idx);
            }
            state.worklist_mut().insert(0, node_idx);
            visited += 1;
        }
        None
    }

    /// `schedule.py` `Scheduler.try_to_trash_pack`.
    pub fn try_to_trash_pack<S: ScheduleDriver>(&self, state: &mut S) -> bool {
        if state.worklist().is_empty() {
            return false;
        }
        let mut i = 0;
        let mut node_idx = state.worklist()[i];
        i += 1;
        while i < state.worklist().len() && state.graph().nodes[node_idx].pack.is_none() {
            node_idx = state.worklist()[i];
            i += 1;
        }
        let Some(pack_id) = state.graph().nodes[node_idx].pack else {
            return false;
        };
        let pack_members: Vec<usize> = state
            .graph()
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, n)| (n.pack == Some(pack_id)).then_some(idx))
            .collect();
        if pack_members
            .iter()
            .any(|&idx| state.graph().nodes[idx].depends_count() > 0)
        {
            for idx in pack_members {
                state.graph_mut().nodes[idx].pack = None;
                state.graph_mut().nodes[idx].pack_position = -1;
            }
            return true;
        }
        false
    }

    /// `schedule.py` `Scheduler.delay`.
    pub fn delay<S: ScheduleDriver>(&self, node_idx: usize, state: &S) -> bool {
        if state.delay(node_idx) {
            return true;
        }
        state.graph().nodes[node_idx].depends_count() != 0
    }

    /// `schedule.py` `Scheduler.walk_and_emit` returning vectorization errors.
    pub fn walk_and_emit_result<S: ScheduleDriver>(
        &self,
        state: &mut S,
        arena: &CompileArena,
    ) -> Result<(), VectorizeError> {
        while state.has_more() {
            if let Some(node_idx) = self.next(state) {
                state.try_emit_or_delay(node_idx, arena)?;
                continue;
            }
            if !state.has_more() {
                break;
            }
            if self.try_to_trash_pack(state) {
                continue;
            }
            panic!("schedule failed cannot continue. possible reason: cycle");
        }
        for node in &state.graph().nodes {
            debug_assert!(node.emitted);
        }
        Ok(())
    }

    /// `schedule.py` `Scheduler.walk_and_emit`.
    pub fn walk_and_emit(&self, state: &mut SchedulerState, arena: &CompileArena) {
        self.walk_and_emit_result(state, arena)
            .expect("base SchedulerState::try_emit_or_delay is infallible");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizeopt::dependency::{DependencyGraph, IndexVar};
    use majit_ir::operand::Operand;
    use majit_ir::{CompileArena, InputArg, Op, OpCode, OpRc, OpRef, Type, Value};

    fn make_op_rc(opcode: OpCode, args: &[Operand], pos: OpRef, arena: &CompileArena) -> OpRc {
        let op = Op::new(opcode, args);
        op.pos().set(pos);
        let rc = OpRc::new_in(arena, op);
        arena.adopt_op(&rc);
        rc
    }

    #[test]
    fn test_pack_load_variants() {
        let arena = CompileArena::new();
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i0_opnd = Operand::from_bound_inputarg(&i0);
        let f0 = InputArg::from_type_rc(Type::Float, 1);
        let f0_opnd = Operand::from_bound_inputarg(&f0);
        let p0 = InputArg::from_type_rc(Type::Ref, 2);
        let p0_opnd = Operand::from_bound_inputarg(&p0);
        let c1 = arena.mint_const(Value::Int(1));
        let c4 = arena.mint_const(Value::Int(4));
        let empty = Pack {
            scalar_opcode: OpCode::IntAdd,
            vector_opcode: OpCode::VecIntAdd,
            members: vec![],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        let mut state = VecScheduleState::new(100);
        let empty_graph = DependencyGraph::build(&[], &|b| b.const_int());
        assert_eq!(empty.pack_load(16, &empty_graph, &mut state, &[]), -1);

        let add0 = make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(1), &arena);
        let add1 = make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(2), &arena);
        let cast_f2i = make_op_rc(OpCode::CastFloatToInt, &[f0_opnd], OpRef::int_op(3), &arena);
        let cast_f2s = make_op_rc(
            OpCode::CastFloatToSinglefloat,
            &[f0_opnd],
            OpRef::int_op(4),
            &arena,
        );
        let cast_s2f = make_op_rc(
            OpCode::CastSinglefloatToFloat,
            &[cast_f2s.pos().get()].map(|_| Operand::from_bound_op(&cast_f2s)),
            OpRef::float_op(5),
            &arena,
        );
        let signext = make_op_rc(OpCode::IntSignext, &[i0_opnd, c4], OpRef::int_op(6), &arena);
        let guard0 = make_op_rc(OpCode::GuardTrue, &[i0_opnd], OpRef::void_op(7), &arena);
        let store_descr = majit_ir::descr::make_array_descr_full(0, 8, 4, 1, Type::Int);
        let store0 = Op::with_descr(OpCode::SetarrayitemGc, &[p0_opnd, c1, i0_opnd], store_descr);
        store0.pos().set(OpRef::void_op(8));
        let store0 = OpRc::new_in(&arena, store0);
        arena.adopt_op(&store0);

        let ops = vec![
            add0, add1, cast_f2i, cast_f2s, cast_s2f, signext, guard0, store0,
        ];
        let raw_ops: Vec<Op> = ops.iter().map(|rc| (**rc).clone()).collect();
        let graph = DependencyGraph::build(&raw_ops, &|b| b.const_int());
        for op in &ops {
            state.set_op_forwarded_vecinfo(op, &|b| b.const_int());
        }

        let pack_int_1 = Pack {
            scalar_opcode: OpCode::IntAdd,
            vector_opcode: OpCode::VecIntAdd,
            members: vec![0],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        let pack_int_2 = pack_int_1.clone_with_members(vec![0, 1]);
        assert!(pack_int_1.pack_load(16, &graph, &mut state, &ops) < Pack::FULL);
        assert_eq!(
            pack_int_2.pack_load(16, &graph, &mut state, &ops),
            Pack::FULL
        );
        assert!(pack_int_2.pack_load(8, &graph, &mut state, &ops) > Pack::FULL);

        let pack_f2i = Pack {
            scalar_opcode: OpCode::CastFloatToInt,
            vector_opcode: OpCode::VecCastFloatToInt,
            members: vec![2, 2],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        // CastFloatToInt casts down (8 -> 4 on x86, 8 -> 8 on aarch64); input_bytesize = 8 * 2 = 16.
        assert_eq!(pack_f2i.pack_load(16, &graph, &mut state, &ops), Pack::FULL);

        let pack_f2s = Pack {
            scalar_opcode: OpCode::CastFloatToSinglefloat,
            vector_opcode: OpCode::VecCastFloatToSinglefloat,
            members: vec![3, 3],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        assert_eq!(pack_f2s.pack_load(16, &graph, &mut state, &ops), Pack::FULL);

        let pack_s2f = Pack {
            scalar_opcode: OpCode::CastSinglefloatToFloat,
            vector_opcode: OpCode::VecCastSinglefloatToFloat,
            members: vec![4, 4],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        assert_eq!(pack_s2f.pack_load(16, &graph, &mut state, &ops), Pack::FULL);

        let pack_sext = Pack {
            scalar_opcode: OpCode::IntSignext,
            vector_opcode: OpCode::VecIntSignext,
            members: vec![5, 5],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        assert_eq!(
            pack_sext.pack_load(16, &graph, &mut state, &ops),
            Pack::FULL
        );

        let pack_guard = Pack {
            scalar_opcode: OpCode::GuardTrue,
            vector_opcode: OpCode::VecGuardTrue,
            members: vec![6, 6],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        assert_eq!(
            pack_guard.pack_load(16, &graph, &mut state, &ops),
            Pack::FULL
        );

        let pack_store = Pack {
            scalar_opcode: OpCode::SetarrayitemGc,
            vector_opcode: OpCode::VecStore,
            members: vec![7, 7],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        assert_eq!(pack_store.pack_load(16, &graph, &mut state, &ops), -8);
        assert_eq!(
            pack_store
                .clone_with_members(vec![7, 7, 7, 7])
                .pack_load(16, &graph, &mut state, &ops),
            Pack::FULL
        );
    }

    #[test]
    fn test_scheduler_state_drops_dead_pure_and_keeps_live_pure() {
        let arena = CompileArena::new();
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i0_opnd = Operand::from_bound_inputarg(&i0);
        let c1 = arena.mint_const(Value::Int(1));
        let c2 = arena.mint_const(Value::Int(2));
        let c3 = arena.mint_const(Value::Int(3));

        let label = Op::new(OpCode::Label, &[i0_opnd]);
        label.pos().set(OpRef::void_op(0));
        let dead_add = make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(1), &arena);
        let live_add = make_op_rc(OpCode::IntAdd, &[i0_opnd, c2], OpRef::int_op(2), &arena);
        let live_opnd = Operand::from_bound_op(&live_add);
        let cmp = make_op_rc(OpCode::IntLt, &[live_opnd, c3], OpRef::int_op(3), &arena);
        let cmp_opnd = Operand::from_bound_op(&cmp);
        let guard = make_op_rc(OpCode::GuardTrue, &[cmp_opnd], OpRef::void_op(4), &arena);
        let jump = Op::new(OpCode::Jump, &[live_opnd]);
        jump.pos().set(OpRef::void_op(5));

        let mut vloop = VectorLoop::new_rc(label, vec![dead_add, live_add, cmp, guard], jump);
        let raw_ops: Vec<Op> = vloop.operations.iter().map(|rc| (**rc).clone()).collect();
        let graph = DependencyGraph::build(&raw_ops, &|b| b.const_int());
        let mut state = SchedulerState::new(graph, 100);
        state.schedule(&mut vloop, &arena);

        let emitted: Vec<OpRef> = vloop.operations.iter().map(|op| op.pos().get()).collect();
        assert!(!emitted.contains(&OpRef::int_op(1)), "dead pure op dropped");
        assert!(emitted.contains(&OpRef::int_op(2)), "live pure op kept");
        assert!(emitted.contains(&OpRef::int_op(3)), "guard condition kept");
        assert!(emitted.contains(&OpRef::void_op(4)), "guard kept");
    }

    #[test]
    fn test_scheduler_state_reuses_equal_index_var_and_skips_imaginary() {
        let arena = CompileArena::new();
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i0_opnd = Operand::from_bound_inputarg(&i0);
        let c1 = arena.mint_const(Value::Int(1));

        let label = Op::new(OpCode::Label, &[i0_opnd]);
        label.pos().set(OpRef::void_op(0));
        let add1 = make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(1), &arena);
        let add2 = make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(2), &arena);
        let add1_opnd = Operand::from_bound_op(&add1);
        let add2_opnd = Operand::from_bound_op(&add2);
        let guard1 = make_op_rc(OpCode::GuardTrue, &[add1_opnd], OpRef::void_op(3), &arena);
        let guard2 = make_op_rc(OpCode::GuardTrue, &[add2_opnd], OpRef::void_op(4), &arena);
        let jump = Op::new(OpCode::Jump, &[add2_opnd]);
        jump.pos().set(OpRef::void_op(5));

        let mut vloop = VectorLoop::new_rc(label, vec![add1, add2, guard1, guard2], jump);
        let raw_ops: Vec<Op> = vloop.operations.iter().map(|rc| (**rc).clone()).collect();
        let mut graph = DependencyGraph::build(&raw_ops, &|b| b.const_int());
        let imag = graph.add_imaginary_node("early exit");
        graph.edge_to(2, imag, None, false);
        let iv = IndexVar {
            var: i0_opnd.to_opref(),
            var_box: Some(i0_opnd),
            var_const: None,
            coefficient_mul: 1,
            coefficient_div: 1,
            constant: 1,
        };
        graph.index_vars.insert(OpRef::int_op(1), iv.clone());
        graph.index_vars.insert(OpRef::int_op(2), iv);

        let mut state = SchedulerState::new(graph, 100);
        state.schedule(&mut vloop, &arena);

        let emitted_adds: Vec<OpRef> = vloop
            .operations
            .iter()
            .filter(|op| op.opcode == OpCode::IntAdd)
            .map(|op| op.pos().get())
            .collect();
        assert_eq!(
            emitted_adds.len(),
            1,
            "second equal IndexVar must be reused"
        );
        assert_eq!(vloop.jump.arg(0).to_opref(), emitted_adds[0]);
    }

    #[test]
    fn test_scheduler_try_to_trash_pack_breaks_deadlock() {
        let arena = CompileArena::new();
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i0_opnd = Operand::from_bound_inputarg(&i0);
        let c1 = arena.mint_const(Value::Int(1));

        let op0 = make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(1), &arena);
        let op1 = make_op_rc(
            OpCode::IntAdd,
            &[Operand::from_bound_op(&op0), c1],
            OpRef::int_op(2),
            &arena,
        );
        let raw_ops = vec![(*op0).clone(), (*op1).clone()];
        let mut graph = DependencyGraph::build(&raw_ops, &|b| b.const_int());
        graph.nodes[0].pack = Some(0);
        graph.nodes[0].pack_position = 0;
        graph.nodes[1].pack = Some(0);
        graph.nodes[1].pack_position = 1;

        let mut state = SchedulerState::new(graph, 100);
        state.worklist.push(0);
        let scheduler = Scheduler::new();
        assert!(scheduler.try_to_trash_pack(&mut state));
        assert!(state.graph.nodes[0].pack.is_none());
        assert_eq!(state.graph.nodes[0].pack_position, -1);
        assert!(state.graph.nodes[1].pack.is_none());
        assert_eq!(state.graph.nodes[1].pack_position, -1);
    }

    #[test]
    fn test_scheduler_state_emits_shared_delayed_pure_op_once() {
        let arena = CompileArena::new();
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i0_opnd = Operand::from_bound_inputarg(&i0);
        let c0 = arena.mint_const(Value::Int(0));
        let c1 = arena.mint_const(Value::Int(1));

        let label = Op::new(OpCode::Label, &[i0_opnd]);
        label.pos().set(OpRef::void_op(0));
        let vadd = make_op_rc(
            OpCode::VecIntAdd,
            &[i0_opnd, i0_opnd],
            OpRef::int_op(1),
            &arena,
        );
        let vadd_opnd = Operand::from_bound_op(&vadd);
        let unpack0 = make_op_rc(
            OpCode::VecUnpackI,
            &[vadd_opnd, c0, c1],
            OpRef::int_op(2),
            &arena,
        );
        let unpack1 = make_op_rc(
            OpCode::VecUnpackI,
            &[vadd_opnd, c1, c1],
            OpRef::int_op(3),
            &arena,
        );
        let jump = Op::new(
            OpCode::Jump,
            &[
                Operand::from_bound_op(&unpack0),
                Operand::from_bound_op(&unpack1),
            ],
        );
        jump.pos().set(OpRef::void_op(4));

        let mut vloop = VectorLoop::new_rc(label, vec![vadd, unpack0, unpack1], jump);
        let raw_ops: Vec<Op> = vloop.operations.iter().map(|rc| (**rc).clone()).collect();
        let graph = DependencyGraph::build(&raw_ops, &|b| b.const_int());
        let mut state = SchedulerState::new(graph, 100);
        state.schedule(&mut vloop, &arena);

        let vadd_positions: Vec<usize> = vloop
            .operations
            .iter()
            .enumerate()
            .filter_map(|(i, op)| (op.opcode == OpCode::VecIntAdd).then_some(i))
            .collect();
        assert_eq!(
            vadd_positions.len(),
            1,
            "shared delayed VecIntAdd must be emitted once: {:?}",
            vloop
                .operations
                .iter()
                .map(|op| op.opcode)
                .collect::<Vec<_>>()
        );
        let vadd_idx = vadd_positions[0];
        for (i, op) in vloop.operations.iter().enumerate() {
            if op.opcode == OpCode::VecUnpackI {
                assert!(vadd_idx < i, "VecIntAdd must precede VecUnpackI");
            }
        }
    }

    #[test]
    fn test_vector_ext_rejects_unsupported_op() {
        let vext = VectorExt::with_size(16, false);
        let call = Op::new(OpCode::CallI, &[]);
        let jump = Op::new(OpCode::Jump, &[]);
        assert!(vext.get_operation_restriction(&call).is_err());
        assert!(vext.get_operation_restriction(&jump).is_err());
    }

    #[test]
    fn test_pack_split_uses_caller_index_space() {
        let arena = CompileArena::new();
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i0_opnd = Operand::from_bound_inputarg(&i0);
        let c1 = arena.mint_const(Value::Int(1));
        let ops = vec![
            make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(1), &arena),
            make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(2), &arena),
            make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(3), &arena),
            make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(4), &arena),
        ];
        let mut graph = DependencyGraph::build_rc(&ops, &|b| b.const_int());
        let mut state = VecScheduleState::new(100);
        for op in &ops {
            state.set_op_forwarded_vecinfo(op, &|b| b.const_int());
        }
        let mut pack = Pack {
            scalar_opcode: OpCode::IntAdd,
            vector_opcode: OpCode::VecIntAdd,
            members: vec![0, 1, 2, 3],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        let mut newpacks = Vec::new();
        pack.split(7, &mut newpacks, 10, 16, &mut graph, &mut state, &ops)
            .unwrap();
        assert_eq!(pack.members, vec![0, 1]);
        assert_eq!(newpacks.len(), 1);
        assert_eq!(newpacks[0].members, vec![2, 3]);
        assert_eq!(graph.nodes[0].pack, Some(7));
        assert_eq!(graph.nodes[1].pack, Some(7));
        assert_eq!(graph.nodes[2].pack, Some(10));
        assert_eq!(graph.nodes[3].pack, Some(10));
    }

    #[test]
    #[should_panic(expected = "unsupported void op")]
    fn test_pack_load_panics_on_unsupported_void_op() {
        let arena = CompileArena::new();
        let store = make_op_rc(OpCode::SetfieldGc, &[], OpRef::void_op(1), &arena);
        let ops = vec![store];
        let graph = DependencyGraph::build_rc(&ops, &|b| b.const_int());
        let mut state = VecScheduleState::new(100);
        let pack = Pack {
            scalar_opcode: OpCode::SetfieldGc,
            vector_opcode: OpCode::SetfieldGc,
            members: vec![0],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        let _ = pack.pack_load(16, &graph, &mut state, &ops);
    }

    #[test]
    fn test_turn_into_vector_returns_err_for_unsupported_pack() {
        let arena = CompileArena::new();
        let call = make_op_rc(OpCode::CallI, &[], OpRef::int_op(1), &arena);
        let ops = vec![call];
        let mut state = VecScheduleState::new(100);
        let pack = Pack {
            scalar_opcode: OpCode::CallI,
            vector_opcode: OpCode::CallI,
            members: vec![0],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        assert!(turn_into_vector(&mut state, &pack, &ops, &arena).is_err());
    }

    #[derive(Debug)]
    struct TestCustomArrayDescr {
        base: usize,
        item: usize,
        ty: Type,
    }

    impl majit_ir::descr::Descr for TestCustomArrayDescr {
        fn index(&self) -> u32 {
            u32::MAX
        }
        fn as_array_descr(&self) -> Option<&dyn majit_ir::ArrayDescr> {
            Some(self)
        }
    }

    impl majit_ir::ArrayDescr for TestCustomArrayDescr {
        fn base_size(&self) -> usize {
            self.base
        }
        fn item_size(&self) -> usize {
            self.item
        }
        fn type_id(&self) -> u32 {
            0
        }
        fn item_type(&self) -> Type {
            self.ty
        }
    }

    #[test]
    fn test_custom_array_descr_works_across_schedule_paths() {
        let arena = CompileArena::new();
        let arr = InputArg::from_type_rc(Type::Ref, 0);
        let idx = InputArg::from_type_rc(Type::Int, 1);
        let val = InputArg::from_type_rc(Type::Int, 2);
        let arr_opnd = Operand::from_bound_inputarg(&arr);
        let idx_opnd = Operand::from_bound_inputarg(&idx);
        let val_opnd = Operand::from_bound_inputarg(&val);
        let custom_descr = std::sync::Arc::new(TestCustomArrayDescr {
            base: 16,
            item: 8,
            ty: Type::Int,
        });

        let load0 = OpRc::new_in(
            &arena,
            Op::with_descr(
                OpCode::GetarrayitemGcI,
                &[arr_opnd, idx_opnd],
                custom_descr.clone(),
            ),
        );
        load0.pos().set(OpRef::int_op(1));
        let load1 = OpRc::new_in(
            &arena,
            Op::with_descr(
                OpCode::GetarrayitemGcI,
                &[arr_opnd, idx_opnd],
                custom_descr.clone(),
            ),
        );
        load1.pos().set(OpRef::int_op(2));
        let store0 = OpRc::new_in(
            &arena,
            Op::with_descr(
                OpCode::SetarrayitemGc,
                &[arr_opnd, idx_opnd, val_opnd],
                custom_descr.clone(),
            ),
        );
        store0.pos().set(OpRef::void_op(3));
        let store1 = OpRc::new_in(
            &arena,
            Op::with_descr(
                OpCode::SetarrayitemGc,
                &[arr_opnd, idx_opnd, val_opnd],
                custom_descr,
            ),
        );
        store1.pos().set(OpRef::void_op(4));

        let ops = vec![load0, load1, store0, store1];
        let graph = DependencyGraph::build_rc(&ops, &|b| b.const_int());
        let mut state = VecScheduleState::new(100);
        for op in &ops {
            state.set_op_forwarded_vecinfo(op, &|b| b.const_int());
        }

        let vi = state.forwarded_vecinfo(&ops[0]);
        assert_eq!(vi.datatype, 'i');
        assert_eq!(vi.getbytesize(), 8);

        let load_pack = Pack {
            scalar_opcode: OpCode::GetarrayitemGcI,
            vector_opcode: OpCode::VecLoadI,
            members: vec![0, 1],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        let store_pack = Pack {
            scalar_opcode: OpCode::SetarrayitemGc,
            vector_opcode: OpCode::VecStore,
            members: vec![2, 3],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        assert_eq!(
            store_pack.pack_load(16, &graph, &mut state, &ops),
            Pack::FULL
        );
        assert_eq!(
            load_pack
                .opcount_filling_vector_register(16, &graph, &mut state, &ops)
                .unwrap(),
            2
        );
        assert_eq!(
            store_pack
                .opcount_filling_vector_register(16, &graph, &mut state, &ops)
                .unwrap(),
            2
        );
        turn_into_vector(&mut state, &load_pack, &ops, &arena).unwrap();
        let last = state.oplist.last().unwrap();
        assert_eq!(last.opcode, OpCode::VecLoadI);
        assert_eq!(last.num_args(), 4);
        assert_eq!(last.arg(2).const_int(), Some(1));
        assert_eq!(last.arg(3).const_int(), Some(16));
    }

    #[test]
    fn test_check_if_pack_supported_rejects_narrow_typecast() {
        let arena = CompileArena::new();
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i0_opnd = Operand::from_bound_inputarg(&i0);
        let c2 = arena.mint_const(Value::Int(2));
        let sext = make_op_rc(OpCode::IntSignext, &[i0_opnd, c2], OpRef::int_op(1), &arena);
        let ops = vec![sext];
        let mut state = VecScheduleState::new(100);
        state.set_op_forwarded_vecinfo(&ops[0], &|b| b.const_int());
        let pack = Pack {
            scalar_opcode: OpCode::IntSignext,
            vector_opcode: OpCode::VecIntSignext,
            members: vec![0],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        assert!(check_if_pack_supported(&mut state, &pack, &ops).is_err());
    }

    #[test]
    fn test_crop_vector_uses_store_restrict_preserves_signed_and_prevents_narrow_crop() {
        let arena = CompileArena::new();
        let arr = InputArg::from_type_rc(Type::Ref, 0);
        let idx = InputArg::from_type_rc(Type::Int, 1);
        let val = InputArg::from_type_rc(Type::Int, 2);
        let arr_opnd = Operand::from_bound_inputarg(&arr);
        let idx_opnd = Operand::from_bound_inputarg(&idx);
        let val_opnd = Operand::from_bound_inputarg(&val);

        let descr_4 = std::sync::Arc::new(TestCustomArrayDescr {
            base: 16,
            item: 4,
            ty: Type::Int,
        });
        let descr_2 = std::sync::Arc::new(TestCustomArrayDescr {
            base: 16,
            item: 2,
            ty: Type::Int,
        });
        let store4 = OpRc::new_in(
            &arena,
            Op::with_descr(
                OpCode::SetarrayitemGc,
                &[arr_opnd, idx_opnd, val_opnd],
                descr_4,
            ),
        );
        store4.pos().set(OpRef::void_op(1));
        let store2 = OpRc::new_in(
            &arena,
            Op::with_descr(
                OpCode::SetarrayitemGc,
                &[arr_opnd, idx_opnd, val_opnd],
                descr_2,
            ),
        );
        store2.pos().set(OpRef::void_op(2));
        let ops = vec![store4, store2];
        let mut state = VecScheduleState::new(100);
        let unsigned_vec = state.create_vec_op(OpCode::VecI, &[], 'i', 8, false, 2, &arena);
        let unsigned_vec_ref = unsigned_vec.pos().get();
        state.append_to_oplist(unsigned_vec, &arena);

        let vext = VectorExt::with_size(16, false);
        let store_restrict = vext.get_operation_restriction(&ops[0]).unwrap();
        let tr = store_restrict.argument_restrictions()[2].unwrap();
        let pack4 = Pack {
            scalar_opcode: OpCode::SetarrayitemGc,
            vector_opcode: OpCode::VecStore,
            members: vec![0],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        let mut args = vec![arr_opnd.to_opref(), idx_opnd.to_opref(), unsigned_vec_ref];
        crop_vector(
            &mut state,
            &store_restrict,
            &tr,
            &pack4,
            &mut args,
            2,
            &ops,
            &arena,
        )
        .unwrap();
        assert_ne!(args[2], unsigned_vec_ref);
        let signext = state.oplist.last().unwrap().clone();
        assert_eq!(signext.opcode, OpCode::VecIntSignext);
        assert_eq!(signext.arg(1).const_int(), Some(4));
        assert!(
            !state.forwarded_vecinfo(&signext).signed,
            "crop_vector must preserve vecinfo.signed"
        );

        let pack2 = Pack {
            scalar_opcode: OpCode::SetarrayitemGc,
            vector_opcode: OpCode::VecStore,
            members: vec![1],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        let mut args2 = vec![arr_opnd.to_opref(), idx_opnd.to_opref(), unsigned_vec_ref];
        assert!(
            crop_vector(
                &mut state,
                &store_restrict,
                &tr,
                &pack2,
                &mut args2,
                2,
                &ops,
                &arena,
            )
            .is_err()
        );
    }

    #[test]
    fn test_position_values_uses_restrict_max_input_count() {
        let arena = CompileArena::new();
        let f0 = InputArg::from_type_rc(Type::Float, 0);
        let f1 = InputArg::from_type_rc(Type::Float, 1);
        let cast0 = make_op_rc(
            OpCode::CastFloatToInt,
            &[Operand::from_bound_inputarg(&f0)],
            OpRef::int_op(1),
            &arena,
        );
        let cast1 = make_op_rc(
            OpCode::CastFloatToInt,
            &[Operand::from_bound_inputarg(&f1)],
            OpRef::int_op(2),
            &arena,
        );
        let ops = vec![cast0, cast1];
        let mut state = VecScheduleState::new(100);
        let src_vec = state.create_vec_op(OpCode::VecF, &[], 'f', 8, false, 4, &arena);
        let src_ref = src_vec.pos().get();
        state.append_to_oplist(src_vec, &arena);

        let vext = VectorExt::with_size(16, false);
        let oprestrict = vext.get_operation_restriction(&ops[0]).unwrap();
        let restrict = oprestrict.argument_restrictions()[0].unwrap();
        let pack = Pack {
            scalar_opcode: OpCode::CastFloatToInt,
            vector_opcode: OpCode::VecCastFloatToInt,
            members: vec![0, 1],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        let mut args = vec![src_ref];
        position_values(&mut state, &restrict, &pack, &mut args, 0, 2, &ops, &arena);
        let unpack = state.oplist.last().unwrap();
        assert_eq!(unpack.opcode, OpCode::VecUnpackF);
        assert_eq!(unpack.arg(1).const_int(), Some(2));
        assert_eq!(unpack.arg(2).const_int(), Some(2));
    }

    #[test]
    #[should_panic(expected = "unpack_from_vector out of bounds")]
    fn test_unpack_from_vector_panics_out_of_bounds() {
        let arena = CompileArena::new();
        let mut state = VecScheduleState::new(100);
        let vec_op = state.create_vec_op(OpCode::VecI, &[], 'i', 8, true, 2, &arena);
        let vec_ref = vec_op.pos().get();
        state.append_to_oplist(vec_op, &arena);
        let _ = unpack_from_vector(&mut state, vec_ref, 1, 2, &arena);
    }

    #[test]
    fn test_vec_schedule_state_mutates_in_place_and_drops_dead_pure() {
        use crate::optimizeopt::vector::PackSet;

        let arena = CompileArena::new();
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i1 = InputArg::from_type_rc(Type::Int, 1);
        let i0_opnd = Operand::from_bound_inputarg(&i0);
        let i1_opnd = Operand::from_bound_inputarg(&i1);
        let c1 = arena.mint_const(Value::Int(1));

        let label = Op::new(OpCode::Label, &[i0_opnd, i1_opnd]);
        label.pos().set(OpRef::void_op(0));
        let add0 = make_op_rc(OpCode::IntAdd, &[i0_opnd, c1], OpRef::int_op(1), &arena);
        let add1 = make_op_rc(OpCode::IntAdd, &[i1_opnd, c1], OpRef::int_op(2), &arena);
        let dead_pure = make_op_rc(
            OpCode::IntAdd,
            &[i0_opnd, i1_opnd],
            OpRef::int_op(3),
            &arena,
        );
        let add0_opnd = Operand::from_bound_op(&add0);
        let add1_opnd = Operand::from_bound_op(&add1);
        let guard = make_op_rc(OpCode::GuardTrue, &[add0_opnd], OpRef::void_op(4), &arena);
        let jump = Op::new(OpCode::Jump, &[add0_opnd, add1_opnd]);
        jump.pos().set(OpRef::void_op(5));

        let mut vloop = VectorLoop::new_rc(
            label,
            vec![add0.clone(), add1.clone(), dead_pure, guard],
            jump,
        );
        let mut graph = DependencyGraph::build_for_loop(&vloop, &|b| b.const_int());
        assert!(std::ptr::eq(&**graph.nodes[0].op_rc().unwrap(), &*add0));
        assert!(std::ptr::eq(&**graph.nodes[1].op_rc().unwrap(), &*add1));

        let mut packset = PackSet::new();
        let pack = Pack {
            scalar_opcode: OpCode::IntAdd,
            vector_opcode: OpCode::VecIntAdd,
            members: vec![0, 1],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        pack.update_pack_of_nodes(0, &mut graph);
        packset.add_pack(pack);

        let mut state = VecScheduleState::new(100);
        state.costmodel.savings = 10;
        let _graph = state.schedule(graph, packset, &mut vloop, &arena).unwrap();

        assert!(
            vloop
                .operations
                .iter()
                .any(|op| op.opcode == OpCode::VecIntAdd),
            "pack must be vectorized by VecScheduleState::schedule"
        );
        assert!(
            !vloop
                .operations
                .iter()
                .any(|op| op.pos().get() == OpRef::int_op(3)),
            "unused pure op must be delayed and dropped"
        );
    }

    #[test]
    fn test_vec_schedule_state_trashes_deadlocked_pack() {
        use crate::optimizeopt::vector::PackSet;

        let arena = CompileArena::new();
        let arr = InputArg::from_type_rc(Type::Ref, 0);
        let idx = InputArg::from_type_rc(Type::Int, 1);
        let arr_opnd = Operand::from_bound_inputarg(&arr);
        let idx_opnd = Operand::from_bound_inputarg(&idx);
        let descr = majit_ir::make_array_descr(16, 8, Type::Int);

        let label = Op::new(OpCode::Label, &[arr_opnd, idx_opnd]);
        label.pos().set(OpRef::void_op(0));
        let p0 = OpRc::new_in(
            &arena,
            Op::with_descr(OpCode::RawLoadI, &[arr_opnd, idx_opnd], descr.clone()),
        );
        p0.pos().set(OpRef::int_op(1));
        arena.adopt_op(&p0);
        let p0_opnd = Operand::from_bound_op(&p0);
        let mid = make_op_rc(
            OpCode::IntAdd,
            &[p0_opnd, idx_opnd],
            OpRef::int_op(2),
            &arena,
        );
        let mid_opnd = Operand::from_bound_op(&mid);
        let p1 = OpRc::new_in(
            &arena,
            Op::with_descr(OpCode::RawLoadI, &[arr_opnd, mid_opnd], descr),
        );
        p1.pos().set(OpRef::int_op(3));
        arena.adopt_op(&p1);
        let p1_opnd = Operand::from_bound_op(&p1);
        let jump = Op::new(OpCode::Jump, &[arr_opnd, p1_opnd]);
        jump.pos().set(OpRef::void_op(4));

        let mut vloop = VectorLoop::new_rc(label, vec![p0, mid, p1], jump);
        let mut graph = DependencyGraph::build_for_loop(&vloop, &|b| b.const_int());

        let mut packset = PackSet::new();
        let pack = Pack {
            scalar_opcode: OpCode::RawLoadI,
            vector_opcode: OpCode::VecLoadI,
            members: vec![0, 2],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        pack.update_pack_of_nodes(0, &mut graph);
        packset.add_pack(pack);

        let mut state = VecScheduleState::new(100);
        let _graph = state.schedule(graph, packset, &mut vloop, &arena).unwrap();

        let opcodes: Vec<OpCode> = vloop.operations.iter().map(|op| op.opcode).collect();
        assert_eq!(
            opcodes,
            vec![OpCode::RawLoadI, OpCode::IntAdd, OpCode::RawLoadI],
            "deadlocked pack must be trashed and emitted as scalars in topological order"
        );
    }

    #[test]
    fn test_vec_schedule_state_emits_accumulating_pack() {
        use crate::optimizeopt::vector::PackSet;

        let arena = CompileArena::new();
        let acc = InputArg::from_type_rc(Type::Int, 0);
        let x0 = InputArg::from_type_rc(Type::Int, 1);
        let x1 = InputArg::from_type_rc(Type::Int, 2);
        let acc_opnd = Operand::from_bound_inputarg(&acc);
        let x0_opnd = Operand::from_bound_inputarg(&x0);
        let x1_opnd = Operand::from_bound_inputarg(&x1);

        let label = Op::new(OpCode::Label, &[acc_opnd, x0_opnd, x1_opnd]);
        label.pos().set(OpRef::void_op(0));
        let add0 = make_op_rc(
            OpCode::IntAdd,
            &[acc_opnd, x0_opnd],
            OpRef::int_op(1),
            &arena,
        );
        let add0_opnd = Operand::from_bound_op(&add0);
        let add1 = make_op_rc(
            OpCode::IntAdd,
            &[add0_opnd, x1_opnd],
            OpRef::int_op(2),
            &arena,
        );
        let add1_opnd = Operand::from_bound_op(&add1);
        let jump = Op::new(OpCode::Jump, &[add1_opnd, x0_opnd, x1_opnd]);
        jump.pos().set(OpRef::void_op(3));

        let mut vloop = VectorLoop::new_rc(label, vec![add0, add1], jump);
        let mut graph = DependencyGraph::build_for_loop(&vloop, &|b| b.const_int());

        let mut packset = PackSet::new();
        let pack = Pack {
            scalar_opcode: OpCode::IntAdd,
            vector_opcode: OpCode::VecIntAdd,
            members: vec![0, 1],
            is_accumulating: true,
            position: 0,
            operator: Some('+'),
        };
        pack.update_pack_of_nodes(0, &mut graph);
        packset.add_pack(pack);

        let mut state = VecScheduleState::new(100);
        state.costmodel.savings = 10;
        let _graph = state.schedule(graph, packset, &mut vloop, &arena).unwrap();

        assert!(
            vloop
                .operations
                .iter()
                .any(|op| op.opcode == OpCode::VecIntAdd),
            "accumulating pack must be unblocked and emitted as VecIntAdd"
        );
    }

    #[test]
    fn test_new_with_backend_honors_load_supported_factors() {
        let arena = CompileArena::new();
        let arr = InputArg::from_type_rc(Type::Ref, 0);
        let idx = InputArg::from_type_rc(Type::Int, 1);
        let arr_opnd = Operand::from_bound_inputarg(&arr);
        let idx_opnd = Operand::from_bound_inputarg(&idx);
        let descr = majit_ir::make_array_descr(16, 8, Type::Int);

        let load0 = OpRc::new_in(
            &arena,
            Op::with_descr(
                OpCode::GetarrayitemGcI,
                &[arr_opnd, idx_opnd],
                descr.clone(),
            ),
        );
        load0.pos().set(OpRef::int_op(1));
        let load1 = OpRc::new_in(
            &arena,
            Op::with_descr(OpCode::GetarrayitemGcI, &[arr_opnd, idx_opnd], descr),
        );
        load1.pos().set(OpRef::int_op(2));
        let ops = vec![load0, load1];
        let pack = Pack {
            scalar_opcode: OpCode::GetarrayitemGcI,
            vector_opcode: OpCode::VecLoadI,
            members: vec![0, 1],
            is_accumulating: false,
            position: -1,
            operator: None,
        };

        let mut st_supported =
            VecScheduleState::new_with_backend(100, VectorExt::with_size(16, false), &[1, 2, 4, 8]);
        turn_into_vector(&mut st_supported, &pack, &ops, &arena).unwrap();
        assert!(
            !st_supported
                .oplist
                .iter()
                .any(|op| op.opcode == OpCode::IntLshift),
            "supported factor 8 must pass through without IntLshift"
        );
        let load_supported = st_supported
            .oplist
            .iter()
            .find(|op| op.opcode == OpCode::VecLoadI)
            .unwrap();
        assert_eq!(load_supported.arg(2).const_int(), Some(8));

        let mut st_unsupported =
            VecScheduleState::new_with_backend(100, VectorExt::with_size(16, false), &[1]);
        turn_into_vector(&mut st_unsupported, &pack, &ops, &arena).unwrap();
        assert!(
            st_unsupported
                .oplist
                .iter()
                .any(|op| op.opcode == OpCode::IntLshift),
            "unsupported factor 8 must emit IntLshift pre-scale"
        );
        let load_unsupported = st_unsupported
            .oplist
            .iter()
            .find(|op| op.opcode == OpCode::VecLoadI)
            .unwrap();
        assert_eq!(load_unsupported.arg(2).const_int(), Some(1));
    }

    #[test]
    fn test_prepare_fail_arguments_unpacks_already_vector_failarg() {
        let arena = CompileArena::new();
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i0_opnd = Operand::from_bound_inputarg(&i0);

        let mut state = VecScheduleState::new(100);
        let vec_add = state.create_vec_op(
            OpCode::VecIntAdd,
            &[i0_opnd.to_opref(), i0_opnd.to_opref()],
            'i',
            8,
            true,
            2,
            &arena,
        );
        let vec_ref = vec_add.pos().get();
        let vec_rc = OpRc::new_in(&arena, vec_add);
        arena.adopt_op(&vec_rc);
        state.oplist.push(vec_rc.clone());
        let vec_opnd = Operand::from_bound_op(&vec_rc);

        let guard_rc = OpRc::new_in(&arena, Op::new(OpCode::GuardTrue, &[i0_opnd]));
        guard_rc.pos().set(OpRef::void_op(1));
        guard_rc.setfailargs([vec_opnd].into_iter().collect());
        let ops = vec![guard_rc];
        let pack = Pack {
            scalar_opcode: OpCode::GuardTrue,
            vector_opcode: OpCode::VecGuardTrue,
            members: vec![0],
            is_accumulating: false,
            position: -1,
            operator: None,
        };
        let mut vecop = Op::new(OpCode::VecGuardTrue, &[i0_opnd]);
        assert!(state.getvector_of_box(vec_ref).is_none());

        prepare_fail_arguments(&mut state, &pack, &ops, &mut vecop, &arena);

        assert!(
            state.oplist.iter().any(|op| op.opcode == OpCode::VecUnpackI
                && op.arg(0).to_opref() == vec_ref
                && op.arg(1).const_int() == Some(0)
                && op.arg(2).const_int() == Some(1)),
            "already-vector guard failarg with no box_to_vbox entry must be unpacked"
        );
        let failargs = vecop.guard_fail_args().expect("vecop failargs");
        assert_eq!(failargs.len(), 1);
        assert_ne!(
            failargs[0].to_opref(),
            vec_ref,
            "guard failarg must reference the unpacked scalar, not the vector box"
        );
    }

    #[test]
    fn test_vec_schedule_state_inputargs_uses_original_loop_inputargs() {
        let arena = CompileArena::new();
        let orig0 = InputArg::from_type_rc(Type::Int, 0);
        let orig1 = InputArg::from_type_rc(Type::Int, 1);
        let renamed0 = InputArg::from_type_rc(Type::Int, 10);
        let renamed1 = InputArg::from_type_rc(Type::Int, 11);

        let orig_label = Op::new(
            OpCode::Label,
            &[
                Operand::from_bound_inputarg(&orig0),
                Operand::from_bound_inputarg(&orig1),
            ],
        );
        orig_label.pos().set(OpRef::void_op(0));
        let jump = Op::new(
            OpCode::Jump,
            &[
                Operand::from_bound_inputarg(&renamed0),
                Operand::from_bound_inputarg(&renamed1),
            ],
        );
        jump.pos().set(OpRef::void_op(1));

        let mut vloop = VectorLoop::new_rc(orig_label, vec![], jump);
        // Simulate alignment unrolling replacing `label` while keeping `inputargs`.
        vloop.label = Op::new(
            OpCode::Label,
            &[
                Operand::from_bound_inputarg(&renamed0),
                Operand::from_bound_inputarg(&renamed1),
            ],
        );
        vloop.label.pos().set(OpRef::void_op(2));

        let graph = DependencyGraph::build_for_loop(&vloop, &|b| b.const_int());
        let mut state = VecScheduleState::new(100);
        let mut runner = VecScheduleRunner {
            state: &mut state,
            graph,
            packset: super::super::vector::PackSet::new(),
            graph_ops: vec![],
            worklist: vec![],
            seen: IndexSet::new(),
            delayed: vec![],
        };
        runner.prepare(&vloop, &arena).unwrap();

        assert!(
            runner
                .state
                .inputargs
                .contains_key(&OpRef::input_arg_int(0))
        );
        assert!(
            runner
                .state
                .inputargs
                .contains_key(&OpRef::input_arg_int(1))
        );
        assert!(
            !runner
                .state
                .inputargs
                .contains_key(&OpRef::input_arg_int(10))
        );
        assert!(
            !runner
                .state
                .inputargs
                .contains_key(&OpRef::input_arg_int(11))
        );
        assert!(runner.seen.contains(&OpRef::input_arg_int(10)));
        assert!(runner.seen.contains(&OpRef::input_arg_int(11)));
        assert!(!runner.seen.contains(&OpRef::input_arg_int(0)));
        assert!(!runner.seen.contains(&OpRef::input_arg_int(1)));
    }
}
