/// IR → wasm bytecode compilation.
///
/// Generates a wasm module from majit IR ops using `wasm-encoder`.
/// Generated function signature: `(param $frame_ptr i32) (result i32)`
///
/// Frame layout in shared linear memory (items base = `jf_frame`):
///   offset 0:       dispatch key (i64). The exit descr lives in `jf_descr`.
///   offset 8:       slot[0] (i64)
///   offset 16:      slot[1] (i64)
///   ...
///
/// The residual-call trampoline scratch is stored separately at the static
/// base returned by `jit_call_area_addr`.
use indexmap::IndexMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::rc::Rc;
use std::sync::Arc;

use majit_backend::BackendError;
use majit_gc::header::{GcHeader, TYPE_ID_MASK};
use majit_ir::operand::Operand;
use majit_ir::{CompileArena, InputArg, InputArgRc, Op, OpCode, OpRc, OpRef, Type};
use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, EntityType, ExportKind, ExportSection, Function,
    FunctionSection, GlobalSection, GlobalType, ImportSection, InstructionSink, MemArg, MemoryType,
    Module, RefType, TableType, TypeSection, ValType,
};

/// Interns wasm function types on first use so the type section contains only
/// signatures a function declaration, import, `call_indirect` /
/// `return_call_indirect`, or block type references. wasmtime compiles one
/// `wasm_to_array` trampoline per unique type, used or not; unused unique
/// entries are the cost this builder removes. Duplicate used signatures share
/// one index.
struct TypeInterner {
    entries: std::cell::RefCell<indexmap::IndexMap<(Vec<ValType>, Vec<ValType>), u32>>,
}

impl TypeInterner {
    fn new() -> Self {
        Self {
            entries: std::cell::RefCell::new(indexmap::IndexMap::new()),
        }
    }

    fn intern(&self, params: Vec<ValType>, results: Vec<ValType>) -> u32 {
        let key = (params, results);
        let mut entries = self.entries.borrow_mut();
        if let Some(&idx) = entries.get(&key) {
            return idx;
        }
        let idx = entries.len() as u32;
        entries.insert(key, idx);
        idx
    }

    /// `(i64×n) -> i64` residual / CA / realloc / write-barrier family.
    fn i64_arity(&self, n: usize) -> u32 {
        self.intern(vec![ValType::I64; n], vec![ValType::I64])
    }

    /// `(i64×n) -> ()` true-void residual family.
    fn true_void_arity(&self, n: usize) -> u32 {
        self.intern(vec![ValType::I64; n], vec![])
    }

    /// `(i32) -> i32` loop / host / frame-entry dispatch.
    fn loop_entry(&self) -> u32 {
        self.frame_params(0)
    }

    /// `(i32, i64×arity) -> i32` parameter entry, JUMP-wide, or param-dispatch.
    fn frame_params(&self, arity: usize) -> u32 {
        self.intern(
            std::iter::once(ValType::I32)
                .chain(std::iter::repeat_n(ValType::I64, arity))
                .collect(),
            vec![ValType::I32],
        )
    }

    fn jit_call(&self) -> u32 {
        self.intern(vec![ValType::I32, ValType::I32], vec![])
    }

    fn spill_helper(&self, arity: usize) -> u32 {
        self.intern(
            std::iter::once(ValType::I32)
                .chain(std::iter::repeat_n(ValType::I64, arity))
                .collect(),
            vec![],
        )
    }

    fn frame_wb(&self) -> u32 {
        self.intern(vec![ValType::I32], vec![])
    }

    fn guard_exit(&self) -> u32 {
        self.intern(vec![ValType::I32, ValType::I32, ValType::I64], vec![])
    }

    fn typed(&self, params: Vec<ValType>, result: Option<ValType>) -> u32 {
        self.intern(params, result.into_iter().collect())
    }

    fn section(&self) -> TypeSection {
        let mut types = TypeSection::new();
        for (params, results) in self.entries.borrow().keys() {
            types.ty().function(params.clone(), results.clone());
        }
        types
    }
}

/// Insert GETARRAYITEM loads for LABEL args that have no producer.
///
/// `patch_new_loop_to_load_virtualizable_fields` rewrites root inputarg
/// slots only. A body LABEL still carries virtualstate boxes for
/// `locals_cells_stack_w` items the peel never wrote. Native regalloc
/// binds those boxes to the same location the heap load would use; wasm
/// locals start at zero, so a later deopt writes a null local back as
/// bytecode state. Clone an existing array load in this trace — same
/// descr, same array pointer — and store into the missing LABEL id.
pub fn materialize_unbound_label_args(
    inputargs: &[InputArgRc],
    ops: &mut Vec<Op>,
    arena: &CompileArena,
) {
    let produced: std::collections::HashSet<u32> = ops
        .iter()
        .filter_map(result_value_raw)
        .chain(inputargs.iter().map(|ia| ia.index))
        .collect();
    let Some(label) = ops.iter().find(|op| op.opcode == OpCode::Label) else {
        return;
    };
    let label_args: Vec<OpRef> = label.getarglist().iter().map(|a| a.to_opref()).collect();
    let mut missing: Vec<(usize, u32)> = Vec::new();
    for (i, opref) in label_args.iter().enumerate() {
        // Peeled live-ins are InputArg* block parameters, not residual
        // virtualizable slots. Do not replace them with a heap load.
        if opref.is_none() || opref.is_constant() || opref.is_input_arg() {
            continue;
        }
        let raw = opref.raw();
        if !produced.contains(&raw) {
            missing.push((i, raw));
        }
    }
    if missing.is_empty() {
        return;
    }
    // Only a GETARRAYITEM whose result is already a LABEL arg is the
    // frame-locals array. A list/tuple items load in the same trace is the
    // wrong array; cloning it writes a foreign object into a vable slot.
    let mut template: Option<(Op, i64, usize)> = None;
    for (i, opref) in label_args.iter().enumerate() {
        if opref.is_none() || opref.is_constant() {
            continue;
        }
        let raw = opref.raw();
        let Some(op) = ops.iter().find(|op| {
            matches!(
                op.opcode,
                OpCode::GetarrayitemGcR | OpCode::GetarrayitemGcI | OpCode::GetarrayitemGcF
            ) && op.pos().get() != OpRef::NONE
                && !op.pos().get().is_constant()
                && op.pos().get().raw() == raw
        }) else {
            continue;
        };
        if op.num_args() < 2 {
            continue;
        }
        let Some(index) = op.arg(1).to_opref().inline_const_bits() else {
            continue;
        };
        template = Some((op.clone(), index, i));
        break;
    }
    let Some((template, template_index, template_label_i)) = template else {
        return;
    };
    let insert_at = ops
        .iter()
        .position(|op| op.opcode == OpCode::Label)
        .unwrap_or(0);
    let mut loads = Vec::new();
    for (label_i, raw) in missing {
        let array_index = template_index + (label_i as i64 - template_label_i as i64);
        if array_index < 0 {
            continue;
        }
        let load = template.clone();
        load.setarg(
            1,
            majit_ir::operand::Operand::const_from_value_in(
                majit_ir::Value::Int(array_index),
                arena,
            ),
        );
        let result_ty = match template.opcode {
            OpCode::GetarrayitemGcI => Type::Int,
            OpCode::GetarrayitemGcF => Type::Float,
            _ => Type::Ref,
        };
        load.pos().set(OpRef::op_typed(raw, result_ty));
        loads.push(load);
    }
    if !loads.is_empty() {
        ops.splice(insert_at..insert_at, loads);
    }
}

/// Frame slot byte offset: slot[i] is at frame_ptr + 8 + i * 8.
pub const FRAME_SLOT_BASE: u64 = 8;
pub(crate) const SLOT_SIZE: u64 = 8;

/// Where `force` reads one fail argument of a GUARD_NOT_FORCED(_2), the way
/// `store_info_on_descr` leaves one position per fail argument in `rd_locs`.
/// The locations are fixed when the module is built, so the trace writes only
/// the words that live nowhere else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForceLoc {
    /// Reads 0: a logical hole, a null constant, or the result of the call the
    /// guard brackets, which is not defined while a force can run.
    Zero,
    /// Byte offset of a force word `emit_force_arm` writes.
    Word(u32),
    /// Byte offset of the Ref's home. The home is in the frame's gcmap, so a
    /// collection the bracketed call performs forwards it; the force words are
    /// not traced.
    Home(u32),
    /// Address of a non-null `ConstPtr`'s GC-table slot, which the collector
    /// forwards. The guard descr of an armed frame keeps the
    /// CompiledLoopToken, and with it the table.
    GcTable(u32),
}

/// Scratch i64 locals reserved past the value locals for `emit_umulhi`
/// (al, ah, bl, bh, mid1).
const UMULHI_SCRATCH: u32 = 5;

/// Compile-time ConstPtr identities of the `GcTable`s this emit owns, in
/// slot order under each table's `base_addr`.
///
/// `GcTable::compile_key` is the address `store_info_on_descr` leaves in the
/// assembler's constant-pointer table. A later collection forwards the slot;
/// the key does not change. Lookup is the emitting region's base, so two
/// tables that reuse one nursery address do not share a slot.
struct ConstPtrTables {
    entries: Vec<(u32, Vec<usize>)>,
}

impl ConstPtrTables {
    fn push(&mut self, base: u32, keys: &[usize]) {
        if keys.is_empty() || self.entries.iter().any(|(b, _)| *b == base) {
            return;
        }
        self.entries.push((base, keys.to_vec()));
    }

    fn slot(&self, base: u32, compile_key: usize) -> Option<(u32, u32)> {
        let keys = self.entries.iter().find(|(b, _)| *b == base)?.1.as_slice();
        let index = keys.iter().position(|&key| key == compile_key)? as u32;
        Some((base, index))
    }
}

/// Value boxes occupy wasm locals, numbered by opencoder `_index`
/// (`InputArg*` / `IntOp` / `FloatOp` / `RefOp`). Void ops are
/// `VoidOp(_count)` (`opencoder.py` `_op_end`); that payload shares the
/// integer space with a later value box, so it must not index a local.
fn value_box_raw(r: OpRef) -> Option<u32> {
    if r.is_none() || r.is_constant() || r.is_temp_var() {
        return None;
    }
    if r.ty() == Some(Type::Void) {
        return None;
    }
    Some(r.raw())
}

fn result_value_raw(op: &Op) -> Option<u32> {
    if op.result_type() == Type::Void {
        None
    } else {
        value_box_raw(op.pos().get())
    }
}

fn widen_value_id(r: OpRef, end: &mut u32) {
    if let Some(id) = value_box_raw(r) {
        *end = (*end).max(id + 1);
    }
}

/// Dense wasm-local assignment for the sparse value-id namespace.
struct ValueLocals {
    by_id: Vec<Option<u32>>,
    types: Vec<ValType>,
    /// First non-parameter local.  Ordinary traces have one frame-pointer
    /// parameter; parameter-entry bridges have that plus their fail values.
    first_local: u32,
}

impl ValueLocals {
    fn mark(
        by_id: &mut [Option<u32>],
        id_types: &mut [ValType],
        has_authoritative_type: &mut [bool],
        id: u32,
        ty: ValType,
        authoritative: bool,
    ) {
        let i = id as usize;
        assert!(i < by_id.len(), "value id {id} exceeds pre-pass bounds");
        by_id[i] = Some(0);
        // InputArg::tp and Op::result_type describe the defining value.  An
        // operand may be visited before its producer, so its embedded tag
        // only supplies a type while no definition has claimed this id.
        if authoritative || !has_authoritative_type[i] {
            id_types[i] = ty;
        }
        has_authoritative_type[i] |= authoritative;
    }

    fn collect(inputargs: &[InputArgRc], ops: &[Op], num_vars: u32, first_local: u32) -> Self {
        let mut by_id = vec![None; num_vars as usize];
        let mut id_types = vec![ValType::I64; num_vars as usize];
        let mut has_authoritative_type = vec![false; num_vars as usize];

        for ia in inputargs {
            Self::mark(
                &mut by_id,
                &mut id_types,
                &mut has_authoritative_type,
                ia.index,
                if ia.tp.get() == Type::Float {
                    ValType::F64
                } else {
                    ValType::I64
                },
                true,
            );
        }
        for op in ops {
            if let Some(id) = result_value_raw(op) {
                Self::mark(
                    &mut by_id,
                    &mut id_types,
                    &mut has_authoritative_type,
                    id,
                    if op.result_type() == Type::Float {
                        ValType::F64
                    } else {
                        ValType::I64
                    },
                    true,
                );
            }
            for arg in op.getarglist() {
                let arg = arg.to_opref();
                if let Some(id) = value_box_raw(arg) {
                    Self::mark(
                        &mut by_id,
                        &mut id_types,
                        &mut has_authoritative_type,
                        id,
                        if arg.ty() == Some(Type::Float) {
                            ValType::F64
                        } else {
                            ValType::I64
                        },
                        false,
                    );
                }
            }
            if let Some(failargs) = op.getfailargs() {
                for arg in failargs {
                    let arg = arg.to_opref();
                    if let Some(id) = value_box_raw(arg) {
                        Self::mark(
                            &mut by_id,
                            &mut id_types,
                            &mut has_authoritative_type,
                            id,
                            if arg.ty() == Some(Type::Float) {
                                ValType::F64
                            } else {
                                ValType::I64
                            },
                            false,
                        );
                    }
                }
            }
        }

        // RPython's SAME_AS is a location remap, not a move. Preserve that
        // identity at the wasm-local boundary: an SSA alias can share
        // its source local for its whole lifetime. Ref homes remain value-id
        // based below, so an aliased Ref that needs a distinct force/resume
        // home is written from this shared local at the next collecting
        // site's `emit_store_site_homes`.
        // LABEL args are mutable phi locations in this backend: terminal JUMP
        // rebinds them on every iteration. Never coalesce either side with a
        // label local, because two equal values at SAME_AS can diverge after
        // the back-edge assignment.
        let mut label_value_ids = vec![false; num_vars as usize];
        for id in ops
            .iter()
            .filter(|op| op.opcode == OpCode::Label)
            .flat_map(|op| op.getarglist().into_iter().map(|arg| arg.to_opref()))
            .filter_map(value_box_raw)
        {
            label_value_ids[id as usize] = true;
        }
        let mut alias_source = vec![None; num_vars as usize];
        for op in ops {
            if !matches!(
                op.opcode,
                OpCode::SameAsI | OpCode::SameAsR | OpCode::SameAsF
            ) {
                continue;
            }
            let result = op.pos().get();
            let source = op.arg(0).to_opref();
            let Some(result_id) = value_box_raw(result) else {
                continue;
            };
            let Some(source_id) = value_box_raw(source) else {
                continue;
            };
            if label_value_ids[result_id as usize] || label_value_ids[source_id as usize] {
                continue;
            }
            let dst = result_id as usize;
            let src = source_id as usize;
            if dst < alias_source.len()
                && src < by_id.len()
                && by_id[src].is_some()
                && id_types[dst] == id_types[src]
            {
                alias_source[dst] = Some(src);
            }
        }
        // Loop-closing defs that do not interfere with their LABEL slot
        // share that slot's local (x86 colors the same way). SAME_AS
        // above refuses LABEL ids; this edge is the one JUMP rewrite.
        for (jid, lid) in jump_phi_coalesce_pairs(ops) {
            let dst = jid as usize;
            let src = lid as usize;
            if dst < alias_source.len()
                && src < by_id.len()
                && by_id[src].is_some()
                && by_id[dst].is_some()
                && alias_source[dst].is_none()
                && id_types[dst] == id_types[src]
            {
                alias_source[dst] = Some(src);
            }
        }

        // One wasm local per SSA root. A loop-carried Int whose last body
        // read is before a later def must still occupy that local on the
        // backedge. x86 `consider_label` force_spill parks it in a frame
        // slot (`is_last_real_use_before`) so the register can be reused;
        // wasm Ints have no such slot.
        let mut types = Vec::new();
        let mut root_locals = vec![None; num_vars as usize];
        for id in 0..by_id.len() {
            if by_id[id].is_none() {
                continue;
            }
            let mut root = id;
            let mut remaining = alias_source.len();
            while let Some(source) = alias_source[root] {
                // SAME_AS edges are SSA-backward and therefore acyclic.  Keep
                // the bound nevertheless so malformed IR fails closed into a
                // distinct local instead of looping in backend compilation.
                if remaining == 0 || source >= alias_source.len() {
                    root = id;
                    break;
                }
                root = source;
                remaining -= 1;
            }
            let local = if let Some(local) = root_locals[root] {
                local
            } else {
                let local = types.len() as u32 + first_local;
                root_locals[root] = Some(local);
                types.push(id_types[root]);
                local
            };
            by_id[id] = Some(local);
        }
        Self {
            by_id,
            types,
            first_local,
        }
    }

    fn local(&self, id: u32) -> u32 {
        self.mapped_local(id)
            .unwrap_or_else(|| panic!("wasm value local is unmapped for id {id}"))
    }

    fn mapped_local(&self, id: u32) -> Option<u32> {
        self.by_id.get(id as usize).copied().flatten()
    }

    fn ty(&self, id: u32) -> ValType {
        self.types[(self.local(id) - self.first_local) as usize]
    }

    fn count(&self) -> u32 {
        self.types.len() as u32
    }

    fn types(&self) -> &[ValType] {
        &self.types
    }

    /// Local index immediately after the dense value-local range.
    fn end_local(&self) -> u32 {
        self.first_local + self.count()
    }

    /// Last dense value-local index, used as the base before scratch locals.
    fn last_local(&self) -> u32 {
        self.end_local() - 1
    }
}

/// Call area layout in the historical fixed frame geometry.
///
/// These offsets are the host trampoline's ABI, not a private detail: a caller
/// writes the callee's function-table index, the argument count and the
/// arguments into this block, invokes the import, and reads the callee's
/// result back from it. Whoever satisfies that import reads the same block
/// from the other side, so both ends name these constants instead of each
/// restating the numbers.
pub const CALL_RESULT_OFS: u64 = 2000;
pub const CALL_FUNC_OFS: u64 = 2008;
pub const CALL_NARGS_OFS: u64 = 2016;
pub const CALL_ARGS_OFS: u64 = 2024;
/// `CallDescr.result_size` for the residual, in bytes. Zero is void.
pub const CALL_RESULT_SIZE_OFS: u64 = CALL_ARGS_OFS + (MAX_CALL_ARGS as u64) * SLOT_SIZE;
/// Host-allocated sret slot. Size is the descr `result_size`, capped by
/// [`MAX_SRET_BYTES`].
pub const CALL_SRET_OFS: u64 = CALL_RESULT_SIZE_OFS + SLOT_SIZE;

/// Arguments the module-static residual-call scratch has room for. A residual
/// call with more arguments than this has nowhere to put them, so a caller
/// checks its arity against this bound rather than writing past the scratch.
pub const MAX_CALL_ARGS: usize = 16;

/// One-word sret blob. A descr whose `result_size` exceeds a word is an
/// aggregate `bh_call_*` cannot describe.
pub const MAX_SRET_BYTES: usize = 8;

const STATIC_CALL_RESULT_OFS: u64 = 0;
const STATIC_CALL_FUNC_OFS: u64 = SLOT_SIZE;
const STATIC_CALL_NARGS_OFS: u64 = 2 * SLOT_SIZE;
const STATIC_CALL_ARGS_OFS: u64 = 3 * SLOT_SIZE;
const STATIC_CALL_RESULT_SIZE_OFS: u64 = STATIC_CALL_ARGS_OFS + (MAX_CALL_ARGS as u64) * SLOT_SIZE;

/// Byte size of the historical in-object call area (`FrameGeometry::fixed`,
/// host residual scratch). Compact frames do not include this region.
///
/// Derived from where the arguments start and how many fit, so raising
/// [`MAX_CALL_ARGS`] cannot leave the scratch one argument short of the area
/// it is sized to hold.
pub const MIN_FRAME_BYTES: usize = CALL_SRET_OFS as usize + MAX_SRET_BYTES;

/// Per-token layout of a wasm execution frame. Residual calls use the
/// module-static scratch at [`crate::jit_call_area_addr`]; the historical
/// trampoline offsets stay on the struct for [`Self::fixed`]. Host entry and
/// CALL_ASSEMBLER allocate `frame_bytes` (`jfi_frame_depth`), the depth
/// `assembler.py` `assemble_loop` publishes through `update_frame_depth`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameGeometry {
    /// Number of value slots before the dispatch key (including frame[0]).
    pub value_slots: usize,
    /// Force slots this geometry can address, prefix plus tail. Compact
    /// geometries set this to the trace's GUARD_NOT_FORCED(_2) live fail-arg
    /// count; [`Self::extend`] grows it when a later bridge writes more.
    pub force_slots: usize,
    /// Byte offset of the call trampoline result word.
    pub call_result_ofs: u64,
    pub call_func_ofs: u64,
    pub call_nargs_ofs: u64,
    pub call_args_ofs: u64,
    /// Byte offset of the resume-at-LABEL key.
    pub dispatch_key_ofs: u64,
    /// Byte offset of Ref-home zero.
    pub home_slot_base: u64,
    /// Number of Ref-home slots the layout reserves.
    pub home_slots: usize,
    /// Number of slots at the END of the Ref-home prefix reserved for
    /// resume-at-LABEL live-ins. Ordinary per-trace Ref homes grow upward
    /// from `home_slot_base`; these captures sit past the frozen ordinary-home
    /// boundary so a chained bridge's own home map may reuse the low slots
    /// without overwriting them. Extra ordinary homes from `extend` go to
    /// the tail. The published `jf_gcmap` marks the used ordinary homes plus
    /// these captures.
    pub label_ref_slots: usize,
    /// Start of the GUARD_NOT_FORCED(_2) failarg spill area. Compact
    /// geometries reserve [`Self::prefix_force_slots`] i64 words here
    /// (zero when the trace has no force guard). Extra force args from
    /// `extend` sit in the tail. Residual calls use the module-static
    /// scratch (`jit_call_area_addr`), not this object.
    pub force_slot_base: u64,
    /// Bytes through the end of the prefix force region. Equals
    /// [`Self::frame_bytes`] on a compact geometry (no in-object call area).
    /// An extend tail sits past this prefix; `jfi_frame_depth` covers it.
    pub ca_frame_bytes: u32,
    /// Full bytes in the frame layout. Host entry, CALL_ASSEMBLER, and
    /// chained bridges allocate this many item bytes (`ca_frame_depth` /
    /// `jfi_frame_depth`). An extended geometry keeps the source bytes through
    /// [`Self::tail_base`] and stores the grown total here.
    pub frame_bytes: u32,
    /// Value slots addressed at [`FRAME_SLOT_BASE`]. Equals [`Self::value_slots`]
    /// until [`Self::extend`] appends the overflow past [`Self::tail_base`].
    pub prefix_value_slots: usize,
    /// Force slots addressed at [`Self::force_slot_base`]. Equals the compact
    /// `force_slots` argument until [`Self::extend`] appends overflow past
    /// [`Self::tail_base`].
    pub prefix_force_slots: usize,
    /// Ordinary Ref homes addressed at [`Self::home_slot_base`]. Label captures
    /// stay at the end of this prefix; extra ordinary homes go to the tail.
    pub prefix_ordinary_homes: usize,
    /// Ordinary Ref homes past [`Self::prefix_ordinary_homes`], one per tail row.
    pub extra_ordinary_homes: usize,
    /// Byte offset of tail row 0. Zero when the geometry is not extended.
    /// A later [`Self::extend`] keeps this base: row `j` stays three words
    /// `[value_j, force_j, home_j]`.
    pub tail_base: u64,
}

impl FrameGeometry {
    /// result, function, nargs, args, result_size, sret blob.
    pub const CALL_AREA_SLOTS: usize = 3 + MAX_CALL_ARGS + 1 + MAX_SRET_BYTES / 8;

    /// Historical fixed geometry, used by direct codegen tests and by callers
    /// that deliberately need the arena-compatible layout.
    pub const fn fixed() -> Self {
        Self {
            value_slots: MIN_FRAME_BYTES / 8,
            force_slots: MIN_FRAME_BYTES / 8,
            call_result_ofs: CALL_RESULT_OFS,
            call_func_ofs: CALL_FUNC_OFS,
            call_nargs_ofs: CALL_NARGS_OFS,
            call_args_ofs: CALL_ARGS_OFS,
            dispatch_key_ofs: DISPATCH_KEY_OFS,
            home_slot_base: HOME_SLOT_BASE,
            home_slots: 0,
            label_ref_slots: 0,
            force_slot_base: (MIN_FRAME_BYTES + SLOT_SIZE as usize) as u64,
            ca_frame_bytes: (MIN_FRAME_BYTES * 2 + SLOT_SIZE as usize) as u32,
            frame_bytes: (MIN_FRAME_BYTES * 2 + SLOT_SIZE as usize) as u32,
            prefix_value_slots: MIN_FRAME_BYTES / 8,
            prefix_force_slots: MIN_FRAME_BYTES / 8,
            prefix_ordinary_homes: 0,
            extra_ordinary_homes: 0,
            tail_base: 0,
        }
    }

    /// Compact geometry for one token:
    /// `[value slots | dispatch key | Ref homes | force slots]`.
    /// `value_slots` includes frame[0]. `force_slots` is the maximum count of
    /// force words any `GUARD_NOT_FORCED` / `GUARD_NOT_FORCED_2` writes
    /// through [`Self::force_slot_ofs`] ([`frame_force_slots`]); zero when the
    /// trace has none. Residual calls use the module-static scratch, so this
    /// object does not reserve a call area. A later bridge that needs more
    /// slots keeps these offsets and appends a tail (`extend`);
    /// `_check_frame_depth` / `wasm_realloc_frame` grow the live frame
    /// (`assembler.py` `assemble_loop` `update_frame_depth`,
    /// `llmodel.py` `realloc_frame`).
    pub fn compact(
        value_slots: usize,
        home_slots: usize,
        label_ref_slots: usize,
        force_slots: usize,
    ) -> Self {
        debug_assert!(label_ref_slots <= home_slots);
        let value_slots = value_slots.max(1);
        let dispatch_key_ofs = (value_slots as u64) * SLOT_SIZE;
        let home_slot_base = dispatch_key_ofs + SLOT_SIZE;
        let force_slot_base = home_slot_base + home_slots as u64 * SLOT_SIZE;
        let ca_frame_bytes = force_slot_base + force_slots as u64 * SLOT_SIZE;
        let call_result_ofs = ca_frame_bytes;
        let call_func_ofs = call_result_ofs + SLOT_SIZE;
        let call_nargs_ofs = call_func_ofs + SLOT_SIZE;
        let call_args_ofs = call_nargs_ofs + SLOT_SIZE;
        let frame_bytes = ca_frame_bytes;
        Self {
            value_slots,
            force_slots,
            call_result_ofs,
            call_func_ofs,
            call_nargs_ofs,
            call_args_ofs,
            dispatch_key_ofs,
            home_slot_base,
            home_slots,
            label_ref_slots,
            force_slot_base,
            ca_frame_bytes: ca_frame_bytes as u32,
            frame_bytes: frame_bytes as u32,
            prefix_value_slots: value_slots,
            prefix_force_slots: force_slots,
            prefix_ordinary_homes: home_slots - label_ref_slots,
            extra_ordinary_homes: 0,
            tail_base: 0,
        }
    }

    /// `assembler.py` `_check_frame_depth`: keep every offset of `self`.
    /// Overflow value slots, force args, and ordinary Ref homes share a
    /// tail of fixed-stride rows at [`Self::tail_base`]. Row `j` is
    /// `[value_j, force_j, home_j]`. A second extend keeps `tail_base` and
    /// the prefix counts, so an index already published does not move.
    /// A trace that already fits is returned unchanged.
    pub fn extend(self, value_slots: usize, ordinary_homes: usize, force_slots: usize) -> Self {
        let values = value_slots.max(self.value_slots);
        let homes = ordinary_homes.max(self.addressable_ordinary_homes());
        let forces = force_slots.max(self.force_slots);
        if values == self.value_slots
            && homes == self.addressable_ordinary_homes()
            && forces == self.force_slots
        {
            return self;
        }
        let mut ext = self;
        if ext.tail_base == 0 {
            ext.tail_base = self.frame_bytes as u64;
        }
        ext.value_slots = values;
        ext.force_slots = forces;
        ext.extra_ordinary_homes = homes - self.prefix_ordinary_homes;
        let extra_values = values - self.prefix_value_slots;
        let extra_force = forces - self.prefix_force_slots;
        let rows = extra_values.max(extra_force).max(ext.extra_ordinary_homes) as u64;
        let growth = 3 * rows * SLOT_SIZE;
        ext.frame_bytes = u32::try_from(ext.tail_base)
            .expect("tail_base")
            .checked_add(u32::try_from(growth).expect("tail growth"))
            .expect("extended frame_bytes");
        ext
    }

    /// True when [`Self::extend`] appended a tail past the source layout.
    pub const fn has_tail(self) -> bool {
        self.tail_base != 0
    }

    /// Frame depth, in Signed items, that `compile_loop` installs on the
    /// token's `frame_info`. `assembler.py` `assemble_loop` /
    /// `update_frame_depth` publishes the assembled depth; `rewrite.py`
    /// `handle_call_assembler` / `gen_malloc_frame` and `llmodel.py`
    /// `malloc_jitframe` allocate from that same `jfi_frame_depth`. The
    /// running `jf_frame` must cover every offset this geometry stores,
    /// including an `extend` tail.
    pub const fn ca_frame_depth(self) -> usize {
        self.signed_item_count()
    }

    /// Signed item count `JitFrame::init` stores as `jf_frame.length`.
    pub const fn signed_item_count(self) -> usize {
        self.frame_bytes as usize / std::mem::size_of::<isize>()
    }

    /// Fail-arg / input slot `slot`. Indices below the source prefix stay at
    /// [`FRAME_SLOT_BASE`]; the rest are the value word of tail row
    /// `slot - prefix_value_slots`.
    pub fn spill_slot_ofs(self, slot: u64) -> u64 {
        let prefix = self.prefix_value_slots as u64;
        if slot < prefix || !self.has_tail() {
            FRAME_SLOT_BASE + slot * SLOT_SIZE
        } else {
            self.tail_base + 3 * (slot - prefix) * SLOT_SIZE
        }
    }

    /// Physical `jf_frame` item of [`Self::spill_slot_ofs`]: `(offset -
    /// FRAME_SLOT_BASE) / SLOT_SIZE`. Identity when the geometry has no tail,
    /// so a recorded fail location and `FRAME_SLOT_BASE + loc * 8` name the
    /// same byte the guest stored. Tail items are three apart.
    pub fn spill_slot_index(self, slot: u64) -> u64 {
        (self.spill_slot_ofs(slot) - FRAME_SLOT_BASE) / SLOT_SIZE
    }

    /// Physical item of the first tail value word. Later tail values are
    /// three items apart (`value_tail_index + 3*j`).
    pub fn value_tail_index(self) -> u64 {
        (self.tail_base - FRAME_SLOT_BASE) / SLOT_SIZE
    }

    /// GUARD_NOT_FORCED(_2) failarg `slot`. In-prefix iff
    /// `slot < prefix_force_slots`; a slot at or past that count is the
    /// force word of tail row `slot - prefix_force_slots`.
    pub fn force_slot_ofs(self, slot: u64) -> u64 {
        let prefix = self.prefix_force_slots as u64;
        if slot < prefix {
            self.force_slot_base + slot * SLOT_SIZE
        } else {
            debug_assert!(
                self.has_tail(),
                "force slot {slot} needs a tail past prefix {prefix}"
            );
            self.tail_base + (3 * (slot - prefix) + 1) * SLOT_SIZE
        }
    }

    /// Byte offset of the first tail force word. Zero when [`Self::has_tail`]
    /// is false. Later force words are three slots apart, matching the
    /// stride of [`Self::spill_slot_index`].
    pub fn force_tail_base(self) -> u64 {
        if !self.has_tail() {
            return 0;
        }
        self.tail_base + SLOT_SIZE
    }

    /// LABEL scalar capture. In-prefix slots keep `slot * SLOT_SIZE`.
    /// A tail slot is the value word of that row, the same bytes as
    /// [`Self::spill_slot_ofs`].
    pub fn capture_value_ofs(self, slot: usize) -> u64 {
        let slot = slot as u64;
        let prefix = self.prefix_value_slots as u64;
        if slot < prefix || !self.has_tail() {
            slot * SLOT_SIZE
        } else {
            self.spill_slot_ofs(slot)
        }
    }

    /// Ordinary Ref home `h`. Homes below the source prefix stay at
    /// `home_slot_base`. Home `h >= prefix_ordinary_homes` is the home word
    /// of tail row `h - prefix_ordinary_homes`. Label captures are not
    /// ordinary homes and keep `home_slot_base`.
    pub fn home_ofs(self, h: u64) -> u64 {
        let prefix = self.prefix_ordinary_homes as u64;
        if h < prefix {
            self.home_slot_base + h * SLOT_SIZE
        } else {
            self.tail_base + (3 * (h - prefix) + 2) * SLOT_SIZE
        }
    }

    /// Ordinary homes this geometry can address, prefix plus tail.
    pub const fn addressable_ordinary_homes(self) -> usize {
        self.ordinary_home_slots() + self.extra_ordinary_homes
    }

    /// Force slots this geometry can address, prefix plus tail.
    pub const fn addressable_force_slots(self) -> usize {
        self.force_slots
    }

    /// Host entry writes `nargs` values at [`Self::spill_slot_ofs`] and the
    /// dispatch key at [`Self::dispatch_key_ofs`]. Each arg slot must end at
    /// or before the key, and the key must end at or before the Ref homes.
    pub fn debug_assert_dispatch_entry_slots(self, nargs: u64) {
        let key = self.dispatch_key_ofs;
        for i in 0..nargs {
            let end = self.spill_slot_ofs(i) + SLOT_SIZE;
            debug_assert!(
                end <= key,
                "entry arg {i} ends at {end}, past dispatch key {key}"
            );
        }
        let key_end = key + SLOT_SIZE;
        debug_assert!(
            key_end <= self.home_slot_base,
            "dispatch key ends at {key_end}, past homes at {}",
            self.home_slot_base
        );
    }

    /// Low Ref homes available to the trace currently executing on this
    /// geometry.  The high `label_ref_slots` belong to the source loop's LABEL
    /// capture plan and must not be cleared or reused by a chained bridge.
    pub const fn ordinary_home_slots(self) -> usize {
        self.home_slots - self.label_ref_slots
    }
}

/// Byte offset of the Ref-home region within the frame. Each Ref value that is
/// live across a collecting call is given a dedicated home slot here: it is
/// null-initialized at trace entry and written by `emit_store_site_homes`
/// immediately before that site (`regalloc.py` `before_call` /
/// `_sync_var_to_stack` / `get_gcmap`, `assembler.py` `_build_malloc_slowpath`
/// `_push_all_regs_to_frame` on overflow), plus the entry / LABEL-resume
/// loaders and [`emit_label_capture_restore`]. JUMP and the inlined-region
/// move write locals only. A home slot only ever holds null or a valid
/// GcRef at a safepoint that names it. A collecting allocation registers
/// these slots as GC roots and forwards them, then the trace reloads the
/// live Ref locals from their homes — making object movement transparent
/// without rooting Refs that never cross a collection.
///
/// In compact geometries this region follows the dispatch key and precedes the
/// force slots. Inert while `wasm_jit_alloc` is no-collect (epic B): the
/// extra stores write a region nothing reads until the allocator collects.
pub const HOME_SLOT_BASE: u64 = MIN_FRAME_BYTES as u64 + SLOT_SIZE;

/// Historical fixed-geometry resume-at-LABEL dispatch key (one reserved frame
/// slot, between the call area and the Ref-home region). 0 = preamble/host entry (the `vec![0i64]`
/// frame is always 0 here on a fresh `execute_token`); non-zero = a
/// loop-closing bridge re-entering a single-label peeled loop at its LABEL,
/// skipping the preamble. Compact geometries derive this offset from their
/// value-slot count.
pub const DISPATCH_KEY_OFS: u64 = MIN_FRAME_BYTES as u64;
const _: () = assert!(HOME_SLOT_BASE == DISPATCH_KEY_OFS + SLOT_SIZE);

fn mem64(offset: u64) -> MemArg {
    MemArg {
        offset,
        align: 3,
        memory_index: 0,
    }
}

fn mem32(offset: u64) -> MemArg {
    memarg(offset, 2)
}

fn memarg(offset: u64, align: u32) -> MemArg {
    MemArg {
        offset,
        align,
        memory_index: 0,
    }
}

/// A small lookbehind buffer for local wasm instruction folds.
///
/// Every instruction method used by this emitter is spelled out below.  In
/// particular, this type deliberately does not implement `Deref`: reaching
/// the underlying sink without flushing would reorder pending instructions.
/// What `end` closes. Only `if` splits the straight-line `jf_gcmap` fact:
/// an arm may store, and the join must keep the value from before the `if`.
enum GcmapCtrl {
    Block,
    /// Loop header is a back-edge target, so the body cannot inherit a
    /// pre-loop map. The fall-through after `end` cannot either.
    Loop,
    /// `jf_gcmap` value known on every path that entered this `if`.
    If(i64),
}

/// The Refs whose current value is in the frame only: a collecting call has
/// run since their wasm local was written, and nothing has read them since.
///
/// `regalloc.py` `before_call` leaves a value that is live across a call in
/// its frame location. `make_sure_var_in_reg` loads it back at the first
/// operation that reads it, and `locs_for_fail` names the frame location in
/// a guard that does not. Here an operation loads its own arguments back
/// ([`FrameRefs::load_args`]), and every other read of such a local, on an
/// exit edge or in an arm, is a load from the home ([`PeepSink::local_get`]).
#[derive(Default)]
struct FrameRefs {
    /// Per wasm local, the frame offset of the home to read instead.
    homes: Vec<Option<u64>>,
    /// Per wasm local, whether a site has to reload it at once
    /// ([`FrameRefs::reloaded_at_site`]).
    reload_at_site: Vec<bool>,
    /// Block depth at which the current operation is emitted, when its
    /// collecting call runs on every path through it. A reload below that
    /// depth is on one arm, and the local is current on the other.
    site_depth: Option<usize>,
}

impl FrameRefs {
    /// The locals a site cannot leave behind:
    /// - one that several value ids map to (SAME_AS, JUMP to LABEL
    ///   coalescing), as the other id reads or writes it under its own home;
    /// - a value live into a LABEL that does not take it as an argument: the
    ///   back edge does not rebind it, so the local itself carries it;
    /// - a value that an inlined region reads without having it as an input.
    fn reloaded_at_site(
        value_types: &ValueLocals,
        ops: &[Op],
        regions: &[InlinedRegionSpan],
        liveness: &HomeLiveness,
    ) -> Vec<bool> {
        let end = value_types.end_local() as usize;
        let mut mapped = vec![false; end];
        let mut reload = vec![false; end];
        for &local in value_types.by_id.iter().flatten() {
            let local = local as usize;
            reload[local] |= std::mem::replace(&mut mapped[local], true);
        }
        let mut region: Option<&InlinedRegionSpan> = None;
        for (at, op) in ops.iter().enumerate() {
            region = regions.iter().find(|r| r.ops_start == at).or(region);
            if op.opcode == OpCode::Label {
                let args = op.getarglist();
                for (raw, local) in value_types.by_id.iter().enumerate() {
                    let Some(local) = *local else { continue };
                    let raw = raw as u32;
                    if liveness.def_pos(raw) < at as i32
                        && liveness.last_use(raw) > at as i32
                        && !args
                            .iter()
                            .any(|arg| value_box_raw(arg.to_opref()) == Some(raw))
                    {
                        reload[local as usize] = true;
                    }
                }
            }
            let Some(region) = region else { continue };
            let args = op.getarglist();
            let failargs = op.getfailargs();
            for arg in args.iter().chain(failargs.iter().flat_map(|fa| fa.iter())) {
                if let Some(raw) = value_box_raw(arg.to_opref())
                    && liveness.def_pos(raw) < region.ops_start as i32 - 1
                    && !region.inputarg_ids.contains(&raw)
                    && let Some(local) = value_types.mapped_local(raw)
                {
                    reload[local as usize] = true;
                }
            }
        }
        reload
    }

    /// Load the arguments of the next operation back into their locals. The
    /// position is unconditional, so they are current from here on.
    fn load_args(sink: &mut PeepSink<'_, '_>, value_types: &ValueLocals, op: &Op) {
        for arg in op.getarglist().iter() {
            let Some(local) =
                value_box_raw(arg.to_opref()).and_then(|raw| value_types.mapped_local(raw))
            else {
                continue;
            };
            if sink.frame_refs.in_frame(local) {
                sink.local_get(local);
                sink.local_set(local);
                sink.frame_refs.homes[local as usize] = None;
            }
        }
    }

    fn in_frame(&self, local: u32) -> bool {
        matches!(self.homes.get(local as usize), Some(Some(_)))
    }

    /// Leave `local` behind at the current site; `false` when the site has
    /// to reload it.
    fn leave_in_frame(&mut self, local: u32, home_ofs: u64, depth: usize) -> bool {
        if self.site_depth != Some(depth) || self.reload_at_site[local as usize] {
            return false;
        }
        if self.homes.len() <= local as usize {
            self.homes.resize(local as usize + 1, None);
        }
        self.homes[local as usize] = Some(home_ofs);
        true
    }
}

struct PeepSink<'sink, 'buf> {
    sink: &'sink mut InstructionSink<'buf>,
    pending: Vec<PendingInstruction>,
    /// `local 0 - FIRST_ITEM_OFFSET`, the jitframe base. `0` means this
    /// function has no header (`compute_home_gcmap` is off) and must not
    /// write `jf_gcmap`.
    gcmap_frame_local: u32,
    /// Pointer last stored to `jf_gcmap` on the straight-line path.
    /// `i64::MIN` means the next push must store.
    gcmap_known: i64,
    gcmap_ctrl: Vec<GcmapCtrl>,
    /// `gc_ll_descr.write_barrier_descr` as `_reload_frame_if_necessary`
    /// reads it; `None` when the module has no collector barrier or no
    /// collecting site.
    frame_wb: Option<FrameWriteBarrier>,
    /// [`ModuleBuildInputs::wide_arithmetic`].
    wide_arithmetic: bool,
    frame_refs: FrameRefs,
}

/// The jitframe barrier operands: `wasm_jit_write_barrier`, its
/// `(i64) -> i64` residual type, and the flag byte it tests.
#[derive(Clone, Copy)]
struct FrameWriteBarrier {
    fn_ptr: i64,
    type_idx: u32,
    flag_byteofs: i32,
    if_flag: u8,
    /// Function index of the outlined slow path. `None` emits the slow
    /// path at this site.
    helper: Option<u32>,
}

#[derive(Clone, Copy)]
enum PendingInstruction {
    LocalSet(u32),
    I64Const(i64),
    I32Const(i32),
    I64ExtendI32U,
    I64ExtendI32S,
}

macro_rules! forward_zero {
    ($($method:ident),* $(,)?) => {
        $(
            fn $method(&mut self) -> &mut Self {
                self.flush();
                self.sink.$method();
                self
            }
        )*
    };
}

macro_rules! forward_one {
    ($($method:ident($arg:ident: $ty:ty)),* $(,)?) => {
        $(
            fn $method(&mut self, $arg: $ty) -> &mut Self {
                self.flush();
                self.sink.$method($arg);
                self
            }
        )*
    };
}

macro_rules! forward_two {
    ($($method:ident($first:ident: $first_ty:ty, $second:ident: $second_ty:ty)),* $(,)?) => {
        $(
            fn $method(&mut self, $first: $first_ty, $second: $second_ty) -> &mut Self {
                self.flush();
                self.sink.$method($first, $second);
                self
            }
        )*
    };
}

impl<'sink, 'buf> PeepSink<'sink, 'buf> {
    fn new(sink: &'sink mut InstructionSink<'buf>) -> Self {
        Self {
            sink,
            pending: Vec::with_capacity(2),
            gcmap_frame_local: 0,
            gcmap_known: i64::MIN,
            gcmap_ctrl: Vec::new(),
            frame_wb: None,
            wide_arithmetic: false,
            frame_refs: FrameRefs::default(),
        }
    }

    /// Items base is in local 0. Refresh the jitframe base local from it.
    fn sync_gcmap_frame(&mut self) {
        let frame = self.gcmap_frame_local;
        if frame == 0 {
            return;
        }
        self.local_get(0);
        self.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
        self.i32_sub();
        self.local_set(frame);
    }

    fn gcmap_tracking(&self) -> bool {
        self.gcmap_frame_local != 0
    }

    /// Commit every buffered instruction in program order.
    fn flush(&mut self) {
        for instruction in self.pending.drain(..) {
            match instruction {
                PendingInstruction::LocalSet(local) => {
                    self.sink.local_set(local);
                }
                PendingInstruction::I64Const(value) => {
                    self.sink.i64_const(value);
                }
                PendingInstruction::I32Const(value) => {
                    self.sink.i32_const(value);
                }
                PendingInstruction::I64ExtendI32U => {
                    self.sink.i64_extend_i32_u();
                }
                PendingInstruction::I64ExtendI32S => {
                    self.sink.i64_extend_i32_s();
                }
            }
        }
    }

    fn local_set(&mut self, local: u32) -> &mut Self {
        self.flush();
        self.pending.push(PendingInstruction::LocalSet(local));
        self
    }

    fn local_get(&mut self, local: u32) -> &mut Self {
        if let Some(&Some(home_ofs)) = self.frame_refs.homes.get(local as usize) {
            return self.local_get(0).i64_load(mem64(home_ofs));
        }
        if matches!(self.pending.last(), Some(PendingInstruction::LocalSet(previous)) if *previous == local)
        {
            self.pending.pop();
            self.flush();
            self.sink.local_tee(local);
        } else {
            self.flush();
            self.sink.local_get(local);
        }
        self
    }

    fn i64_const(&mut self, value: i64) -> &mut Self {
        if !matches!(self.pending.as_slice(), [PendingInstruction::I64Const(_)]) {
            self.flush();
        }
        self.pending.push(PendingInstruction::I64Const(value));
        self
    }

    /// Fold two adjacent i64 constants, or remove an identity constant that
    /// is the right operand of a value already committed to the sink.
    fn fold_i64_binary(
        &mut self,
        right_identity: Option<i64>,
        fold: impl FnOnce(i64, i64) -> i64,
    ) -> bool {
        if let [
            PendingInstruction::I64Const(lhs),
            PendingInstruction::I64Const(rhs),
        ] = self.pending.as_slice()
        {
            let value = fold(*lhs, *rhs);
            self.pending.clear();
            self.pending.push(PendingInstruction::I64Const(value));
            true
        } else if let [PendingInstruction::I64Const(rhs)] = self.pending.as_slice()
            && right_identity == Some(*rhs)
        {
            self.pending.clear();
            true
        } else {
            false
        }
    }

    fn i64_add(&mut self) -> &mut Self {
        if !self.fold_i64_binary(Some(0), i64::wrapping_add) {
            self.flush();
            self.sink.i64_add();
        }
        self
    }

    fn i64_sub(&mut self) -> &mut Self {
        if !self.fold_i64_binary(Some(0), i64::wrapping_sub) {
            self.flush();
            self.sink.i64_sub();
        }
        self
    }

    fn i64_mul(&mut self) -> &mut Self {
        if !self.fold_i64_binary(Some(1), i64::wrapping_mul) {
            self.flush();
            self.sink.i64_mul();
        }
        self
    }

    fn i64_and(&mut self) -> &mut Self {
        if !self.fold_i64_binary(Some(-1), |lhs, rhs| lhs & rhs) {
            self.flush();
            self.sink.i64_and();
        }
        self
    }

    fn i64_or(&mut self) -> &mut Self {
        if !self.fold_i64_binary(Some(0), |lhs, rhs| lhs | rhs) {
            self.flush();
            self.sink.i64_or();
        }
        self
    }

    fn i64_xor(&mut self) -> &mut Self {
        if !self.fold_i64_binary(Some(0), |lhs, rhs| lhs ^ rhs) {
            self.flush();
            self.sink.i64_xor();
        }
        self
    }

    fn i64_shl(&mut self) -> &mut Self {
        if !self.fold_i64_binary(Some(0), |lhs, rhs| lhs.wrapping_shl(rhs as u32 & 63)) {
            self.flush();
            self.sink.i64_shl();
        }
        self
    }

    fn i64_shr_s(&mut self) -> &mut Self {
        if !self.fold_i64_binary(Some(0), |lhs, rhs| lhs >> (rhs as u32 & 63)) {
            self.flush();
            self.sink.i64_shr_s();
        }
        self
    }

    fn i64_shr_u(&mut self) -> &mut Self {
        if !self.fold_i64_binary(Some(0), |lhs, rhs| {
            ((lhs as u64) >> (rhs as u32 & 63)) as i64
        }) {
            self.flush();
            self.sink.i64_shr_u();
        }
        self
    }

    fn i32_wrap_i64(&mut self) -> &mut Self {
        // Inspect the tail before removing it, the way every other fold here
        // does: `pending` is a lookbehind buffer, not an operand stack, so a
        // tail this fold does not consume still owes its instruction to
        // `flush`.
        match self.pending.last().copied() {
            Some(PendingInstruction::I64Const(value)) => {
                self.pending.pop();
                self.pending
                    .push(PendingInstruction::I32Const(value as u64 as u32 as i32));
            }
            Some(PendingInstruction::I64ExtendI32U) | Some(PendingInstruction::I64ExtendI32S) => {
                // wrap(extend_{u,s}(x)) == x for an i32 address already on
                // the stack.
                self.pending.pop();
            }
            _ => {
                self.flush();
                self.sink.i32_wrap_i64();
            }
        }
        self
    }

    fn i64_extend_i32_u(&mut self) -> &mut Self {
        if let Some(PendingInstruction::I32Const(value)) = self.pending.last().copied() {
            self.pending.pop();
            self.pending
                .push(PendingInstruction::I64Const(value as u32 as u64 as i64));
        } else {
            self.flush();
            self.pending.push(PendingInstruction::I64ExtendI32U);
        }
        self
    }

    fn i64_extend_i32_s(&mut self) -> &mut Self {
        if let Some(PendingInstruction::I32Const(value)) = self.pending.last().copied() {
            self.pending.pop();
            self.pending
                .push(PendingInstruction::I64Const(value as i64));
        } else {
            self.flush();
            self.pending.push(PendingInstruction::I64ExtendI32S);
        }
        self
    }

    fn i32_const(&mut self, value: i32) -> &mut Self {
        if !matches!(self.pending.as_slice(), [PendingInstruction::I32Const(_)]) {
            self.flush();
        }
        self.pending.push(PendingInstruction::I32Const(value));
        self
    }

    fn fold_i32_binary(
        &mut self,
        right_identity: Option<i32>,
        fold: impl FnOnce(i32, i32) -> i32,
    ) -> bool {
        if let [
            PendingInstruction::I32Const(lhs),
            PendingInstruction::I32Const(rhs),
        ] = self.pending.as_slice()
        {
            let value = fold(*lhs, *rhs);
            self.pending.clear();
            self.pending.push(PendingInstruction::I32Const(value));
            true
        } else if let [PendingInstruction::I32Const(rhs)] = self.pending.as_slice()
            && right_identity == Some(*rhs)
        {
            self.pending.clear();
            true
        } else {
            false
        }
    }

    fn i32_mul(&mut self) -> &mut Self {
        if !self.fold_i32_binary(Some(1), i32::wrapping_mul) {
            self.flush();
            self.sink.i32_mul();
        }
        self
    }

    fn i32_sub(&mut self) -> &mut Self {
        if !self.fold_i32_binary(Some(0), i32::wrapping_sub) {
            self.flush();
            self.sink.i32_sub();
        }
        self
    }

    fn i32_and(&mut self) -> &mut Self {
        if !self.fold_i32_binary(Some(-1), |lhs, rhs| lhs & rhs) {
            self.flush();
            self.sink.i32_and();
        }
        self
    }

    fn i32_or(&mut self) -> &mut Self {
        if !self.fold_i32_binary(Some(0), |lhs, rhs| lhs | rhs) {
            self.flush();
            self.sink.i32_or();
        }
        self
    }

    fn i32_xor(&mut self) -> &mut Self {
        if !self.fold_i32_binary(Some(0), |lhs, rhs| lhs ^ rhs) {
            self.flush();
            self.sink.i32_xor();
        }
        self
    }

    fn i32_shl(&mut self) -> &mut Self {
        if !self.fold_i32_binary(Some(0), |lhs, rhs| lhs.wrapping_shl(rhs as u32 & 31)) {
            self.flush();
            self.sink.i32_shl();
        }
        self
    }

    fn i32_shr_u(&mut self) -> &mut Self {
        if !self.fold_i32_binary(Some(0), |lhs, rhs| {
            ((lhs as u32) >> (rhs as u32 & 31)) as i32
        }) {
            self.flush();
            self.sink.i32_shr_u();
        }
        self
    }

    fn i32_add(&mut self) -> &mut Self {
        if !self.fold_i32_binary(Some(0), i32::wrapping_add) {
            self.flush();
            self.sink.i32_add();
        }
        self
    }

    fn br_table<V: IntoIterator<Item = u32>>(&mut self, labels: V, default: u32) -> &mut Self
    where
        V::IntoIter: ExactSizeIterator,
    {
        self.flush();
        self.sink.br_table(labels, default);
        self
    }

    fn else_(&mut self) -> &mut Self {
        self.flush();
        if self.gcmap_tracking()
            && let Some(GcmapCtrl::If(saved)) = self.gcmap_ctrl.last()
        {
            self.gcmap_known = *saved;
        }
        self.sink.else_();
        self
    }

    fn end(&mut self) -> &mut Self {
        self.flush();
        if self.gcmap_tracking() {
            match self.gcmap_ctrl.pop() {
                // The join runs whether or not the arm stored, so the
                // pre-`if` fact does not survive. Arms still see it on entry.
                Some(GcmapCtrl::If(_)) => self.gcmap_known = i64::MIN,
                // `br` lands at the end of a block, and a loop's back edge
                // lands at its header. Neither path has the body's stores.
                Some(GcmapCtrl::Loop | GcmapCtrl::Block) => self.gcmap_known = i64::MIN,
                None => {}
            }
        }
        self.sink.end();
        self
    }

    fn block(&mut self, block_type: BlockType) -> &mut Self {
        self.flush();
        if self.gcmap_tracking() {
            self.gcmap_ctrl.push(GcmapCtrl::Block);
        }
        self.sink.block(block_type);
        self
    }

    fn if_(&mut self, block_type: BlockType) -> &mut Self {
        self.flush();
        if self.gcmap_tracking() {
            self.gcmap_ctrl.push(GcmapCtrl::If(self.gcmap_known));
        }
        self.sink.if_(block_type);
        self
    }

    fn loop_(&mut self, block_type: BlockType) -> &mut Self {
        self.flush();
        if self.gcmap_tracking() {
            // Back-edge target: a store before the loop does not dominate.
            self.gcmap_known = i64::MIN;
            self.gcmap_ctrl.push(GcmapCtrl::Loop);
        }
        self.sink.loop_(block_type);
        self
    }

    forward_zero!(
        drop,
        f64_abs,
        f64_add,
        f64_convert_i64_s,
        f64_div,
        f64_eq,
        f64_floor,
        f64_ge,
        f64_gt,
        f64_le,
        f64_lt,
        f64_mul,
        f64_ne,
        f64_neg,
        f64_sqrt,
        f64_reinterpret_i64,
        f64_sub,
        f32_demote_f64,
        f32_reinterpret_i32,
        f64_promote_f32,
        i32_eq,
        i32_eqz,
        i32_gt_u,
        i32_lt_u,
        i64_eq,
        i64_eqz,
        i64_extend32_s,
        i64_mul_wide_u,
        i64_ge_s,
        i64_ge_u,
        i64_gt_s,
        i64_gt_u,
        i64_le_s,
        i64_le_u,
        i64_lt_s,
        i64_lt_u,
        i64_ne,
        i32_reinterpret_f32,
        i64_reinterpret_f64,
        i64_trunc_sat_f64_s,
        return_,
        select,
        unreachable,
    );

    forward_one!(
        br(label: u32),
        br_if(label: u32),
        call(function: u32),
        f64_load(memarg: MemArg),
        f64_store(memarg: MemArg),
        i32_load(memarg: MemArg),
        i64_load16_s(memarg: MemArg),
        i64_load16_u(memarg: MemArg),
        i64_load32_s(memarg: MemArg),
        i64_load32_u(memarg: MemArg),
        i64_load8_s(memarg: MemArg),
        i64_load8_u(memarg: MemArg),
        i64_store16(memarg: MemArg),
        i64_store32(memarg: MemArg),
        i64_store8(memarg: MemArg),
        i32_load8_u(memarg: MemArg),
        i32_store(memarg: MemArg),
        i32_store8(memarg: MemArg),
        i64_load(memarg: MemArg),
        i64_store(memarg: MemArg),
        local_tee(local: u32),
        memory_fill(mem: u32),
        return_call(function: u32),
    );

    forward_two!(
        call_indirect(table_index: u32, type_index: u32),
        return_call_indirect(table_index: u32, type_index: u32),
    );
}

impl Drop for PeepSink<'_, '_> {
    fn drop(&mut self) {
        self.flush();
    }
}

fn runtime_addr(get: fn() -> usize) -> i32 {
    get() as i32
}

fn emit_call_area_addr(sink: &mut PeepSink<'_, '_>) {
    sink.i32_const(runtime_addr(crate::jit_call_area_addr));
}

/// Invoke the residual-call trampoline, which reads its scratch at
/// `base + offset`. The scratch no longer lives in the frame, so the pair is
/// always the static call area at offset zero, and the base-only import — whose
/// host side adds a baked `CALL_RESULT_OFS` — can no longer be used.
/// Call a `(i64 save_err)->i64` errno helper (`write_real_errno` /
/// `read_real_errno`) through the residual type family at `base`.
fn emit_errno_helper_call(
    sink: &mut PeepSink<'_, '_>,
    residual_types: &TypeInterner,
    save_err: i64,
    fn_ptr: i64,
) {
    sink.i64_const(save_err);
    sink.i32_const(fn_ptr as i32);
    sink.call_indirect(0, residual_types.i64_arity(1));
    sink.drop();
}

fn emit_jit_call(sink: &mut PeepSink<'_, '_>, jit_call_idx: u32) {
    emit_call_area_addr(sink);
    sink.i32_const(0);
    sink.call(jit_call_idx);
}

/// `CallDescr.result_size`. A missing descr is a void residual (`0`).
fn call_descr_result_facts(op: &Op) -> i64 {
    let Some(descr) = op.getdescr() else {
        return 0;
    };
    match descr.as_call_descr() {
        Some(cd) => cd.result_size() as i64,
        None => 0,
    }
}

fn emit_store_call_result_facts(sink: &mut PeepSink<'_, '_>, result_size: i64) {
    emit_call_area_addr(sink);
    sink.i64_const(result_size);
    sink.i64_store(mem64(STATIC_CALL_RESULT_SIZE_OFS));
}

/// `assembler.py` raw call through the host trampoline. `home` is the result
/// value to fill; `None` drops the result the way `COND_CALL_N` does.
fn emit_residual_trampoline_call(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    jit_call: u32,
    func: OpRef,
    call_args: &[OpRef],
    site_gcmap: &[i64],
    site_homes: &[Vec<(u32, u32)>],
    op_idx: usize,
    op: &Op,
    home: Option<u32>,
    frame: FrameGeometry,
    store_homes: bool,
) -> Result<(), BackendError> {
    if call_args.len() > MAX_CALL_ARGS {
        return Err(BackendError::Unsupported(format!(
            "wasm codegen: residual call has {} arguments; the static call area holds {MAX_CALL_ARGS}",
            call_args.len()
        )));
    }
    emit_call_area_addr(sink);
    emit_resolve(sink, value_types, func);
    sink.i64_store(mem64(STATIC_CALL_FUNC_OFS));
    emit_call_area_addr(sink);
    sink.i64_const(call_args.len() as i64);
    sink.i64_store(mem64(STATIC_CALL_NARGS_OFS));
    for (i, arg) in call_args.iter().enumerate() {
        emit_call_area_addr(sink);
        emit_resolve(sink, value_types, *arg);
        sink.i64_store(mem64(STATIC_CALL_ARGS_OFS + i as u64 * SLOT_SIZE));
    }
    emit_store_call_result_facts(sink, call_descr_result_facts(op));
    if store_homes {
        emit_store_site_homes(
            sink,
            value_types,
            site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
            home,
            frame,
        );
    }
    emit_push_site(sink, site_gcmap, op_idx);
    emit_jit_call(sink, jit_call);
    if let Some(vi) = home {
        emit_call_area_addr(sink);
        sink.i64_load(mem64(STATIC_CALL_RESULT_OFS));
        if value_types.ty(vi) == ValType::F64 {
            sink.f64_reinterpret_i64();
        } else {
            sign_extend_trampolined_int(sink, op);
        }
        sink.local_set(value_types.local(vi));
    }
    Ok(())
}

/// Emit a width-correct integer load. The element address (i32) must be on
/// the stack; the result is an i64, sign- or zero-extended from `size`
/// bytes. Word-sized fields are 4 bytes on wasm32 (`isize`/`usize`/pointer),
/// 8 bytes on 64-bit; reading a fixed 8 bytes here would fold in the next
/// field's bytes on wasm32.
fn emit_sized_int_load(sink: &mut PeepSink<'_, '_>, offset: u64, size: usize, signed: bool) {
    // The i64 family loads and extends in one instruction, so the widening
    // never has to be spelled separately.
    match (size, signed) {
        (4, true) => sink.i64_load32_s(memarg(offset, 2)),
        (4, false) => sink.i64_load32_u(memarg(offset, 2)),
        (2, true) => sink.i64_load16_s(memarg(offset, 1)),
        (2, false) => sink.i64_load16_u(memarg(offset, 1)),
        (1, true) => sink.i64_load8_s(memarg(offset, 0)),
        (1, false) => sink.i64_load8_u(memarg(offset, 0)),
        _ => sink.i64_load(mem64(offset)),
    };
}

/// Emit a width-correct integer store. The stack must hold
/// `[addr_i32, value_i64]`; the low `size` bytes of the value are stored.
/// A fixed 8-byte store would clobber the adjacent field/item (or run past
/// the array end) for word-sized fields and pointer array items on wasm32.
fn emit_sized_int_store(sink: &mut PeepSink<'_, '_>, offset: u64, size: usize) {
    // The i64 family truncates as it stores, so the narrowing never has to be
    // spelled separately.
    match size {
        4 => sink.i64_store32(memarg(offset, 2)),
        2 => sink.i64_store16(memarg(offset, 1)),
        1 => sink.i64_store8(memarg(offset, 0)),
        _ => sink.i64_store(mem64(offset)),
    };
}

/// A GCREF is a machine word. The rewriter's size immediate can still be
/// 8 when a descr was built with host `sizeof(void*)`; an `i64` load/store
/// would then fold the next field (or the GC header of the next object)
/// into the pointer on wasm32.
fn wasm_ref_access_size(is_ref: bool, size: usize) -> usize {
    if is_ref {
        std::mem::size_of::<usize>()
    } else {
        size
    }
}

fn value_is_f64(value_types: &ValueLocals, val: OpRef) -> bool {
    if val.is_constant() {
        return val.ty() == Some(Type::Float);
    }
    value_types.ty(val.raw()) == ValType::F64
}

fn emit_float_store(
    sink: &mut PeepSink<'_, '_>,
    offset: u64,
    size: usize,
) -> Result<(), BackendError> {
    // `get_type_flag`: only `lltype.Float` is FLAG_FLOAT, and it is 8 bytes.
    // A singlefloat store is an integer store, not `f32.demote` + `f32.store`.
    if size != 8 {
        return Err(BackendError::Unsupported(format!(
            "wasm codegen: float store has size {size} (get_type_flag: lltype.Float is 8 bytes)"
        )));
    }
    sink.f64_store(mem64(offset));
    Ok(())
}

/// Address the GC rewrite's descriptor-free `base + offset` memory form.
/// A non-negative constant that fits wasm's unsigned `MemArg` displacement is
/// returned to the caller; dynamic and negative offsets are folded into the
/// i32 address with wasm32 wrapping semantics.
fn emit_gc_offset_addr(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    base: OpRef,
    offset: OpRef,
) -> u64 {
    emit_resolve(sink, value_types, base);
    sink.i32_wrap_i64();
    if let Some(offset) = const_operand_value(offset) {
        if let Ok(offset) = u32::try_from(offset) {
            return offset as u64;
        }
        sink.i32_const(offset as i32);
    } else {
        emit_resolve(sink, value_types, offset);
        sink.i32_wrap_i64();
    }
    sink.i32_add();
    0
}

/// Address the GC rewrite's `base + index * scale + offset` form.  Scale and
/// base offset are rewriter immediates; the index itself remains a runtime
/// value.  Negative offsets (notably accesses into the GC header) cannot use a
/// wasm `MemArg`, so they are added to the address explicitly.
fn emit_gc_indexed_addr(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    op: &Op,
    scale_arg: usize,
    offset_arg: usize,
) -> Result<u64, BackendError> {
    let scale = const_operand_value(op.arg(scale_arg).to_opref()).ok_or_else(|| {
        BackendError::RetryableUnsupported(format!(
            "wasm codegen: {:?} scale is not constant",
            op.opcode
        ))
    })?;
    let scale = u64::try_from(scale).map_err(|_| {
        BackendError::Unsupported(format!(
            "wasm codegen: {:?} has negative scale {scale}",
            op.opcode
        ))
    })?;
    let offset = const_operand_value(op.arg(offset_arg).to_opref()).ok_or_else(|| {
        BackendError::RetryableUnsupported(format!(
            "wasm codegen: {:?} base offset is not constant",
            op.opcode
        ))
    })?;

    emit_resolve(sink, value_types, op.arg(0).to_opref());
    sink.i32_wrap_i64();
    emit_resolve(sink, value_types, op.arg(1).to_opref());
    sink.i32_wrap_i64();
    emit_scale_index(sink, scale);
    sink.i32_add();
    if let Ok(offset) = u32::try_from(offset) {
        return Ok(offset as u64);
    }
    sink.i32_const(offset as i32);
    sink.i32_add();
    Ok(0)
}

fn gc_rewrite_access_size(op: &Op, arg: usize) -> Result<(usize, bool), BackendError> {
    let encoded = const_operand_value(op.arg(arg).to_opref()).ok_or_else(|| {
        BackendError::RetryableUnsupported(format!(
            "wasm codegen: {:?} item size is not constant",
            op.opcode
        ))
    })?;
    let size = encoded.unsigned_abs() as usize;
    if !matches!(size, 1 | 2 | 4 | 8) {
        return Err(BackendError::Unsupported(format!(
            "wasm codegen: {:?} has unsupported item size {encoded}",
            op.opcode
        )));
    }
    Ok((size, encoded < 0))
}

/// Dense census of every non-constant Ref-typed value (input arg / op result),
/// independent of whether it needs a home slot. Write-barrier selection still
/// needs the full Ref type set after homes are shrunk to only values live across
/// collecting calls.
struct RefValues {
    /// `Vec<bool>` is a wasteful container in general, but justified here: the
    /// set is built and dropped within one `build_wasm_module` call, sized to
    /// the trace's value count (tens to low hundreds), and only ever
    /// point-queried. At that size a direct byte index beats a bitset's
    /// shift/mask, and the workspace pulls in no bitset crate; it matches the
    /// backend's other id-indexed flag vectors (`label_resume_safety`,
    /// `failguard`).
    by_id: Vec<bool>,
}

impl RefValues {
    fn mark(by_id: &mut Vec<bool>, id: u32) {
        let i = id as usize;
        if i >= by_id.len() {
            by_id.resize(i + 1, false);
        }
        by_id[i] = true;
    }

    fn collect(inputargs: &[InputArgRc], ops: &[Op]) -> Self {
        let mut by_id = Vec::new();
        for ia in inputargs {
            if ia.tp.get() == Type::Ref {
                Self::mark(&mut by_id, ia.index);
            }
        }
        for op in ops {
            if let Some(id) = result_value_raw(op) {
                if op.result_type() == Type::Ref {
                    Self::mark(&mut by_id, id);
                }
            }
        }
        Self { by_id }
    }

    fn contains(&self, v: OpRef) -> bool {
        value_box_raw(v)
            .and_then(|id| self.by_id.get(id as usize).copied())
            .unwrap_or(false)
    }
}

/// Maps each homed Ref-typed value (input arg / op result) to a compact
/// home-slot index `0..len`, where its current `GcRef` is mirrored into the
/// frame's GC-root region (`HOME_SLOT_BASE + home * 8`) so a collecting
/// allocation inside the trace can forward it.
///
/// Indices follow `regalloc.py` `FrameManager.get_new_loc` / `mark_as_free`:
/// a home is shared only by values with disjoint `[def_pos, last_use]`
/// intervals, and `len` is the peak number of simultaneously bound homes.
///
/// Pinned values keep a dedicated home that is never handed to another
/// value: trace `inputargs` (entry); `GUARD_NOT_FORCED_2` fail args
/// (`HomeLiveness::collect_with_regions` already extends `last_use` to
/// `ops.len()` for `_finish_gcmap`, so the pin is free); `forced_refs`
/// (LABEL resume captures); either side of a `jump_phi_coalesce_pairs`
/// pair (JUMP→LABEL coalescing); LABEL op args; `InlinedRegionSpan`
/// input args (region entry).
///
/// CALL_ASSEMBLER args and `GUARD_NOT_FORCED` fail args stay in the homed
/// set and take an index from the free list. Their runtime reads sit
/// inside `[def_pos, last_use]`: `emit_force_arm` and `WasmBackend::force`
/// run during the preceding call, before the guard; the guard's deopt
/// read is at the guard index; the CA arm (`emit_resolve` of arg 0)
/// resolves args at the CA index; `take_free` releases a home only when
/// `last_use` is strictly less than the current op index.
///
/// Keyed by value id (`OpRef::raw()` / input `index`), which is the dense
/// `[0, num_vars)` value-id space; a flat vector indexed by that id is the
/// natural fit — no hashing, and iteration is
/// in id order, so the emitted module stays deterministic without sorting. The
/// `is_constant` guard lives in one place (`home`): a constant `raw()` is a
/// distinct namespace that must never alias a value's home.
struct RefHomes {
    /// `by_id[raw] = home index`, or `NONE` where the value is not a Ref home.
    /// Sized to the last Ref id; queries for higher ids miss via `get`.
    by_id: Vec<u32>,
    len: usize,
}

impl RefHomes {
    const NONE: u32 = u32::MAX;

    fn bind(by_id: &mut Vec<u32>, id: u32, home: u32) {
        let i = id as usize;
        if i >= by_id.len() {
            by_id.resize(i + 1, Self::NONE);
        }
        if by_id[i] == Self::NONE {
            by_id[i] = home;
        }
    }

    fn assign(by_id: &mut Vec<u32>, next: &mut u32, id: u32) {
        if by_id.get(id as usize).copied().unwrap_or(Self::NONE) != Self::NONE {
            return;
        }
        let home = *next;
        *next += 1;
        Self::bind(by_id, id, home);
    }

    fn flag_set(flags: &mut Vec<bool>, id: u32) {
        let i = id as usize;
        if i >= flags.len() {
            flags.resize(i + 1, false);
        }
        flags[i] = true;
    }

    fn is_flag(flags: &[bool], id: u32) -> bool {
        flags.get(id as usize).copied().unwrap_or(false)
    }

    fn take_free(free: &mut BinaryHeap<Reverse<u32>>, next: &mut u32) -> u32 {
        match free.pop() {
            Some(Reverse(h)) => h,
            None => {
                let h = *next;
                *next += 1;
                h
            }
        }
    }

    fn collect(
        inputargs: &[InputArgRc],
        ops: &[Op],
        include_ca_collects: bool,
        forced_refs: &[OpRef],
        regions: &[InlinedRegionSpan],
    ) -> Self {
        let liveness = HomeLiveness::collect_with_regions(inputargs, ops, regions);
        let collect_positions = collecting_call_positions(ops, include_ca_collects);
        let ref_values = RefValues::collect(inputargs, ops);
        let phi_pairs = jump_phi_coalesce_pairs(ops);

        let mut homed = Vec::new();
        for ia in inputargs {
            if ia.tp.get() == Type::Ref && liveness.live_across_any(ia.index, &collect_positions) {
                Self::flag_set(&mut homed, ia.index);
            }
        }
        for op in ops {
            if let Some(id) = result_value_raw(op) {
                if op.result_type() == Type::Ref && liveness.live_across_any(id, &collect_positions)
                {
                    Self::flag_set(&mut homed, id);
                }
            }
        }
        if include_ca_collects {
            // The CA arm allocates its callee frame before it resolves this
            // CALL_ASSEMBLER's arguments. Those Ref operands are used at (not
            // after) this op, so ordinary `live_across` deliberately excludes
            // them; they nevertheless need homes through the prior allocation.
            for op in ops.iter().filter(|op| op.opcode.is_call_assembler()) {
                for arg in op.getarglist() {
                    let arg = arg.to_opref();
                    if ref_values.contains(arg) {
                        Self::flag_set(&mut homed, arg.raw());
                    }
                }
            }
        }
        // `store_force_descr` publishes the bracketing guard's fail arguments
        // into the frame and leaves the bracket armed past the op, so a force
        // arriving later is what reads them; x86 keeps that guard's gcmap as
        // `finish_gcmap` for the same reason.  Ordinary liveness stops at the
        // guard — nothing consumes them after it — so a Ref that crosses no
        // collecting call would take no home, and its raw pointer would have
        // to go into the untraced force words.  Give every one of them a
        // traced home for `ForceLoc::Home` to name instead.
        for op in ops
            .iter()
            .filter(|op| matches!(op.opcode, OpCode::GuardNotForced | OpCode::GuardNotForced2))
        {
            for arg in exit_fail_args(op) {
                if ref_values.contains(arg) {
                    Self::flag_set(&mut homed, arg.raw());
                }
            }
        }
        // Resume-at-LABEL Ref captures must also have an ordinary home.  The
        // high capture slot preserves the value while another bridge executes
        // on this frame; the ordinary home participates in the existing
        // post-collection local reload machinery once the target resumes.
        for &r in forced_refs {
            if ref_values.contains(r) {
                Self::flag_set(&mut homed, r.raw());
            }
        }

        let mut pinned = Vec::new();
        for ia in inputargs {
            Self::flag_set(&mut pinned, ia.index);
        }
        for op in ops.iter().filter(|op| op.opcode == OpCode::GuardNotForced2) {
            for arg in exit_fail_args(op) {
                if let Some(id) = value_box_raw(arg) {
                    Self::flag_set(&mut pinned, id);
                }
            }
        }
        for &r in forced_refs {
            if let Some(id) = value_box_raw(r) {
                Self::flag_set(&mut pinned, id);
            }
        }
        for &(jid, lid) in &phi_pairs {
            Self::flag_set(&mut pinned, jid);
            Self::flag_set(&mut pinned, lid);
        }
        for op in ops.iter().filter(|op| op.opcode == OpCode::Label) {
            for arg in op.getarglist() {
                if let Some(id) = value_box_raw(arg.to_opref()) {
                    Self::flag_set(&mut pinned, id);
                }
            }
        }
        for region in regions {
            for &id in &region.inputarg_ids {
                Self::flag_set(&mut pinned, id);
            }
        }

        let mut by_id = Vec::new();
        let mut next = 0u32;
        // Pinned homes first, in the same visit order as the previous
        // one-index-per-value assignment, so the dedicated slots are
        // deterministic and never enter the recycled free list.
        for ia in inputargs {
            if Self::is_flag(&homed, ia.index) && Self::is_flag(&pinned, ia.index) {
                Self::assign(&mut by_id, &mut next, ia.index);
            }
        }
        for op in ops {
            if let Some(id) = result_value_raw(op)
                && Self::is_flag(&homed, id)
                && Self::is_flag(&pinned, id)
            {
                Self::assign(&mut by_id, &mut next, id);
            }
        }
        for op in ops.iter().filter(|op| op.opcode == OpCode::GuardNotForced2) {
            for arg in exit_fail_args(op) {
                if ref_values.contains(arg) {
                    Self::assign(&mut by_id, &mut next, arg.raw());
                }
            }
        }
        for &r in forced_refs {
            if ref_values.contains(r) {
                Self::assign(&mut by_id, &mut next, r.raw());
            }
        }

        let mut free: BinaryHeap<Reverse<u32>> = BinaryHeap::new();
        let mut bound: Vec<(u32, i32)> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let at = i as i32;
            let mut k = 0;
            while k < bound.len() {
                if bound[k].1 < at {
                    free.push(Reverse(bound[k].0));
                    bound.swap_remove(k);
                } else {
                    k += 1;
                }
            }
            let Some(id) = result_value_raw(op) else {
                continue;
            };
            if !Self::is_flag(&homed, id) || Self::is_flag(&pinned, id) {
                continue;
            }
            let already = by_id.get(id as usize).copied().unwrap_or(Self::NONE);
            if already != Self::NONE {
                continue;
            }
            let home = Self::take_free(&mut free, &mut next);
            Self::bind(&mut by_id, id, home);
            bound.push((home, liveness.last_use(id)));
        }

        // Same JUMP→LABEL coloring as ValueLocals: one home for the
        // coalesced pair so the next collecting site's
        // `emit_store_site_homes` (`before_call` / `_sync_var_to_stack`)
        // writes the slot the next iteration reloads.
        for (jid, lid) in phi_pairs {
            let j = jid as usize;
            let l = lid as usize;
            let jh = by_id.get(j).copied().unwrap_or(Self::NONE);
            let lh = by_id.get(l).copied().unwrap_or(Self::NONE);
            match (jh != Self::NONE, lh != Self::NONE) {
                (true, true) => {
                    if j < by_id.len() {
                        by_id[j] = lh;
                    }
                }
                (false, true) => {
                    if j >= by_id.len() {
                        by_id.resize(j + 1, Self::NONE);
                    }
                    by_id[j] = lh;
                }
                (true, false) => {
                    if l >= by_id.len() {
                        by_id.resize(l + 1, Self::NONE);
                    }
                    by_id[l] = jh;
                }
                (false, false) => {}
            }
        }

        // Homed values that are not an op result, not an inputarg, and not
        // otherwise pinned never enter the linear scan. Give each a fresh
        // dedicated index so they still have a home.
        for (id, flagged) in homed.iter().enumerate() {
            if !*flagged {
                continue;
            }
            let id = id as u32;
            if by_id.get(id as usize).copied().unwrap_or(Self::NONE) != Self::NONE {
                continue;
            }
            Self::assign(&mut by_id, &mut next, id);
        }
        RefHomes {
            by_id,
            len: next as usize,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    /// Home index of value id `id` (caller guarantees it is a value, not a
    /// constant — e.g. an input-arg index).
    fn home_id(&self, id: u32) -> Option<u32> {
        match self.by_id.get(id as usize) {
            Some(&h) if h != Self::NONE => Some(h),
            _ => None,
        }
    }

    /// Home index of `v`, or `None` if it is a constant, a void op, or not a Ref home.
    fn home(&self, v: OpRef) -> Option<u32> {
        value_box_raw(v).and_then(|id| self.home_id(id))
    }

    /// `(value id, home index)` pairs in id order (deterministic).
    fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.by_id
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, h)| h != Self::NONE)
            .map(|(id, h)| (id as u32, h))
    }
}

#[derive(Clone, Copy)]
enum LabelCaptureStorage {
    /// Absolute frame value-slot index (slot zero is the fail index).
    ValueSlot(usize),
    /// Ordinal within the high, GC-rooted LABEL-capture home region.
    RefSlot(usize),
}

/// Backend-only preservation plan for values that remain live across a peeled
/// LABEL without appearing in that LABEL's semantic argument list. The x86
/// assembler keeps such values in the JITFRAME; wasm locals disappear on a
/// tail-call re-entry, so we store them in the source prefix that
/// `FrameGeometry::extend` keeps.
struct LabelResumeData {
    per_label: Vec<Vec<OpRef>>,
    uncapturable: Vec<bool>,
    capture_by_id: Vec<Option<LabelCaptureStorage>>,
    captured_refs: Vec<OpRef>,
    scalar_slots: usize,
    ref_slots: usize,
}

/// Where one inlined bridge region starts in a merged analysis stream, and
/// which value ids carry that region's own live-ins.
struct InlinedRegionSpan {
    ops_start: usize,
    /// See [`InlinedBridge::param_dispatch`].
    param_dispatch: bool,
    /// See [`InlinedBridge::gc_table_base`].
    gc_table_base: u32,
    inputarg_ids: Vec<u32>,
}

impl InlinedRegionSpan {
    /// The regions occupy the tail of the merged stream in `inlined_bridges`
    /// order, so their starts run back from the end of `ops`. `bridges` must be
    /// the rebased copies the merged stream was built from, so the recorded ids
    /// are the ids that stream reads.
    fn collect(ops_len: usize, bridges: &[InlinedBridge]) -> Vec<Self> {
        let mut start =
            ops_len.saturating_sub(bridges.iter().map(|bridge| bridge.ops.len()).sum::<usize>());
        bridges
            .iter()
            .map(|bridge| {
                let span = Self {
                    ops_start: start,
                    param_dispatch: bridge.param_dispatch,
                    gc_table_base: bridge.gc_table_base,
                    inputarg_ids: bridge.inputargs.iter().map(|ia| ia.index).collect(),
                };
                start += bridge.ops.len();
                span
            })
            .collect()
    }

    /// Bridge-entry convention of the exit at `op_idx` of the merged stream:
    /// that of the region holding it, or `owner` ahead of the first region.
    fn param_dispatch_at(spans: &[Self], owner: bool, op_idx: usize) -> bool {
        spans
            .iter()
            .rev()
            .find(|span| span.ops_start <= op_idx)
            .map_or(owner, |span| span.param_dispatch)
    }

    /// Base of the GC table the operation at `op_idx` was compiled against.
    fn gc_table_base_at(spans: &[Self], owner: u32, op_idx: usize) -> u32 {
        spans
            .iter()
            .rev()
            .find(|span| span.ops_start <= op_idx)
            .map_or(owner, |span| span.gc_table_base)
    }
}

impl LabelResumeData {
    fn collect(inputargs: &[InputArgRc], ops: &[Op]) -> Self {
        Self::collect_with_regions(inputargs, ops, &[], inputargs.len())
    }

    fn collect_with_regions(
        inputargs: &[InputArgRc],
        ops: &[Op],
        regions: &[InlinedRegionSpan],
        entry_arity: usize,
    ) -> Self {
        let (_, num_vars) = collect_guards_and_vars(inputargs, ops);
        let ref_values = RefValues::collect(inputargs, ops);
        let normal_value_slots = normal_frame_value_slots_for(inputargs, ops, entry_arity);
        let mut has_producer = vec![false; num_vars as usize];
        let mut is_input = vec![false; num_vars as usize];
        for ia in inputargs {
            if let Some(v) = is_input.get_mut(ia.index as usize) {
                *v = true;
            }
        }
        for op in ops {
            if let Some(id) = result_value_raw(op)
                && let Some(v) = has_producer.get_mut(id as usize)
            {
                *v = true;
            }
            if op.opcode == OpCode::Label {
                for a in op.getarglist().iter() {
                    let opref = a.to_opref();
                    // Peeled InputArgRef live-ins are real LABEL params.
                    // A producerless RefOp is a residual virtualizable slot.
                    if opref != OpRef::NONE
                        && !opref.is_constant()
                        && !matches!(opref, OpRef::RefOp(_))
                        && let Some(v) = has_producer.get_mut(opref.raw() as usize)
                    {
                        *v = true;
                    }
                }
            }
        }
        let mut per_label = Vec::new();
        let mut uncapturable = Vec::new();

        // Only the labels the entry dispatch can land on need a capture plan;
        // an in-body label is never resumed, so reserving frame slots for its
        // live-ins would only inflate the published frame.
        let resumable = resumable_label_count(ops);
        for (label_pos, label) in ops
            .iter()
            .enumerate()
            .filter(|(_, op)| op.opcode == OpCode::Label)
            .take(resumable)
        {
            let mut available = vec![false; num_vars as usize];
            let mut defined_before = vec![false; num_vars as usize];
            // Producer-less int/float ids are Const operands (`is_constant`)
            // and need no frame capture. A producerless LABEL RefOp is a
            // residual virtualizable slot — wasm would bind it to a null
            // local. Peeled InputArgRef live-ins stay defined at the LABEL.
            let mut unbound_label_ref = vec![false; num_vars as usize];
            for op in ops {
                if op.opcode != OpCode::Label {
                    continue;
                }
                for a in op.getarglist() {
                    let opref = a.to_opref();
                    if opref == OpRef::NONE
                        || opref.is_constant()
                        || !matches!(opref, OpRef::RefOp(_))
                    {
                        continue;
                    }
                    let id = opref.raw() as usize;
                    if !has_producer.get(id).copied().unwrap_or(false)
                        && !is_input.get(id).copied().unwrap_or(false)
                        && let Some(v) = unbound_label_ref.get_mut(id)
                    {
                        *v = true;
                    }
                }
            }
            for (id, produced) in has_producer.iter().copied().enumerate() {
                if !produced && !is_input[id] && !unbound_label_ref[id] {
                    available[id] = true;
                    defined_before[id] = true;
                }
            }
            for ia in inputargs {
                if let Some(v) = defined_before.get_mut(ia.index as usize) {
                    *v = true;
                }
            }
            for op in &ops[..label_pos] {
                if let Some(id) = result_value_raw(op)
                    && let Some(v) = defined_before.get_mut(id as usize)
                {
                    *v = true;
                }
            }
            for arg in label.getarglist() {
                if let Some(id) = value_box_raw(arg.to_opref())
                    && let Some(v) = available.get_mut(id as usize)
                {
                    *v = true;
                }
            }
            // An appended region's live-ins reach it only through the
            // guard-fail branch that is the region's sole predecessor, and that
            // branch assigns them. Nothing the entry dispatch can land on
            // reaches a region's first read without passing it, so those ids
            // are dead until written here. Treating them as live would reserve
            // one frame slot per region live-in at every resumable
            // label, and the resume loader would reload a value the guard
            // overwrites before anything reads it.
            for region in regions {
                if region.ops_start <= label_pos {
                    continue;
                }
                for &id in &region.inputarg_ids {
                    if let Some(v) = available.get_mut(id as usize) {
                        *v = true;
                    }
                }
            }

            let mut missing = Vec::new();
            let mut bad = false;
            // An appended region is not a predecessor of this label's
            // resume. Its body reads would only reserve extra slots
            // the resume loader never reloads — the guard-fail branch
            // is the region's sole predecessor.
            let scan_end = regions
                .iter()
                .filter(|region| region.ops_start > label_pos)
                .map(|region| region.ops_start)
                .min()
                .unwrap_or(ops.len());
            for op in &ops[label_pos + 1..scan_end] {
                let mut reads: Vec<OpRef> = op.getarglist().iter().map(|a| a.to_opref()).collect();
                if let Some(failargs) = op.getfailargs() {
                    reads.extend(failargs.iter().map(|a| a.to_opref()));
                }
                for r in reads {
                    let Some(id) = value_box_raw(r) else {
                        continue;
                    };
                    let id = id as usize;
                    if !available.get(id).copied().unwrap_or(false) {
                        if !defined_before.get(id).copied().unwrap_or(false) {
                            bad = true;
                            continue;
                        }
                        missing.push(r);
                        if let Some(v) = available.get_mut(id) {
                            *v = true;
                        }
                    }
                }
                if let Some(id) = result_value_raw(op)
                    && let Some(v) = available.get_mut(id as usize)
                {
                    *v = true;
                }
            }
            per_label.push(missing);
            uncapturable.push(bad);
        }

        let mut capture_by_id = vec![None; num_vars as usize];
        let mut captured_refs = Vec::new();
        let mut scalar_slots = 0usize;
        let mut ref_slots = 0usize;
        for &r in per_label.iter().flatten() {
            let id = r.raw() as usize;
            if capture_by_id[id].is_some() {
                continue;
            }
            let storage = if ref_values.contains(r) {
                captured_refs.push(r);
                let slot = LabelCaptureStorage::RefSlot(ref_slots);
                ref_slots += 1;
                slot
            } else {
                let slot = LabelCaptureStorage::ValueSlot(normal_value_slots + scalar_slots);
                scalar_slots += 1;
                slot
            };
            capture_by_id[id] = Some(storage);
        }

        Self {
            per_label,
            uncapturable,
            capture_by_id,
            captured_refs,
            scalar_slots,
            ref_slots,
        }
    }

    fn storage(&self, r: OpRef) -> Option<LabelCaptureStorage> {
        value_box_raw(r).and_then(|id| self.capture_by_id.get(id as usize).copied().flatten())
    }

    fn shortage(&self, frame: FrameGeometry) -> Option<super::FrameShortage> {
        if self.ref_slots > frame.label_ref_slots {
            return Some(super::FrameShortage::new(
                super::FrameShortageKind::LabelResumeRefSlots,
                self.ref_slots,
                frame.label_ref_slots,
            ));
        }
        for storage in self.capture_by_id.iter().flatten() {
            match storage {
                LabelCaptureStorage::ValueSlot(slot) if *slot >= frame.value_slots => {
                    return Some(super::FrameShortage::new(
                        super::FrameShortageKind::LabelResumeCaptureSlots,
                        slot + 1,
                        frame.value_slots,
                    ));
                }
                LabelCaptureStorage::RefSlot(slot) if *slot >= frame.label_ref_slots => {
                    return Some(super::FrameShortage::new(
                        super::FrameShortageKind::LabelResumeCaptureSlots,
                        slot + 1,
                        frame.label_ref_slots,
                    ));
                }
                LabelCaptureStorage::ValueSlot(_) | LabelCaptureStorage::RefSlot(_) => {}
            }
        }
        None
    }

    fn supported_by(&self, frame: FrameGeometry) -> bool {
        self.shortage(frame).is_none()
    }

    fn frame_offset(&self, storage: LabelCaptureStorage, frame: FrameGeometry) -> u64 {
        match storage {
            LabelCaptureStorage::ValueSlot(slot) => frame.capture_value_ofs(slot),
            LabelCaptureStorage::RefSlot(slot) => {
                frame.home_slot_base + (frame.ordinary_home_slots() + slot) as u64 * SLOT_SIZE
            }
        }
    }
}

/// Number of Ref-home slots a trace with these `inputargs`/`ops` reserves,
/// matching the `num_ref_homes` [`build_wasm_module`] returns. Lets a CA-arena
/// caller size the callee frame and the GC walker for a (wider) bridge's home
/// region before codegen runs.
pub fn count_ref_homes(inputargs: &[InputArgRc], ops: &[Op]) -> usize {
    // This pre-sizing query is used for CA bridges before `CaParams` exists, so
    // count CALL_ASSEMBLER as a collecting position to match CA codegen.
    let resume = LabelResumeData::collect(inputargs, ops);
    RefHomes::collect(inputargs, ops, true, &resume.captured_refs, &[]).len()
}

/// Number of high GC-rooted homes reserved exclusively for LABEL live-ins.
pub fn label_ref_capture_slots(inputargs: &[InputArgRc], ops: &[Op]) -> usize {
    LabelResumeData::collect(inputargs, ops).ref_slots
}

/// Mark the homes this module initializes: the used ordinary prefix and the
/// LABEL-capture tail. Unused reserved words stay unmarked so recycled
/// nursery bytes are not traced. assembler.py writes `jf_gcmap` for live
/// slots only.
pub fn build_home_gcmap(
    frame: FrameGeometry,
    used_ordinary: usize,
    used_labels: usize,
) -> Box<[usize]> {
    let sign = std::mem::size_of::<isize>();
    let bits_per_word = std::mem::size_of::<usize>() * 8;
    let prefix = frame.prefix_ordinary_homes.min(frame.ordinary_home_slots());
    let ordinary = used_ordinary.min(frame.addressable_ordinary_homes());
    let in_prefix = ordinary.min(prefix);
    let label_base = frame.ordinary_home_slots();
    let label_n = used_labels.min(frame.label_ref_slots);
    if ordinary == 0 && label_n == 0 {
        // One empty data word: a non-null jf_gcmap that traces nothing.
        return vec![1usize, 0usize].into_boxed_slice();
    }
    let mut offsets = Vec::new();
    for h in 0..in_prefix {
        offsets.push(frame.home_slot_base as usize + h * 8);
    }
    for h in prefix..ordinary {
        offsets.push(frame.home_ofs(h as u64) as usize);
    }
    for h in label_base..label_base + label_n {
        offsets.push(frame.home_slot_base as usize + h * 8);
    }
    let last_index = offsets.iter().copied().max().unwrap_or(0) / sign;
    let num_words = last_index / bits_per_word + 1;
    let mut buf = vec![0usize; 1 + num_words];
    buf[0] = num_words;
    for offset in offsets {
        let index = offset / sign;
        buf[1 + index / bits_per_word] |= 1usize << (index % bits_per_word);
    }
    buf.into_boxed_slice()
}

/// Item index of ordinary Ref home `home`. Tail homes go through
/// [`FrameGeometry::home_ofs`]; prefix homes stay at `home_slot_base`.
fn home_item_index(frame: FrameGeometry, home: u32) -> u32 {
    let sign = std::mem::size_of::<isize>();
    (frame.home_ofs(home as u64) as usize / sign) as u32
}

/// `jf_frame` item of a FINISH's Ref result: value slot 0.
const FINISH_RESULT_ITEM: u32 = (FRAME_SLOT_BASE as usize / std::mem::size_of::<isize>()) as u32;

/// `BaseAssembler.gcmap_for_finish`: marks the result only. The `jf_descr` of a
/// finished frame keeps no loop, so this map belongs to none.
pub(crate) static GCMAP_FOR_FINISH: [usize; 2] = [1, 1 << FINISH_RESULT_ITEM];

/// Intern equal bitmaps so each distinct map of one build is parked once.
struct ParkedGcmaps {
    sink: usize,
    cached: Vec<(Box<[usize]>, i64)>,
}

impl ParkedGcmaps {
    fn new(sink: usize) -> Self {
        ParkedGcmaps {
            sink,
            cached: Vec::new(),
        }
    }

    fn intern(&mut self, mut indices: Vec<u32>) -> i64 {
        if indices.is_empty() {
            return 0;
        }
        indices.sort_unstable();
        indices.dedup();
        let map = gcmap_for_item_indices(&indices);
        for (bits, ptr) in &self.cached {
            if bits.as_ref() == map.as_ref() {
                return *ptr;
            }
        }
        let ptr = crate::release::park_gcmap(self.sink, map.clone()) as i64;
        self.cached.push((map, ptr));
        ptr
    }
}

/// CALL-range helpers whose emission arms never invoke a callee.
/// `CheckMemoryError` is an inline null/exit test (`assembler.py`
/// `genop_discard_check_memory_error`); `RecordKnownResult` is optimizer
/// metadata and emits nothing. Shared with [`has_trampoline_calls`].
fn call_emits_no_callee(opcode: OpCode) -> bool {
    matches!(opcode, OpCode::CheckMemoryError | OpCode::RecordKnownResult)
}

/// Residual call, malloc, or CALL_ASSEMBLER that can collect. Excludes
/// [`call_emits_no_callee`]: those opcodes sit in the CALL range and
/// `call_can_collect` conservatively answers true without a descr, but
/// neither arm is a safepoint.
fn collecting_site(op: &Op) -> bool {
    (op.opcode.is_call() && !call_emits_no_callee(op.opcode) && call_can_collect(op))
        || op.opcode.is_malloc()
        || op.opcode.is_call_assembler()
}

/// First [`collecting_site`] in `ops[start..end]`, or `i32::MAX` if none.
fn first_collecting_in(ops: &[Op], start: usize, end: usize) -> i32 {
    let end = end.min(ops.len());
    if start >= end {
        return i32::MAX;
    }
    ops[start..end]
        .iter()
        .position(collecting_site)
        .and_then(|k| i32::try_from(start + k).ok())
        .unwrap_or(i32::MAX)
}

/// First op index at which each value id's home has been stored.
///
/// `regalloc.py` `get_gcmap` marks a slot only while a live box is bound
/// there. `before_call` / `_sync_var_to_stack` write those slots immediately
/// before a collecting call. `assembler.py` `_build_malloc_slowpath`
/// `_push_all_regs_to_frame` does the same on overflow. Built in one pass:
/// an input is stored before op 0 (entry loader); an inlined region's
/// live-in at the first [`collecting_site`] in `[ops_start, region_end)`
/// (`i32::MAX` if none) — the region move writes locals only; a producer
/// at the first collecting site after its def; a LABEL arg at the first
/// collecting site after *that* LABEL (`i32::MAX` if none). The keyed
/// LABEL resume loader and [`emit_label_capture_restore`] still store
/// ordinary homes; JUMP fall-through skips the loader, so those writes do
/// not count as "stored" on the back edge. "Stored before `at`" is
/// `store_index <= at`, so the map at site `S` includes the values whose
/// store dominates `S`. [`emit_store_site_homes`] writes
/// `site_store_homes ⊆ site_live_homes`: a later site on the same
/// straight-line path skips a home already sitting in its frame slot
/// (`_sync_var_to_stack` / `before_call`).
struct LabelArgStore {
    label_pos: usize,
    first_collect: i32,
    args: Vec<u32>,
}

struct HomeStoreAt {
    /// `i32::MAX` — the home is never stored.
    at: Vec<i32>,
    /// Per LABEL: first collecting site after that LABEL, and the args
    /// it rebinds. Overlay on [`Self::stored_before`]: the latest LABEL
    /// at or before `at` that lists `raw` wins over [`Self::threshold`].
    labels: Vec<LabelArgStore>,
}

impl HomeStoreAt {
    fn build(inputargs: &[InputArgRc], ops: &[Op], regions: &[InlinedRegionSpan]) -> Self {
        let mut at = Vec::new();
        let note = |at: &mut Vec<i32>, id: u32, when: i32| {
            let i = id as usize;
            if i >= at.len() {
                at.resize(i + 1, i32::MAX);
            }
            if at[i] == i32::MAX {
                at[i] = when;
            }
        };
        for ia in inputargs {
            note(&mut at, ia.index, 0);
        }
        // Region live-ins override a function input: the id is not stored on
        // the entry path. The region move writes locals only
        // (`regalloc.py` `_sync_var_to_stack` / `before_call` at the first
        // in-region collecting site, `assembler.py` `_build_malloc_slowpath`
        // on overflow), so date them there rather than at `ops_start`.
        for (r, region) in regions.iter().enumerate() {
            let end = regions
                .get(r + 1)
                .map(|later| later.ops_start)
                .unwrap_or(ops.len());
            let when = first_collecting_in(ops, region.ops_start, end);
            for &id in &region.inputarg_ids {
                let i = id as usize;
                if i >= at.len() {
                    at.resize(i + 1, i32::MAX);
                }
                at[i] = when;
            }
        }
        for (i, op) in ops.iter().enumerate() {
            let Some(id) = result_value_raw(op) else {
                continue;
            };
            let when = first_collecting_in(ops, i + 1, ops.len());
            note(&mut at, id, when);
        }
        let mut labels = Vec::new();
        for (label_pos, op) in ops.iter().enumerate() {
            if op.opcode != OpCode::Label {
                continue;
            }
            let args: Vec<u32> = op
                .getarglist()
                .iter()
                .filter_map(|a| value_box_raw(a.to_opref()))
                .collect();
            if args.is_empty() {
                continue;
            }
            labels.push(LabelArgStore {
                label_pos,
                first_collect: first_collecting_in(ops, label_pos + 1, ops.len()),
                args,
            });
        }
        Self { at, labels }
    }

    fn threshold(&self, raw: u32) -> i32 {
        self.at.get(raw as usize).copied().unwrap_or(i32::MAX)
    }

    /// Latest LABEL at or before `at_op` that lists `raw`.
    fn last_label_for(&self, raw: u32, at_op: usize) -> Option<&LabelArgStore> {
        self.labels
            .iter()
            .rev()
            .find(|label| label.label_pos <= at_op && label.args.contains(&raw))
    }

    /// Op index at which `raw`'s home is first stored on the path that
    /// reaches `at_op`. A LABEL arg uses that LABEL's first collecting
    /// site, not the entry-loader date of 0: JUMP fall-through skips the
    /// resume loader, so the home still holds the pre-JUMP value until
    /// the next `emit_store_site_homes`.
    fn store_index(&self, raw: u32, at_op: usize) -> i32 {
        if let Some(label) = self.last_label_for(raw, at_op) {
            label.first_collect
        } else {
            self.threshold(raw)
        }
    }

    fn stored_before(&self, raw: u32, at_op: usize) -> bool {
        self.store_index(raw, at_op) <= i32::try_from(at_op).unwrap_or(i32::MAX)
    }
}

/// `get_gcmap` marks a frame slot only when a live Ref binding is in it.
/// An inlined region is a separate entry: only stores inside the region
/// have written the slot (`before_call` / `_sync_var_to_stack` /
/// `_build_malloc_slowpath`). A LABEL does not clear homes. JUMP
/// fall-through leaves the home holding the pre-JUMP value until the
/// first collecting site after that LABEL; the resume loader (plus
/// capture restore) rewrites the same ordinary homes on the resume path
/// only.
fn ref_home_stored_for_site(
    raw: u32,
    at: usize,
    store_at: &HomeStoreAt,
    ops: &[Op],
    regions: &[InlinedRegionSpan],
) -> bool {
    if let Some(region) = regions.iter().rev().find(|region| at >= region.ops_start) {
        let end = regions
            .iter()
            .find(|later| later.ops_start > region.ops_start)
            .map(|later| later.ops_start)
            .unwrap_or(ops.len());
        if at < end {
            let t = store_at.store_index(raw, at);
            return t != i32::MAX && (t as usize) >= region.ops_start && (t as usize) <= at;
        }
    }
    store_at.stored_before(raw, at)
}

/// `(value id, home index)` pairs `get_gcmap` marks at `at`: Ref homes live
/// across the op whose store dominates it. Id order matches `RefHomes::iter`.
/// The parked bitmap and the post-call reload both use this vec, so a reload
/// never reads a slot the map did not trace.
fn site_live_homes(
    ref_homes: &RefHomes,
    liveness: &HomeLiveness,
    store_at: &HomeStoreAt,
    ops: &[Op],
    regions: &[InlinedRegionSpan],
    at: usize,
) -> Vec<(u32, u32)> {
    let mut homes = Vec::new();
    for (raw, h) in ref_homes.iter() {
        if !liveness.live_across(raw, at) {
            continue;
        }
        if !ref_home_stored_for_site(raw, at, store_at, ops, regions) {
            continue;
        }
        homes.push((raw, h));
    }
    homes
}

/// One parked pointer per op, plus the `(raw, home)` list that pointer marks.
/// `0` is not a collecting site, or the exact `get_gcmap` set is empty.
/// Identical bitmaps share one pointer. The home list is what
/// [`emit_reload_refs_from_homes`] reloads.
fn build_site_gcmaps(
    frame: FrameGeometry,
    ref_homes: &RefHomes,
    liveness: &HomeLiveness,
    store_at: &HomeStoreAt,
    ops: &[Op],
    regions: &[InlinedRegionSpan],
    sink: usize,
    park: bool,
) -> (Vec<i64>, Vec<Vec<(u32, u32)>>) {
    let mut parked = ParkedGcmaps::new(sink);
    let mut ptrs = Vec::with_capacity(ops.len());
    let mut homes = Vec::with_capacity(ops.len());
    for (at, op) in ops.iter().enumerate() {
        if !collecting_site(op) {
            ptrs.push(0);
            homes.push(Vec::new());
            continue;
        }
        let live = site_live_homes(ref_homes, liveness, store_at, ops, regions, at);
        let ptr = if park {
            let indices = live
                .iter()
                .map(|&(_, h)| home_item_index(frame, h))
                .collect();
            parked.intern(indices)
        } else {
            0
        };
        ptrs.push(ptr);
        homes.push(live);
    }
    (ptrs, homes)
}

/// True when this op's `emit_store_site_homes` runs on the straight-line
/// path. Nursery overflow (`assembler.py` `_build_malloc_slowpath`) and
/// `CondCall*` taken arms store only inside an `if`; those sites never
/// make a home clean for a later site. `New`/`NewArray*` are rewritten
/// before emit; `CallMallocNurseryVarsizeHeaderless` is declined.
fn site_store_runs_unconditionally(op: &Op, nursery: bool) -> bool {
    if !collecting_site(op) {
        return false;
    }
    match op.opcode {
        OpCode::CondCallN
        | OpCode::CondCallValueI
        | OpCode::CondCallValueR
        | OpCode::CondCallGcWb
        | OpCode::CondCallGcWbArray => false,
        OpCode::CallMallocNursery => !nursery_malloc_overflow_only(op, nursery),
        OpCode::CallMallocNurseryHeaderless => !nursery_headerless_overflow_only(op, nursery),
        OpCode::CallMallocNurseryVarsize | OpCode::CallMallocNurseryVarsizeFrame => !nursery,
        OpCode::CallMallocNurseryVarsizeHeaderless
        | OpCode::New
        | OpCode::NewWithVtable
        | OpCode::NewArray
        | OpCode::NewArrayClear => false,
        _ => true,
    }
}

/// `CallMallocNursery` with a const size inlines `malloc_cond`; the helper
/// CALL and its home store sit on the overflow then-arm only.
fn nursery_malloc_overflow_only(op: &Op, nursery: bool) -> bool {
    nursery
        && const_operand_value(op.arg(0).to_opref())
            .and_then(|size| u32::try_from(size).ok())
            .is_some()
}

/// `CallMallocNurseryHeaderless` inlines when the size is a const bump.
fn nursery_headerless_overflow_only(op: &Op, nursery: bool) -> bool {
    nursery
        && const_operand_value(op.arg(0).to_opref())
            .and_then(aligned_varsize_frame_bump)
            .is_some()
}

/// Per-site store list: `site_store_homes(at) ⊆ site_live_homes(at)`.
///
/// x86 `regalloc.py` `_sync_var_to_stack` (from `before_call` /
/// `save_all_regs`) is a no-op when `frame_manager.get(v)` already names a
/// frame location. Wasm mirrors that: after an unconditional collecting
/// site stored home `h` for value `raw` and `emit_reload_refs_from_homes`
/// rewrote `raw`'s local from `h`, a later site on the same straight-line
/// path skips the STORE. The gcmap and the reload set stay
/// `site_live_homes`.
///
/// A LABEL op ends the scope for every value (JUMP fall-through rebinds
/// label args; dating already treats a LABEL as a rebinding point). An
/// inlined-region start ends the scope (the region move writes locals
/// only). A conditional site may skip a home already clean from an
/// earlier unconditional site and never makes a home clean.
///
/// The second list is per exit, in `fail_index` order: the homed fail args
/// whose home is not clean when the guard fails. `regalloc.py`
/// `locs_for_fail` names a spilled value by its frame location, so a
/// failing guard writes only the others.
fn build_site_store_homes(
    ops: &[Op],
    site_homes: &[Vec<(u32, u32)>],
    regions: &[InlinedRegionSpan],
    ref_homes: &RefHomes,
    value_types: &ValueLocals,
    nursery: bool,
) -> (Vec<Vec<(u32, u32)>>, Vec<Vec<(u32, u32)>>) {
    let mut clean: Vec<(u32, u32)> = Vec::new();
    let mut out = Vec::with_capacity(ops.len());
    let mut exits = Vec::new();
    for (at, op) in ops.iter().enumerate() {
        if op.opcode == OpCode::Label || regions.iter().any(|region| region.ops_start == at) {
            clean.clear();
        }
        if op.opcode.is_guard() || op.opcode == OpCode::Finish {
            let mut homes = live_failarg_homes(op, ref_homes);
            homes.retain(|home| !clean.contains(home));
            exits.push(homes);
        }
        if collecting_site(op) {
            let live = site_homes.get(at).map(Vec::as_slice).unwrap_or(&[]);
            let mut store = Vec::new();
            for &(raw, h) in live {
                if clean.contains(&(raw, h)) {
                    continue;
                }
                store.push((raw, h));
                // A different value occupying `h` (recycled home) drops
                // the previous occupant. Disjoint `[def_pos, last_use]`
                // plus pinned LABEL/region/phi homes keep two live ids
                // off one home; this is the closed form.
                clean.retain(|&(_, hh)| hh != h);
            }
            if site_store_runs_unconditionally(op, nursery) {
                for &(raw, h) in live {
                    if !clean.contains(&(raw, h)) {
                        clean.push((raw, h));
                    }
                }
            }
            out.push(store);
        } else {
            out.push(Vec::new());
        }
        // Result locals are written after this op's store/call. SAME_AS
        // is a location remap (`ValueLocals`); the local already holds
        // the value. A later def that shares a local (JUMP→LABEL
        // `jump_phi_coalesce_pairs`) invalidates the previous occupant.
        if !matches!(
            op.opcode,
            OpCode::SameAsI | OpCode::SameAsR | OpCode::SameAsF
        ) && let Some(id) = result_value_raw(op)
            && let Some(local) = value_types.mapped_local(id)
        {
            clean.retain(|&(raw, _)| raw == id || value_types.mapped_local(raw) != Some(local));
        }
    }
    (out, exits)
}

/// assembler.py `push_gcmap(..., store=True)`: one `i32.store`/`i64.store`
/// at `jf_gcmap`, addressed from the jitframe-base local. A `call` here
/// would spill every live wasm local. A straight-line path that already
/// holds `ptr` emits nothing; `pop_gcmap` still stores 0.
fn emit_push_gcmap(sink: &mut PeepSink<'_, '_>, ptr: i64) {
    if ptr == 0 || sink.gcmap_frame_local == 0 || sink.gcmap_known == ptr {
        return;
    }
    emit_gcmap_store(sink, ptr);
    sink.gcmap_known = ptr;
}

/// assembler.py `pop_gcmap`: one store of 0. Same no-call constraint as
/// [`emit_push_gcmap`]. Not elided: the call returns with the map still
/// installed, and the next straight-line push must see 0.
fn emit_pop_gcmap(sink: &mut PeepSink<'_, '_>) {
    if sink.gcmap_frame_local == 0 {
        return;
    }
    emit_gcmap_store(sink, 0);
    sink.gcmap_known = 0;
}

fn emit_gcmap_store(sink: &mut PeepSink<'_, '_>, ptr: i64) {
    use majit_backend::jitframe::{JF_GCMAP_OFS, SIZEOFSIGNED};
    sink.local_get(sink.gcmap_frame_local);
    if SIZEOFSIGNED == 4 {
        sink.i32_const(ptr as i32);
        sink.i32_store(memarg(JF_GCMAP_OFS as u64, 2));
    } else {
        sink.i64_const(ptr);
        sink.i64_store(memarg(JF_GCMAP_OFS as u64, 3));
    }
}

fn emit_push_site(sink: &mut PeepSink<'_, '_>, site_gcmap: &[i64], op_idx: usize) {
    let ptr = site_gcmap.get(op_idx).copied().unwrap_or(0);
    emit_push_gcmap(sink, ptr);
}

fn emit_pop_site(sink: &mut PeepSink<'_, '_>, site_gcmap: &[i64], op_idx: usize) {
    if site_gcmap.get(op_idx).copied().unwrap_or(0) != 0 {
        emit_pop_gcmap(sink);
    }
}

/// First free value position — one past the highest id any value reference in
/// the trace occupies (input args, op results, and every op argument).
/// `majit_gc::rewrite::remove_ref_constants` numbers the
/// `LoadFromGcTable` results it emits from here upward, so the operand
/// numbering the optimizer produced stays untouched. Same id set
/// `collect_guards_and_vars` sizes `num_vars` from, so the loads land inside
/// the locals the function declares.
pub fn next_value_pos(inputargs: &[InputArgRc], ops: &[Op]) -> u32 {
    collect_guards_and_vars(inputargs, ops).1
}

/// Positional frame slots required for a token's inputs and guard spills.
/// Slot zero is the fail index; the returned count therefore also gives the
/// first free slot for the call trampoline.
///
/// The GUARD_VALUE counter slot is reserved unconditionally, including for a
/// trace whose own guards spill nothing. A bridge runs in its source token's
/// frame, whose offsets froze when that token was compiled, and `compile_bridge`
/// refuses a bridge whose `frame_value_slots` exceeds `source_frame.value_slots`
/// — a refusal the guard descr makes permanent, so the guard blackholes
/// for the rest of the run. Reserving only when THIS trace spills would let a
/// loop with no GUARD_VALUE freeze a frame one slot too narrow for the first
/// bridge that promotes a value, which is the ordinary way a bridge acquires
/// one. Upstream never faces the question: `regalloc.py prepare_op_guard_value`
/// names a slot in the register save area `_push_all_regs_to_frame` writes at
/// every exit, so a slot always exists and no frame is ever sized for it.
fn normal_frame_value_slots(inputargs: &[InputArgRc], ops: &[Op]) -> usize {
    normal_frame_value_slots_for(inputargs, ops, inputargs.len())
}

/// Widest positional transfer a LABEL resume loader or a JUMP stores through
/// [`FrameGeometry::spill_slot_ofs`]. Entry and fail-arg spills are counted
/// separately.
fn positional_transfer_arity(ops: &[Op]) -> usize {
    ops.iter()
        .filter(|op| matches!(op.opcode, OpCode::Label | OpCode::Jump))
        .map(|op| op.num_args())
        .max()
        .unwrap_or(0)
}

fn normal_frame_value_slots_for(inputargs: &[InputArgRc], ops: &[Op], entry_arity: usize) -> usize {
    let (guards, _) = collect_guards_and_vars(inputargs, ops);
    let max_fail_args = guards
        .iter()
        .map(|g| live_fail_arg_count(g.meta_descr.as_ref(), g.fail_arg_refs.len()))
        .max()
        .unwrap_or(0);
    // `spill_slot_ofs(i)` is `FRAME_SLOT_BASE + i * SLOT_SIZE` in the prefix.
    // The dispatch key starts at `value_slots * SLOT_SIZE`, so arg `i` lands
    // on it when `i + 1 == value_slots`. Reserving the fail index, the
    // widest transfer, and the GUARD_VALUE counter keeps every such store
    // strictly below the key.
    let value_area = max_fail_args
        .max(entry_arity)
        .max(positional_transfer_arity(ops));
    1 + value_area + 1
}

/// The trace-wide GUARD_VALUE counter slot, or `None` when no guard needs one.
///
/// The first slot past the value area every exit writes into, so it is free in
/// every exit's layout, and `normal_frame_value_slots` reserves it.
fn counter_slot(inputargs: &[InputArgRc], ops: &[Op]) -> Option<usize> {
    let (guards, _) = collect_guards_and_vars(inputargs, ops);
    if guards.iter().all(|g| g.counter_value_spill.is_none()) {
        return None;
    }
    let max_fail_args = guards
        .iter()
        .map(|g| live_fail_arg_count(g.meta_descr.as_ref(), g.fail_arg_refs.len()))
        .max()
        .unwrap_or(0);
    Some(max_fail_args.max(inputargs.len()))
}

pub fn frame_value_slots(inputargs: &[InputArgRc], ops: &[Op]) -> usize {
    normal_frame_value_slots(inputargs, ops) + LabelResumeData::collect(inputargs, ops).scalar_slots
}

/// Whether a fail argument can need a force word ([`ForceLoc::Word`]). A Ref
/// box is read out of its home and a null out of nothing.
fn may_need_force_word(arg: OpRef) -> bool {
    if arg.is_none() {
        return false;
    }
    if arg.is_constant() {
        return !arg.as_const_ptr().is_some_and(|g| g.is_null());
    }
    arg.ty() != Some(Type::Ref)
}

/// Most force words one guard of the trace stores through
/// [`FrameGeometry::force_slot_ofs`]. Zero when the trace has no
/// `GUARD_NOT_FORCED` / `GUARD_NOT_FORCED_2`.
pub fn frame_force_slots(_inputargs: &[InputArgRc], ops: &[Op]) -> usize {
    ops.iter()
        .filter(|op| matches!(op.opcode, OpCode::GuardNotForced | OpCode::GuardNotForced2))
        .map(|op| {
            live_exit_fail_args(op)
                .into_iter()
                .filter(|&arg| may_need_force_word(arg))
                .count()
        })
        .max()
        .unwrap_or(0)
}

/// [`ForceLoc`] of each logical fail argument of `guard_op`. `undefined` is the
/// result of the call the guard brackets.
fn force_locs(
    guard_op: &Op,
    undefined: Option<u32>,
    ref_homes: &RefHomes,
    frame: FrameGeometry,
    const_tables: &ConstPtrTables,
    const_table_base: u32,
) -> Vec<ForceLoc> {
    let args = exit_fail_args(guard_op);
    let live = live_fail_arg_mask(guard_op.getdescr().as_ref(), args.len());
    let mut words = 0;
    args.into_iter()
        .zip(live)
        .map(|(arg, live)| {
            // Inline-Const failargs have no `raw()` index (`ConstPtr` panics).
            if !live
                || arg.is_none()
                || (!arg.is_constant() && undefined == Some(arg.raw()))
                || arg.as_const_ptr().is_some_and(|g| g.is_null())
            {
                return ForceLoc::Zero;
            }
            if let Some(home) = ref_homes.home(arg) {
                return ForceLoc::Home(frame.home_ofs(home as u64) as u32);
            }
            if let Some(g) = arg.as_const_ptr()
                && let Some((base, index)) = const_tables.slot(const_table_base, g.0)
            {
                return ForceLoc::GcTable(
                    base + index * std::mem::size_of::<majit_ir::GcRef>() as u32,
                );
            }
            assert!(
                may_need_force_word(arg),
                "a Ref fail argument of a force guard has a home: {arg:?}"
            );
            let word = ForceLoc::Word(frame.force_slot_ofs(words) as u32);
            words += 1;
            word
        })
        .collect()
}

/// `CondCallGcWb` / `CondCallGcWbArray` are the rewriter's already-decided
/// barrier ops (`rewrite.py gen_write_barrier` / `gen_write_barrier_array`);
/// the stored value is no longer on the op, so the base is `arg(0)`.
fn write_barrier_base(op: &Op, ref_values: &RefValues) -> Option<OpRef> {
    if matches!(op.opcode, OpCode::CondCallGcWb | OpCode::CondCallGcWbArray) {
        return Some(op.arg(0).to_opref());
    }
    let val = op.arg(ref_store_value_arg(op)?).to_opref();
    // `contains` returns false for constants, matching the gate's `not ConstPtr`.
    ref_values.contains(val).then(|| op.arg(0).to_opref())
}
/// `llsupport/gc.py WriteBarrierDescr` as the emitted barrier reads it, paired
/// with the addresses of the two helpers its arms call.
///
/// A zero `cards_set` is the collector saying it has no cards, which is the
/// gate `x86/assembler.py _write_barrier_fastpath` spells as
/// `if array and descr.jit_wb_cards_set`; the dynasm backends read the same
/// field off the same descriptor.
#[derive(Clone, Copy)]
pub struct WriteBarrierHelpers {
    /// `wasm_jit_write_barrier`, the `remember_young_pointer` entry point.
    pub fn_ptr: i64,
    /// `wasm_jit_write_barrier_from_array`, the
    /// `jit_remember_young_pointer_from_array` entry point.
    pub array_fn_ptr: i64,
    /// `jit_wb_if_flag_byteofs`: where the flag byte sits relative to the
    /// object pointer. Negative, because the header precedes the object.
    pub flag_byteofs: i32,
    /// `jit_wb_if_flag_singlebyte`.
    pub if_flag: u8,
    /// `jit_wb_cards_set_singlebyte`.
    pub cards_set: u8,
    /// `jit_wb_card_page_shift`.
    pub card_page_shift: u32,
}

impl WriteBarrierHelpers {
    /// Take the geometry from a collector's descriptor. The addresses are the
    /// backend's own exported helpers, so they are supplied separately.
    pub fn new(fn_ptr: i64, array_fn_ptr: i64, descr: &majit_gc::WriteBarrierDescr) -> Self {
        Self {
            fn_ptr,
            array_fn_ptr,
            flag_byteofs: descr.jit_wb_if_flag_byteofs,
            if_flag: descr.jit_wb_if_flag_singlebyte,
            cards_set: descr.jit_wb_cards_set_singlebyte as u8,
            card_page_shift: descr.jit_wb_card_page_shift,
        }
    }

    /// The geometry the running collector advertises, for a caller that has no
    /// descriptor in hand.
    pub fn for_current_gc(fn_ptr: i64, array_fn_ptr: i64) -> Self {
        Self::new(
            fn_ptr,
            array_fn_ptr,
            &majit_gc::WriteBarrierDescr::for_current_gc(),
        )
    }

    /// The `TEST8` mask: the TRACK_YOUNG_PTRS byte, widened to also catch
    /// CARDS_SET when this store can mark a card, so one test covers both
    /// arms (`_write_barrier_fastpath`: `mask = jit_wb_if_flag_singlebyte |
    /// -0x80`).
    fn flag_mask(&self, card_marking: bool) -> i32 {
        let mask = if card_marking {
            self.if_flag | self.cards_set
        } else {
            self.if_flag
        };
        i32::from(mask)
    }
}

/// Push the barrier flag byte, the operand of `TEST8 [obj + jit_wb_if_flag_byteofs]`.
fn emit_load_wb_flag_byte(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    wb: &WriteBarrierHelpers,
    base_ref: OpRef,
) {
    emit_resolve(sink, value_types, base_ref);
    sink.i32_wrap_i64();
    sink.i32_const(wb.flag_byteofs);
    sink.i32_add();
    sink.i32_load8_u(memarg(0, 0));
}

/// Push `index >> card_page_shift`, the card bit's index.
fn emit_push_card_bitindex(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    wb: &WriteBarrierHelpers,
    index: OpRef,
) {
    emit_resolve(sink, value_types, index);
    sink.i32_wrap_i64();
    if wb.card_page_shift != 0 {
        sink.i32_const(wb.card_page_shift as i32);
        sink.i32_shr_u();
    }
}

/// Push the address `incminimark.py get_card` computes:
/// `obj - HEADER + ~(bitindex >> 3)`.
///
/// `WriteBarrierSlowPath` builds it in the same order — shift, `NOT`, subtract
/// the header, add the base — so that only the last term needs the object.
fn emit_push_card_addr(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    wb: &WriteBarrierHelpers,
    base_ref: OpRef,
    index: OpRef,
) {
    emit_push_card_bitindex(sink, value_types, wb, index);
    sink.i32_const(3);
    sink.i32_shr_u();
    sink.i32_const(-1);
    sink.i32_xor();
    sink.i32_const(majit_gc::header::GcHeader::SIZE as i32);
    sink.i32_sub();
    emit_resolve(sink, value_types, base_ref);
    sink.i32_wrap_i64();
    sink.i32_add();
}

/// `*get_card(obj, bitindex >> 3) |= 1 << (bitindex & 7)`.
///
/// The address is built twice rather than parked in a local: every term is
/// pure arithmetic, which the guest optimizer both folds and commons, while a
/// local would have to be carved out of the `UintMulHigh` scratch pool.
///
/// `remember_young_pointer_from_array2` returns early when the bit is already
/// set; the inlined form ORs unconditionally, exactly as
/// `WriteBarrierSlowPath` does.
fn emit_inline_card_mark(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    wb: &WriteBarrierHelpers,
    base_ref: OpRef,
    index: OpRef,
) {
    emit_push_card_addr(sink, value_types, wb, base_ref, index);
    emit_push_card_addr(sink, value_types, wb, base_ref, index);
    sink.i32_load8_u(memarg(0, 0));
    sink.i32_const(1);
    emit_push_card_bitindex(sink, value_types, wb, index);
    sink.i32_const(7);
    sink.i32_and();
    sink.i32_shl();
    sink.i32_or();
    sink.i32_store8(memarg(0, 0));
}

/// Call a one-arg `(i64)->i64` barrier helper and drop the dummy 0 result.
fn emit_wb_helper_call(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    residual_types: &TypeInterner,
    fn_ptr: i64,
    base_ref: OpRef,
    gcmap_ptr: i64,
    ca_reload_fn_ptr: i64,
    jf_top_addr: Option<u32>,
) {
    // assembler.py `push_gcmap` on the write-barrier slow path. The fast
    // path does not call and does not publish a map.
    emit_push_gcmap(sink, gcmap_ptr);
    emit_resolve(sink, value_types, base_ref);
    sink.i32_const(fn_ptr as i32);
    sink.call_indirect(0, residual_types.i64_arity(1));
    sink.drop();
    if gcmap_ptr != 0 {
        // The helper may move the frame. `pop_gcmap` has to clear the
        // forwarded jitframe, the same order as `_reload_frame_if_necessary`
        // before `pop_gcmap`.
        emit_reload_frame_if_necessary(sink, Some(residual_types), ca_reload_fn_ptr, jf_top_addr);
        emit_pop_gcmap(sink);
    }
}

/// Emit a write-barrier check on `base_ref` for a rewriter `CondCallGcWb` /
/// `CondCallGcWbArray`.
///
/// `_write_barrier_fastpath`: one test of the flag byte, and only a flagged
/// object enters the body. A `card_index` store then follows
/// `WriteBarrierSlowPath` — CARDS_SET already armed marks the card inline,
/// otherwise `jit_remember_young_pointer_from_array` runs and the same test
/// decides again on its return. A field store calls `wasm_jit_write_barrier`.
///
/// The `(i64)->i64` residual type is declared for every module that contains
/// one of these ops (`direct_helper_i64_arity`). Operand-stack-neutral: every
/// push is consumed by a store, the call, or the result drop.
#[allow(clippy::too_many_arguments)]
fn emit_write_barrier(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    residual_types: Option<&TypeInterner>,
    wb: &WriteBarrierHelpers,
    base_ref: OpRef,
    card_index: Option<OpRef>,
    gcmap_ptr: i64,
    ca_reload_fn_ptr: i64,
    jf_top_addr: Option<u32>,
) -> Result<(), BackendError> {
    let Some(base) = residual_types else {
        return Err(BackendError::Unsupported(
            "wasm codegen: write barrier has no residual call type".into(),
        ));
    };
    emit_load_wb_flag_byte(sink, value_types, wb, base_ref);
    sink.i32_const(wb.flag_mask(card_index.is_some()));
    sink.i32_and();
    sink.if_(BlockType::Empty);
    match card_index {
        Some(index) => {
            emit_load_wb_flag_byte(sink, value_types, wb, base_ref);
            sink.i32_const(i32::from(wb.cards_set));
            sink.i32_and();
            sink.if_(BlockType::Empty);
            emit_inline_card_mark(sink, value_types, wb, base_ref, index);
            sink.else_();
            emit_wb_helper_call(
                sink,
                value_types,
                base,
                wb.array_fn_ptr,
                base_ref,
                gcmap_ptr,
                ca_reload_fn_ptr,
                jf_top_addr,
            );
            emit_load_wb_flag_byte(sink, value_types, wb, base_ref);
            sink.i32_const(i32::from(wb.cards_set));
            sink.i32_and();
            sink.if_(BlockType::Empty);
            emit_inline_card_mark(sink, value_types, wb, base_ref, index);
            sink.end();
            sink.end();
        }
        None => {
            emit_wb_helper_call(
                sink,
                value_types,
                base,
                wb.fn_ptr,
                base_ref,
                gcmap_ptr,
                ca_reload_fn_ptr,
                jf_top_addr,
            );
        }
    }
    sink.end();
    Ok(())
}

/// assembler.py `_reload_frame_if_necessary` tail:
/// `_write_barrier_fastpath(mc, wbdescr, [ebp], array=False, is_frame=True)`.
/// Local 0 was just reloaded; a frame the collection promoted has
/// TRACK_YOUNG_PTRS set and joins the remembered set before the home stores
/// that follow. Frames never use card marking. The helper cannot collect
/// (`_build_wb_slowpath(for_frame=True)`), so no gcmap is pushed and the
/// frame is not reloaded again. Off-GC frames reserve a zeroed header too
/// (`alloc_off_gc_jitframe`), so their flag-byte read is valid.
fn emit_frame_write_barrier(sink: &mut PeepSink<'_, '_>) {
    let Some(wb) = sink.frame_wb else {
        return;
    };
    // assembler.py `_write_barrier_fastpath`: TEST8 the flag at the site;
    // only the NZ path is a helper (`WriteBarrierSlowPath`).
    sink.local_get(0);
    sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
    sink.i32_sub();
    sink.i32_const(wb.flag_byteofs);
    sink.i32_add();
    sink.i32_load8_u(memarg(0, 0));
    sink.i32_const(i32::from(wb.if_flag));
    sink.i32_and();
    sink.if_(BlockType::Empty);
    if let Some(helper) = wb.helper {
        sink.local_get(0);
        sink.call(helper);
    } else {
        emit_frame_wb_slow_path(sink, wb);
    }
    sink.end();
}

fn emit_frame_wb_slow_path(sink: &mut PeepSink<'_, '_>, wb: FrameWriteBarrier) {
    sink.local_get(0);
    sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
    sink.i32_sub();
    sink.i64_extend_i32_u();
    sink.i32_const(wb.fn_ptr as i32);
    sink.call_indirect(0, wb.type_idx);
    sink.drop();
}

/// Date a use at `at` unless it is an owner-defined value leaking into an
/// appended region's body. Those reads are not successors of the owner's
/// collect points — the guard-fail branch is the region's only predecessor
/// — so they must not keep a Ref home live across the owner
/// (`regalloc.py` `Lifetime.last_usage` on the reachable path). Such a value
/// is still read, so its interval ends where it is defined rather than being
/// absent.
///
/// The walk is backwards (`compute_vars_longevity`), so the first use noted is
/// the last one.
fn note_home_use(
    last_use: &mut [i32],
    def_pos: &[i32],
    regions: &[InlinedRegionSpan],
    raw: usize,
    at: i32,
) {
    if let Some(region) = regions
        .iter()
        .rev()
        .find(|region| at as usize >= region.ops_start)
    {
        let region_def = region.ops_start as i32 - 1;
        if def_pos[raw] < region_def && !region.inputarg_ids.contains(&(raw as u32)) {
            last_use[raw] = last_use[raw].max(def_pos[raw]);
            return;
        }
    }
    last_use[raw] = last_use[raw].max(at);
}

/// Per-value def / last-use op positions over the trace, used to filter the
/// post-collection Ref reloads ([`emit_reload_refs_from_homes`]) down to
/// values that are both already defined and still read — the wasm-shaped
/// analog of the native regalloc reloading a spilled box on its next use
/// (llsupport/regalloc.py `longevity`) instead of eagerly rebinding every
/// home.
///
/// Positions: inputs are defined at `-1`; an op result at its op index; a
/// LABEL's args additionally at the label's index (a loop-carried value
/// re-enters the body there — a def index past a reload site must not hide
/// the stale local from the reload on the next iteration). Uses are op args
/// plus guard fail args; the loop-closing JUMP's args are op args, so
/// loop-carried values stay live through the backedge.
struct HomeLiveness {
    def_pos: Vec<i32>,
    last_use: Vec<i32>,
}

impl HomeLiveness {
    fn collect_with_regions(
        inputargs: &[InputArgRc],
        ops: &[Op],
        regions: &[InlinedRegionSpan],
    ) -> Self {
        let mut n = inputargs
            .iter()
            .map(|ia| ia.index as usize + 1)
            .max()
            .unwrap_or(0);
        for op in ops {
            if let Some(id) = result_value_raw(op) {
                n = n.max(id as usize + 1);
            }
        }
        let mut def_pos = vec![i32::MAX; n];
        let mut last_use = vec![-1i32; n];
        for ia in inputargs {
            def_pos[ia.index as usize] = -1;
        }
        for (i, op) in ops.iter().enumerate() {
            if let Some(id) = result_value_raw(op) {
                let d = &mut def_pos[id as usize];
                *d = (*d).min(i as i32);
            }
            if op.opcode != OpCode::Label {
                continue;
            }
            // A LABEL arg is a phi def (`consider_label`). A
            // producerless RefOp is a residual virtualizable slot,
            // not a phi: dating it here would hide the unwritten
            // local from the post-collection reload.
            for a in op.getarglist().iter() {
                let a = a.to_opref();
                if matches!(a, OpRef::RefOp(_)) {
                    continue;
                }
                if let Some(d) = value_box_raw(a).and_then(|id| def_pos.get_mut(id as usize)) {
                    *d = (*d).min(i as i32);
                }
            }
        }
        for (i, op) in ops.iter().enumerate().rev() {
            // `compute_vars_longevity`: "result not used, operation has no
            // side-effect, it can be removed". Its arguments are not uses.
            if Self::is_unused(&last_use, op) {
                continue;
            }
            let mut note = |a: OpRef| {
                if let Some(id) = value_box_raw(a)
                    && (id as usize) < n
                {
                    note_home_use(&mut last_use, &def_pos, regions, id as usize, i as i32);
                }
            };
            for a in op.getarglist().iter() {
                note(a.to_opref());
            }
            if let Some(fa) = op.getfailargs() {
                for a in fa.iter() {
                    note(a.to_opref());
                }
            }
        }
        // An appended region's live-ins are written by the guard-fail branch
        // that is the region's sole predecessor, and that branch jumps straight
        // into the region. Their entry in the merged input-arg list would
        // otherwise date them to trace entry, making them live across every
        // collecting call in the owner's body: each would take a Ref home and
        // be reloaded there on every iteration, for a value nothing in the
        // owner reads. Date them to the region instead, so they stay live
        // across the region's own collect points and nowhere else.
        for region in regions {
            let defined_at = region.ops_start as i32 - 1;
            for &id in &region.inputarg_ids {
                if let Some(d) = def_pos.get_mut(id as usize) {
                    *d = defined_at;
                }
            }
        }
        // `store_force_descr` keeps the GUARD_NOT_FORCED_2 gcmap as
        // `_finish_gcmap` and `genop_finish` publishes it. Those homes have
        // to stay traced at every later safepoint, or a collection frees the
        // object and the retained map follows a dead nursery word.
        let end = ops.len() as i32;
        for op in ops.iter().filter(|op| op.opcode == OpCode::GuardNotForced2) {
            let Some(fa) = op.getfailargs() else {
                continue;
            };
            for a in fa.iter() {
                let a = a.to_opref();
                if a.ty() != Some(Type::Ref) {
                    continue;
                }
                let Some(id) = value_box_raw(a) else {
                    continue;
                };
                let raw = id as usize;
                if raw < last_use.len() {
                    last_use[raw] = last_use[raw].max(end);
                }
            }
        }
        Self { def_pos, last_use }
    }

    fn is_unused(last_use: &[i32], op: &Op) -> bool {
        op.opcode.has_no_side_effect()
            && result_value_raw(op).is_some_and(|id| last_use[id as usize] < 0)
    }

    /// `walk_operations`: `rop.has_no_side_effect(op.opnum) and op not in
    /// self.longevity`.
    fn is_dead(&self, op: &Op) -> bool {
        Self::is_unused(&self.last_use, op)
    }

    /// Value `raw` is defined before op `at` and read after it — i.e. its
    /// local holds a value a collection at op `at` could invalidate.
    fn live_across(&self, raw: u32, at: usize) -> bool {
        let raw = raw as usize;
        raw < self.def_pos.len() && self.def_pos[raw] < at as i32 && self.last_use[raw] > at as i32
    }

    fn live_across_any(&self, raw: u32, positions: &[usize]) -> bool {
        positions.iter().any(|&at| self.live_across(raw, at))
    }

    /// Index of the last op that reads `raw` (arg or fail arg), or `-1` when
    /// nothing reads it. `regalloc.py` spells this `Lifetime.last_usage`.
    fn last_use(&self, raw: u32) -> i32 {
        self.last_use.get(raw as usize).copied().unwrap_or(-1)
    }

    /// Op index that defines `raw`, or `-1` for a trace input. `i32::MAX` when
    /// the id is unknown. `regalloc.py` spells the interval start as
    /// `Lifetime.definition_pos`.
    fn def_pos(&self, raw: u32) -> i32 {
        self.def_pos.get(raw as usize).copied().unwrap_or(i32::MAX)
    }

    fn defined_at(&self, raw: u32) -> i32 {
        self.def_pos(raw)
    }
}

/// Whether a call has to be followed by the frame and home reloads.
///
/// callbuilder.py splits this in two: `emit_no_collect` prepares the
/// arguments and calls, while `emit` additionally pushes a gcmap and reloads a
/// possibly-forwarded frame afterwards. Without a gcmap the collector cannot
/// reach the home slots, so a callee that cannot collect leaves the JitFrame
/// and every home exactly where they were and the reload only re-reads what
/// the locals already hold. `x86/assembler.py:2205-2209` takes the same
/// decision from the same bit, as does the cranelift residual call emission.
///
/// Two families keep their reloads whatever the effect info says, because
/// upstream pushes their gcmap without ever consulting it:
///
/// - `CALL_RELEASE_GIL` — `x86/assembler.py:2200-2203` dispatches to
///   `emit_call_release_gil` before the `check_can_collect()` test, and
///   `push_gcmap_for_call_release_gil` is unconditional; `emit`'s own
///   docstring reads "not for CALL_RELEASE_GIL". The bit describes the callee,
///   while another thread may collect for the span the GIL is released.
/// - `COND_CALL` / `COND_CALL_VALUE` — `x86/regalloc.py consider_cond_call` builds the gcmap with
///   `get_gcmap()` (`get_gcmap([resloc])` for `COND_CALL_VALUE_*`) and reads no effect info at all.
///
/// A call carrying no call descr also keeps its reloads: this narrows a
/// conservative answer where the effect info is there to narrow it, and never
/// widens one.
fn call_can_collect(op: &Op) -> bool {
    if matches!(
        op.opcode,
        OpCode::CallReleaseGilI
            | OpCode::CallReleaseGilN
            | OpCode::CallReleaseGilF
            | OpCode::CondCallN
            | OpCode::CondCallValueI
            | OpCode::CondCallValueR
    ) {
        return true;
    }
    // SAFETY: op's descr is not set or cleared while this view lives.
    unsafe { op.with_call_descr(|descr| descr.get_extra_info().check_can_collect()) }
        .unwrap_or(true)
}

/// Static collecting-call positions whose gcmap-visible homes may be forwarded.
/// Every `is_malloc` op (post-rewrite `CallMallocNursery*` included) routes
/// through a collecting allocator. A residual call earns a
/// position only where [`call_can_collect`] admits it, which is the predicate
/// the reload side already applies: a home exists so a collection can forward
/// the value, so a call that cannot collect would buy a home that nothing ever
/// reloads, and its site store is a store cranelift does not remove. A value
/// live across some other collecting position still takes a home from that
/// position.
fn collecting_call_positions(ops: &[Op], include_ca_collects: bool) -> Vec<usize> {
    ops.iter()
        .enumerate()
        .filter_map(|(i, op)| {
            ((op.opcode.is_call() && call_can_collect(op)) || op.opcode.is_malloc())
                .then_some(i)
                .or_else(|| (include_ca_collects && op.opcode.is_call_assembler()).then_some(i))
        })
        .collect()
}

/// Null-initialise the home slots of `range` that `wanted` selects.
///
/// The slots are adjacent 8-byte words, so a run of them is a memset: one
/// `memory.fill` writes what would otherwise be a `local.get`/`i64.const`/
/// `i64.store` triple per slot. A trace with hundreds of homes spells that
/// triple hundreds of times in its entry prologue, and the module is charged
/// for it twice — once in what the host hands cranelift, and again on every
/// entry that executes it.
///
/// A run pays for the fill's own operands only once it is long enough:
/// the triple encodes in 7-9 bytes against the fill's 12-15, so a run of one
/// or two slots stays a store. Both forms write exactly the same bytes.
/// `_check_frame_depth` (assembler.py): if `jf_frame.length` is below this
/// module's item count, `wasm_realloc_frame` grows it and local 0 becomes
/// the new items base.
///
/// `gcmap_ptr` is the parked map of Ref spill slots live at this entry
/// (`IncreaseStackSlowPath.generate_body` calls `push_gcmap(..., store=True)`
/// before `CALL(realloc_frame)`). Zero means this entry has no Ref input.
fn emit_check_frame_depth(
    sink: &mut PeepSink<'_, '_>,
    depth_items: usize,
    realloc_fn_ptr: i64,
    residual_types: &TypeInterner,
    gcmap_ptr: i64,
    result_local: u32,
    ca_reload_fn_ptr: i64,
    jf_top_addr: Option<u32>,
    propagate_exception_descr: usize,
) {
    let len_size = majit_backend::jitframe::SIZEOFSIGNED as i32;
    sink.local_get(0);
    sink.i32_const(len_size);
    sink.i32_sub();
    sink.i32_load(mem32(0));
    sink.i32_const(depth_items as i32);
    sink.i32_lt_u();
    sink.if_(BlockType::Empty);
    // IncreaseStackSlowPath.generate_body: push_gcmap(store=True) before
    // CALL(realloc_frame). Homes are still null; the map names Ref inputs
    // sitting in their spill slots.
    if gcmap_ptr != 0 {
        emit_store_header_word(
            sink,
            majit_backend::jitframe::JF_GCMAP_OFS as u64,
            gcmap_ptr as usize,
        );
    }
    sink.local_get(0);
    sink.i64_extend_i32_u();
    sink.i64_const(depth_items as i64);
    sink.i32_const(realloc_fn_ptr as i32);
    sink.call_indirect(0, residual_types.i64_arity(2));
    sink.i32_wrap_i64();
    // A 0 return is MemoryError (`emit_memory_error_on_truthy`). Local 0
    // stays the old frame; only a live items base is installed.
    sink.local_set(result_local);
    sink.local_get(result_local);
    sink.i32_eqz();
    emit_memory_error_on_truthy(
        sink,
        Some(residual_types),
        ca_reload_fn_ptr,
        jf_top_addr,
        propagate_exception_descr,
    );
    sink.local_get(result_local);
    sink.local_set(0);
    sink.sync_gcmap_frame();
    sink.end();
}

/// Publish each live Ref the site's precise map names into its ordinary home.
///
/// x86 `regalloc.py` `before_call` / `_sync_var_to_stack` / `save_all_regs`
/// spill surviving GCREFs to their frame locations before a collecting call.
/// `x86/assembler.py` `_build_malloc_slowpath` does the same on the nursery
/// overflow arm (`_push_all_regs_to_frame` before the helper CALL). Wasm
/// homes are those frame locations. The triple `local.get 0; local.get
/// <value>; i64.store home_ofs` is stack-neutral, so helper arguments may
/// already sit on the operand stack.
///
/// `homes` is `site_store_homes[op_idx]`, a subset of `site_live_homes`.
/// The gcmap and [`emit_reload_refs_from_homes`] keep the live set;
/// `_sync_var_to_stack` / `before_call` skip a home already sitting in
/// its frame slot. Skip constants/NONE, a value whose local is not yet
/// defined, and `skip_raw` (the site's own result from
/// [`result_value_raw`]: None on a void op, never `pos().raw()`).
fn emit_store_site_homes(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    homes: &[(u32, u32)],
    skip_raw: Option<u32>,
    frame: FrameGeometry,
) {
    for &(raw, h) in homes {
        if Some(raw) == skip_raw {
            continue;
        }
        if OpRef::raw_is_constant(raw) || raw == u32::MAX {
            continue;
        }
        let Some(local) = value_types.mapped_local(raw) else {
            continue;
        };
        sink.local_get(0);
        sink.local_get(local);
        if value_types.ty(raw) == ValType::F64 {
            sink.i64_reinterpret_f64();
        }
        sink.i64_store(mem64(frame.home_ofs(h as u64)));
    }
}

fn live_failarg_homes(op: &Op, ref_homes: &RefHomes) -> Vec<(u32, u32)> {
    let mut homes = Vec::new();
    for arg in live_exit_fail_args(op) {
        if arg.is_none() || arg.is_constant() {
            continue;
        }
        if let Some(h) = ref_homes.home(arg) {
            homes.push((arg.raw(), h));
        }
    }
    homes
}

fn emit_reload_refs_from_homes(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    homes: &[(u32, u32)],
    skip_raw: Option<u32>,
    frame: FrameGeometry,
    site_gcmap: &[i64],
    at_op: usize,
) {
    // `homes` is the set `site_live_homes` parked into `jf_gcmap` for this
    // op. A home that no path has stored yet is absent, so the reload cannot
    // clobber the local with nursery bytes (`arena_reset`).
    for &(raw, h) in homes {
        if Some(raw) == skip_raw {
            continue;
        }
        let local = value_types.local(raw);
        let home_ofs = frame.home_ofs(h as u64);
        if sink.frame_refs.in_frame(local)
            || sink
                .frame_refs
                .leave_in_frame(local, home_ofs, sink.gcmap_ctrl.len())
        {
            continue;
        }
        sink.local_get(0);
        sink.i64_load(mem64(home_ofs));
        sink.local_set(local);
    }
    // assembler.py `pop_gcmap` after `_reload_frame_if_necessary`.
    emit_pop_site(sink, site_gcmap, at_op);
}

/// RPython `_reload_frame_if_necessary` (x86 `assembler.py:1369`) for wasm
/// trace bodies: a collecting direct call may have forwarded the running
/// JitFrame, while wasm local 0 still holds its old ITEMS base.
fn emit_reload_frame_if_necessary(
    sink: &mut PeepSink<'_, '_>,
    residual_types: Option<&TypeInterner>,
    ca_reload_fn_ptr: i64,
    jf_top_addr: Option<u32>,
) {
    if let Some(top_addr) = jf_top_addr {
        // assembler.py:1369-1377: reload the possibly-forwarded top JitFrame
        // directly from the shadow-stack cell. Unlike the helper-table call,
        // this does not need the residual direct-call type to be declared.
        emit_ca_reload_top(sink, top_addr);
        sink.local_set(0);
        emit_frame_write_barrier(sink);
    } else if let Some(base) = residual_types.filter(|_| ca_reload_fn_ptr != 0) {
        sink.i32_const(ca_reload_fn_ptr as i32);
        sink.call_indirect(0, base.i64_arity(0));
        sink.i32_wrap_i64();
        sink.local_set(0);
        sink.sync_gcmap_frame();
        emit_frame_write_barrier(sink);
    } else {
        // No shadow top and no reload helper: no active GC, or an embedder
        // that never pushed a JitFrame. Reloading from a shadow stack that
        // never held this frame would install an unrelated one.
    }
}

/// CA-arm-only variant of [`emit_reload_frame_if_necessary`]. The direct CA
/// configuration owns an inline shadow-stack top cell; all other call sites
/// retain their pre-existing helper reload.
fn emit_reload_ca_frame_if_necessary(
    sink: &mut PeepSink<'_, '_>,
    residual_types: Option<&TypeInterner>,
    ca_reload_fn_ptr: i64,
    ca_inline: Option<CaInlineParams>,
) {
    if let Some(inline) = ca_inline {
        debug_assert!(residual_types.is_some());
        emit_ca_reload_top(sink, inline.jf_top_addr);
        sink.local_set(0);
        emit_frame_write_barrier(sink);
    } else {
        emit_reload_frame_if_necessary(sink, residual_types, ca_reload_fn_ptr, None);
    }
}

/// assembler.py `_reload_frame_if_necessary`: `top[-WORD]` is the top
/// jitframe pointer. The wasm CA ABI carries its ITEMS base in local 0.
fn emit_ca_reload_top(sink: &mut PeepSink<'_, '_>, top_addr: u32) {
    sink.i32_const(top_addr as i32);
    sink.i32_load(mem32(0));
    sink.i32_const(4);
    sink.i32_sub();
    sink.i32_load(mem32(0));
    if sink.gcmap_frame_local != 0 {
        let frame = sink.gcmap_frame_local;
        sink.local_tee(frame);
    }
    sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
    sink.i32_add();
}

fn emit_word_store(sink: &mut PeepSink<'_, '_>, offset: u64) {
    if majit_backend::jitframe::SIZEOFSIGNED == 4 {
        sink.i32_wrap_i64();
        sink.i32_store(memarg(offset, 2));
    } else {
        sink.i64_store(memarg(offset, 3));
    }
}

/// assembler.py `_call_footer_shadowstack`: `SUB [rootstacktop], 2*WORD`.
fn emit_ca_pop_shadowstack(sink: &mut PeepSink<'_, '_>, top_addr: u32) {
    let ss_word = std::mem::size_of::<usize>() as i32;
    sink.i32_const(top_addr as i32);
    sink.i32_const(top_addr as i32);
    sink.i32_load(mem32(0));
    sink.i32_const(2 * ss_word);
    sink.i32_sub();
    sink.i32_store(mem32(0));
}

/// CA return footer: `_call_footer_shadowstack`, the x86 `SUB`.
///
/// `genop_finish` publishes `_finish_gcmap` (or NULL) before the footer, and
/// a CA callee's `FINISH` does that publish inside generated wasm. A callee
/// that retains `GUARD_NOT_FORCED_2` keeps that map while its force token is
/// armed, because the frame stays reachable after the pop; an unarmed one
/// clears it. The flag is the callee's and lives on the stable dispatch
/// cell, not the pre-call snapshot: a GNF2 bridge can attach while this
/// invocation is inside the callee. The caller's own ops do not describe
/// the frame being popped, including after `redirect_call_assembler`.
fn emit_ca_pop_footer(
    sink: &mut PeepSink<'_, '_>,
    inline: CaInlineParams,
    scratch: u32,
    dispatch_entry: i32,
) {
    use majit_backend::jitframe::{JF_FORCE_DESCR_OFS, JF_GCMAP_OFS, SIZEOFSIGNED};
    sink.i32_const(dispatch_entry);
    sink.i32_load(mem32(crate::failguard::WASM_CA_DISPATCH_HAS_GNF2_OFS));
    sink.if_(BlockType::Empty);
    let ss_word = std::mem::size_of::<usize>() as i32;
    // `assembler.py` `_reload_frame_if_necessary`: `top[-WORD]` is the
    // jitframe, not the CA items base (which a collection may have moved).
    sink.i32_const(inline.jf_top_addr as i32);
    sink.i32_load(mem32(0));
    sink.i32_const(ss_word);
    sink.i32_sub();
    sink.i32_load(mem32(0));
    sink.local_tee(scratch);
    if SIZEOFSIGNED == 4 {
        sink.i32_load(memarg(JF_FORCE_DESCR_OFS as u64, 2));
        sink.i32_eqz();
    } else {
        sink.i64_load(memarg(JF_FORCE_DESCR_OFS as u64, 3));
        sink.i64_eqz();
    }
    sink.if_(BlockType::Empty);
    sink.local_get(scratch);
    if SIZEOFSIGNED == 4 {
        sink.i32_const(0);
        sink.i32_store(memarg(JF_GCMAP_OFS as u64, 2));
    } else {
        sink.i64_const(0);
        sink.i64_store(memarg(JF_GCMAP_OFS as u64, 3));
    }
    sink.end();
    sink.end();
    emit_ca_pop_shadowstack(sink, inline.jf_top_addr);
}

/// While a CA callee is pushed, its caller's `jf_ptr` is `top[-3 * WORD]`.
fn emit_ca_reload_caller(sink: &mut PeepSink<'_, '_>, top_addr: u32) {
    sink.i32_const(top_addr as i32);
    sink.i32_load(mem32(0));
    sink.i32_const(12);
    sink.i32_sub();
    sink.i32_load(mem32(0));
    if sink.gcmap_frame_local != 0 {
        let frame = sink.gcmap_frame_local;
        sink.local_tee(frame);
    }
    sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
    sink.i32_add();
}

/// `_call_header_shadowstack` (`assembler.py`). `ca_cfp_local` holds the
/// object base returned by `CallMallocNurseryVarsizeFrame`.
///
/// The two stores run in the guest when `jf_top` / `jf_limit` are published.
/// A full shadow stack, or a build that did not publish those cells, calls
/// `wasm_jit_ca_push_frame`: the stack then lives in host TLS.
fn emit_ca_push_frame(
    sink: &mut PeepSink<'_, '_>,
    inline: Option<&CaInlineParams>,
    residual_types: Option<&TypeInterner>,
    ca_push_fn_ptr: i64,
    jit_call_idx: Option<u32>,
    ca_cfp_local: u32,
    alloc_scratch_local: u32,
) -> Result<(), BackendError> {
    if let Some(inline) = inline {
        let ss_word = std::mem::size_of::<usize>() as i32;
        sink.i32_const(inline.jf_top_addr as i32);
        sink.i32_load(mem32(0));
        sink.local_tee(alloc_scratch_local);
        sink.i32_const(2 * ss_word);
        sink.i32_add();
        sink.i32_const(inline.jf_limit_addr as i32);
        sink.i32_load(mem32(0));
        sink.i32_gt_u();
        sink.if_(BlockType::Empty);
        let Some(base) = residual_types else {
            return Err(BackendError::Unsupported(
                "wasm codegen: CALL_ASSEMBLER shadow-stack overflow needs a push helper type"
                    .into(),
            ));
        };
        sink.local_get(ca_cfp_local);
        sink.i64_extend_i32_u();
        sink.i32_const(ca_push_fn_ptr as i32);
        sink.call_indirect(0, base.i64_arity(1));
        sink.drop();
        sink.else_();
        sink.local_get(alloc_scratch_local);
        sink.i64_const(1);
        emit_word_store(sink, 0);
        sink.local_get(alloc_scratch_local);
        sink.local_get(ca_cfp_local);
        sink.i64_extend_i32_u();
        emit_word_store(sink, ss_word as u64);
        sink.i32_const(inline.jf_top_addr as i32);
        sink.local_get(alloc_scratch_local);
        sink.i32_const(2 * ss_word);
        sink.i32_add();
        sink.i32_store(mem32(0));
        sink.end();
        return Ok(());
    }
    if let Some(base) = residual_types {
        sink.local_get(ca_cfp_local);
        sink.i64_extend_i32_u();
        sink.i32_const(ca_push_fn_ptr as i32);
        sink.call_indirect(0, base.i64_arity(1));
        sink.drop();
        return Ok(());
    }
    let jit_call = jit_call_idx.ok_or_else(|| {
        BackendError::Unsupported(
            "wasm codegen: CALL_ASSEMBLER needs jit_call to push the frame".into(),
        )
    })?;
    emit_call_area_addr(sink);
    sink.i64_const(ca_push_fn_ptr);
    sink.i64_store(mem64(STATIC_CALL_FUNC_OFS));
    emit_call_area_addr(sink);
    sink.i64_const(1);
    sink.i64_store(mem64(STATIC_CALL_NARGS_OFS));
    emit_call_area_addr(sink);
    sink.local_get(ca_cfp_local);
    sink.i64_extend_i32_u();
    sink.i64_store(mem64(STATIC_CALL_ARGS_OFS));
    emit_store_call_result_facts(sink, 8);
    emit_jit_call(sink, jit_call);
    Ok(())
}

/// Information about a guard exit collected during pre-scan.
/// The live-position mask a guard's bridge inputargs were filtered by.
///
/// `pyjitpl.rs initialize_state_from_guard_failure` builds the bridge history
/// from `rd_locs`: a position is live when its entry is not `0xFFFF`, and a
/// descr whose `rd_locs` has not been sized to the fail-arg list (a synthetic
/// one that never reached codegen) declares every position live. Any arity a
/// backend compares against `bridge.inputargs.len()` has to come from that same
/// table — `OpRef::is_none()` is this backend's own IR-level hole set and is a
/// different mask, so counting with it refuses bridges whose arity was fine.
pub fn live_fail_arg_mask(meta_descr: Option<&majit_ir::DescrRef>, n: usize) -> Vec<bool> {
    match meta_descr.and_then(|d| d.as_fail_descr()) {
        Some(fd) if fd.rd_locs().len() == n => {
            fd.rd_locs().iter().map(|&pos| pos != 0xFFFF).collect()
        }
        _ => vec![true; n],
    }
}

/// How many of a guard's fail-arg positions reach its bridge as inputargs.
pub fn live_fail_arg_count(meta_descr: Option<&majit_ir::DescrRef>, n: usize) -> usize {
    live_fail_arg_mask(meta_descr, n)
        .iter()
        .filter(|l| **l)
        .count()
}

/// One past the highest live LOGICAL resume position. The frontend keeps
/// these coordinates, while `GuardExit.fail_locs` maps them to compact
/// physical slots, like BaseAssembler.store_info_on_descr. This extent sizes
/// the frontend counter coordinate, never the generated frame's spill area.
pub fn live_fail_arg_extent(meta_descr: Option<&majit_ir::DescrRef>, n: usize) -> usize {
    live_fail_arg_mask(meta_descr, n)
        .iter()
        .rposition(|&live| live)
        .map_or(0, |i| i + 1)
}

/// BaseAssembler.rebuild_faillocs_from_descr skips holes when binding bridge
/// inputs. Our compact spill assigns those live positions slot 0, 1, ... in
/// the same order, so a frame-entry bridge reads that physical sequence.
pub fn frame_entry_reads_live_positions(
    fail_descr: &dyn majit_ir::FailDescr,
    bridge_inputs: usize,
) -> bool {
    let n = fail_descr.fail_arg_types().len();
    let locs = fail_descr.rd_locs();
    if locs.len() != n {
        return bridge_inputs == n;
    }
    let live = locs.iter().filter(|&&pos| pos != 0xFFFF).count();
    bridge_inputs == live
}

/// Live values this exit recovers, in slot order.
///
/// Same count the parameter-dispatch arity table stores:
/// `live_fail_arg_count(descr, exit_fail_args(op).len())`. `exit_fail_args`
/// reads `getarglist()` on FINISH (`genop_finish`) and `getfailargs()` on a
/// guard (`locs_for_fail`). An absent guard list is malformed IR.
fn live_exit_fail_args(op: &Op) -> Vec<OpRef> {
    let args = exit_fail_args(op);
    let live = live_fail_arg_mask(op.getdescr().as_ref(), args.len());
    args.into_iter()
        .zip(live)
        .filter_map(|(arg, live)| live.then_some(arg))
        .collect()
}

pub struct GuardExit {
    /// llsupport/assembler.py BaseAssembler.store_info_on_descr: logical
    /// resume positions name physical spill locations; holes own no slot.
    pub fail_locs: Vec<Option<usize>>,
    pub fail_index: u32,
    pub fail_arg_refs: Vec<OpRef>,
    pub fail_arg_types: Vec<Type>,
    pub is_finish: bool,
    /// GUARD_NOT_FORCED(_2): where `force` reads each logical fail argument.
    /// Empty for any other exit.
    pub force_locs: Vec<ForceLoc>,
    /// `GUARD_NOT_FORCED_2`: the homes in `force_locs` are the gcmap
    /// `store_force_descr` saves as `assembler._finish_gcmap`.
    pub publishes_finish_gcmap: bool,
    /// Compile-time map the exit stores in `jf_gcmap`. `0` stores a null map.
    pub exit_gcmap_ptr: usize,
    /// The GUARD_VALUE operand this exit parks in the trace's counter slot,
    /// for `make_a_counter_per_value`. `None` when the guard is not a
    /// GUARD_VALUE, or when its operand is already one of the fail arguments
    /// and so already has a slot. See `counter_value_spill`.
    pub counter_value_spill: Option<OpRef>,
    /// Guest address of this guard's bridge-target cell. `0` when the
    /// module has no bridge dispatch. Stamped onto `adr_jump_offset`.
    pub bridge_cell: u32,
    /// `op.descr` snapshot — passed through to `WasmFailDescr.meta_descr`
    /// so `get_latest_descr_arc` can return the canonical metainterp Arc
    /// (parity with dynasm/cranelift's `meta_descr` forwarding).
    pub meta_descr: Option<majit_ir::DescrRef>,
}

/// Pre-fetched GC-type-guard metadata for the wasm codegen.
///
/// RPython's `genop_guard_guard_*` methods call into
/// `self.cpu.gc_ll_descr` at codegen time to obtain the TYPE_INFO
/// table base, the `infobits` offset / byte mask, the subclassrange
/// field offset, and the `(subclassrange_min, subclassrange_max)`
/// bounds for the constant expected-class pointer. The wasm backend
/// has no direct handle on a `GcAllocator` at this layer, so the
/// caller (`WasmBackend::compile_loop`) pre-fetches each of those
/// values and bundles them here.
///
/// Parity references:
///  * `llsupport/gc.py:162` / `gc.py:318` — `supports_guard_gc_type`
///  * `llsupport/gc.py` — `get_translated_info_for_typeinfo`
///  * `llsupport/gc.py` — `get_translated_info_for_guard_is_object`
///  * `x86/assembler.py` — `cpu.subclassrange_min_offset`
///  * `x86/assembler.py:1971-1974` — constant-time
///    `(vtable_ptr.subclassrange_min, vtable_ptr.subclassrange_max)`
///
/// The default sets `supports_guard_gc_type = false`, matching
/// `AbstractCPU.supports_guard_gc_type` in `backend/model.py`; the
/// codegen arms assert this flag before reading any other field.
#[derive(Clone, Default)]
pub struct GuardGcTypeInfo {
    pub supports_guard_gc_type: bool,
    /// `get_translated_info_for_typeinfo()` = (base, shift, sizeof_ti).
    pub base_type_info: usize,
    pub shift_by: u8,
    pub sizeof_ti: usize,
    /// `get_translated_info_for_guard_is_object()`
    ///     = (infobits_offset, T_IS_RPYTHON_INSTANCE_BYTE).
    pub infobits_offset: usize,
    pub is_object_flag: u8,
    /// `cpu.subclassrange_min_offset` (x86/assembler.py).
    pub subclassrange_min_offset: usize,
    /// `(vtable_ptr.subclassrange_min, vtable_ptr.subclassrange_max)`
    /// looked up by constant classptr. Empty when
    /// `supports_guard_gc_type == false`.
    pub subclass_ranges: IndexMap<i64, (i64, i64)>,
}

/// Descr-derived wasm type the direct arm would use for this op.
///
/// CallN's void-word vs true-void result follows `result_size`
/// (`descr.py` `CallDescr.get_result_size`): 0 is void, 8 is `i64`.
/// Shared by the direct-vs-trampoline predicate and the emitter's type-index choice.
fn expected_direct_wasm_sig(op: &Op) -> Option<TypedResidualSig> {
    expected_direct_wasm_sig_at(op, residual_func_ofs(op.opcode))
}

fn expected_direct_wasm_sig_at(op: &Op, func_arg: usize) -> Option<TypedResidualSig> {
    let descr = op.getdescr()?;
    let cd = descr.as_call_descr()?;
    let arg_types = cd.arg_types();
    let arg_classes = cd.arg_classes();
    let mut params = Vec::with_capacity(arg_types.len());
    for (idx, ty) in arg_types.iter().enumerate() {
        // `descr.py map_type_to_argclass`: `'S'` is an int-bank value passed
        // as C `float`. `CallBuilder64.prepare_arguments` moves it with MOVD32.
        if arg_classes.as_bytes().get(idx) == Some(&b'S') {
            params.push(ValType::F32);
            continue;
        }
        params.push(match ty {
            Type::Float => ValType::F64,
            Type::Int | Type::Ref => ValType::I64,
            Type::Void => return None,
        });
    }
    let nargs = op.num_args().saturating_sub(func_arg + 1);
    if params.len() != nargs {
        return None;
    }
    let is_void_op = matches!(
        op.opcode,
        OpCode::CallN
            | OpCode::CallPureN
            | OpCode::CallLoopinvariantN
            | OpCode::CallMayForceN
            | OpCode::CallReleaseGilN
            | OpCode::CondCallN
    );
    let result = if is_void_op {
        if cd.result_type() != Type::Void {
            return None;
        }
        match cd.result_size() {
            0 => None,
            8 => Some(ValType::I64),
            _ => return None,
        }
    } else {
        if op.result_type() != cd.result_type() {
            return None;
        }
        match cd.result_type() {
            Type::Float => Some(ValType::F64),
            // `descr.py` result `'S'`: the callee returns C `float` and
            // `singlefloat2int` keeps the bits. The IR result stays `Int`.
            Type::Int if cd.result_class() == 'S' => Some(ValType::F32),
            Type::Int | Type::Ref => Some(ValType::I64),
            Type::Void => return None,
        }
    };
    Some((params, result))
}

fn func_sig_val_to_valtype(val: crate::FuncSigVal) -> ValType {
    match val {
        crate::FuncSigVal::I32 => ValType::I32,
        crate::FuncSigVal::I64 => ValType::I64,
        crate::FuncSigVal::F32 => ValType::F32,
        crate::FuncSigVal::F64 => ValType::F64,
    }
}

fn wasm_sig_to_typed(sig: &crate::WasmSig) -> TypedResidualSig {
    (
        sig.params
            .iter()
            .copied()
            .map(func_sig_val_to_valtype)
            .collect(),
        sig.result.map(func_sig_val_to_valtype),
    )
}

/// `CallDescr.create_call_stub` casts `func` to `lltype.Ptr(FUNC)` of the
/// calldescr (`rffi.cast`). The word view is I64 for `'i'`/`'r'`, F64 for
/// `'f'`, F32 for `'S'`. A table slot may be the wasm32-narrow twin
/// (I32 pointer / usize, F32 float).
fn valtype_word_convertible(expected: ValType, real: ValType) -> bool {
    match expected {
        ValType::I64 => matches!(real, ValType::I32 | ValType::I64),
        ValType::F64 => matches!(real, ValType::F32 | ValType::F64),
        other => other == real,
    }
}

fn typed_sig_convertible(expected: &TypedResidualSig, real: &TypedResidualSig) -> bool {
    if expected.0.len() != real.0.len() {
        return false;
    }
    expected
        .0
        .iter()
        .zip(real.0.iter())
        .all(|(want, got)| valtype_word_convertible(*want, *got))
        && match (expected.1, real.1) {
            (None, None) => true,
            (Some(want), Some(got)) => valtype_word_convertible(want, got),
            _ => false,
        }
}

/// `_genop_call` emits `CallDescr.get_arg_types` / `get_result_type` /
/// `get_result_size`. The descr is the call type.
///
/// `CallDescr.create_call_stub` does `rffi.cast(lltype.Ptr(FUNC), func)`
/// from that same FUNC, and `emit_raw_call` CALLs it. Wasm `call_indirect`
/// type-checks the table slot, so a constant callee whose real table FUNC
/// equals the descr, or is element-wise convertible from it, emits
/// `call_indirect` of the real type and converts each argument (i64 word
/// to i32 pointer, f64 to f32). An unknown table type keeps `jit_call`
/// only when the host reflects table types (`host-import` on wasm32);
/// everywhere else the descr FUNC is the type, the same call the native
/// backends emit.
fn residual_callee_direct_emit_sig_at(
    op: &Op,
    func_arg: usize,
    expected: &TypedResidualSig,
) -> Option<TypedResidualSig> {
    let func_ptr = op.getarglist().get(func_arg).map(|arg| arg.to_opref())?;
    if !func_ptr.is_constant() {
        // The descr is the type, the same call the native backends emit.
        return Some(expected.clone());
    }
    let addr = resolve_const_bits(func_ptr);
    match crate::residual_target_sig(addr) {
        Some(real) => {
            let real_typed = wasm_sig_to_typed(&real);
            if real_typed == *expected {
                Some(expected.clone())
            } else if typed_sig_convertible(expected, &real_typed) {
                Some(real_typed)
            } else {
                // Native tests inject table types; the guest is where a
                // non-convertible table type is a programming error.
                #[cfg(target_arch = "wasm32")]
                debug_assert!(
                    false,
                    "residual callee table type {real_typed:?} is not convertible from the \
                     calldescr FUNC {expected:?} (descr.py create_call_stub, \
                     callbuilder.py emit_raw_call)"
                );
                None
            }
        }
        None if cfg!(all(target_arch = "wasm32", feature = "host-import")) => None,
        None => Some(expected.clone()),
    }
}

fn residual_direct_emit_sig(op: &Op) -> Option<TypedResidualSig> {
    let expected = expected_direct_wasm_sig(op)?;
    residual_callee_direct_emit_sig_at(op, residual_func_ofs(op.opcode), &expected)
}

/// Direct uniform-word shapes for COND_CALL. Conditional calls place the
/// predicate at arg 0 and the callee at arg 1, unlike ordinary residual CALLs.
/// Returning `(arity, returns_word)` distinguishes COND_CALL_VALUE from the
/// void form whose descr may still carry the historical dummy-word ABI.
fn conditional_call_word_shape(op: &Op) -> Option<(usize, bool)> {
    if !matches!(
        op.opcode,
        OpCode::CondCallN | OpCode::CondCallValueI | OpCode::CondCallValueR
    ) {
        return None;
    }
    let descr = op.getdescr()?;
    let cd = descr.as_call_descr()?;
    let returns_word = matches!(op.opcode, OpCode::CondCallValueI | OpCode::CondCallValueR);
    if returns_word {
        if !matches!(cd.result_type(), Type::Int | Type::Ref)
            || cd.result_type() != op.result_type()
        {
            return None;
        }
    } else if cd.result_type() != Type::Void || !matches!(cd.result_size(), 0 | 8) {
        return None;
    }
    if cd
        .arg_types()
        .iter()
        .any(|ty| !matches!(ty, Type::Int | Type::Ref))
    {
        return None;
    }
    let nargs = op.getarglist().len().saturating_sub(2);
    if cd.arg_types().len() != nargs {
        return None;
    }
    let expected = expected_direct_wasm_sig_at(op, 1)?;
    let emit = residual_callee_direct_emit_sig_at(op, 1, &expected)?;
    if emit.0.iter().any(|t| *t != ValType::I64) {
        return None;
    }
    let emit_word = emit.1 == Some(ValType::I64);
    if returns_word != emit_word && returns_word {
        return None;
    }
    Some((emit.0.len(), emit_word))
}

fn conditional_call_i64_arity(op: &Op) -> Option<usize> {
    conditional_call_word_shape(op)
        .filter(|(_, returns_word)| *returns_word)
        .map(|(arity, _)| arity)
}

fn conditional_call_true_void_arity(op: &Op) -> Option<usize> {
    conditional_call_word_shape(op)
        .filter(|(_, returns_word)| !*returns_word)
        .map(|(arity, _)| arity)
}

/// Descr-derived signature of a `COND_CALL` when the uniform word families
/// do not already cover it. The callee sits at arg 1. A table type that
/// is element-wise convertible from the descr (i32 pointer, f32 float)
/// is the emit type here; a non-convertible mismatch keeps the trampoline.
fn conditional_call_typed_sig(op: &Op) -> Option<TypedResidualSig> {
    if !matches!(
        op.opcode,
        OpCode::CondCallN | OpCode::CondCallValueI | OpCode::CondCallValueR
    ) {
        return None;
    }
    if conditional_call_i64_arity(op).is_some() || conditional_call_true_void_arity(op).is_some() {
        return None;
    }
    let expected = expected_direct_wasm_sig_at(op, 1)?;
    residual_callee_direct_emit_sig_at(op, 1, &expected)
}

/// `_emit_call` / `simple_call`: one lowering for CALL and COND_CALL.
/// Arguments follow the descr `ValType`, the func slot is the table index,
/// then `call_indirect`. The caller handles the result.
#[allow(clippy::too_many_arguments)]
fn emit_typed_residual_call(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    args: &[Operand],
    params: &[ValType],
    func: OpRef,
    site_gcmap: &[i64],
    site_homes: &[Vec<(u32, u32)>],
    op_idx: usize,
    skip_raw: Option<u32>,
    type_idx: u32,
    frame: FrameGeometry,
    store_homes: bool,
) {
    for (arg, ty) in args.iter().zip(params) {
        match *ty {
            ValType::F64 => {
                emit_resolve_f64(sink, value_types, arg.to_opref());
            }
            ValType::I32 => {
                emit_resolve(sink, value_types, arg.to_opref());
                sink.i32_wrap_i64();
            }
            ValType::F32 => {
                let arg = arg.to_opref();
                if arg.ty() == Some(Type::Float) {
                    emit_resolve_f64(sink, value_types, arg);
                    sink.f32_demote_f64();
                } else {
                    emit_resolve(sink, value_types, arg);
                    sink.i32_wrap_i64();
                    sink.f32_reinterpret_i32();
                }
            }
            _ => {
                emit_resolve(sink, value_types, arg.to_opref());
            }
        }
    }
    emit_resolve(sink, value_types, func);
    sink.i32_wrap_i64();
    if store_homes {
        emit_store_site_homes(
            sink,
            value_types,
            site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
            skip_raw,
            frame,
        );
    }
    emit_push_site(sink, site_gcmap, op_idx);
    sink.call_indirect(0, type_idx);
}

/// `callbuilder.py` `load_result`: a result narrower than a word is sign- or
/// zero-extended from `result_size`. An i32 wasm result whose descr is a full
/// word zero-extends (wasm32 pointer / `usize`). An f32 float promotes; an f32
/// whose descr is an int is a singlefloat bit pattern.
fn widen_direct_call_result(sink: &mut PeepSink<'_, '_>, op: &Op, result_ty: Option<ValType>) {
    match result_ty {
        Some(ValType::I32) => {
            let signed = op.getdescr().is_some_and(|descr| {
                descr.as_call_descr().is_some_and(|cd| {
                    cd.result_type() == Type::Int && cd.is_result_signed() && cd.result_size() < 8
                })
            });
            if signed {
                sink.i64_extend_i32_s();
            } else {
                sink.i64_extend_i32_u();
            }
        }
        Some(ValType::F32) => {
            if op.result_type() == Type::Float {
                sink.f64_promote_f32();
            } else {
                sink.i32_reinterpret_f32();
                sink.i64_extend_i32_u();
            }
        }
        _ => {}
    }
}

/// Host `jit_call` stores an i32 result zero-extended. `load_result` then
/// sign-extends a signed int narrower than a word. The wasm C ABI already
/// extended a 1- or 2-byte return to i32, so one `i64.extend_i32_s` covers it.
fn sign_extend_trampolined_int(sink: &mut PeepSink<'_, '_>, op: &Op) {
    let narrow_signed = op.getdescr().is_some_and(|descr| {
        descr.as_call_descr().is_some_and(|cd| {
            cd.result_type() == Type::Int && cd.is_result_signed() && cd.result_size() < 8
        })
    });
    if narrow_signed {
        sink.i32_wrap_i64();
        sink.i64_extend_i32_s();
    }
}

/// If `op` is a residual CALL whose ABI is uniformly i64 (all Int/Ref args and
/// an Int/Ref result), return its argument count — eligible for a direct
/// `call_indirect` of type `(i64×n) -> i64`. `None` keeps the `jit_call`
/// trampoline: void / float / release-GIL / assembler calls, a missing
/// call descr, or an arg-count/descr-shape mismatch (defensive).
///
/// This includes `CallMayForce{I,R}` when their ABI is uniformly i64: the force
/// protocol rides the frame's own data region
/// (`emit_force_bracket_before_call` before the call, `GuardNotForced` after),
/// which neither lowering touches, so a direct call is sound. `CallReleaseGilI`
/// is the same ABI with the callee at arg 1 (`direct_call_release_gil`);
/// wasm32 has no GIL to drop, so the call itself is an ordinary residual.
/// Float / assembler calls and non-reflectable descrs remain on
/// the trampoline. `COND_CALL` declines instead of using it.
fn residual_func_ofs(opcode: OpCode) -> usize {
    usize::from(matches!(
        opcode,
        OpCode::CallReleaseGilI | OpCode::CallReleaseGilF | OpCode::CallReleaseGilN
    ))
}

fn residual_call_i64_arity(op: &Op) -> Option<usize> {
    use OpCode::*;
    if !matches!(
        op.opcode,
        CallI
            | CallR
            | CallPureI
            | CallPureR
            | CallLoopinvariantI
            | CallLoopinvariantR
            | CallMayForceI
            | CallMayForceR
            | CallReleaseGilI
    ) {
        return None;
    }
    if !matches!(op.result_type(), Type::Int | Type::Ref) {
        return None;
    }
    let descr = op.getdescr()?;
    let cd = descr.as_call_descr()?;
    let arg_types = cd.arg_types();
    if arg_types
        .iter()
        .any(|t| !matches!(t, Type::Int | Type::Ref))
    {
        return None;
    }
    // Ordinary CALL: func at arg 0, call args at `[1..]`.
    // CALL_RELEASE_GIL: savebox at 0, func at 1, call args at `[2..]`.
    let func_ofs = residual_func_ofs(op.opcode);
    let nargs = op.num_args().saturating_sub(func_ofs + 1);
    if arg_types.len() != nargs {
        return None;
    }
    let emit = residual_direct_emit_sig(op)?;
    if emit.0.iter().any(|t| *t != ValType::I64) || emit.1 != Some(ValType::I64) {
        return None;
    }
    Some(nargs)
}

/// Wasm parameter types and result type of a residual call lowered directly.
/// A residual callee's wasm signature taken from its call descr: the
/// parameter sequence, and the result -- `None` for a callee that returns
/// nothing, which wasm spells as an empty result list rather than a type.
type TypedResidualSig = (Vec<ValType>, Option<ValType>);

/// If `op` is a residual float CALL with only float arguments, return its wasm
/// parameter types — eligible for a direct `call_indirect` returning `f64`.
/// Float-result targets are not audited for a uniform word ABI: a `Ref` or
/// `Int` argument may actually be an `i32` pointer, such as
/// `jit_bigint_to_f64_or_inf`. `None` keeps the `jit_call` trampoline:
/// non-float / release-GIL / assembler calls, a missing call descr, a
/// non-float argument or result type, or an arg-count/descr-shape mismatch
/// (defensive).
///
/// This includes `CallMayForceF`: the force protocol rides the frame's own data
/// region (`emit_force_bracket_before_call` before the call, `GuardNotForced`
/// after), which neither lowering touches, so a direct call is sound.
fn residual_call_typed_sig(op: &Op) -> Option<TypedResidualSig> {
    use OpCode::*;
    if !matches!(
        op.opcode,
        CallF | CallPureF | CallLoopinvariantF | CallMayForceF | CallReleaseGilF
    ) && !matches!(
        op.opcode,
        CallI | CallPureI | CallLoopinvariantI | CallMayForceI | CallReleaseGilI
    ) && !matches!(
        op.opcode,
        CallR | CallPureR | CallLoopinvariantR | CallMayForceR
    ) && !matches!(
        op.opcode,
        CallN | CallPureN | CallLoopinvariantN | CallMayForceN | CallReleaseGilN
    ) {
        return None;
    }
    // The uniform families are preferred wherever they can express the callee,
    // and the emit arm tries them first. Declining here rather than at the call
    // site keeps the four predicates disjoint, so the signature collected for an
    // op is always the signature its emit reaches -- a type collected for an op
    // the i64 family claims would declare an index nothing branches to.
    if residual_call_i64_arity(op).is_some()
        || residual_call_void_word_arity(op).is_some()
        || residual_call_void_true_arity(op).is_some()
    {
        return None;
    }
    residual_direct_emit_sig(op)
}

/// Void-recorded counterpart of [`residual_call_i64_arity`]: an eligible
/// void residual CALL whose descr records the dummy-word C ABI
/// (`result_size == 8`, minted by `make_call_descr_void_word_abi`) — the
/// callee is really `(i64×n) -> i64` with the result ignored, so it lowers
/// through the same i64 type family with a trailing `drop`. This includes
/// `CallMayForceN` with the word ABI: the force protocol rides the frame's own
/// data region (`emit_force_bracket_before_call` before the call,
/// `GuardNotForced` after), which neither lowering touches, so a direct call is
/// sound.
/// Float / release-GIL / assembler calls and non-reflectable descrs
/// remain on the trampoline. `COND_CALL` declines instead of using it.
fn residual_call_void_word_arity(op: &Op) -> Option<usize> {
    use OpCode::*;
    if !matches!(
        op.opcode,
        CallN | CallPureN | CallLoopinvariantN | CallMayForceN | CallReleaseGilN
    ) {
        return None;
    }
    let descr = op.getdescr()?;
    let cd = descr.as_call_descr()?;
    if cd.result_type() != Type::Void {
        return None;
    }
    let arg_types = cd.arg_types();
    if arg_types
        .iter()
        .any(|t| !matches!(t, Type::Int | Type::Ref))
    {
        return None;
    }
    let func_ofs = residual_func_ofs(op.opcode);
    let nargs = op.num_args().saturating_sub(func_ofs + 1);
    if arg_types.len() != nargs {
        return None;
    }
    let emit = residual_direct_emit_sig(op)?;
    if emit.0.iter().any(|t| *t != ValType::I64) || emit.1 != Some(ValType::I64) {
        return None;
    }
    Some(nargs)
}

/// True-void counterpart of [`residual_call_void_word_arity`]: an eligible
/// void residual CALL whose descr records a `()` result (`result_size == 0`).
/// Int/Ref-only arguments lower through the `(i64×n) -> ()` type family with
/// no result to drop. Float / release-GIL / assembler calls,
/// non-reflectable descrs, and descr/operand arity mismatches remain on the
/// trampoline. `COND_CALL` declines instead of using it.
fn residual_call_void_true_arity(op: &Op) -> Option<usize> {
    use OpCode::*;
    if !matches!(
        op.opcode,
        CallN | CallPureN | CallLoopinvariantN | CallMayForceN | CallReleaseGilN
    ) {
        return None;
    }
    let descr = op.getdescr()?;
    let cd = descr.as_call_descr()?;
    if cd.result_type() != Type::Void {
        return None;
    }
    let arg_types = cd.arg_types();
    if arg_types
        .iter()
        .any(|t| !matches!(t, Type::Int | Type::Ref))
    {
        return None;
    }
    let func_ofs = residual_func_ofs(op.opcode);
    let nargs = op.num_args().saturating_sub(func_ofs + 1);
    if arg_types.len() != nargs {
        return None;
    }
    let emit = residual_direct_emit_sig(op)?;
    if emit.0.iter().any(|t| *t != ValType::I64) || emit.1.is_some() {
        return None;
    }
    Some(nargs)
}

/// Arity of `op`'s in-module `(i64×n) -> i64` lowering, if it has one: an
/// eligible residual CALL (word-result or word-ABI void), a
/// `CallMallocNursery*` slow path (the `wasm_jit_alloc*` helper targets are
/// plain `extern "C" fn(i64×n) -> i64` table entries), or a
/// `CondCallGcWb*` (`wasm_jit_write_barrier` takes 1 arg). All of these share
/// the i64-result residual-call type family, so one max covers them. True-void
/// residuals use a separate result family and arity census.
fn direct_helper_i64_arity(op: &Op, ref_values: &RefValues) -> Option<usize> {
    if let Some(n) = conditional_call_i64_arity(op) {
        return Some(n);
    }
    if let Some(n) = residual_call_i64_arity(op) {
        return Some(n);
    }
    if let Some(n) = residual_call_void_word_arity(op) {
        return Some(n);
    }
    match op.opcode {
        // wasm_jit_alloc(type_id, size)
        OpCode::CallMallocNursery => Some(2),
        OpCode::CallMallocNurseryHeaderless | OpCode::ThreadlocalrefGet => Some(1),
        OpCode::CallMallocNurseryVarsizeFrame => Some(2),
        // wasm_jit_alloc_array(type_id, base_size, item_size, length, len_offset)
        OpCode::NewArray
        | OpCode::NewArrayClear
        | OpCode::CallMallocNurseryVarsize
        | OpCode::Newstr
        | OpCode::Newunicode => Some(5),
        // rewrite_ops_for_gc lowers SETFIELD_GC / SETARRAYITEM_GC to these.
        OpCode::CondCallGcWb => Some(1),
        OpCode::CondCallGcWbArray => Some(2),
        // wasm_jit_write_barrier(base)
        _ => write_barrier_base(op, ref_values).map(|_| 1),
    }
}

/// Whether this trace emits a host `jit_call` / `jit_call_compact` trampoline
/// invocation and therefore needs the corresponding function import.
///
/// Keep this in lockstep with the individual emission arms below: the uniform
/// i64, typed float, and true-void residual families, `CallMallocNursery*`,
/// and write barriers are direct when the call descr and the callee's table
/// type agree, or when the table type is element-wise convertible from the
/// descr (`residual_call_typed_sig`). A `COND_CALL` whose descr does not
/// establish that signature declines. A non-convertible mismatch, a host
/// import, and string allocation retain the trampoline for ordinary calls.
fn has_trampoline_calls(inputargs: &[InputArgRc], ops: &[Op], emit_ca: bool) -> bool {
    let ref_values = RefValues::collect(inputargs, ops);
    ops.iter().any(|op| match op.opcode {
        // `build_function` handles an enabled CALL_ASSEMBLER before the generic
        // CALL arm, lowering it directly to the callee-loop table slot. It
        // therefore never uses the residual trampoline.
        opcode if opcode.is_call_assembler() && emit_ca => false,
        opcode if call_emits_no_callee(opcode) => false,
        // Every residual CALL uses the trampoline unless its exact lowering
        // predicate supplies an i64, typed float, or true-void helper ABI.
        _ if op.opcode.is_call() => {
            direct_helper_i64_arity(op, &ref_values).is_none()
                && residual_call_typed_sig(op).is_none()
                && residual_call_void_true_arity(op).is_none()
                && conditional_call_true_void_arity(op).is_none()
                && conditional_call_typed_sig(op).is_none()
        }
        // `CallMallocNursery*` and `CondCallGcWb*` are covered by
        // `direct_helper_i64_arity`, so their direct-family arms do not touch
        // the static call area.
        _ => false,
    })
}

fn collect_guards_and_vars(inputargs: &[InputArgRc], ops: &[Op]) -> (Vec<GuardExit>, u32) {
    let mut guards = Vec::new();
    let mut max_var: u32 = 0;

    for ia in inputargs {
        if ia.index + 1 > max_var {
            max_var = ia.index + 1;
        }
    }

    let mut fail_index = 0u32;
    for op in ops {
        if let Some(id) = result_value_raw(op) {
            max_var = max_var.max(id + 1);
        }
        // Every value an op reads occupies a local, whether or not the trace
        // also contains an op that produces it. Counting only op results would
        // under-size `num_vars` for a leftover SSA id and, through
        // `next_value_pos`, let `remove_ref_constants` reuse it for a
        // `LoadFromGcTable` — whose store then lands after the read, so the
        // read returns the zero wasm initializes the local to. Const operands
        // are not value ids (`value_box_raw`).
        for a in op.getarglist().iter() {
            widen_value_id(a.to_opref(), &mut max_var);
        }
        if let Some(fa) = op.getfailargs() {
            for a in fa.iter() {
                widen_value_id(a.to_opref(), &mut max_var);
            }
        }

        if op.opcode.is_guard() || op.opcode == OpCode::Finish {
            let fail_args: Vec<OpRef> = exit_fail_args(op);
            let fail_arg_types = op
                .get_fail_arg_types()
                .unwrap_or_else(|| fail_args.iter().map(|_| Type::Int).collect());

            let meta_descr = op.getdescr();
            // `regalloc.py consider_guard_value` — stamp the per-value
            // counter here, where the native backends stamp it during guard
            // layout, so the `status == 0` gate of `store_hash`
            // (`compile.py`) leaves it alone and `must_compile` hashes
            // the (guard, failing value) pair. Without it a guard whose failing
            // value never repeats accumulates in one bucket and compiles
            // another bridge every `trace_eagerness` failures, without bound.
            // The compared operand of a GUARD_VALUE is a promoted value the
            // resume re-derives, so it is almost never one of the guard's own
            // fail arguments: 0 of 16 on a synthetic polymorphic call site, 0
            // of 21 on pyre/bench/fannkuch.py. Reading its slot out of the fail
            // arguments alone therefore left the stamp unwritten on nearly
            // every GUARD_VALUE, and an unstamped guard keeps the per-guard
            // hash: every `trace_eagerness` failures compile another bridge for
            // a value that never repeats, without bound
            // (`foriter_make_function_body`: 47 bridges, 0 of them entered).
            //
            // `regalloc.py consider_guard_value` hands
            // `all_reg_indexes[x.value]` — a deadframe slot, not a fail-argument
            // position — so an operand the guard does not carry is still
            // readable. This backend's slot space is the exit's own frame
            // slots, so give such an operand one past the last fail argument
            // and spill it there (`emit_guard_fail_args_spill`);
            // `normal_frame_value_slots` reserves it and
            // `resolve_guard_value_operand` reads it back through
            // `get_value_direct`.
            // Stamping, sizing and emission use the same live-position mask.
            // A compared operand carried only in a logical hole still needs
            // its own readable counter slot.
            let counter_value_spill = counter_value_spill(op, &fail_args);
            if op.opcode == OpCode::GuardValue
                && let Some(fd) = meta_descr.as_ref().and_then(|d| d.as_fail_descr())
            {
                let arg0 = op.arg(0).to_opref();
                // The parked case is stamped after this loop, where the
                // trace-wide slot is known.
                if counter_value_spill.is_none()
                    && let Some(idx) = live_fail_arg_position(op, &fail_args, arg0)
                {
                    let type_tag = match fail_arg_types.get(idx) {
                        Some(Type::Ref) => majit_backend::STATUS_TY_REF,
                        Some(Type::Float) => majit_backend::STATUS_TY_FLOAT,
                        _ => majit_backend::STATUS_TY_INT,
                    };
                    fd.make_a_counter_per_value(idx as u32, type_tag);
                }
            }
            let mut next_slot = 0;
            let fail_locs = live_fail_arg_mask(meta_descr.as_ref(), fail_args.len())
                .into_iter()
                .map(|live| {
                    live.then(|| {
                        let slot = next_slot;
                        next_slot += 1;
                        slot
                    })
                })
                .collect();
            guards.push(GuardExit {
                fail_locs,
                fail_index,
                fail_arg_refs: fail_args,
                fail_arg_types,
                is_finish: op.opcode == OpCode::Finish,
                force_locs: Vec::new(),
                publishes_finish_gcmap: false,
                exit_gcmap_ptr: 0,
                counter_value_spill,
                bridge_cell: 0,
                meta_descr,
            });
            fail_index += 1;
        }
    }

    (guards, max_var)
}

/// Park every GUARD_VALUE counter on one slot past the owner's value area.
///
/// Merged analysis concatenates region InputArgs into one id namespace; those
/// ids are not simultaneous entry slots. The physical slot and the stamp
/// index are the owner's function-entry arity, the same width
/// `normal_frame_value_slots` reserved when the token published its prefix
/// (`extend` keeps that width).
fn park_guard_value_counters(guards: &mut [GuardExit], entry_arity: usize) {
    if guards.iter().all(|g| g.counter_value_spill.is_none()) {
        return;
    }
    let value_area = guards
        .iter()
        .map(|g| live_fail_arg_extent(g.meta_descr.as_ref(), g.fail_arg_refs.len()))
        .max()
        .unwrap_or(0)
        .max(entry_arity);
    let physical_value_area = guards
        .iter()
        .map(|g| live_fail_arg_count(g.meta_descr.as_ref(), g.fail_arg_refs.len()))
        .max()
        .unwrap_or(0)
        .max(entry_arity);
    for g in guards {
        if g.counter_value_spill.is_some() {
            g.fail_locs.resize(value_area + 1, None);
            g.fail_locs[value_area] = Some(physical_value_area);
        }
        if let Some(operand) = g.counter_value_spill
            && let Some(fd) = g.meta_descr.as_ref().and_then(|d| d.as_fail_descr())
        {
            let type_tag = match operand.ty() {
                Some(Type::Ref) => majit_backend::STATUS_TY_REF,
                Some(Type::Float) => majit_backend::STATUS_TY_FLOAT,
                _ => majit_backend::STATUS_TY_INT,
            };
            fd.make_a_counter_per_value(value_area as u32, type_tag);
        }
    }
}

/// Number of guard/finish exits a module will need bridge-dispatch cells for.
/// Cell ownership belongs to the compiled trace, outside module generation.
pub fn guard_exit_count(inputargs: &[InputArgRc], ops: &[Op]) -> usize {
    collect_guards_and_vars(inputargs, ops).0.len()
}

/// Each exit's `GuardExit.meta_descr` in `collect_guards_and_vars` order.
pub(crate) fn guard_exit_descrs(
    inputargs: &[InputArgRc],
    ops: &[Op],
) -> Vec<Option<majit_ir::DescrRef>> {
    collect_guards_and_vars(inputargs, ops)
        .0
        .into_iter()
        .map(|g| g.meta_descr)
        .collect()
}

/// Dense wasm-local assignment and type lookup for each addressed SSA value.
fn collect_value_types(
    inputargs: &[InputArgRc],
    ops: &[Op],
    num_vars: u32,
    first_local: u32,
) -> ValueLocals {
    ValueLocals::collect(inputargs, ops, num_vars, first_local)
}

/// Assign each Ref-typed value (input arg or op result) a dense home-slot
/// index, keyed by its value id (`raw()`), the same id its wasm local uses
/// (the dense wasm local is assigned separately). Input args and op results
/// share one value-id space (see
/// `collect_guards_and_vars`), so a single map covers both. Int / Float /
/// Void values are skipped — only GC references need a forwarding home.
/// Allocate the per-guard bridge-slot cell array for inter-trace chaining and
/// return `(base address in the shared linear memory, owner)`.
///
/// One zero-initialised i32 cell per guard, indexed by `fail_index`;
/// `compile_bridge` writes the bridge's table slot into the matching cell. The
/// returned `Box<[u32]>` is the array's owner — the caller stores it on the
/// compiled loop (or, for a bridge, on its source loop's owned-cells list) so
/// it is freed on `Drop`. The base address aliases the box's heap buffer, which
/// is stable across moves of the owning box, so baking it into the module here
/// stays valid for the loop's lifetime.
///
/// On native the trace is never executed, so the dispatch is omitted and no
/// cells are needed — returning `(0, None)` keeps the emitted module
/// byte-identical to the pre-chaining output and allocates nothing.
pub fn alloc_bridge_cells(num_guards: usize) -> (u32, Option<Box<[u32]>>) {
    // `Box<[u32; 0]>` has a non-null dangling `as_mut_ptr()`.  The pointer is
    // not a dispatch table, so preserve the no-dispatch representation even
    // on wasm where allocating that empty box would otherwise make the
    // epilogue load an uninitialised bridge-slot local.
    if num_guards == 0 {
        return (0, None);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut cells = vec![0u32; num_guards].into_boxed_slice();
        let base = cells.as_mut_ptr() as usize as u32;
        (base, Some(cells))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = num_guards;
        (0, None)
    }
}

fn call_assembler_token_key(descr: &majit_ir::DescrRef) -> Option<usize> {
    descr
        .as_loop_token_descr()?
        .token_handle_any()?
        .downcast_ref::<std::sync::Arc<majit_backend::JitCellToken>>()
        .map(|t| t.identity_key())
}

/// Parameters for the guest→guest `CALL_ASSEMBLER` `call_indirect` arm.
/// `emit_ca == false` (the default) keeps every emitted module byte-identical
/// to the pre-feature backend.
#[derive(Clone, Default)]
pub struct CaParams {
    /// Emit the dedicated `CALL_ASSEMBLER` arm.
    pub emit_ca: bool,
    /// Geometry and entry metadata, keyed by the CALL_ASSEMBLER callee token.
    /// Every entry describes exactly the JitFrame allocated for that target.
    pub targets: IndexMap<usize, CaTarget>,
    /// `__indirect_function_table` slot of `wasm_ca_resume_deopt`
    /// (`lib.rs::ca_deopt_helper_slot`). When a callee `call_indirect` returns a
    /// non-finish `fail_index` (a guard deopt), the CA arm `call_indirect`s this
    /// slot to blackhole-resume the callee on the host and read back its result,
    /// instead of trapping. `0` (unset) ⇒ no helper, so `compile_bridge` declines
    /// the CA lift before reaching codegen.
    pub deopt_helper_slot: u32,
    /// `__indirect_function_table` slot of `wasm_jit_ca_push_frame`.
    /// Used when `jf_top` is not published: the shadow stack is host TLS.
    /// `(i64)->i64`.
    pub ca_push_fn_ptr: i64,
    /// `__indirect_function_table` slot of `lib.rs::wasm_jit_ca_pop_frame`,
    /// called on CA-arm exit to pop the callee frame off the jitframe shadow
    /// stack (strict LIFO).
    pub ca_pop_fn_ptr: i64,
    /// `__indirect_function_table` slot of `lib.rs::wasm_jit_ca_reload_frame`,
    /// called after the recursive call to recover this level's possibly-moved
    /// nursery frame from the jitframe shadow stack.
    pub ca_reload_fn_ptr: i64,
    /// Address of the active jitframe shadow-stack top cell, baked for every
    /// trace body so post-collecting-call local-0 reloads can match
    /// assembler.py without a helper round trip. `None` keeps the existing
    /// helper/trampoline behavior when compilation has no active GC.
    pub jf_top_addr: Option<u32>,
    /// `__indirect_function_table` slot of
    /// `lib.rs::wasm_jit_ca_reload_caller_frame`, called while the callee is
    /// still pushed to recover this invocation's possibly-moved local-0 frame.
    pub ca_reload_caller_fn_ptr: i64,
    /// Active-GC state for the direct CA-only inline allocation/frame path.
    /// `None` retains the helpers (including under gc_stress).
    pub inline: Option<CaInlineParams>,
    /// `build_home_gcmap` pointer published after the fresh-entry home/input
    /// stores, and again on each keyed LABEL resume after those slots are
    /// already valid or newly marked ones have been nulled. A resume whose
    /// live map already covers this pointer leaves `jf_gcmap` unchanged.
    /// Used only when [`Self::compute_home_gcmap`] is false. Zero leaves
    /// `jf_gcmap` unset in the generated module (tests). assembler.py
    /// writes `jf_gcmap` at safepoints once those slots are live.
    pub home_gcmap_ptr: i64,
    /// When set, leak a map from this module's `RefHomes` and LABEL captures
    /// (raised to the `home_gcmap_min_*` floors) instead of
    /// [`Self::home_gcmap_ptr`]. Re-emission and out-of-line bridges need
    /// the floors so a later keyed tail-call cannot drop the source loop's
    /// already-initialized homes.
    pub compute_home_gcmap: bool,
    pub home_gcmap_min_ordinary: usize,
    pub home_gcmap_min_labels: usize,
    /// True when `home_gcmap_min_*` is a previous publication's floor
    /// (re-emission or a bridge that must cover the source loop). False
    /// on a first compile, where min=0 must not wipe live homes on keyed
    /// resume. Distinguishes a 0→N merge from an initial compile.
    pub home_gcmap_has_prior: bool,
    /// True only when a re-emitted module must null newly marked LABEL
    /// homes for a keyed caller whose map did not include them. Re-emission
    /// itself leaves this false and drops stale owner attachments when
    /// the LABEL tail grows; key-0 still clears the full used-label range.
    /// A compiled bridge with more captures than its source also leaves
    /// this false: it writes those slots on the first crossing.
    pub home_gcmap_null_grown_labels: bool,
    /// `LoopAsmResources` that owns the maps and the guard-exit blob of this
    /// build. `0` leaks them for a direct codegen test.
    pub resources_sink: usize,
    /// Guest address of `[descr_cell, gcmap]` pairs, one pair per guard,
    /// indexed by `guard_idx - fail_index_base`. `0` in a direct codegen
    /// test: the exit still loads a pair, from offset 0, so two builds of
    /// the same trace stay byte-identical. `compile_loop` parks the real
    /// table on `LoopAsmResources` and passes its address.
    pub exit_table_base: u32,
    /// Guest address of this owner's `{generation, slot}` cell. `0` emits
    /// no back-edge check (codegen tests, host-less compiles). A local JUMP
    /// loads `generation` the way `GuardNotInvalidated` loads its flag and,
    /// when the cell is newer than the generation baked into this module,
    /// tail-calls `slot` with the same jitframe.
    pub resume_entry_addr: u32,
    /// Generation this module was compiled as. The running copy redirects
    /// only when the cell is strictly greater, so a module compiled ahead
    /// of an unbumped cell does not bounce back to the old slot.
    pub resume_generation: u32,
    /// `compile_loop` / `compile_bridge` snapshot of this cpu's six exit
    /// cells (`runner.rs` `AttachedDescrPtrs` captured at entry). `0` is
    /// unattached: direct codegen tests leave the fields at default.
    pub attached: majit_backend::AttachedDescrPtrs,
    /// `__indirect_function_table` slot of `wasm_realloc_frame`. Zero omits
    /// `_check_frame_depth` so a frame that already fits stays byte-identical.
    /// `(i64 items, i64 depth) -> i64` at residual type base + 2.
    pub realloc_fn_ptr: i64,
    /// Signed item count `_check_frame_depth` compares against. Zero uses
    /// [`FrameGeometry::signed_item_count`] of this module. `assemble_bridge`
    /// passes `max(frame_depth, jump target jfi_frame_depth)` without changing
    /// this module's spill or home offsets.
    pub frame_depth_items: usize,
    /// Geometry of this module's cross-module JUMP target. `None` stores at
    /// this module's own offsets. An inlined region carries the same geometry
    /// on [`ExternalJump`] instead, because the owner's params describe the
    /// owner loop.
    pub external_jump_frame: Option<FrameGeometry>,
    /// True when `reemit_loop` is building this module. The wide (label-param)
    /// body then keeps `_check_frame_depth`. `compile_loop` leaves this false
    /// and omits the check from a first-compile wide body.
    /// `home_gcmap_has_prior` is also set on `compile_bridge` and is not
    /// this signal.
    pub is_reemit: bool,
}

/// Per-CALL_ASSEMBLER target dispatch baked into the corresponding wasm arm.
/// Frame geometry is deliberately not stored here: PyPy permits
/// `redirect_call_assembler` to replace a temporary callback with a deeper
/// real loop, so every mutable target field is loaded through the stable entry.
#[derive(Clone)]
pub struct CaTarget {
    /// Stable guest-memory [`WasmCaDispatchEntry`](crate::failguard::WasmCaDispatchEntry)
    /// address.  The call slot, finish index, and deopt metadata are loaded
    /// through it at runtime so pending->real install and redirects do not
    /// require patching an already-compiled wasm module.
    pub dispatch_entry: u32,
}

/// Direct CA fast-path values baked at bridge compilation time.
#[derive(Clone, Copy)]
pub struct CaInlineParams {
    pub nursery_free_addr: u32,
    pub nursery_top_addr: u32,
    pub jf_top_addr: u32,
    pub jf_limit_addr: u32,
    pub jitframe_tid: u32,
    /// `max_nursery_object_size` — a runtime frame whose aligned total
    /// meets or exceeds this goes through the collecting helper, the
    /// same exclusive bound `can_use_nursery_malloc` uses.
    pub large_threshold: usize,
}

/// Inline nursery-bump fast-path parameters for post-rewrite
/// `CallMallocNursery*` ops (rewrite.py's malloc fast path over the
/// gc.py `get_nursery_free_addr`/`get_nursery_top_addr` surface,
/// which the x86 backend lowers as `malloc_cond`: load free, bump, compare
/// top, call the slow path only on overflow). `None` keeps every allocation
/// on the `wasm_jit_alloc` helper call.
#[derive(Clone)]
pub struct NurseryAllocParams {
    /// Linear-memory address of the GC's `nursery_free` bump pointer.
    pub free_addr: u32,
    /// Linear-memory address of the GC's `nursery_top` limit pointer.
    pub top_addr: u32,
    /// `max_nursery_object_size` / `JIT_max_size_of_young_obj` — the exclusive
    /// `large_object` boundary, so the inline path applies strictly below it.
    pub large_threshold: usize,
    /// Type ids whose allocation is a plain bump + header write (no
    /// destructor / weakref side-list registration).
    pub plain_tids: std::collections::HashSet<u32>,
}
/// `Nursery::alloc` 8-aligns the total. The inline VarsizeFrame and
/// headerless bumps write `nursery_free` themselves, so a wasm32 size that
/// is only word-aligned has to be raised here or the next object header is
/// misaligned.
fn aligned_varsize_frame_bump(size: i64) -> Option<u32> {
    let size = u32::try_from(size).ok()?;
    Some(size.checked_add(7)? & !7)
}

/// `gen_initialize_tid` immediately after `CallMallocNursery`: a constant
/// Signed `HDR.tid` store of the type id into the header word at
/// `obj - HDR_SIZE`.
struct NurseryTidStore {
    tid: i64,
    offset: i64,
    width: usize,
}

fn nursery_header_tid_store(next: &Op, malloc_result: OpRef) -> Option<NurseryTidStore> {
    if next.opcode != OpCode::GcStore || next.num_args() < 4 {
        return None;
    }
    if next.arg(0).to_opref() != malloc_result {
        return None;
    }
    let offset = const_operand_value(next.arg(1).to_opref())?;
    if offset != -(GcHeader::SIZE as i64) {
        return None;
    }
    let width = const_operand_value(next.arg(3).to_opref())?;
    if width != std::mem::size_of::<usize>() as i64 {
        return None;
    }
    let tid = const_operand_value(next.arg(2).to_opref())?;
    Some(NurseryTidStore {
        tid,
        offset,
        width: width as usize,
    })
}

/// `CALL_MALLOC_NURSERY_VARSIZE` slow arm: the arity-5 array helper
/// (`wasm_jit_alloc_array(type_id, base_size, item_size, length, len_offset)`).
/// x86 `MallocCondVarsizeSlowPath.generate_body` `push_gcmap`s before the
/// call; the caller's `emit_reload_refs_from_homes` pops it.
#[allow(clippy::too_many_arguments)]
fn emit_alloc_array_helper(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    type_id: i64,
    base_size: i64,
    itemsize: OpRef,
    length: OpRef,
    len_offset: i64,
    new_array_fn_ptr: i64,
    residual_types: &TypeInterner,
    site_gcmap: &[i64],
    site_homes: &[Vec<(u32, u32)>],
    op_idx: usize,
    skip_raw: Option<u32>,
    frame: FrameGeometry,
) {
    sink.i64_const(type_id);
    sink.i64_const(base_size);
    emit_resolve(sink, value_types, itemsize);
    emit_resolve(sink, value_types, length);
    sink.i64_const(len_offset);
    sink.i32_const(new_array_fn_ptr as i32);
    emit_store_site_homes(
        sink,
        value_types,
        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
        skip_raw,
        frame,
    );
    emit_push_site(sink, site_gcmap, op_idx);
    sink.call_indirect(0, residual_types.i64_arity(5));
}

pub(crate) const BUILTIN_STRING_HASH_OFFSET: usize = majit_backend::BUILTIN_STRING_HASH_OFFSET;
pub(crate) const BUILTIN_STRING_HASH_SIZE: usize = std::mem::size_of::<usize>();
pub(crate) const BUILTIN_STRING_LEN_OFFSET: usize = majit_backend::BUILTIN_STRING_LEN_OFFSET;
pub(crate) const BUILTIN_STR_TOKEN_BASE_SIZE: usize = majit_backend::BUILTIN_STR_TOKEN_BASE_SIZE;
pub(crate) const BUILTIN_UNICODE_TOKEN_BASE_SIZE: usize = 2 * std::mem::size_of::<usize>();

#[derive(Debug)]
struct BuiltinFieldDescr {
    offset: usize,
    field_size: usize,
    field_type: Type,
    signed: bool,
}

impl majit_ir::Descr for BuiltinFieldDescr {
    fn as_field_descr(&self) -> Option<&dyn majit_ir::FieldDescr> {
        Some(self)
    }
}

impl majit_ir::FieldDescr for BuiltinFieldDescr {
    fn offset(&self) -> usize {
        self.offset
    }
    fn field_size(&self) -> usize {
        self.field_size
    }
    fn field_type(&self) -> Type {
        self.field_type
    }
    fn is_field_signed(&self) -> bool {
        self.signed
    }
}

#[derive(Debug)]
struct BuiltinArrayDescr {
    base_size: usize,
    item_size: usize,
    type_id: u32,
    item_type: Type,
    signed: bool,
    len_descr: Arc<BuiltinFieldDescr>,
}

impl majit_ir::Descr for BuiltinArrayDescr {
    fn as_array_descr(&self) -> Option<&dyn majit_ir::ArrayDescr> {
        Some(self)
    }
}

impl majit_ir::ArrayDescr for BuiltinArrayDescr {
    fn base_size(&self) -> usize {
        self.base_size
    }
    fn item_size(&self) -> usize {
        self.item_size
    }
    fn type_id(&self) -> u32 {
        self.type_id
    }
    fn item_type(&self) -> Type {
        self.item_type
    }
    fn is_item_signed(&self) -> bool {
        self.signed
    }
    fn len_descr(&self) -> Option<&dyn majit_ir::FieldDescr> {
        Some(self.len_descr.as_ref())
    }
}

pub(crate) fn builtin_string_array_descr(opcode: OpCode) -> Option<majit_ir::DescrRef> {
    let (base_size, item_size, type_id) = match opcode {
        OpCode::Newstr
        | OpCode::Strlen
        | OpCode::Strgetitem
        | OpCode::Strsetitem
        | OpCode::Copystrcontent => (
            BUILTIN_STR_TOKEN_BASE_SIZE,
            1,
            majit_gc::lowlevel_str_type_id(),
        ),
        OpCode::Newunicode
        | OpCode::Unicodelen
        | OpCode::Unicodegetitem
        | OpCode::Unicodesetitem
        | OpCode::Copyunicodecontent => (
            BUILTIN_UNICODE_TOKEN_BASE_SIZE,
            4,
            majit_gc::lowlevel_unicode_type_id(),
        ),
        _ => return None,
    };
    let len_descr = Arc::new(BuiltinFieldDescr {
        offset: BUILTIN_STRING_LEN_OFFSET,
        field_size: BUILTIN_STRING_HASH_SIZE,
        field_type: Type::Int,
        signed: false,
    });
    Some(Arc::new(BuiltinArrayDescr {
        base_size,
        item_size,
        type_id,
        item_type: Type::Int,
        signed: false,
        len_descr,
    }))
}

pub(crate) fn builtin_string_hash_field_descr(opcode: OpCode) -> Option<majit_ir::DescrRef> {
    if !matches!(opcode, OpCode::Strhash | OpCode::Unicodehash) {
        return None;
    }
    Some(Arc::new(BuiltinFieldDescr {
        offset: BUILTIN_STRING_HASH_OFFSET,
        field_size: BUILTIN_STRING_HASH_SIZE,
        field_type: Type::Int,
        signed: true,
    }))
}

/// Cranelift/dynasm `inject_builtin_string_descrs`: vstring mints
/// `NEWSTR/1/r` with no descr, and rewrite.py fills it from `str_descr`.
///
/// `setdescr` is interior-mutable, so this takes a shared slice: the GC
/// rewrite runs it on the incoming stream before it boxes the ops, and
/// codegen runs it again on a stream that never went through the rewrite.
pub(crate) fn inject_builtin_string_descrs(ops: &[Op]) {
    for op in ops {
        if op.has_descr() {
            continue;
        }
        if let Some(descr) = builtin_string_array_descr(op.opcode) {
            op.setdescr(descr);
        } else if let Some(descr) = builtin_string_hash_field_descr(op.opcode) {
            op.setdescr(descr);
        }
    }
}

fn needs_builtin_string_descr(op: &Op) -> bool {
    !op.has_descr()
        && (builtin_string_array_descr(op.opcode).is_some()
            || builtin_string_hash_field_descr(op.opcode).is_some())
}
/// `__indirect_function_table` indices of the allocation helpers a compiled
/// trace calls for `CallMallocNursery*` slow paths.
#[derive(Clone, Copy, Default)]
pub struct AllocHelpers {
    pub new_fn_ptr: i64,
    pub new_array_fn_ptr: i64,
    pub headerless_fn_ptr: i64,
    pub threadlocal_fn_ptr: i64,
    pub fmod_fn_ptr: i64,
    /// callbuilder.py `write_real_errno` / `read_real_errno`, `(i64)->i64`.
    pub write_real_errno_fn_ptr: i64,
    pub read_real_errno_fn_ptr: i64,
}

type BuildWasmModuleOutput = (Vec<u8>, Vec<GuardExit>, usize, usize);

/// Counts entries into an out-of-line bridge module and calls out once there
/// have been enough of them to pay for merging that bridge into its owner.
///
/// The callee only records the request — the merge itself runs after the trace
/// returns, because the host holds the driver mutably across the whole
/// compiled run.
#[derive(Clone, Copy)]
pub struct InlineTripProbe {
    /// Address of this bridge's own `u64` entry counter.
    pub counter_addr: u32,
    /// Entry count at which the callback fires — once, on equality.
    pub threshold: u64,
    /// `__indirect_function_table` index of the `(i64) -> i64` callback.
    pub trip_fn_ptr: i64,
    /// The callback's only argument: address of the `PendingInlineSlot`.
    pub pending_slot: i64,
}

/// Owned inputs for one wasm module build.  A loop retains this after its
/// first build so it can emit the same trace again without revisiting mutable
/// backend state such as GC-reference interning.
pub struct ModuleBuildInputs {
    pub inputargs: Vec<InputArgRc>,
    /// These are the post-intern operations.  Re-interning them would lose the
    /// already allocated GC-table base encoded by `gc_table_base`.
    pub ops: Vec<Op>,
    /// Producers named by `ops`' args and fail args. The stored `ops` are
    /// `Op::clone`s whose args still name the original producer objects;
    /// this list keeps those objects alive for re-emission without relying
    /// on `Operand`'s strong count (the analog of the trace boxes staying
    /// reachable from the retained operation list).
    pub arg_producers: Vec<OpRc>,
    /// InputArg producers named by `ops`' args and fail args. Some already
    /// sit in `inputargs`; `rebase_region_value_ids` and tests mint others
    /// that are not `InputArgRc::ptr_eq` any entry of that list.
    pub arg_inputargs: Vec<InputArgRc>,
    /// Loop-closing bridge regions emitted inside this loop's wasm function.
    /// Each is retained in its own trace's numbering; `build_wasm_module`
    /// rebases them onto a private id range before merging, because the owner
    /// and every region number their values independently from zero.
    pub inlined_bridges: Vec<InlinedBridge>,
    pub vtable_offset: Option<usize>,
    pub classptr_to_typeid: IndexMap<i64, u32>,
    pub guard_gc_type_info: GuardGcTypeInfo,
    pub alloc: AllocHelpers,
    pub wb: WriteBarrierHelpers,
    pub nursery: Option<NurseryAllocParams>,
    pub invalidated_flag_addr: u32,
    pub gc_table_base: u32,
    /// `GcTable::compile_key` for each slot at `gc_table_base`, in order.
    pub gc_const_keys: Vec<usize>,
    pub fail_index_base: u32,
    pub bridge_cells_base: u32,
    /// Per-guard cell addresses in collect order. A non-zero entry is the
    /// guard's existing cell; re-emission passes these so the new module
    /// loads the same cells instead of a fresh array.
    pub guard_cell_addrs: Vec<u32>,
    /// A bridge reached from an armed guard takes its fail values as `i64`
    /// parameters after the frame pointer. Float bits use the same i64 carrier,
    /// so a single function type per arity covers every failure signature.
    pub bridge_entry_arity: Option<usize>,
    /// Emit fixed-arity guard-to-bridge parameter tail-call arms for the
    /// guards of `ops`. A merged region's guards follow its own
    /// [`InlinedBridge::param_dispatch`].
    pub bridge_param_dispatch: bool,
    /// Guest-memory counters baked into an armed trace-entry census module.
    /// `None` keeps the generated module byte-identical to the normal path.
    pub trace_entry_census: Option<crate::TraceEntryCensusStorage>,
    /// The host accepts the wide-arithmetic proposal, so the high word of a
    /// product is one `i64.mul_wide_u`.
    pub wide_arithmetic: bool,
    /// Entry counter and callback for a bridge whose merge into its owner is
    /// deferred until it has been crossed often enough to pay for the owner's
    /// re-emission. `None` keeps the generated module byte-identical.
    pub inline_trip: Option<InlineTripProbe>,
    pub external_jump_slot: u32,
    pub external_jump_key: u32,
    /// The target loop's `trace_wide` table slot, when it published one. The
    /// slot the host appends beside `external_jump_slot` holds that owner's
    /// frozen-arity parameter entry, so a loop-closing JUMP can hand its args
    /// over as wasm parameters instead of writing them to frame slots the
    /// target's narrow shim would immediately read back. `0` = the target has
    /// no wide entry.
    pub external_jump_wide_slot: u32,
    /// `LabelTarget::wide_arity` of `external_jump_wide_slot`. Unused when
    /// the slot is 0. The JUMP declares `(i32, i64×this) -> i32`.
    pub external_jump_wide_arity: usize,
    /// Frozen owner `trace_wide` width. `None` computes from the current ops
    /// (direct codegen tests). `Some(0)` is a frozen absence; `Some(n)` is the
    /// width first compile published and every re-emit must keep.
    pub frozen_label_param_arity: Option<usize>,
    pub frame: FrameGeometry,
    pub ca: CaParams,
    pub arena: Rc<CompileArena>,
}

/// The cross-module target of a region's closing JUMP, as `compile_bridge`
/// resolved it for the bridge the region stands in for.
///
/// The region's owner declares the target's wide type `(i32, i64×wide_arity)
/// -> i32` (deduped with the owner's own label-param type when the widths
/// match) and `return_call_indirect`s `wide_slot`, the same lowering a
/// standalone loop-closing bridge uses. `wide_slot == 0`, or a JUMP whose
/// arg count exceeds `wide_arity`, still spills into `frame` and tail-calls
/// the type-0 shim at `slot`.
#[derive(Clone, Debug)]
pub struct ExternalJump {
    /// `__indirect_function_table` slot of the target loop's narrow entry.
    pub slot: u32,
    /// Resume-at-LABEL dispatch key: `target label ordinal + 1`, or `0` when
    /// the target is not peeled.
    pub key: u32,
    /// Target loop's frame. Spill and dispatch-key stores use these offsets
    /// (`remap_frame_layout`); the narrow shim reloads the same words.
    pub frame: FrameGeometry,
    /// `LabelTarget::wide_slot` of this JUMP's target. `0` = no wide entry;
    /// the JUMP takes the type-0 shim path.
    pub wide_slot: u32,
    /// `LabelTarget::wide_arity` of `wide_slot`. Unused when the slot is 0.
    pub wide_arity: usize,
}

pub struct InlinedBridge {
    /// Per-trace fail index of the guard that enters this region.
    pub source_fail_index: u32,
    /// Where this region's closing JUMP goes when it names a LABEL published
    /// by ANOTHER module. `None` is the in-module case: the JUMP rebinds the
    /// owner's own loop args and lowers to a `br`.
    pub external_jump: Option<ExternalJump>,
    /// Emit this region's block outside the header `loop` and its body past
    /// that loop's `end`, rather than inside it.
    ///
    /// Forced when the source guard is in the peeled preamble, which has not
    /// entered the loop the inside blocks are opened in. It is also the only
    /// placement left to a region attaching AFTER one of those, because merging
    /// is append-only: an outside region's ops are the tail of the merged
    /// stream, and splicing anything ahead of them would renumber the exits its
    /// own sub-bridges' dispatch cells are keyed by.
    pub outside_loop: bool,
    /// The `bridge_param_dispatch` this region's own bridge module was born
    /// with. Bridges already attached to its guards were compiled with the
    /// matching entry type, so the merged module keeps it for these guards.
    pub param_dispatch: bool,
    pub trace_id: u64,
    pub inputargs: Vec<InputArgRc>,
    pub ops: Vec<Op>,
    /// Producers named by `ops`' args and fail args. The stored `ops` are
    /// `Op::clone`s whose args still name the original producer objects;
    /// this list keeps those objects alive for re-emission without relying
    /// on `Operand`'s strong count (the analog of the trace boxes staying
    /// reachable from the retained operation list).
    pub arg_producers: Vec<OpRc>,
    /// InputArg producers named by `ops`' args and fail args. Some already
    /// sit in `inputargs`; rebase mints others that are not
    /// `InputArgRc::ptr_eq` any entry of that list.
    pub arg_inputargs: Vec<InputArgRc>,
    /// Base of this already-interned region's GC table. Each region retains
    /// its own roots; codegen selects it by the LoadFromGcTable producer.
    pub gc_table_base: u32,
    /// `GcTable::compile_key` for each slot at `gc_table_base`, in order.
    pub gc_const_keys: Vec<usize>,
    pub arena: Rc<CompileArena>,
}

/// Whether the exact operation stream emitted for `inputs` has a local loop
/// back-edge target.  An inline bridge transfers with `br`, which can only
/// target the wasm `loop` opened for that LABEL.
pub fn merged_stream_has_loop_label(inputs: &ModuleBuildInputs) -> bool {
    let mut ops = inputs.ops.clone();
    for bridge in &inputs.inlined_bridges {
        ops.extend(bridge.ops.iter().cloned());
    }
    find_loop_label_index(&ops).is_some_and(|label_idx| label_idx < inputs.ops.len())
}

/// Whether a bridge runs straight to its `FINISH`: no JUMP to follow and no
/// LABEL to come back to.
pub fn ends_in_finish(ops: &[Op]) -> bool {
    ops.last().is_some_and(|op| op.opcode == OpCode::Finish)
        && !ops
            .iter()
            .any(|op| matches!(op.opcode, OpCode::Label | OpCode::Jump))
}

/// Whether control that enters this region never returns to the owner's ops.
/// Such a region needs only a forward `br` to its own block, so it can be
/// placed outside the header `loop`, or in an owner that has none.
fn region_leaves_owner(region: &InlinedBridge) -> bool {
    region.external_jump.is_some() || ends_in_finish(&region.ops)
}

/// Whether the guard at exit ordinal `fail_index` sits in the peeled preamble,
/// ahead of the loop header LABEL.
///
/// A region attaching to such a guard cannot take the loop-body placement: its
/// block would be opened inside the `loop` the preamble has not entered.
/// `build_function` gives this class its own blocks outside that loop and
/// emits their bodies after it closes, which is why the ordinal decides the
/// emission order of the merged stream.
///
/// `fail_index` is the exit ordinal within the owner's own stream — the
/// numbering `collect_guards_and_vars` assigns and `InlinedBridge` records as
/// `source_fail_index`. The merged stream appends every region after the
/// owner, so the same ordinal reads the same guard there.
pub fn source_guard_precedes_loop_label(ops: &[Op], fail_index: u32) -> bool {
    match (exit_op_index(ops, fail_index), find_loop_label_index(ops)) {
        (Some(pos), Some(label_idx)) => pos < label_idx,
        _ => false,
    }
}

/// An outside-loop region skips its target LABEL's capture loader. The
/// source path must therefore have crossed that LABEL already. Share this
/// structural check between emission and deferred-inline eligibility.
/// A failed install restores the out-of-line cell, so a compile-time
/// miss (sibling peel not yet attached) can still arm a trip.
pub fn outside_region_labels_initialized(
    owner_ops: &[Op],
    source_fail_index: u32,
    region_ops: &[Op],
) -> bool {
    let Some(guard_pos) = exit_op_index(owner_ops, source_fail_index) else {
        return false;
    };
    region_ops
        .iter()
        .filter(|op| op.opcode == OpCode::Jump)
        .all(|jump| {
            find_jump_target_label_index(owner_ops, jump).is_some_and(|label| label < guard_pos)
        })
}

/// Whether these ops carry a `GUARD_NOT_INVALIDATED`, so their validity is
/// watched through the invalidation flag of whichever module emits them.
pub fn has_invalidation_guard(ops: &[Op]) -> bool {
    ops.iter()
        .any(|op| op.opcode == OpCode::GuardNotInvalidated)
}

/// Position in `ops` of the exit with ordinal `fail_index`.
fn exit_op_index(ops: &[Op], fail_index: u32) -> Option<usize> {
    ops.iter()
        .enumerate()
        .filter(|(_, op)| op.opcode.is_guard() || op.opcode == OpCode::Finish)
        .nth(fail_index as usize)
        .map(|(pos, _)| pos)
}

/// Every `OpRc` an arg or fail arg of `ops` names (`Operand::bound_op`).
/// Duplicates allowed; no dedup map. Analog of
/// `ExportedState.short_box_producer_roots` / cranelift `MergeSource.ops`.
pub fn arg_producers(ops: &[Op]) -> Vec<OpRc> {
    let mut out = Vec::new();
    for op in ops {
        for arg in op.args_slice() {
            if let Some(producer) = arg.bound_op() {
                out.push(producer);
            }
        }
        if let Some(fail_args) = op.guard_fail_args() {
            for arg in fail_args {
                if let Some(producer) = arg.bound_op() {
                    out.push(producer);
                }
            }
        }
    }
    out
}

/// Every `InputArgRc` an arg or fail arg of `ops` names
/// (`Operand::bound_inputarg`). Duplicates allowed. Needed because
/// rebase mints an InputArg that is not `InputArgRc::ptr_eq` the
/// compile's `inputargs` list.
pub fn arg_inputargs(ops: &[Op]) -> Vec<InputArgRc> {
    let mut out = Vec::new();
    for op in ops {
        for arg in op.args_slice() {
            if let Some(producer) = arg.bound_inputarg() {
                out.push(producer);
            }
        }
        if let Some(fail_args) = op.guard_fail_args() {
            for arg in fail_args {
                if let Some(producer) = arg.bound_inputarg() {
                    out.push(producer);
                }
            }
        }
    }
    out
}

/// Clone rewritten boxes to `Op` inners while those boxes still keep the
/// producers the inners' args name, and return both. `Operand` holds no
/// count; the `OpRc` list is [`ModuleBuildInputs::arg_producers`].
pub fn ops_with_arg_keepalive(rewritten: Vec<OpRc>) -> (Vec<Op>, Vec<OpRc>) {
    let ops: Vec<Op> = rewritten.iter().map(|rc| (**rc).clone()).collect();
    let mut keep = arg_producers(&ops);
    keep.extend(rewritten);
    (ops, keep)
}

impl ModuleBuildInputs {
    /// Refill keepalive lists from the stored `ops` clones (and each
    /// inlined region's). Used after a rewrite replaces `ops`.
    pub fn refresh_arg_producers(&mut self) {
        self.arg_producers = arg_producers(&self.ops);
        self.arg_inputargs = arg_inputargs(&self.ops);
        for region in &mut self.inlined_bridges {
            region.arg_producers = arg_producers(&region.ops);
            region.arg_inputargs = arg_inputargs(&region.ops);
        }
    }
}

impl Clone for InlinedBridge {
    fn clone(&self) -> Self {
        Self {
            source_fail_index: self.source_fail_index,
            external_jump: self.external_jump.clone(),
            outside_loop: self.outside_loop,
            param_dispatch: self.param_dispatch,
            trace_id: self.trace_id,
            inputargs: self.inputargs.iter().cloned().collect(),
            ops: self.ops.clone(),
            arg_producers: self.arg_producers.clone(),
            arg_inputargs: self.arg_inputargs.clone(),
            gc_table_base: self.gc_table_base,
            gc_const_keys: self.gc_const_keys.clone(),
            arena: Rc::clone(&self.arena),
        }
    }
}

impl Clone for ModuleBuildInputs {
    fn clone(&self) -> Self {
        Self {
            inputargs: self.inputargs.iter().cloned().collect(),
            ops: self.ops.clone(),
            arg_producers: self.arg_producers.clone(),
            arg_inputargs: self.arg_inputargs.clone(),
            inlined_bridges: self.inlined_bridges.clone(),
            vtable_offset: self.vtable_offset,
            classptr_to_typeid: self.classptr_to_typeid.clone(),
            guard_gc_type_info: self.guard_gc_type_info.clone(),
            alloc: self.alloc,
            wb: self.wb,
            nursery: self.nursery.clone(),
            invalidated_flag_addr: self.invalidated_flag_addr,
            gc_table_base: self.gc_table_base,
            gc_const_keys: self.gc_const_keys.clone(),
            fail_index_base: self.fail_index_base,
            bridge_cells_base: self.bridge_cells_base,
            guard_cell_addrs: self.guard_cell_addrs.clone(),
            bridge_entry_arity: self.bridge_entry_arity,
            bridge_param_dispatch: self.bridge_param_dispatch,
            trace_entry_census: self.trace_entry_census,
            wide_arithmetic: self.wide_arithmetic,
            inline_trip: self.inline_trip,
            external_jump_slot: self.external_jump_slot,
            external_jump_key: self.external_jump_key,
            external_jump_wide_slot: self.external_jump_wide_slot,
            external_jump_wide_arity: self.external_jump_wide_arity,
            frozen_label_param_arity: self.frozen_label_param_arity,
            frame: self.frame,
            ca: self.ca.clone(),
            arena: Rc::clone(&self.arena),
        }
    }
}

/// One past the highest value id `inputargs`/`ops` define or read. Mirrors the
/// `max_var` half of `collect_guards_and_vars` without its guard collection,
/// which stamps per-value counters onto guard descrs and must run once only.
fn value_id_end(inputargs: &[InputArgRc], ops: &[Op]) -> u32 {
    let mut end: u32 = 0;
    for ia in inputargs {
        if ia.index + 1 > end {
            end = ia.index + 1;
        }
    }
    for op in ops {
        if let Some(id) = result_value_raw(op) {
            end = end.max(id + 1);
        }
        for a in op.getarglist().iter() {
            widen_value_id(a.to_opref(), &mut end);
        }
        if let Some(fa) = op.getfailargs() {
            for a in fa.iter() {
                widen_value_id(a.to_opref(), &mut end);
            }
        }
    }
    end
}

/// Move every value id a region defines or reads up by `offset`, returning the
/// rebased region and the width of the id range it now occupies.
///
/// The owner trace and each region are separately recorded traces, so both
/// number their values from zero and their ids overlap. A region is entered by
/// `local.set`ting the id each of its input args carries
/// (`emit_guard_inline_bridge_move`) and leaves through the loop header, so an
/// id it shares with an owner value that is live across the back edge
/// overwrites that value for every following iteration. Rebasing onto a
/// disjoint range is what makes the merged stream's single local namespace
/// sound.
///
/// `TempVar` ids live in a reserved high strip and constants in their own
/// namespace; neither indexes a value local, so both pass through unchanged.
fn rebase_region_value_ids(
    bridge: &InlinedBridge,
    offset: u32,
) -> Result<(InlinedBridge, u32), BackendError> {
    let shift = |r: OpRef| -> OpRef {
        match value_box_raw(r) {
            Some(id) => r.with_raw(id + offset),
            None => r,
        }
    };

    let width = value_id_end(&bridge.inputargs, &bridge.ops);
    // `with_raw` keeps the variant, but the emitters classify by raw payload
    // (`OpRef::raw_is_constant`), so an id shifted to or past the limit reads
    // as a constant and its result is skipped. Decline instead: the merged
    // stream is an optimization, and no renumbering is correct once the
    // region's range no longer fits below the limit.
    if offset
        .checked_add(width)
        .is_none_or(|end| end > OpRef::VALUE_ID_LIMIT)
    {
        return Err(BackendError::Unsupported(format!(
            "wasm backend: inlined bridge value ids exceed the value-id space \
             (offset {offset}, width {width})"
        )));
    }
    let inputargs: Vec<InputArgRc> = bridge
        .inputargs
        .iter()
        .map(|ia| InputArgRc::new(InputArg::from_type(ia.tp.get(), ia.index + offset)))
        .collect();
    // `Op::clone` gives the copy its own arg/failarg slots, but the operands in
    // them keep pointing at the region's original producers, whose `pos` this
    // must not touch — the region is retained for the next re-emission. So each
    // moved reference is rebound to a synthetic producer carrying the new id.
    // The minted `OpRc` / `InputArgRc` is kept in `arg_producers` /
    // `arg_inputargs` (`bound_from_opref_into`, owned by this
    // rebased `InlinedBridge`).
    let ops: Vec<Op> = bridge.ops.to_vec();
    let mut minted_ops: Vec<OpRc> = Vec::new();
    let mut minted_inputargs: Vec<InputArgRc> = Vec::new();
    for op in &ops {
        op.pos().set(shift(op.pos().get()));
        for (i, arg) in op.getarglist().iter().enumerate() {
            let before = arg.to_opref();
            let after = shift(before);
            if after != before {
                op.setarg(
                    i,
                    mint_rebased_operand(
                        after,
                        &mut minted_ops,
                        &mut minted_inputargs,
                        &bridge.arena,
                    ),
                );
            }
        }
        if let Some(mut fail_args) = op.getfailargs() {
            let mut moved = false;
            for slot in fail_args.iter_mut() {
                let before = slot.to_opref();
                let after = shift(before);
                if after != before {
                    *slot = mint_rebased_operand(
                        after,
                        &mut minted_ops,
                        &mut minted_inputargs,
                        &bridge.arena,
                    );
                    moved = true;
                }
            }
            if moved {
                op.setfailargs(fail_args);
            }
        }
    }

    let mut producers = arg_producers(&ops);
    producers.extend(minted_ops);
    let mut inputarg_roots = arg_inputargs(&ops);
    inputarg_roots.extend(minted_inputargs);

    Ok((
        InlinedBridge {
            source_fail_index: bridge.source_fail_index,
            external_jump: bridge.external_jump.clone(),
            outside_loop: bridge.outside_loop,
            param_dispatch: bridge.param_dispatch,
            trace_id: bridge.trace_id,
            inputargs,
            arg_producers: producers,
            arg_inputargs: inputarg_roots,
            ops,
            gc_table_base: bridge.gc_table_base,
            gc_const_keys: bridge.gc_const_keys.clone(),
            arena: Rc::clone(&bridge.arena),
        },
        width,
    ))
}

/// Mint a synthetic producer for a shifted region id with
/// `Operand::bound_from_opref_into` so `InlinedBridge.arg_producers` /
/// `arg_inputargs` own it. Constant cells live on `arena`
/// (`InlinedBridge.arena`).
fn mint_rebased_operand(
    after: OpRef,
    arg_producers: &mut Vec<OpRc>,
    arg_inputargs: &mut Vec<InputArgRc>,
    arena: &CompileArena,
) -> Operand {
    Operand::bound_from_opref_into(after, arg_producers, arg_inputargs, arena)
}

/// Build a wasm module from majit IR.
pub fn build_wasm_module(
    inputs: &ModuleBuildInputs,
) -> Result<BuildWasmModuleOutput, BackendError> {
    build_wasm_module_reporting_shortage(inputs, &mut None)
}

/// [`build_wasm_module`], also naming the frame layout shortage when the build
/// declines because `inputs.frame` is too small. A caller that may grow the
/// frame (`_check_frame_depth`) extends it by that shortage and builds again.
pub(crate) fn build_wasm_module_reporting_shortage(
    inputs: &ModuleBuildInputs,
    shortage_out: &mut Option<super::FrameShortage>,
) -> Result<BuildWasmModuleOutput, BackendError> {
    let ModuleBuildInputs {
        inputargs,
        ops,
        arg_producers: _,
        arg_inputargs: _,
        inlined_bridges,
        vtable_offset,
        classptr_to_typeid,
        guard_gc_type_info,
        alloc,
        wb,
        nursery,
        invalidated_flag_addr,
        gc_table_base,
        gc_const_keys,
        fail_index_base,
        bridge_cells_base,
        guard_cell_addrs,
        bridge_entry_arity,
        bridge_param_dispatch,
        trace_entry_census,
        wide_arithmetic,
        inline_trip,
        external_jump_slot,
        external_jump_key,
        external_jump_wide_slot,
        external_jump_wide_arity,
        frozen_label_param_arity,
        frame,
        ca,
        arena: _,
    } = inputs;
    let ops_with_string_descrs;
    let ops: &[Op] = if ops.iter().any(needs_builtin_string_descr) {
        let cloned = ops.to_vec();
        inject_builtin_string_descrs(&cloned);
        ops_with_string_descrs = cloned;
        &ops_with_string_descrs
    } else {
        ops
    };
    // A bridge region has no function-entry loads, but its InputArgs and ops
    // still need locals, liveness, homes, guard exits, and call signatures.
    // Analyse the complete function as one stream while keeping `inputargs`
    // below as the actual function-entry list.
    // A normal module is emitted directly from its retained vectors.  Keep
    // that path allocation-free: code generation runs in the guest process,
    // so transient merged-stream allocations can otherwise perturb the next
    // collection boundary before any bridge is attached.
    let mut merged_inputargs = Vec::new();
    let mut merged_ops = Vec::new();
    let mut gc_table_bases = IndexMap::new();
    let mut rebased_bridges: Vec<InlinedBridge> = Vec::new();
    let (analysis_inputargs, analysis_ops): (&[InputArgRc], &[Op]) = if inlined_bridges.is_empty() {
        (inputargs, ops)
    } else {
        merged_inputargs.extend(inputargs.iter().cloned());
        merged_ops.extend(ops.iter().cloned());
        // The merged stream has one local namespace, so every region has to be
        // moved off the ids the owner and the earlier regions already use.
        let mut next_value_id = value_id_end(inputargs, ops);
        for bridge in inlined_bridges {
            let (bridge, width) = rebase_region_value_ids(bridge, next_value_id)?;
            next_value_id += width;
            merged_inputargs.extend(bridge.inputargs.iter().cloned());
            for op in &bridge.ops {
                if op.opcode == OpCode::LoadFromGcTable {
                    gc_table_bases.insert(op.pos().get().raw(), bridge.gc_table_base);
                }
            }
            merged_ops.extend(bridge.ops.iter().cloned());
            rebased_bridges.push(bridge);
        }
        inject_builtin_string_descrs(&merged_ops);
        (&merged_inputargs, &merged_ops)
    };
    // Guard-entry moves and region emission must name the rebased ids, not the
    // ids the retained regions still carry.
    let emitted_bridges: &[InlinedBridge] = if inlined_bridges.is_empty() {
        inlined_bridges
    } else {
        &rebased_bridges
    };
    let region_spans = InlinedRegionSpan::collect(analysis_ops.len(), emitted_bridges);
    let (mut guards, num_vars) = collect_guards_and_vars(analysis_inputargs, analysis_ops);
    park_guard_value_counters(&mut guards, inputargs.len());
    record_physical_fail_locs(&mut guards, *frame);

    // An inlined bridge that closes into the owner branches back with wasm
    // `br`.  The merged stream must therefore contain the local LABEL that
    // opens the wasm loop.  A region that leaves the owner has no such target
    // and is placed past the owner's ops.
    if inlined_bridges
        .iter()
        .any(|bridge| !(bridge.outside_loop && region_leaves_owner(bridge)))
        && !merged_stream_has_loop_label(inputs)
    {
        return Err(BackendError::Unsupported(
            "wasm backend: inlined bridge stream has no local loop LABEL".into(),
        ));
    }
    for bridge in inlined_bridges {
        if bridge.ops.is_empty() {
            return Err(BackendError::Unsupported(
                "wasm backend: inlined bridge stream has an empty region".into(),
            ));
        }
        // The back edge rebinds the target LABEL's args from the region's
        // closing JUMP as a parallel move bounded by `min(jump, label)`, so a
        // JUMP naming fewer args leaves the remaining loop-carried locals
        // holding whatever the failing iteration left in them. Nothing
        // downstream reports that: wasm offset 0 is valid linear memory, so a
        // stale or zero Ref is read as an object instead of trapping.
        // `resolve_cross_loop_jump_target` refuses an arity mismatch before a
        // region is ever retained; this asserts the same invariant where the
        // move is emitted, rather than trusting a check in another file.
        if let Some(jump) = bridge
            .ops
            .last()
            .filter(|op| op.opcode == OpCode::Jump && bridge.external_jump.is_none())
        {
            let label_args = find_label_args(analysis_ops, jump);
            let jump_arity = jump.getarglist().len();
            if jump_arity < label_args.len() {
                return Err(BackendError::Unsupported(format!(
                    "wasm backend: inlined bridge JUMP rebinds {jump_arity} of the \
                     target LABEL's {} args",
                    label_args.len()
                )));
            }
        }
        // A region can carry a CALL_ASSEMBLER this build has no arm for. The
        // dedicated arm is selected by `ca.emit_ca`, which is decided when the
        // OWNER is compiled, and it reads the callee's geometry out of
        // `ca.targets`; a region merged in later brings its own callee. An op
        // that misses that arm does not fail — it falls through to the ordinary
        // residual-call arm, which lowers arg 0 as an
        // `__indirect_function_table` slot, and a CALL_ASSEMBLER's arg 0 is the
        // callee's first frame slot. That calls whatever the slot happens to
        // index and returns its result as the callee's, which is a silent wrong
        // answer rather than a trap. `wasm_unsupported_trace_reason` asks this
        // question of every trace's own ops; the merged stream is the one place
        // it is never re-asked, so ask it here.
        for op in &bridge.ops {
            if !op.opcode.is_call_assembler() {
                continue;
            }
            let target = op.getdescr().as_ref().and_then(call_assembler_token_key);
            if !ca.emit_ca || target.is_none_or(|token| !ca.targets.contains_key(&token)) {
                return Err(BackendError::Unsupported(format!(
                    "wasm backend: inlined bridge carries {:?}, which the owner \
                     build has no CALL_ASSEMBLER arm for",
                    op.opcode
                )));
            }
        }
        let source_guard = guards
            .get(bridge.source_fail_index as usize)
            .ok_or_else(|| {
                BackendError::Unsupported(
                    "wasm backend: inlined bridge source guard is outside the owner stream".into(),
                )
            })?;
        let source_args = live_fail_arg_count(
            source_guard.meta_descr.as_ref(),
            source_guard.fail_arg_refs.len(),
        );
        if source_args != bridge.inputargs.len() {
            return Err(BackendError::Unsupported(format!(
                "wasm backend: inlined bridge input arity {} differs from source guard arity {source_args}",
                bridge.inputargs.len(),
            )));
        }
    }

    // `fail_index` stays a per-module ordinal for bridge-cell addressing.
    // The exit names itself by the descr cell in `jf_descr`, so a chained
    // module does not share an index space. `build_function` seeds
    // `guard_idx` with this base; mirror that on `GuardExit.fail_index`.
    for (index, g) in guards.iter_mut().enumerate() {
        g.fail_index += *fail_index_base;
        let from_list = guard_cell_addrs
            .get(index)
            .copied()
            .filter(|&addr| addr != 0);
        let preexisting = g
            .meta_descr
            .as_ref()
            .and_then(|meta| meta.as_fail_descr())
            .map(|fd| fd.adr_jump_offset())
            .filter(|&addr| addr > crate::PENDING_NO_CELL);
        let addr = if let Some(addr) = from_list.or(preexisting.map(|addr| addr as u32)) {
            addr
        } else if *bridge_cells_base != 0 {
            *bridge_cells_base
                + (g.fail_index - *fail_index_base) * std::mem::size_of::<u32>() as u32
        } else {
            0
        };
        // `adr_jump_offset` is stamped by the caller once the module is
        // accepted (`patch_pending_failure_recoveries`). A build that is
        // declined after this point drops the cell array, so a stamp written
        // here would leave the descr naming freed memory for the next compile.
        g.bridge_cell = addr;
    }
    let cell_addrs: Vec<u32> = guards.iter().map(|g| g.bridge_cell).collect();

    // Inter-trace chaining: a loop trace's guard exits dispatch to a compiled
    // bridge in-module via `call_indirect` through the shared
    // `__indirect_function_table` (see the epilogue in `build_function`)
    // instead of returning the guard index to the host and round-tripping
    // through the interpreter. Each guard owns one i32 cell in a contiguous
    // `[u32]` array (indexed by `fail_index`) holding its bridge's table slot,
    // `0` = no bridge yet. The array lives in the shared linear memory so the
    // trace reads it and `compile_bridge` (guest-side) writes it. On native
    // builds the trace is never executed, so `alloc_bridge_cells` returns 0 and
    // the dispatch is omitted entirely — the module stays byte-identical.
    // Label-less traces still want guard cells: the self-recursive
    // CALL_ASSEMBLER case chains a guard exit of a Label-less recursion LOOP
    // into its CA bridge, and a BRIDGE's own guards chain nested sub-bridges the
    // same way (a hot guard inside a chained bridge would otherwise round-trip
    // to the host forever). So any guarded trace wants dispatch cells.
    let bridge_dispatch = *bridge_cells_base != 0 || cell_addrs.iter().any(|&addr| addr != 0);
    // Whether any exit still emitted as one enters its bridge through the
    // frame. Those exits share one epilogue that tests the cell before the
    // recovery header is written, so the recovery mode is the module's, while
    // the entry convention is each region's.
    let has_frame_guards = bridge_dispatch
        && analysis_ops
            .iter()
            .enumerate()
            .filter(|(_, op)| op.opcode.is_guard() || op.opcode == OpCode::Finish)
            .enumerate()
            .any(|(exit, (op_idx, op))| {
                op.opcode != OpCode::Finish
                    && !InlinedRegionSpan::param_dispatch_at(
                        &region_spans,
                        *bridge_param_dispatch,
                        op_idx,
                    )
                    && !inlined_bridges
                        .iter()
                        .any(|bridge| bridge.source_fail_index as usize == exit)
            });

    // Frame value slots (inputs at entry, fail-arg spills at guard exit) occupy
    // `[1, 1 + max(num inputs, max fail args))`. They precede the dispatch key,
    // Ref homes, and the force region (sized to GUARD_NOT_FORCED live fail args);
    // a chained bridge that needs more keeps those offsets and appends a tail
    // (`FrameGeometry::extend`).
    let label_resume = LabelResumeData::collect_with_regions(
        &analysis_inputargs,
        &analysis_ops,
        &region_spans,
        inputargs.len(),
    );
    let max_value_slots =
        normal_frame_value_slots_for(&analysis_inputargs, &analysis_ops, inputargs.len())
            + label_resume.scalar_slots;
    if max_value_slots > frame.value_slots {
        let shortage = super::FrameShortage::new(
            super::FrameShortageKind::FrameValueSlots,
            max_value_slots,
            frame.value_slots,
        );
        if !inlined_bridges.is_empty() {
            super::record_inline_geometry(shortage.kind, shortage.needed, shortage.available);
        }
        *shortage_out = Some(shortage);
        return Err(BackendError::Unsupported(format!(
            "wasm backend: {} frame value slots exceed compiled frame layout ({})",
            shortage.needed, shortage.available,
        )));
    }
    let needed_force_slots = frame_force_slots(&analysis_inputargs, &analysis_ops);
    if needed_force_slots > frame.force_slots {
        let shortage = super::FrameShortage::new(
            super::FrameShortageKind::ForceSlots,
            needed_force_slots,
            frame.force_slots,
        );
        if !inlined_bridges.is_empty() {
            super::record_inline_geometry(shortage.kind, shortage.needed, shortage.available);
        }
        *shortage_out = Some(shortage);
        return Err(BackendError::Unsupported(format!(
            "wasm backend: {} force slots exceed compiled frame layout ({})",
            shortage.needed, shortage.available,
        )));
    }

    let label_param_arity = resolved_label_param_arity(
        inputargs,
        ops,
        *bridge_entry_arity,
        *frozen_label_param_arity,
    );
    let label_param_entry = label_param_arity > 0;
    let entry_param_count = 1 + if label_param_entry {
        label_param_arity
    } else {
        bridge_entry_arity.unwrap_or(0)
    } as u32;
    if let Some(arity) = bridge_entry_arity
        && *arity != inputargs.len()
    {
        return Err(BackendError::Unsupported(format!(
            "wasm backend: bridge parameter arity {arity} differs from input arity {}",
            inputargs.len(),
        )));
    }
    let value_types = collect_value_types(
        &analysis_inputargs,
        &analysis_ops,
        num_vars,
        entry_param_count,
    );
    let ref_values = RefValues::collect(&analysis_inputargs, &analysis_ops);
    let ref_homes = RefHomes::collect(
        &analysis_inputargs,
        &analysis_ops,
        ca.emit_ca,
        &label_resume.captured_refs,
        &region_spans,
    );
    let num_ref_homes = ref_homes.len();
    let mut const_tables = ConstPtrTables {
        entries: Vec::new(),
    };
    const_tables.push(*gc_table_base, gc_const_keys);
    for bridge in emitted_bridges {
        const_tables.push(bridge.gc_table_base, &bridge.gc_const_keys);
    }
    // x86 `store_force_descr` / `store_info_on_descr`: the locations are static
    // once RefHomes has assigned the homes.
    let sign = std::mem::size_of::<isize>();
    for (guard, (op_idx, op)) in guards.iter_mut().zip(
        analysis_ops
            .iter()
            .enumerate()
            .filter(|(_, op)| op.opcode.is_guard() || op.opcode == OpCode::Finish),
    ) {
        if !matches!(op.opcode, OpCode::GuardNotForced | OpCode::GuardNotForced2) {
            continue;
        }
        guard.publishes_finish_gcmap = op.opcode == OpCode::GuardNotForced2;
        // Everything a GUARD_NOT_FORCED names is defined before the call it
        // brackets, except the call's own result. A void call has no result;
        // `pos().raw()` is `_count` and must not blank a failarg whose `_index`
        // equals that count.
        let undefined = (op.opcode == OpCode::GuardNotForced && op_idx > 0)
            .then(|| &analysis_ops[op_idx - 1])
            .filter(|call| call_publishes_force_descr(call.opcode))
            .and_then(result_value_raw);
        guard.force_locs = force_locs(
            op,
            undefined,
            &ref_homes,
            *frame,
            &const_tables,
            InlinedRegionSpan::gc_table_base_at(&region_spans, *gc_table_base, op_idx),
        );
    }
    // `generate_quick_failure` stores `guardtok.gcmap` into `jf_gcmap` and
    // the descr into `jf_descr` before the recovery stub returns. A FINISH
    // after GUARD_NOT_FORCED_2 publishes that guard's `_finish_gcmap` (plus
    // the result Ref when there is one), matching `genop_finish`. The frame of
    // any other FINISH keeps no loop, so its map is [`GCMAP_FOR_FINISH`].
    let mut pending_finish: Vec<u32> = Vec::new();
    let mut exit_gcmaps = ParkedGcmaps::new(ca.resources_sink);
    for guard in guards.iter_mut() {
        let mut indices = if guard.is_finish {
            // The FINISH ends the arm GUARD_NOT_FORCED_2 is in. An inlined
            // region's FINISH is in another one.
            std::mem::take(&mut pending_finish)
        } else {
            ref_spill_item_indices(guard, sign)
        };
        if guard.is_finish && guard.fail_arg_types.first() == Some(&Type::Ref) {
            if let Some(slot) = physical_fail_slot(guard, 0) {
                let bit = ((FRAME_SLOT_BASE as usize + slot * 8) / sign) as u32;
                if !indices.contains(&bit) {
                    indices.push(bit);
                }
            }
        }
        if guard.publishes_finish_gcmap {
            pending_finish = guard
                .force_locs
                .iter()
                .filter_map(|loc| match loc {
                    ForceLoc::Home(ofs) => Some(ofs / sign as u32),
                    _ => None,
                })
                .collect();
        }
        guard.exit_gcmap_ptr = if guard.is_finish && indices == [FINISH_RESULT_ITEM] {
            GCMAP_FOR_FINISH.as_ptr() as usize
        } else {
            exit_gcmaps.intern(indices) as usize
        };
    }
    let shortage = if num_ref_homes > frame.addressable_ordinary_homes() {
        Some(super::FrameShortage::new(
            super::FrameShortageKind::OrdinaryRefHomes,
            num_ref_homes,
            frame.addressable_ordinary_homes(),
        ))
    } else {
        label_resume.shortage(*frame)
    };
    if let Some(shortage) = shortage {
        if !inlined_bridges.is_empty() {
            super::record_inline_geometry(shortage.kind, shortage.needed, shortage.available);
        }
        *shortage_out = Some(shortage);
        let reason = match shortage.kind {
            super::FrameShortageKind::OrdinaryRefHomes => format!(
                "wasm backend: {} ordinary ref homes exceed compiled frame layout ({})",
                shortage.needed, shortage.available,
            ),
            super::FrameShortageKind::LabelResumeRefSlots => format!(
                "wasm backend: {} LABEL ref captures exceed label resume layout ({} label ref slots)",
                shortage.needed, shortage.available,
            ),
            super::FrameShortageKind::LabelResumeCaptureSlots => format!(
                "wasm backend: {} LABEL capture slots exceed label resume layout ({})",
                shortage.needed, shortage.available,
            ),
            super::FrameShortageKind::FrameValueSlots => {
                unreachable!("value-slot shortage was checked above")
            }
            super::FrameShortageKind::ForceSlots => {
                unreachable!("force-slot shortage was checked above")
            }
        };
        return Err(BackendError::Unsupported(reason));
    }

    // CA frames execute the source loop and this bridge on the source token's
    // offsets. A bridge that needs more slots keeps those offsets and appends
    // a tail (`FrameGeometry::extend`); `_check_frame_depth` /
    // `wasm_realloc_frame` grow the live frame (`assembler.py`
    // `_check_frame_depth`, `llmodel.py` `realloc_frame`). No global floor or
    // speculative slack is needed here.

    // This exact lowering census controls the host-trampoline import. Direct
    // residual helpers, including the CA arm's inline fast path, use
    // `call_indirect` and need no import. Residual trampoline stores go to
    // the module-static scratch (`jit_call_area_addr`).
    let needs_call = has_trampoline_calls(&analysis_inputargs, &analysis_ops, ca.emit_ca);
    // In-module residual calls: the largest
    // eligible `(i64×n)->i64` arity in this trace — residual CALLs (word
    // result or word-ABI void) plus the `CallMallocNursery*` / write-barrier
    // helper targets, which share the same uniform-i64 ABI — or `None` if there
    // are none. Used arities intern on first `call_indirect`; unused arities
    // in `0..=max` are not declared.
    let residual_max_arity = {
        let scanned = analysis_ops
            .iter()
            .filter_map(|op| direct_helper_i64_arity(op, &ref_values))
            // The `write_real_errno` / `read_real_errno` helpers around a
            // CALL_RELEASE_GIL with a `save_err` are `(i64)->i64`.
            .chain(
                analysis_ops
                    .iter()
                    .filter(|op| {
                        op.opcode.is_call_release_gil()
                            && const_operand_value(op.arg(0).to_opref())
                                .is_some_and(|save_err| save_err != 0)
                    })
                    .map(|_| 1),
            )
            .max();
        // `emit_frame_write_barrier` after each frame reload calls the
        // one-argument `wasm_jit_write_barrier`, which no trace operation names.
        let scanned = if wb.fn_ptr != 0 && analysis_ops.iter().any(collecting_site) {
            Some(scanned.map_or(1, |arity| arity.max(1)))
        } else {
            scanned
        };
        if ca.emit_ca {
            // The CA arm's frame helpers (`wasm_jit_ca_reload_frame()`,
            // `wasm_jit_ca_pop_frame(frame_base)`, and
            // `wasm_jit_ca_push_frame(frame_ptr)`) lower through
            // this same `(i64×n)->i64` family; force the family present so
            // arity 2 can intern at the realloc / CA helper sites.
            Some(scanned.map_or(2, |m| m.max(2)))
        } else if ca.ca_reload_fn_ptr != 0 {
            // Every trace body can reload its own frame after a collecting
            // direct call, even though only bridges emit the CA arm.
            Some(scanned.map_or(0, |m| m))
        } else {
            scanned
        }
    };
    // `_check_frame_depth` calls `wasm_realloc_frame(items, depth) -> items`,
    // the same `(i64, i64) -> i64` family as residual arity 2.
    // `_check_frame_depth` runs when the bridge must grow the live frame,
    // including a compact bridge whose jump target is deeper (`assemble_bridge`).
    let emit_frame_realloc = ca.realloc_fn_ptr != 0;
    let residual_max_arity = if emit_frame_realloc {
        Some(residual_max_arity.unwrap_or(0).max(2))
    } else {
        residual_max_arity
    };
    // Typed float residual calls use the descr-derived wasm type instead
    // of the uniform i64 helper family. Preserve first-use order so a given
    // trace gets stable type indices while declaring each signature once.
    let mut typed_residual_sigs = Vec::new();
    for op in analysis_ops {
        if let Some(sig) = residual_call_typed_sig(op).or_else(|| conditional_call_typed_sig(op))
            && !typed_residual_sigs.contains(&sig)
        {
            typed_residual_sigs.push(sig);
        }
    }
    if analysis_ops.iter().any(|op| op.opcode == OpCode::FloatMod) {
        let sig = (vec![ValType::F64, ValType::F64], Some(ValType::F64));
        if !typed_residual_sigs.contains(&sig) {
            typed_residual_sigs.push(sig);
        }
    }
    // True-void residual calls use `(i64×n) -> ()`, a separate family from the
    // i64- and f64-result types. Used arities intern on first `call_indirect`.
    let true_void_residual_max_arity = analysis_ops
        .iter()
        .filter_map(|op| {
            residual_call_void_true_arity(op).or_else(|| conditional_call_true_void_arity(op))
        })
        .max();
    // The shared indirect-function table backs direct residual helpers as well
    // as host-trampoline dispatch, chained bridges, and CA recursion.
    let needs_table = needs_call
        || bridge_dispatch
        || residual_max_arity.is_some()
        || !typed_residual_sigs.is_empty()
        || true_void_residual_max_arity.is_some()
        || ca.emit_ca
        || inline_trip.is_some()
        || *external_jump_slot != 0
        || emitted_bridges.iter().any(|b| b.external_jump.is_some());
    // `ca.emit_ca` still requires the residual family so CA frame-helper
    // trampoline `else` arms can intern `(i64×n)->i64` on first use.
    debug_assert!(!ca.emit_ca || residual_max_arity.is_some());

    let types = TypeInterner::new();
    // Intern only types a function, import, or later call site references.
    // The entry signature is interned first so type 0 is the first function's
    // type: `(i32)->i32` for the narrow shim / loop entry, or
    // `(i32, i64×arity)->i32` for a parameter entry. Remaining families intern
    // at the import, function declaration, or call site that references them.
    let jump_wide_arity = if *external_jump_wide_slot != 0 {
        *external_jump_wide_arity
    } else {
        0
    };
    let (entry_type_idx, owner_wide_type_idx) = if label_param_entry {
        (
            types.loop_entry(),
            Some(types.frame_params(label_param_arity)),
        )
    } else {
        (types.frame_params(bridge_entry_arity.unwrap_or(0)), None)
    };
    // Intern the JUMP-wide type at the `return_call_indirect` that uses it.
    // A JUMP whose arg count exceeds `wide_arity` falls back to `loop_entry`
    // and must not leave an unused unique signature in the type section.
    let jump_wide = if *external_jump_wide_slot != 0 {
        Some((*external_jump_wide_slot, jump_wide_arity))
    } else {
        None
    };
    // Assembler386.assemble_bridge then write_pending_failure_recoveries:
    // each guard of the bridge gets generate_quick_failure, independent of
    // rebuild_faillocs_from_descr (how THIS module was entered).
    // `bridge_entry_arity` is that entry convention; the recovery-stub types
    // are interned at the `return_call_indirect` site so an unused recovery
    // arity is omitted.
    let jit_call_type_idx = if needs_call {
        Some(types.jit_call())
    } else {
        None
    };
    // Residual, CA-helper, typed residual, true-void, inline-trip, and
    // remaining JUMP-wide / param-dispatch types intern at the call site.
    let residual_types: Option<&TypeInterner> = residual_max_arity.map(|_| &types);
    let true_void_types: Option<&TypeInterner> = true_void_residual_max_arity.map(|_| &types);
    let spill_arities = spill_helper_arities(&guards, *frame);
    let spill_helper_type_indices: Vec<u32> = spill_arities
        .iter()
        .map(|&arity| types.spill_helper(arity))
        .collect();
    let frame_wb_sites = if wb.fn_ptr != 0
        && residual_max_arity.is_some()
        && (ca.jf_top_addr.is_some() || ca.ca_reload_fn_ptr != 0 || ca.emit_ca)
    {
        analysis_ops.iter().filter(|op| collecting_site(op)).count()
    } else {
        0
    };
    let frame_wb_type_idx = if outline_frame_write_barrier(frame_wb_sites) {
        Some(types.frame_wb())
    } else {
        None
    };
    // After the frame-barrier type, for the same reason: a later family must
    // not shift either helper's type index. The blob is a host box, not a
    // wasm data segment, so declaring the type does not put it in the module.
    let mut inline_fail: Vec<u32> = emitted_bridges
        .iter()
        .map(|bridge| fail_index_base.wrapping_add(bridge.source_fail_index))
        .collect();
    inline_fail.sort_unstable();
    // Frame-entry dispatch tests the cell in the shared epilogue, so the
    // helper must not write `jf_descr` / `jf_gcmap` (`patch_jump_for_descr`
    // never does). A module without frame-entry exits calls the helper only on
    // the recovery path (`_build_failure_recovery`).
    let helper_stores_header = !has_frame_guards;
    let planned_guard_exits = plan_guard_exit_outline(
        analysis_ops,
        inputargs,
        &ref_homes,
        *frame,
        *gc_table_base,
        &gc_table_bases,
        ca.exit_table_base,
        *fail_index_base,
        *invalidated_flag_addr,
        &inline_fail,
        helper_stores_header,
    );
    let guard_exit_addrs = if planned_guard_exits.save > GUARD_EXIT_OUTLINE_COST
        && !planned_guard_exits.words.is_empty()
    {
        let base = crate::release::park_guard_exit_blob(
            ca.resources_sink,
            planned_guard_exits.words.into_boxed_slice(),
        );
        // A zero address is the inline sentinel (`emit_outlined_guard_exit`).
        // `exit_table_base == 0` never reaches here; this only rejects a box
        // whose low 32 bits are zero.
        if base == 0 {
            None
        } else {
            Some(
                planned_guard_exits
                    .rel
                    .into_iter()
                    .map(|off| {
                        if off == u32::MAX {
                            0
                        } else {
                            base.wrapping_add(off)
                        }
                    })
                    .collect::<Vec<_>>(),
            )
        }
    } else {
        None
    };
    let guard_exit_type_idx = if guard_exit_addrs.is_some() {
        Some(types.guard_exit())
    } else {
        None
    };

    // Import section
    let mut imports = ImportSection::new();
    imports.import(
        "env",
        "memory",
        MemoryType {
            minimum: 1,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        },
    );
    if needs_call {
        // Import jit_call trampoline as function index 0
        imports.import(
            "env",
            "jit_call_compact",
            EntityType::Function(jit_call_type_idx.expect("jit_call type")),
        );
    }
    if needs_table {
        // Import the host's shared indirect function table as table index 0.
        // `jit_call`'s residual dispatch and the epilogue bridge
        // `call_indirect` both index it; the host registers every compiled
        // trace (and bridge) into this table by slot. A table import does not
        // shift the function index space, so `trace_func_idx` still depends
        // only on whether `jit_call` (a function import) is present.
        imports.import(
            "env",
            "__indirect_function_table",
            EntityType::Table(TableType {
                element_type: RefType::FUNCREF,
                table64: false,
                minimum: 0,
                maximum: None,
                shared: false,
            }),
        );
    }
    // Function section
    let mut functions = FunctionSection::new();
    if label_param_entry {
        // The narrow shim is `(i32)->i32` so the host and every loop-entry
        // indirect call still enter here; the wide entry follows it.
        functions.function(entry_type_idx);
        functions.function(owner_wide_type_idx.expect("a parameter entry declares its own type"));
    } else {
        functions.function(entry_type_idx);
    }
    for &type_idx in &spill_helper_type_indices {
        functions.function(type_idx);
    }
    if let Some(type_idx) = frame_wb_type_idx {
        functions.function(type_idx);
    }
    if let Some(type_idx) = guard_exit_type_idx {
        functions.function(type_idx);
    }
    // Only armed modules carry this global. The runner reads it after
    // instantiation to give `PYRE_WASM_DUMP_ALL_TRACES` the same trace id the
    // census reports; it is omitted entirely from ordinary trace modules.
    let globals = trace_entry_census.map(|census| {
        let mut globals = GlobalSection::new();
        globals.global(
            GlobalType {
                val_type: ValType::I64,
                mutable: false,
                shared: false,
            },
            &ConstExpr::i64_const(census.trace_id as i64),
        );
        globals
    });

    // Export section: trace function index depends on whether we imported jit_call
    let trace_func_idx = if needs_call { 1 } else { 0 };
    let mut exports = ExportSection::new();
    exports.export("trace", ExportKind::Func, trace_func_idx);
    if label_param_entry {
        exports.export("trace_wide", ExportKind::Func, trace_func_idx + 1);
    }
    if trace_entry_census.is_some() {
        exports.export("trace_entry_census_id", ExportKind::Global, 0);
    }
    // Code section
    let mut codes = CodeSection::new();
    let jit_call_idx = if needs_call { Some(0u32) } else { None };
    // The spill functions follow this module's entry function(s) in the
    // function and code sections alike, so their indices start past them.
    let first_spill_func_idx = trace_func_idx + if label_param_entry { 2 } else { 1 };
    let spill_helper_indices: indexmap::IndexMap<usize, u32> = spill_arities
        .iter()
        .enumerate()
        .map(|(i, &arity)| (arity, first_spill_func_idx + i as u32))
        .collect();
    let func = build_function(
        inputargs,
        &analysis_inputargs,
        &analysis_ops,
        emitted_bridges,
        num_vars,
        &value_types,
        jit_call_idx,
        *vtable_offset,
        classptr_to_typeid,
        guard_gc_type_info,
        *alloc,
        wb,
        nursery.as_ref(),
        &ref_values,
        &ref_homes,
        &label_resume,
        *bridge_cells_base,
        &cell_addrs,
        &guards,
        bridge_dispatch,
        *bridge_entry_arity,
        *bridge_param_dispatch,
        has_frame_guards,
        *invalidated_flag_addr,
        *gc_table_base,
        &const_tables,
        &gc_table_bases,
        *fail_index_base,
        *external_jump_slot,
        *external_jump_key,
        jump_wide,
        *frame,
        &types,
        residual_types,
        true_void_types,
        ca.clone(),
        *trace_entry_census,
        *wide_arithmetic,
        label_param_entry,
        label_param_arity,
        *inline_trip,
        &spill_helper_indices,
        frame_wb_type_idx.map(|_| first_spill_func_idx + spill_arities.len() as u32),
        guard_exit_addrs.as_deref().map(|addrs| GuardExitOutline {
            func: first_spill_func_idx
                + spill_arities.len() as u32
                + u32::from(frame_wb_type_idx.is_some()),
            addrs,
        }),
    )?;
    if label_param_entry {
        // Shim `_check_frame_depth` iff `wide_body_skips_frame_depth_check`.
        let skip_wide_entry_depth_check = wide_body_skips_frame_depth_check(true, ca);
        let depth_check =
            (skip_wide_entry_depth_check && ca.realloc_fn_ptr != 0 && residual_max_arity.is_some())
                .then(|| {
                    let gcmap_ptr = realloc_entry_gcmap(*frame, inputargs, ca.resources_sink);
                    LabelParamDepthCheck {
                        realloc_fn_ptr: ca.realloc_fn_ptr,
                        residual_types: &types,
                        gcmap_ptr,
                        ca_reload_fn_ptr: ca.ca_reload_fn_ptr,
                        jf_top_addr: ca.jf_top_addr,
                        propagate_exception_descr: ca.attached.propagate_exception_descr,
                        depth_items: entry_frame_depth_items(ca, frame),
                    }
                });
        codes.function(&build_label_param_shim(
            *frame,
            trace_func_idx + 1,
            &label_param_ref_slots(inputargs, &analysis_ops, label_param_arity),
            depth_check,
        ));
    }
    codes.function(&func);
    for &arity in &spill_arities {
        codes.function(&build_spill_helper(arity));
    }
    if frame_wb_type_idx.is_some() {
        codes.function(&build_frame_wb_helper(FrameWriteBarrier {
            fn_ptr: wb.fn_ptr,
            type_idx: types.i64_arity(1),
            flag_byteofs: wb.flag_byteofs,
            if_flag: wb.if_flag,
            helper: None,
        }));
    }
    if guard_exit_type_idx.is_some() {
        codes.function(&build_guard_exit_helper(helper_stores_header));
    }

    // Type indices are assigned during declaration and body emission. Write
    // the type section first, then the sections that name those indices.
    let mut module = Module::new();
    module.section(&types.section());
    module.section(&imports);
    module.section(&functions);
    if let Some(globals) = &globals {
        module.section(globals);
    }
    module.section(&exports);
    module.section(&codes);

    let used_labels = label_resume.ref_slots.max(ca.home_gcmap_min_labels);
    Ok((module.finish(), guards, num_ref_homes, used_labels))
}

/// Whether a label-param owner's wide body omits `_check_frame_depth`.
///
/// assembler.py `_check_frame_depth` at bridge / entry-bridge / loop
/// entry. A label-param owner's FIRST compile omits it from the wide
/// body: x86 `closing_jump` is a `JMP` to `target_token._ll_loop_code`
/// (no prologue), and `_check_frame_depth` already ran in
/// `assemble_loop` / `assemble_bridge` (`update_frame_depth`).
///
/// First-compile wide body is reached only (a) from the type-0 shim,
/// which checks; (b) from a JUMP whose caller's entry already checked
/// a depth covering the target (`assembler.py` `_assemble`
/// `max(frame_depth, target jfi_frame_depth)`; merge gate
/// `owner_live_items`); (c) after a re-emit, the slot holds a body
/// that checks again (`CaParams::is_reemit`), so JUMPs baked against
/// the earlier geometry stay safe. `reemit_loop` sets `is_reemit`;
/// `home_gcmap_has_prior` is also set on compile_bridge and is not
/// this signal.
///
/// One `_check_frame_depth` on every entry path:
///
/// ```text
/// path                         first compile                 after re-emit
/// execute() / type-0 shim      shim checks, body skips       shim skips, body checks
/// wide JUMP                    no site, body skips           no site, body checks
/// ```
///
/// A JUMP whose caller's checked depth does not cover the target
/// declines rather than reallocating at the JUMP. `collecting_site`
/// excludes JUMP, so a site gcmap is 0.
///
/// The type-0 shim emits the check iff this returns true (the shim site
/// passes `label_param_entry = true`). The wide body emits iff this
/// returns false.
fn wide_body_skips_frame_depth_check(label_param_entry: bool, ca: &CaParams) -> bool {
    label_param_entry && !ca.is_reemit
}

/// Signed item count `_check_frame_depth` compares against at function
/// entry. Zero `CaParams::frame_depth_items` uses this module's geometry.
fn entry_frame_depth_items(ca: &CaParams, frame: &FrameGeometry) -> usize {
    if ca.frame_depth_items != 0 {
        ca.frame_depth_items
    } else {
        frame.signed_item_count()
    }
}

struct LabelParamDepthCheck<'a> {
    realloc_fn_ptr: i64,
    residual_types: &'a TypeInterner,
    gcmap_ptr: i64,
    ca_reload_fn_ptr: i64,
    jf_top_addr: Option<u32>,
    propagate_exception_descr: usize,
    depth_items: usize,
}

fn build_label_param_shim(
    frame: FrameGeometry,
    wide_func_idx: u32,
    ref_slots: &[bool],
    depth_check: Option<LabelParamDepthCheck<'_>>,
) -> Function {
    // Local 1 is `_check_frame_depth`'s realloc result when the shim, not
    // the wide body, owns the check (`execute` / CALL_ASSEMBLER / host).
    let locals = if depth_check.is_some() {
        vec![(1, ValType::I32)]
    } else {
        Vec::new()
    };
    let mut func = Function::new(locals);
    let mut raw_sink = func.instructions();
    let mut sink = PeepSink::new(&mut raw_sink);

    if let Some(check) = depth_check {
        emit_check_frame_depth(
            &mut sink,
            check.depth_items,
            check.realloc_fn_ptr,
            check.residual_types,
            check.gcmap_ptr,
            1,
            check.ca_reload_fn_ptr,
            check.jf_top_addr,
            check.propagate_exception_descr,
        );
    }

    sink.local_get(0);
    let key = frame.dispatch_key_ofs;
    for (k, &is_ref) in ref_slots.iter().enumerate() {
        let ofs = frame.spill_slot_ofs(k as u64);
        // This owner's frozen width. The frame may be narrower: load only
        // slots that end at or before the dispatch key
        // (`debug_assert_dispatch_entry_slots`) and zero-pad the rest so
        // `jfi_frame_size` need not follow the type arity.
        if ofs + SLOT_SIZE <= key {
            sink.local_get(0);
            if is_ref {
                sink.i64_load32_u(memarg(ofs, 2));
            } else {
                sink.i64_load(mem64(ofs));
            }
        } else {
            sink.i64_const(0);
        }
    }
    sink.return_call(wide_func_idx);
    sink.end();
    sink.flush();
    drop(sink);

    func
}

/// What a wasm function costs the host compiler before its body counts, in
/// units of the body instructions the same cost would buy.
///
/// Collapsing 30.9 KB of `for_iter_list_fold` spill runs into 97 extra
/// functions cut cranelift's compile time for its 44 modules from 130.8 ms to
/// 117.7 ms, where the bytes alone were worth 21.1 ms; the difference puts a
/// function's own fixed cost near 0.06 ms, about forty instructions of body.
/// Charging it here keeps the near-break-even counts out.
const SPILL_HELPER_FIXED_INSTRS: usize = 40;

/// Slow-path operators inside the flag test's `if`
/// (`emit_frame_wb_slow_path`).
const FRAME_WB_SLOW_OPS: usize = 7;
/// `local.get 0; call helper` that replaces the slow path when outlined.
const FRAME_WB_CALL_OPS: usize = 2;

/// assembler.py `_write_barrier_fastpath` tests the flag at every site.
/// The slow-path `call_indirect` does not depend on which call just
/// returned, so one `(param i32)` function can hold it. The test stays in
/// the caller. Admitted only when the copied slow-path operators pay for
/// that function; the fixed cost is [`SPILL_HELPER_FIXED_INSTRS`].
fn outline_frame_write_barrier(sites: usize) -> bool {
    sites * (FRAME_WB_SLOW_OPS - FRAME_WB_CALL_OPS) > FRAME_WB_SLOW_OPS + SPILL_HELPER_FIXED_INSTRS
}

/// Fail-argument counts worth a shared spill function, from the guard exits
/// this module is about to emit.
///
/// A guard exit writes its fail arguments to the positional exit slots, three
/// wasm instructions each (`local.get 0`, the value, `i64.store`). Those runs
/// are the largest single thing a trace module contains — 42% of the
/// instructions across `synth/for_iter_list_fold`'s 44 modules. The host
/// compiles every one of those modules with cranelift before the trace can
/// run, at roughly 0.6 ms per kilobyte handed to it against a per-module fixed
/// cost of about 0.2 ms, so what the module costs to admit is very nearly what
/// it weighs. The spill is purely positional, so one function per argument
/// count serves every exit of that count and the call site costs one
/// instruction per argument instead of three.
///
/// A count is admitted only when the exits that share it pay for the function:
/// `uses * (3n - (n + 2))` saved against `3n + 1` emitted, plus
/// [`SPILL_HELPER_FIXED_INSTRS`] for the function itself. Counts of one
/// argument never do (the call site is the same size as the stores), and a
/// count used once never does. An arity admitted here that no exit reaches —
/// a guard whose region was merged branches instead of spilling — costs its
/// unused body and nothing else, so the estimate may over-admit safely.
fn spill_helper_arities(guards: &[GuardExit], frame: FrameGeometry) -> Vec<usize> {
    let mut uses: IndexMap<usize, usize> = IndexMap::new();
    for guard in guards {
        *uses
            .entry(live_fail_arg_count(
                guard.meta_descr.as_ref(),
                guard.fail_arg_refs.len(),
            ))
            .or_default() += 1;
    }
    let mut arities: Vec<usize> = uses
        .into_iter()
        .filter(|&(arity, uses)| {
            arity >= 2
                && uses >= 2
                && uses * (2 * arity - 2) > 3 * arity + 1 + SPILL_HELPER_FIXED_INSTRS
        })
        .map(|(arity, _)| arity)
        .collect();
    // Sort by arity so the emitted helper table order is canonical regardless
    // of which guard first introduces each arity.
    arities.sort_unstable();
    // A tail slot is not at `FRAME_SLOT_BASE + i*8`. The shared helper only
    // writes that prefix, so an arity that reaches the tail stays inline.
    if frame.has_tail() {
        arities.retain(|&arity| arity <= frame.prefix_value_slots);
    }
    arities
}

/// One shared spill function: `(i32 frame_ptr, i64 x arity) -> ()`, writing its
/// arguments to the positional exit slots `frame[1..=arity]`.
fn build_spill_helper(arity: usize) -> Function {
    let mut func = Function::new(Vec::new());
    let mut raw_sink = func.instructions();
    let mut sink = PeepSink::new(&mut raw_sink);
    for i in 0..arity {
        sink.local_get(0);
        sink.local_get(1 + i as u32);
        sink.i64_store(mem64(FRAME_SLOT_BASE + i as u64 * SLOT_SIZE));
    }
    sink.end();
    sink.flush();
    drop(sink);
    func
}

/// The outlined NZ slow path of `_write_barrier_fastpath`. Parameter 0 is
/// the items base the trace passes from local 0. The flag test stays at
/// the call site.
fn build_frame_wb_helper(wb: FrameWriteBarrier) -> Function {
    let mut func = Function::new(Vec::new());
    let mut raw_sink = func.instructions();
    let mut sink = PeepSink::new(&mut raw_sink);
    emit_frame_wb_slow_path(&mut sink, wb);
    sink.end();
    sink.flush();
    drop(sink);
    func
}

/// Homes one outlined guard exit can name. Past this the exit stays inline.
const GUARD_EXIT_MAX_HOMES: usize = 48;
const GUARD_EXIT_FLAG_EXC: u32 = 1;
const GUARD_EXIT_FLAG_COUNTER: u32 = 2;
/// Byte offset of the source-home array inside a record. The header is
/// `n, flags, exit_word_addr, counter_ofs` (four u32s).
const GUARD_EXIT_SRC_BYTE: u32 = 16;
const GUARD_EXIT_DEST_BYTE: u32 = GUARD_EXIT_SRC_BYTE + (GUARD_EXIT_MAX_HOMES as u32) * 4;
const GUARD_EXIT_REC_WORDS: usize = 4 + 2 * GUARD_EXIT_MAX_HOMES;
/// Body of [`build_guard_exit_helper`] plus [`SPILL_HELPER_FIXED_INSTRS`].
/// Padded past the counted operators so a handful of exits does not admit
/// a function that fails to pay for itself.
const GUARD_EXIT_OUTLINE_COST: usize = 160;

/// `(param i32 frame, i32 record, i64 counter) -> ()`.
///
/// A failing guard used to reload every fail-arg home, call the positional
/// spill helper, then reload `jf_descr` / `jf_gcmap` from the exit table.
/// Those runs are most of a pickle trace module: dynasm patches
/// `emit_op_guard_not_invalidated` into a NOP (`invalidate_loop`), and wasm
/// has to spill on the cold edge instead. The homes and the two header
/// words differ per exit only in their immediates, so one helper reads them
/// from a host box parked like [`crate::release::LoopAsmResources::exit_table`].
/// The bridge-cell `local.set` and the `br` stay at the site: a callee cannot
/// write the caller's locals or branch to the caller's block.
///
/// `store_header` is the recovery path (`_build_failure_recovery` writes
/// `jf_descr` / `jf_gcmap`, and `must_save_exception` when the flag is set).
/// Frame-entry dispatch leaves it off: the helper runs before the cell test,
/// and `patch_jump_for_descr` writes neither field.
fn build_guard_exit_helper(store_header: bool) -> Function {
    // params: 0 frame, 1 record, 2 counter value. Locals: 3 index, 4 count, 5 value.
    let mut func = Function::new(vec![(2, ValType::I32), (1, ValType::I64)]);
    let mut raw_sink = func.instructions();
    let mut sink = PeepSink::new(&mut raw_sink);

    sink.local_get(1);
    sink.i32_load(mem32(0));
    sink.local_set(4);
    sink.i32_const(0);
    sink.local_set(3);
    sink.block(BlockType::Empty);
    sink.loop_(BlockType::Empty);
    sink.local_get(3);
    sink.local_get(4);
    sink.i32_lt_u();
    sink.i32_eqz();
    sink.br_if(1);
    sink.local_get(1);
    sink.local_get(3);
    sink.i32_const(2);
    sink.i32_shl();
    sink.i32_add();
    sink.i32_load(mem32(GUARD_EXIT_SRC_BYTE as u64));
    sink.local_get(0);
    sink.i32_add();
    sink.i64_load(mem64(0));
    sink.local_set(5);
    sink.local_get(0);
    sink.local_get(1);
    sink.local_get(3);
    sink.i32_const(2);
    sink.i32_shl();
    sink.i32_add();
    sink.i32_load(mem32(GUARD_EXIT_DEST_BYTE as u64));
    sink.i32_add();
    sink.local_get(5);
    sink.i64_store(mem64(0));
    sink.local_get(3);
    sink.i32_const(1);
    sink.i32_add();
    sink.local_set(3);
    sink.br(0);
    sink.end();
    sink.end();

    sink.local_get(1);
    sink.i32_load(mem32(4));
    sink.i32_const(GUARD_EXIT_FLAG_COUNTER as i32);
    sink.i32_and();
    sink.if_(BlockType::Empty);
    sink.local_get(0);
    sink.local_get(1);
    sink.i32_load(mem32(12));
    sink.i32_add();
    sink.local_get(2);
    sink.i64_store(mem64(0));
    sink.end();

    if store_header {
        emit_dynamic_exit_header(&mut sink, majit_backend::jitframe::JF_DESCR_OFS as u64, 0);
        emit_dynamic_exit_header(&mut sink, majit_backend::jitframe::JF_GCMAP_OFS as u64, 4);

        sink.local_get(1);
        sink.i32_load(mem32(4));
        sink.i32_const(GUARD_EXIT_FLAG_EXC as i32);
        sink.i32_and();
        sink.if_(BlockType::Empty);
        emit_store_guard_exc_raw(&mut sink);
        sink.end();
    }

    sink.end();
    sink.flush();
    drop(sink);
    func
}

/// `jf_descr` / `jf_gcmap` from the record's exit-word address. Word 0 is
/// the descr cell; word 1 is four bytes later, matching
/// [`emit_load_exit_word`]'s wasm32 stride.
fn emit_dynamic_exit_header(sink: &mut PeepSink<'_, '_>, field: u64, word_byte: u32) {
    emit_header_base(sink);
    sink.local_get(1);
    sink.i32_load(mem32(8));
    if word_byte != 0 {
        sink.i32_const(word_byte as i32);
        sink.i32_add();
    }
    sink.i32_load(mem32(0));
    sink.i32_store(memarg(field, 2));
}

/// Byte offset of a homed Ref fail arg the outlined helper copies home →
/// spill (`outline_guard_record` / `build_guard_exit_helper`), or `None`
/// when that exit rematerializes from the GC table or has no home and
/// stays inline. The fail edge stores those homes from the locals before
/// the helper runs. Inline failarg values themselves go through
/// [`emit_resolve_failarg`] (the wasm local).
fn home_load_offset(
    opref: OpRef,
    gc_table_slots: &IndexMap<u32, (u32, i64)>,
    ref_homes: &RefHomes,
    frame: FrameGeometry,
) -> Option<u64> {
    if opref.is_none() || opref.is_constant() {
        return None;
    }
    // Outlined copy skips a preamble `LoadFromGcTable` the same way
    // `emit_resolve_failarg` rematerializes it instead of the home.
    if gc_table_slots.contains_key(&opref.raw()) {
        return None;
    }
    let home = ref_homes.home(opref)?;
    Some(frame.home_ofs(home as u64))
}

fn guard_exit_emits_spill(
    op: &Op,
    guard_idx: u32,
    inline_fail: &[u32],
    invalidated_flag_addr: u32,
) -> bool {
    if inline_fail.binary_search(&guard_idx).is_ok() {
        return false;
    }
    if matches!(op.opcode, OpCode::Finish | OpCode::GuardNotForced2) {
        return false;
    }
    if op.opcode == OpCode::GuardNotInvalidated && invalidated_flag_addr == 0 {
        return false;
    }
    op.opcode.is_guard()
}

/// Smaller of the two inline shapes: the spill-helper call, not the direct
/// stores. Direct stores are larger, so this under-admits them.
fn guard_exit_outline_save(n: usize, exc: bool, counter: bool, store_header: bool) -> usize {
    let header = if store_header {
        14 + usize::from(exc) * 13
    } else {
        0
    };
    let inline = 2 * n + header + usize::from(counter) * 3;
    let site = 4 + usize::from(counter);
    inline.saturating_sub(site)
}

struct PlannedGuardExits {
    /// Per guard-local index, byte offset of the record in [`Self::words`],
    /// or `u32::MAX` when that exit stays inline.
    rel: Vec<u32>,
    words: Vec<u32>,
    save: usize,
}

fn plan_guard_exit_outline(
    ops: &[Op],
    inputargs: &[InputArgRc],
    ref_homes: &RefHomes,
    frame: FrameGeometry,
    gc_table_base: u32,
    gc_table_bases: &IndexMap<u32, u32>,
    exit_table_base: u32,
    fail_index_base: u32,
    invalidated_flag_addr: u32,
    inline_fail: &[u32],
    store_header: bool,
) -> PlannedGuardExits {
    if exit_table_base == 0 {
        return PlannedGuardExits {
            rel: Vec::new(),
            words: Vec::new(),
            save: 0,
        };
    }
    let gc_table_slots = gc_table_failarg_slots(ops, gc_table_base, gc_table_bases);
    let counter_slot = counter_slot(inputargs, ops);
    let mut rel = Vec::new();
    let mut words = Vec::new();
    let mut save = 0usize;
    let mut guard_idx = fail_index_base;
    for op in ops {
        if !(op.opcode.is_guard() || op.opcode == OpCode::Finish) {
            continue;
        }
        let outlined = guard_exit_emits_spill(op, guard_idx, inline_fail, invalidated_flag_addr)
            .then(|| {
                outline_guard_record(
                    op,
                    guard_idx,
                    fail_index_base,
                    exit_table_base,
                    &gc_table_slots,
                    ref_homes,
                    frame,
                    counter_slot,
                    store_header,
                )
            })
            .flatten();
        if let Some((record, site_save)) = outlined {
            rel.push((words.len() * 4) as u32);
            words.extend(record);
            save += site_save;
        } else {
            rel.push(u32::MAX);
        }
        guard_idx += 1;
    }
    PlannedGuardExits { rel, words, save }
}

fn outline_guard_record(
    op: &Op,
    guard_idx: u32,
    fail_index_base: u32,
    exit_table_base: u32,
    gc_table_slots: &IndexMap<u32, (u32, i64)>,
    ref_homes: &RefHomes,
    frame: FrameGeometry,
    counter_slot: Option<usize>,
    store_header: bool,
) -> Option<(Vec<u32>, usize)> {
    let args = live_exit_fail_args(op);
    if args.len() > GUARD_EXIT_MAX_HOMES {
        return None;
    }
    let mut srcs = Vec::with_capacity(args.len());
    let mut dests = Vec::with_capacity(args.len());
    for (i, arg) in args.iter().enumerate() {
        let src = home_load_offset(*arg, gc_table_slots, ref_homes, frame)?;
        let dest = frame.spill_slot_ofs(i as u64);
        srcs.push(u32::try_from(src).ok()?);
        dests.push(u32::try_from(dest).ok()?);
    }
    let counter = counter_value_spill(op, &exit_fail_args(op)).zip(counter_slot);
    let counter_ofs = match counter {
        Some((_, slot)) => Some(u32::try_from(frame.spill_slot_ofs(slot as u64)).ok()?),
        None => None,
    };
    let exc = matches!(
        op.opcode,
        OpCode::GuardNoException | OpCode::GuardException | OpCode::GuardNotForced
    );
    let mut flags = 0u32;
    if exc {
        flags |= GUARD_EXIT_FLAG_EXC;
    }
    if counter_ofs.is_some() {
        flags |= GUARD_EXIT_FLAG_COUNTER;
    }
    let local = (guard_idx - fail_index_base) as usize;
    // `emit_load_exit_word` addresses pair `local` as two wasm32 words.
    let exit_addr = exit_table_base.wrapping_add((local * 2 * 4) as u32);
    let mut record = vec![0u32; GUARD_EXIT_REC_WORDS];
    record[0] = srcs.len() as u32;
    record[1] = flags;
    record[2] = exit_addr;
    record[3] = counter_ofs.unwrap_or(0);
    let src_base = (GUARD_EXIT_SRC_BYTE / 4) as usize;
    let dest_base = (GUARD_EXIT_DEST_BYTE / 4) as usize;
    for (i, src) in srcs.iter().enumerate() {
        record[src_base + i] = *src;
    }
    for (i, dest) in dests.iter().enumerate() {
        record[dest_base + i] = *dest;
    }
    let site_save = guard_exit_outline_save(srcs.len(), exc, counter_ofs.is_some(), store_header);
    Some((record, site_save))
}

/// Absolute guest addresses of outlined records, indexed by
/// `guard_idx - fail_index_base`. Zero keeps that exit inline.
#[derive(Clone, Copy)]
struct GuardExitOutline<'a> {
    func: u32,
    addrs: &'a [u32],
}

#[allow(clippy::too_many_arguments)]
fn build_function(
    entry_inputargs: &[InputArgRc],
    inputargs: &[InputArgRc],
    ops: &[Op],
    inlined_bridges: &[InlinedBridge],
    num_vars: u32,
    value_types: &ValueLocals,
    jit_call_idx: Option<u32>,
    vtable_offset: Option<usize>,
    classptr_to_typeid: &IndexMap<i64, u32>,
    guard_gc_type_info: &GuardGcTypeInfo,
    alloc: AllocHelpers,
    wb: &WriteBarrierHelpers,
    nursery: Option<&NurseryAllocParams>,
    _ref_values: &RefValues,
    ref_homes: &RefHomes,
    label_resume: &LabelResumeData,
    cells_base: u32,
    cell_addrs: &[u32],
    guard_exits: &[GuardExit],
    bridge_dispatch: bool,
    bridge_entry_arity: Option<usize>,
    bridge_param_dispatch: bool,
    has_frame_guards: bool,
    invalidated_flag_addr: u32,
    gc_table_base: u32,
    const_tables: &ConstPtrTables,
    gc_table_bases: &IndexMap<u32, u32>,
    fail_index_base: u32,
    external_jump_slot: u32,
    // Resume-at-LABEL dispatch key the terminal external JUMP writes before
    // tail-calling `external_jump_slot`: `target label ordinal + 1`, so the
    // target's entry `br_table` lands on that label's resume loader. `0` when
    // the target is not peeled (no dispatch reads the slot).
    external_jump_key: u32,
    // `(wide table slot, frozen arity)` of the target's parameter entry, when
    // it published one. The terminal external JUMP interns the matching
    // `(i32, i64×arity)->i32` type and passes its args as parameters instead of
    // through the frame slots the target's narrow shim reads back.
    external_jump_wide: Option<(u32, usize)>,
    frame: FrameGeometry,
    types: &TypeInterner,
    // Residual `(i64×n)->i64` family, or `None` when the trace has no
    // eligible residual call / `CallMallocNursery*` / write barrier, so those
    // arms always use the `jit_call` path. Interned on first use.
    residual_types: Option<&TypeInterner>,
    // True-void `(i64×n)->()` residual family, interned on first use, or
    // `None` when the trace has no eligible true-void residual call.
    true_void_types: Option<&TypeInterner>,
    // Self-recursive CALL_ASSEMBLER arm (`PYRE_WASM_CA`). `ca.emit_ca` off keeps
    // the body byte-identical.
    ca: CaParams,
    trace_entry_census: Option<crate::TraceEntryCensusStorage>,
    wide_arithmetic: bool,
    label_param_entry: bool,
    label_param_arity: usize,
    inline_trip: Option<InlineTripProbe>,
    spill_helper_indices: &indexmap::IndexMap<usize, u32>,
    frame_wb_func_idx: Option<u32>,
    guard_exit_outline: Option<GuardExitOutline<'_>>,
) -> Result<Function, BackendError> {
    // The CA arm requires residual types (the setup above forces arity >= 2
    // whenever it is emitted). Its `jit_call` fallback branches are retained
    // solely for a trace that declared no residual type family at all.
    debug_assert!(!ca.emit_ca || residual_types.is_some());
    let value_locals_end = value_types.end_local();
    // Resume-at-LABEL shape, needed here because `resume_dispatch` costs a
    // local. A peeled loop wraps its preamble in a dispatch so a loop-closing
    // bridge can re-enter AT any LABEL up to the header; labels after the
    // header sit inside the `loop` and get no resume arm
    // (`resumable_label_count`).
    let key_dispatch = is_resumable_peeled(ops);
    let num_labels = if key_dispatch {
        resumable_label_count(ops)
    } else {
        0
    };
    let bridge_op_count = inlined_bridges
        .iter()
        .map(|bridge| bridge.ops.len())
        .sum::<usize>();
    let bridge_start = ops.len().checked_sub(bridge_op_count).ok_or_else(|| {
        BackendError::Unsupported(
            "wasm backend: inlined bridge operations are not contained in the merged stream".into(),
        )
    })?;
    // `InlinedBridge::outside_loop` names the placement. The outside ones are
    // emitted past the header `loop`'s `end`, so their ops are the tail of the
    // merged stream and every inside one has to precede them.
    let body_region_count = inlined_bridges
        .iter()
        .position(|bridge| bridge.outside_loop)
        .unwrap_or(inlined_bridges.len());
    let outside_region_count = inlined_bridges.len() - body_region_count;
    if inlined_bridges[body_region_count..]
        .iter()
        .any(|bridge| !bridge.outside_loop)
    {
        return Err(BackendError::Unsupported(
            "wasm backend: an inside-loop inline region follows an outside-loop one".into(),
        ));
    }
    if inlined_bridges.iter().any(|bridge| {
        !bridge.outside_loop && source_guard_precedes_loop_label(ops, bridge.source_fail_index)
    }) {
        return Err(BackendError::Unsupported(
            "wasm backend: a preamble-sourced inline region is placed inside the loop".into(),
        ));
    }
    // A region's block closes where its own ops begin, so a guard branching
    // into it must sit before them. That one inequality is what makes a
    // region's ordinal usable as a branch depth (`emit_guard_exit` counts it
    // from the family's still-open blocks), and it is also what refuses the two
    // structurally impossible attachments: a region reached from a guard in a
    // LATER region of the same family, and a body region reached from a guard
    // in an outside one, whose header `loop` has already closed.
    {
        let mut start = bridge_start;
        for bridge in inlined_bridges {
            let guard_pos = exit_op_index(ops, bridge.source_fail_index).ok_or_else(|| {
                BackendError::Unsupported(
                    "wasm backend: inlined bridge source guard is outside the merged stream".into(),
                )
            })?;
            if guard_pos >= start {
                return Err(BackendError::Unsupported(
                    "wasm backend: an inline region is reached from a guard at or past its \
                     own ops, so the block it branches to has already closed"
                        .into(),
                ));
            }
            start += bridge.ops.len();
        }
    }
    let outside_start = bridge_start
        + inlined_bridges[..body_region_count]
            .iter()
            .map(|bridge| bridge.ops.len())
            .sum::<usize>();
    let outside_region_reenters = inlined_bridges[body_region_count..]
        .iter()
        .any(|bridge| !region_leaves_owner(bridge));
    if outside_region_reenters && !key_dispatch {
        return Err(BackendError::Unsupported(
            "wasm backend: an outside-loop inline region needs an entry dispatch".into(),
        ));
    }
    // An outside-loop region re-enters PAST its target LABEL's resume loader,
    // so it takes that label's captures from the frame slots the fall-through
    // path writes as it crosses the label — and a fresh entry clears them. A
    // region reached from the loop body has crossed every resumable label by
    // then; one reached from the preamble has only crossed the labels ahead of
    // its own guard.
    {
        let mut start = outside_start;
        for bridge in &inlined_bridges[body_region_count..] {
            if bridge.external_jump.is_some() {
                // A region that leaves by a cross-module tail call re-enters
                // no LABEL of this function, so it crosses none of them.
                start += bridge.ops.len();
                continue;
            }
            if !outside_region_labels_initialized(
                ops,
                bridge.source_fail_index,
                &ops[start..start + bridge.ops.len()],
            ) {
                return Err(BackendError::Unsupported(
                    "wasm backend: an outside-loop inline region closes at a LABEL its \
                         own entry path had not crossed"
                        .into(),
                ));
            }
            start += bridge.ops.len();
        }
    }
    // A JUMP that names a resumable LABEL other than the header cannot `br`
    // to the `loop` — that would skip the segment between that label and the
    // header. Wrap the dispatch in a `loop` such a JUMP re-enters through
    // instead, and give the entry `br_table` a second bucket per label: key
    // `num_labels + 1 + j` lands PAST label j's resume loader, so the JUMP
    // hands its values over in locals rather than through the frame slots the
    // loader reads. That JUMP may be an inlined region's (appended after
    // `bridge_start`) or the owner's own back-edge (`unroll.py`
    // `jump_to_preamble` onto `start_descr` while the body token is the
    // header). A preamble-sourced region always leaves by that route: it is
    // emitted past the `end` of the header `loop`, so no `br` reaches it.
    let resume_dispatch = key_dispatch
        && (outside_region_reenters
            || ops.iter().any(|op| {
                op.opcode == OpCode::Jump && jump_resume_ordinal(ops, op, num_labels).is_some()
            }));

    // Value locals occupy the dense local range beginning at 1; reserve
    // `UMULHI_SCRATCH` i64 locals past them for the `UintMulHigh`
    // 32-bit-split expansion, plus one i64 local for the pending overflow flag.
    // One i32 local past those holds a bridge table slot while a guard arm
    // performs its direct indirect tail call (or while the frame-entry
    // dispatcher is enabled without parameter entries).
    let ovf_flag_local = value_locals_end + UMULHI_SCRATCH;
    let bridge_slot_local = ovf_flag_local + 1;
    // The CALL_ASSEMBLER arm needs three more i32 locals: the current callee
    // frame, its returned fail index, and the immutable runtime-target snapshot
    // loaded from the stable dispatch cell.  Keeping the snapshot address in a
    // local makes function/geometry/GC-map selection coherent across redirect.
    let ca_cfp_local = bridge_slot_local + 1;
    let ca_fi_local = ca_cfp_local + 1;
    let ca_target_local = ca_fi_local + 1;
    // Extra i32 scratches when the inline nursery-bump fast path is armed:
    // one holds the loaded `nursery_free` across the bump/commit sequence;
    // runtime varsize array allocation also needs one for the computed
    // total/new-free word.
    let base_i32_locals: u32 = 1 + if ca.emit_ca { 3 } else { 0 };
    // CALL_ASSEMBLER's push/pop footer uses the two alloc scratches even when
    // the nursery fast path is off. Those locals used to alias the prologue
    // gcmap pair; per-site maps do not reserve that pair.
    let extra_alloc_i32 = u32::from(nursery.is_some() || ca.inline.is_some() || ca.emit_ca) * 2;
    let alloc_scratch_local = bridge_slot_local + base_i32_locals;
    let alloc_size_local = alloc_scratch_local + 1;
    // A keyed census must preserve the raw dispatch value until `br_table`.
    // Its counter-address scratch cannot share `bridge_slot_local`, because
    // the latter would replace the selector with a guest-memory address.
    let trace_entry_key_local = bridge_slot_local + base_i32_locals + extra_alloc_i32;
    let trace_entry_needs_key_local = trace_entry_census.is_some() && is_resumable_peeled(ops);
    // `resume_dispatch` keeps the entry key in a local so a region can rewrite
    // it and branch back into the dispatch; without it the key is consumed
    // straight off the frame load.
    let resume_key_local = trace_entry_key_local + u32::from(trace_entry_needs_key_local);
    // One i32: jitframe base (`local 0 - FIRST_ITEM_OFFSET`) so `jf_gcmap`
    // is `i32.store`/`i64.store` at a constant offset. Header-less traces
    // pass an items pointer of 0 and must not allocate or write it.
    let gcmap_frame_local = ca
        .compute_home_gcmap
        .then_some(resume_key_local + u32::from(resume_dispatch));
    // One i32 for the `_check_frame_depth` result. That pointer must not
    // reuse `bridge_slot_local`; the epilogue calls the table slot in it,
    // and a frame address is out of range.
    let realloc_result_local =
        resume_key_local + u32::from(resume_dispatch) + u32::from(gcmap_frame_local.is_some());
    // Frame-entry dispatch tests for a bridge in the shared epilogue. The
    // descr pair (`exit_table_base`) is a different word from the bridge's
    // table slot (`bridge_slot_local`), so the pair address — and the
    // `must_save_exception` bit — rides here until that test.
    let exit_ident_local =
        (has_frame_guards && ca.exit_table_base != 0).then_some(realloc_result_local + 1);
    debug_assert_eq!(bridge_slot_local, ovf_flag_local + 1);
    debug_assert_eq!(ca_cfp_local, bridge_slot_local + 1);
    debug_assert_eq!(ca_fi_local, ca_cfp_local + 1);
    debug_assert_eq!(ca_target_local, ca_fi_local + 1);
    debug_assert_eq!(alloc_scratch_local, bridge_slot_local + base_i32_locals);
    debug_assert_eq!(alloc_size_local, alloc_scratch_local + 1);
    // rewrite.py clears `gcrefs_recently_loaded` at LABEL. A failarg that
    // is a preamble `LoadFromGcTable` (or SameAs of one) is not a LABEL
    // arg, so the guard must rematerialize the load — cranelift
    // `resolve_failarg_opref` / `GC_TABLE_VAR_INDEX`.
    let gc_table_slots = gc_table_failarg_slots(ops, gc_table_base, gc_table_bases);
    let inline_guards: Vec<InlineGuard<'_>> = inlined_bridges
        .iter()
        .enumerate()
        .map(|(region, bridge)| InlineGuard {
            guard_idx: fail_index_base + bridge.source_fail_index,
            inputargs: &bridge.inputargs,
            // Blocks open in reverse attach order, making region 0 of each
            // family innermost. The enclosing frame the exit sits in
            // contributes the final +1: the failing `if` in
            // `emit_guard_if_exit`, or GuardNonnullClass's `$ok` block in
            // `emit_guard_exit_after_fail_block`.
            region_ordinal: if region < body_region_count {
                region as u32
            } else {
                (region - body_region_count) as u32
            },
            outside_loop: region >= body_region_count,
        })
        .collect();
    let guard_dispatch = BridgeDispatch {
        cells_base,
        cell_addrs,
        guard_exits,
        fail_index_base,
        bridge_slot_local,
        enabled: bridge_dispatch,
        types,
        param_dispatch: bridge_param_dispatch,
        has_frame_guards,
        inline_guards: &inline_guards,
        outside_region_base: 0,
        closed_body_regions: 0,
        closed_outside_regions: 0,
        ref_homes,
        exit_store_homes: &[],
        frame,
        counter_slot: counter_slot(entry_inputargs, ops).map(|slot| slot as u64),
        spill_helpers: spill_helper_indices,
        exit_table_base: ca.exit_table_base,
        gc_table_slots: &gc_table_slots,
        const_tables,
        const_table_base: gc_table_base,
        attached: ca.attached,
        guard_exit: guard_exit_outline,
        exit_ident_local,
    };
    let mut locals = Vec::new();
    let mut start = 0;
    while start < value_types.types().len() {
        let ty = value_types.types()[start];
        let mut end = start + 1;
        while end < value_types.types().len() && value_types.types()[end] == ty {
            end += 1;
        }
        locals.push(((end - start) as u32, ty));
        start = end;
    }
    if let Some((count, ValType::I64)) = locals.last_mut() {
        *count += UMULHI_SCRATCH + 1;
    } else {
        locals.push((UMULHI_SCRATCH + 1, ValType::I64));
    }
    locals.push((
        base_i32_locals
            + extra_alloc_i32
            + u32::from(trace_entry_needs_key_local)
            + u32::from(resume_dispatch)
            + u32::from(gcmap_frame_local.is_some())
            // `_check_frame_depth` result; see `realloc_result_local`.
            + 1
            + u32::from(exit_ident_local.is_some()),
        ValType::I32,
    ));
    let mut func = Function::new(locals);
    let mut raw_sink = func.instructions();
    let mut sink = PeepSink::new(&mut raw_sink);
    sink.wide_arithmetic = wide_arithmetic;
    if let Some(frame_local) = gcmap_frame_local {
        sink.gcmap_frame_local = frame_local;
    }
    if wb.fn_ptr != 0
        && ops.iter().any(collecting_site)
        && let Some(base) = residual_types
    {
        sink.frame_wb = Some(FrameWriteBarrier {
            fn_ptr: wb.fn_ptr,
            type_idx: base.i64_arity(1),
            flag_byteofs: wb.flag_byteofs,
            if_flag: wb.if_flag,
            helper: frame_wb_func_idx,
        });
    }

    // Wide-body `_check_frame_depth` iff `!wide_body_skips_frame_depth_check`.
    if !wide_body_skips_frame_depth_check(label_param_entry, &ca)
        && ca.realloc_fn_ptr != 0
        && let Some(base) = residual_types
    {
        let gcmap_ptr = realloc_entry_gcmap(frame, entry_inputargs, ca.resources_sink);
        emit_check_frame_depth(
            &mut sink,
            entry_frame_depth_items(&ca, &frame),
            ca.realloc_fn_ptr,
            base,
            gcmap_ptr,
            realloc_result_local,
            ca.ca_reload_fn_ptr,
            ca.jf_top_addr,
            ca.attached.propagate_exception_descr,
        );
    }

    // Decline a read of a box that no inputarg, earlier op result, or LABEL
    // parameter defines (`LLFrame.lookup`). Checked before every block so a
    // malformed trace does not emit.
    check_unbound_reads(inputargs, ops, num_vars)?;

    // A peeled loop arrives as `[preamble..][LABEL start][segment..]
    // [LABEL body][body..][JUMP]`. The wasm `loop` opens at the last LABEL
    // before the owner's JUMP (the body token) so every LABEL is in the
    // resumable prefix — `assembler.py` `fixup_target_tokens` / cranelift
    // `set_dispatch_target` stamp every LABEL. A JUMP that names an earlier
    // LABEL (`unroll.py` `jump_to_preamble` onto `start_descr`) re-enters
    // through `jump_resume_ordinal` so the preamble still re-runs.
    let loop_label_idx = find_loop_label_index(ops);
    let has_loop = loop_label_idx.is_some();

    // Def / last-use positions for the post-collection Ref reload filter. The
    // spans must match the ones `RefHomes` was built from, or a home would be
    // reserved and never reloaded (or the reverse).
    let region_spans = InlinedRegionSpan::collect(ops.len(), inlined_bridges);
    let liveness = HomeLiveness::collect_with_regions(inputargs, ops, &region_spans);
    // `get_gcmap` at each collecting op. The pointer is a module constant;
    // `push_gcmap` / `pop_gcmap` bracket the call.
    // `compute_home_gcmap` is the production switch (`compile_loop`): only
    // then is `local 0 - FIRST_ITEM_OFFSET` a real `jf_gcmap`.
    let store_at = HomeStoreAt::build(inputargs, ops, &region_spans);
    let (site_gcmap, site_homes) = build_site_gcmaps(
        frame,
        ref_homes,
        &liveness,
        &store_at,
        ops,
        &region_spans,
        ca.resources_sink,
        ca.compute_home_gcmap,
    );
    let (site_store_homes, exit_store_homes) = build_site_store_homes(
        ops,
        &site_homes,
        &region_spans,
        ref_homes,
        value_types,
        nursery.is_some(),
    );
    sink.sync_gcmap_frame();

    // Resume-at-LABEL: a peeled loop wraps its preamble in a dispatch so a
    // loop-closing bridge can re-enter AT any LABEL — key = label ordinal + 1
    // — skipping the code before it, in-module instead of round-tripping
    // through the host. Keyed on the peeled shape (single- OR multi-label);
    // every other trace (non-peeled loop, straight-line, bridge) keeps its
    // byte-identical layout. Each label gets a (past_loader, loader) block
    // pair; the entry `br_table` jumps to the keyed label's resume loader,
    // and the fall-through path `br`s over each loader. Key 0 (and any
    // out-of-range key) runs the function from its entry (the preamble).
    // Every count below is over the resumable prefix — labels 0..=header.
    let all_label_args: Vec<Vec<OpRef>> = ops
        .iter()
        .filter(|op| op.opcode == OpCode::Label)
        .take(num_labels)
        .map(|op| op.getarglist().iter().map(|a| a.to_opref()).collect())
        .collect();

    // Load inputs from frame into locals, and store Ref inputs to their homes.
    // The input value lives at the frame slot its producer wrote it to: the
    // caller fills slot `k` for the k-th input — `execute_token` for a loop
    // entry, `emit_guard_spill`'s positional fail-arg spill for a bridge entry —
    // so read from the POSITIONAL slot `k`, not `ia.index` (a value number that
    // equals `k` for a loop but not for a bridge, whose live-in args carry their
    // trace value numbers). `ValueLocals` maps each body value id to its dense
    // local index. For `key_dispatch` this runs on
    // the key-0 (preamble) path only, so a resuming
    // bridge never scatters its frame-passed label values into the function
    // inputargs' home slots; those stay null-initialized (GC-safe) and the
    // resume loader sets the live label-arg homes.
    //
    // A Ref parameter arrives zero-extended: the guard and JUMP senders push a
    // Ref local, and the shim loads a slot only Refs are read from at pointer
    // width (`label_param_ref_slots`).
    let param_ref_slots = if label_param_entry {
        label_param_ref_slots(entry_inputargs, ops, label_param_arity)
    } else {
        Vec::new()
    };
    let load_param = |sink: &mut PeepSink<'_, '_>, k: usize, is_ref: bool| {
        sink.local_get(k as u32 + 1);
        if is_ref && param_ref_slots.get(k) == Some(&false) {
            sink.i32_wrap_i64();
            sink.i64_extend_i32_u();
        }
    };
    let load_entry_inputs = |sink: &mut PeepSink<'_, '_>| {
        for (k, ia) in entry_inputargs.iter().enumerate() {
            let local_idx = value_types.local(ia.index);
            let is_ref = ia.tp.get() == Type::Ref;
            if bridge_entry_arity.is_some() || label_param_entry {
                // Parameter entries carry raw i64 words after frame_ptr. Float
                // values use their IEEE bit pattern, matching the guard boundary.
                load_param(sink, k, is_ref);
            } else {
                let offset = frame.spill_slot_ofs(k as u64);
                sink.local_get(0);
                // Value slots are 8 bytes apart (`SLOT_SIZE`), but a Ref store is
                // narrowed to the pointer width. A full `i64.load` then keeps
                // whatever the previous occupant left in the high half, and
                // `PtrEq` against a zero-extended `topframeref` fails on every
                // call-assembler entry. Load the low word the way `GcLoadR` does.
                if is_ref {
                    sink.i64_load32_u(memarg(offset, 2));
                } else {
                    sink.i64_load(mem64(offset));
                }
            }
            if value_types.ty(ia.index) == ValType::F64 {
                sink.f64_reinterpret_i64();
            }
            sink.local_set(local_idx);
            if let Some(h) = ref_homes.home_id(ia.index) {
                sink.local_get(0);
                sink.local_get(local_idx);
                sink.i64_store(mem64(frame.home_ofs(h as u64)));
            }
        }
        // Past the entry loader, so the count is one per entry on the same path
        // the inputs are loaded on.
        if let Some(probe) = inline_trip {
            emit_inline_trip_probe(sink, probe, types.i64_arity(1));
        }
    };
    // Resume loader of label `j`: a loop-closing bridge wrote each label arg
    // into frame slot i (positionally, matching the in-loop JUMP move); load
    // them into the label-arg locals and store their Ref homes. JUMP
    // fall-through does not run this, so dating must not treat this store as
    // "stored" on the back edge (`HomeStoreAt` dates a LABEL arg at the first
    // collecting site after that LABEL: `before_call` / `_sync_var_to_stack`).
    let load_label_args = |sink: &mut PeepSink<'_, '_>, j: usize| {
        for (i, la) in all_label_args[j].iter().enumerate() {
            let is_ref = la.ty() == Some(Type::Ref);
            if label_param_entry && all_label_args[j].len() <= label_param_arity {
                load_param(sink, i, is_ref);
            } else {
                sink.local_get(0);
                let offset = frame.spill_slot_ofs(i as u64);
                if is_ref {
                    sink.i64_load32_u(memarg(offset, 2));
                } else {
                    sink.i64_load(mem64(offset));
                }
            }
            if value_types.ty(la.raw()) == ValType::F64 {
                sink.f64_reinterpret_i64();
            }
            sink.local_set(value_types.local(la.raw()));
            if let Some(h) = ref_homes.home(*la) {
                sink.local_get(0);
                sink.local_get(value_types.local(la.raw()));
                sink.i64_store(mem64(frame.home_ofs(h as u64)));
            }
        }
        // Restore backend-only live-ins after the semantic LABEL args.
        emit_label_capture_restore(sink, label_resume, value_types, ref_homes, frame, j);
    };

    // The enclosing exit block gives each guard and Finish a direct path to
    // the bridge-dispatch epilogue after it has spilled its fail arguments.
    sink.block(BlockType::Empty); // A $hot_exit
    if resume_dispatch {
        // The key must survive into the `loop` a region branches back to, so
        // read it once here, outside that loop. The census stays outside too:
        // it counts entries into the module, and an in-module re-dispatch is
        // not one.
        sink.local_get(0);
        sink.i64_load(mem64(frame.dispatch_key_ofs));
        sink.i32_wrap_i64();
        sink.local_set(resume_key_local);
        if let Some(census) = trace_entry_census {
            emit_trace_entry_census(&mut sink, census, bridge_slot_local, Some(resume_key_local));
        }
        // Read the parameters ahead of the `loop`. A loader inside it would
        // keep every parameter live around the back edge, next to the local
        // the value was copied to, though only the entry reads them.
        sink.block(BlockType::Empty); // loaded
        for _ in 0..num_labels {
            sink.block(BlockType::Empty); // label j's loader (j descending)
        }
        sink.block(BlockType::Empty); // entry loader
        sink.local_get(resume_key_local);
        sink.br_table((0..=num_labels as u32).collect::<Vec<u32>>(), 0);
        sink.end();
        load_entry_inputs(&mut sink);
        for j in 0..num_labels {
            sink.br((num_labels - j) as u32); // loaded
            sink.end();
            load_label_args(&mut sink, j);
        }
        sink.end(); // end loaded
        sink.loop_(BlockType::Empty); // R $resume
    }
    // One block per outside region, outside the (B_j, C_j) label pairs and
    // outside the header `loop`, so a guard anywhere in the function can `br`
    // to it. Region 0 is innermost, matching the order the `end`s below close
    // them in.
    for _ in 0..outside_region_count {
        sink.block(BlockType::Empty); // P_k
    }
    if key_dispatch {
        // Per resumable label j (opened outermost = the loop header):
        //   block $past_loader_j (B_j) — the fall-through path br's over the
        //     label-j resume loader.
        //   block $loader_j (C_j) — the `br_table` lands here (its end) for
        //     key j+1: the label-j resume loader.
        // block $dispatch (D) — key 0 br's here: run from the entry.
        for _ in 0..num_labels {
            sink.block(BlockType::Empty); // B_j (j descending)
            sink.block(BlockType::Empty); // C_j
        }
        sink.block(BlockType::Empty); // D $dispatch
        if resume_dispatch {
            sink.local_get(resume_key_local);
        } else {
            sink.local_get(0);
            sink.i64_load(mem64(frame.dispatch_key_ofs));
            sink.i32_wrap_i64();
            // Without a census the key is already where `br_table` wants it.
            // Only the census needs it a second time, so only the census pays
            // to keep a copy: a `tee`/`get` pair here costs every entry into a
            // peeled module.
            if let Some(census) = trace_entry_census {
                let dispatch_key_local = if trace_entry_needs_key_local {
                    trace_entry_key_local
                } else {
                    bridge_slot_local
                };
                sink.local_tee(dispatch_key_local);
                emit_trace_entry_census(
                    &mut sink,
                    census,
                    bridge_slot_local,
                    Some(dispatch_key_local),
                );
                sink.local_get(dispatch_key_local);
            }
        }
        // Depths at this point, innermost first: D=0, then (C_j, B_j) pairs
        // with C_j at 2j+1 and B_j at 2j+2. Entry j+1 of the table targets
        // C_j — label j's resume loader; entry 0 and the default target D (the
        // entry path). Under `resume_dispatch` a second bucket per label,
        // `num_labels + 1 + j`, targets B_j: past that loader, for a region
        // that has already put the label args in their locals.
        let br_targets: Vec<u32> = std::iter::once(0)
            .chain((0..num_labels as u32).map(|j| 2 * j + 1))
            .chain(
                resume_dispatch
                    .then(|| (0..num_labels as u32).map(|j| 2 * j + 2))
                    .into_iter()
                    .flatten(),
            )
            .collect();
        sink.br_table(br_targets, 0);
        sink.end(); // end D $dispatch — key-0 entry path continues here
    } else if let Some(census) = trace_entry_census {
        emit_trace_entry_census(&mut sink, census, bridge_slot_local, None);
    }

    // `jf_gcmap` stays null until a safepoint (`push_gcmap`). A slot is
    // marked only after a store dominates that safepoint (`get_gcmap`).

    if !resume_dispatch {
        load_entry_inputs(&mut sink);
    }

    // Seed with the fail-index base so each guard/finish exit writes
    // `base + local` into `frame[0]` (every trace passes the next free index
    // of the global fail-index space, `failguard::fail_descr_base`). The local
    // `guard_idx` counter and `collect_guards_and_vars`'s `fail_index` counter
    // increment in lockstep over the same ops, so the value written matches the
    // returned `GuardExit.fail_index` (also offset by the base).
    let mut guard_idx = fail_index_base;
    let mut in_loop_body = false;
    let mut labels_passed = 0usize;
    let mut ovf_flag_live = false;
    let mut fused_guard_at: Option<usize> = None;
    let mut fused_condcall_at: Option<usize> = None;
    let mut skip_nursery_tid_store_at: Option<usize> = None;
    // `_finish_gcmap` is retained only for GUARD_NOT_FORCED_2
    // (`store_force_descr` / `genop_finish`). A leftover `jf_force_descr`
    // from the GUARD_NOT_FORCED that follows CALL_ASSEMBLER is not that map.
    // The CA pop footer loads the callee's flag from the snapshot; this
    // module's ops do not describe the frame being popped.

    // A merged region whose closing JUMP names a LABEL published by another
    // module leaves this function the way its out-of-line bridge did — by
    // tail-calling that module's wide entry when the target published one —
    // because `br` cannot cross one. Its ops are in this stream, so the
    // transfer has to be selected per operation rather than per function.
    let external_jump_by_op: Vec<Option<&ExternalJump>> =
        if inlined_bridges.iter().any(|b| b.external_jump.is_some()) {
            let mut by_op = vec![None; ops.len()];
            let mut start = bridge_start;
            for bridge in inlined_bridges {
                for slot in &mut by_op[start..start + bridge.ops.len()] {
                    *slot = bridge.external_jump.as_ref();
                }
                start += bridge.ops.len();
            }
            by_op
        } else {
            Vec::new()
        };

    sink.frame_refs.reload_at_site =
        FrameRefs::reloaded_at_site(value_types, ops, &region_spans, &liveness);
    for (op_idx, op) in ops.iter().enumerate() {
        if region_spans.iter().any(|region| region.ops_start == op_idx) {
            // Entered from its guard, with its own inputs only.
            sink.frame_refs.homes.clear();
        }
        if skip_nursery_tid_store_at == Some(op_idx) {
            skip_nursery_tid_store_at = None;
            continue;
        }
        if !liveness.is_dead(op) {
            FrameRefs::load_args(&mut sink, value_types, op);
        }
        if op.opcode == OpCode::Label {
            // Another path joins here. What is live past it is an argument,
            // just loaded, or was never left behind.
            sink.frame_refs.homes.clear();
        }
        if op.opcode == OpCode::Label && key_dispatch && labels_passed < num_labels {
            // End of the segment before label j (key-0 / earlier-label path).
            // Branch over the resume loader, then close C_j, emit the loader
            // (resume path only), and close B_j. From inside C_j, `br 1`
            // targets B_j's end, skipping the loader.
            // Preserve every non-argument live-in while its pre-LABEL local is
            // still available. Scalar bits use prefix value slots (`extend`
            // keeps those offsets); Refs use the high, GC-rooted capture
            // region so a chained bridge cannot overwrite them with its own
            // low home mapping.
            for &r in &label_resume.per_label[labels_passed] {
                let storage = label_resume
                    .storage(r)
                    .expect("LABEL live-in has assigned capture storage");
                sink.local_get(0);
                emit_resolve(&mut sink, value_types, r);
                sink.i64_store(mem64(label_resume.frame_offset(storage, frame)));
            }
            sink.br(1); // segment done -> past_loader_j, over the resume loader
            sink.end(); // end C_j (the br_table lands here for key j+1)
            // Under `resume_dispatch` the arguments were loaded ahead of the
            // resume `loop`, and key j+1 only skips to the label.
            if !resume_dispatch {
                load_label_args(&mut sink, labels_passed);
            }
            sink.end(); // end B_j $past_loader
            labels_passed += 1;
        }
        if Some(op_idx) == loop_label_idx {
            sink.loop_(BlockType::Empty);
            for _ in 0..body_region_count {
                sink.block(BlockType::Empty);
            }
            in_loop_body = true;
        }
        // The loop's normal body ends with its JUMP, which branches around all
        // regions. Closing one block before each attached region makes its
        // body reachable only from the guard that branched to that block.
        // Preamble-sourced regions follow the body-sourced ones, and the header
        // `loop` closes before the first of them: their blocks were opened
        // outside it, so their bodies cannot be emitted inside it.
        let in_outside_region = outside_region_count > 0 && op_idx >= outside_start;
        let mut started_body_regions = 0usize;
        let mut started_outside_regions = 0usize;
        if op_idx >= bridge_start {
            let mut start = bridge_start;
            for (region, bridge) in inlined_bridges.iter().enumerate() {
                let outside_placed = region >= body_region_count;
                if op_idx == start {
                    if outside_placed && in_loop_body {
                        // A well-formed body ends in a branch, so this return
                        // is unreachable; emit it anyway so a malformed one
                        // cannot walk out of the loop into a region body.
                        sink.local_get(0);
                        sink.return_();
                        sink.end(); // end loop
                        in_loop_body = false;
                    }
                    sink.end();
                }
                if op_idx >= start {
                    if outside_placed {
                        started_outside_regions += 1;
                    } else {
                        started_body_regions += 1;
                    }
                }
                start += bridge.ops.len();
            }
        }
        // Compute the remaining nesting directly from this operation's
        // position, so a label-less stream cannot close a block that was never
        // opened. The body blocks exist only inside the `loop`; the preamble
        // ones are open from the resume `loop` to the end of the function.
        let open_region_blocks = |opened: usize, total: usize| -> Result<u32, BackendError> {
            let remaining = total.checked_sub(opened).ok_or_else(|| {
                BackendError::Unsupported(
                    "wasm backend: inlined bridge region bookkeeping exceeded its open blocks"
                        .into(),
                )
            })?;
            u32::try_from(remaining).map_err(|_| {
                BackendError::Unsupported(
                    "wasm backend: too many inlined bridge regions for wasm branch depth".into(),
                )
            })
        };
        let open_bridge_blocks = if in_loop_body {
            open_region_blocks(started_body_regions, body_region_count)?
        } else {
            0
        };
        let open_outside_blocks =
            open_region_blocks(started_outside_regions, outside_region_count)?;
        // Depth (from statement level) of the enclosing `block` that guard
        // exits `br` to, counted outward from this operation: the
        // (B_j, C_j) pairs a preamble segment still sits inside, the header
        // `loop`, the region blocks open here, the resume `loop`, and block A.
        // Without `key_dispatch` and without regions the preamble and a
        // straight-line trace are at 0, the universal hot exit block.
        let label_blocks = if key_dispatch && !in_loop_body {
            2 * (num_labels - labels_passed) as u32
        } else {
            0
        };
        let block_exit_depth = label_blocks
            + u32::from(in_loop_body)
            + open_bridge_blocks
            + open_outside_blocks
            + u32::from(resume_dispatch);
        // A region's block, from this operation's statement level. Region 0 is
        // the innermost of each family, so the ordinal adds to the base.
        let outside_region_base =
            block_exit_depth - open_outside_blocks - u32::from(resume_dispatch);
        let guard_dispatch = BridgeDispatch {
            outside_region_base,
            closed_body_regions: started_body_regions as u32,
            closed_outside_regions: started_outside_regions as u32,
            param_dispatch: InlinedRegionSpan::param_dispatch_at(
                &region_spans,
                bridge_param_dispatch,
                op_idx,
            ),
            const_table_base: InlinedRegionSpan::gc_table_base_at(
                &region_spans,
                gc_table_base,
                op_idx,
            ),
            exit_store_homes: &exit_store_homes,
            ..guard_dispatch
        };
        sink.frame_refs.site_depth =
            site_store_runs_unconditionally(op, nursery.is_some()).then(|| sink.gcmap_ctrl.len());
        // The guard whose condition the previous op already pushed and tested.
        // `block_exit_depth` is unchanged across the pair: only a LABEL moves
        // `labels_passed` or opens the `loop`, and a guard is neither.
        if fused_guard_at == Some(op_idx) {
            fused_guard_at = None;
            continue;
        }
        // x86/regalloc.py `walk_operations`.
        if liveness.is_dead(op) {
            continue;
        }
        if let Some(kind) = cond_kind_of(op.opcode) {
            match next_op_can_accept_cc(
                ops,
                op_idx,
                op.pos().get(),
                &liveness,
                label_resume,
                ref_homes,
            ) {
                Some(next)
                    if matches!(
                        next.opcode,
                        OpCode::CondCallN | OpCode::CondCallValueI | OpCode::CondCallValueR
                    ) =>
                {
                    // Leave the comparison's i32 on the stack. CondCallN
                    // calls when the predicate is nonzero; CondCallValue
                    // calls when it is zero. Both arms consume this i32
                    // instead of re-resolving and `i64.eqz`.
                    push_cond(&mut sink, value_types, op, kind);
                    fused_condcall_at = Some(op_idx + 1);
                }
                Some(guard) => {
                    push_guard_failure_cond(&mut sink, value_types, op, kind, guard.opcode);
                    emit_guard_if_exit(
                        &mut sink,
                        value_types,
                        guard_idx,
                        guard,
                        block_exit_depth,
                        guard_dispatch,
                    );
                    guard_idx += 1;
                    fused_guard_at = Some(op_idx + 1);
                }
                None => emit_cond(&mut sink, value_types, op, kind),
            }
            // A comparison result is never a Ref, so it has no home to publish.
            continue;
        }
        // The whole-function target is the one a label-less bridge module
        // carries; a region brings its own (`ExternalJump`), including the
        // target's wide slot/arity.
        let jump_external: Option<(u32, u32, Option<(u32, usize)>, FrameGeometry)> =
            if op.opcode == OpCode::Jump {
                match external_jump_by_op.get(op_idx).copied().flatten() {
                    Some(ext) => {
                        let wide = if ext.wide_slot != 0 {
                            Some((ext.wide_slot, ext.wide_arity))
                        } else {
                            None
                        };
                        Some((ext.slot, ext.key, wide, ext.frame))
                    }
                    None if !has_loop => Some((
                        external_jump_slot,
                        external_jump_key,
                        external_jump_wide,
                        ca.external_jump_frame.unwrap_or(frame),
                    )),
                    None => None,
                }
            } else {
                None
            };
        match op.opcode {
            OpCode::Label => {}

            OpCode::Jump if jump_external.is_some() => {
                let (external_jump_slot, external_jump_key, external_jump_wide, jump_frame) =
                    jump_external.expect(
                        "the arm guard just established this JUMP has a cross-module target",
                    );
                // A JUMP in a trace with no local LABEL closes back into a
                // *separate* loop module (a loop-closing bridge). There is no
                // enclosing `loop` to `br` to, so hand the jump args — the
                // loop's next inputargs, in inputarg order — to the target and
                // `return_call_indirect` its table slot. The tail call reuses
                // this frame instead of nesting, so the loop⇄bridge cycle holds
                // at constant stack depth.
                //
                // A target that published a parameter entry takes them as wasm
                // parameters; otherwise they go through the frame input slots
                // the way `execute_token` fills them. The jump args are this
                // bridge's SSA locals (or constants), and the input slots are a
                // disjoint frame region from any Ref home slot a resolve might
                // load, so storing each pair in turn cannot feed a clobbered
                // read (unlike the local back-edge's parallel move into shared
                // loop locals).
                //
                // assembler.py `_assemble` takes
                // `max(frame_depth, target jfi_frame_depth)` so the caller's
                // prologue `_check_frame_depth` already covers the JUMP
                // target. A merged region stays out of line when
                // `ext.frame.signed_item_count()` exceeds `owner_live_items`
                // (`candidate.frame.ca_frame_depth()`); the re-emitted owner
                // then checks that same owner entry depth. Decline rather
                // than reallocating at the JUMP: `collecting_site` excludes
                // JUMP, so a site gcmap is 0 and live Ref locals would not
                // be saved (`build_frame_realloc_slowpath`).
                let checked_depth = entry_frame_depth_items(&ca, &frame);
                if checked_depth < jump_frame.signed_item_count() {
                    return Err(BackendError::CompilationFailed(
                        "wasm backend: JUMP target frame is deeper than the depth \
                         this module's entry checked"
                            .into(),
                    ));
                }
                let jump_args = op.getarglist();
                // Set the resume-at-LABEL dispatch key so a peeled target
                // re-enters at the JUMP's target LABEL — skipping the code
                // before it — instead of re-running the function from its
                // entry. `compile_bridge` resolves the target label ordinal
                // from the JUMP descr and passes `ordinal + 1` here; the
                // target's entry `br_table` lands on that label's resume
                // loader. Harmless for a non-peeled target, which has no
                // dispatch and ignores the slot (`external_jump_key` 0).
                //
                // The key travels through the frame either way: it selects the
                // entry `br_table` arm, which runs before any parameter is
                // read, so it is not one of the values the wide entry takes.
                let store_dispatch_key = |sink: &mut PeepSink<'_, '_>| {
                    sink.local_get(0); // frame_ptr
                    sink.i64_const(external_jump_key as i64); // dispatch key
                    // Target's `br_table` loads its own `dispatch_key_ofs`.
                    sink.i64_store(mem64(jump_frame.dispatch_key_ofs));
                };
                if let Some((wide_slot, wide_arity)) =
                    external_jump_wide.filter(|&(_, wide_arity)| jump_args.len() <= wide_arity)
                {
                    // The target's narrow entry is a shim that loads the
                    // in-bounds label parameters and tail-calls the wide one,
                    // so storing the args here only to have them read straight
                    // back is a round trip through memory. Both its entry
                    // input loader and every LABEL resume loader read the
                    // parameters, so hand the values over directly.
                    store_dispatch_key(&mut sink);
                    sink.local_get(0); // frame_ptr argument to the loop
                    for k in 0..wide_arity {
                        match jump_args.get(k) {
                            Some(jump_arg) => {
                                emit_resolve(&mut sink, value_types, jump_arg.to_opref())
                            }
                            // `compile_bridge` accepts this JUMP only when its
                            // arity equals the target label's argument count,
                            // and the loader reads exactly that many, so the
                            // parameters past it are never read. They exist to
                            // pad this owner to its frozen width.
                            None => {
                                sink.i64_const(0);
                            }
                        }
                    }
                    sink.i32_const(wide_slot as i32); // wide table slot
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.return_call_indirect(0, types.frame_params(wide_arity));
                } else {
                    // Narrow entry (shim or non-wide body) already checks.
                    for (i, jump_arg) in jump_args.iter().enumerate() {
                        sink.local_get(0); // frame_ptr
                        emit_resolve(&mut sink, value_types, jump_arg.to_opref());
                        // Narrow shim reloads `spill_slot_ofs` of the target.
                        sink.i64_store(mem64(jump_frame.spill_slot_ofs(i as u64)));
                    }
                    store_dispatch_key(&mut sink);
                    sink.local_get(0); // frame_ptr argument to the loop
                    sink.i32_const(external_jump_slot as i32); // table slot
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.return_call_indirect(0, types.loop_entry()); // (i32) -> i32
                }
            }

            OpCode::Jump => {
                // `patch_jump_for_descr` makes a replacement the next
                // iteration of the running loop. The module cannot be
                // rewritten, so the back-edge loads the owner's cell and
                // tail-calls the slot `replace_module` already swapped.
                // Address 0 keeps this arm a plain `br` (tests).
                if ca.resume_entry_addr != 0 {
                    sink.i32_const(ca.resume_entry_addr as i32);
                    sink.i32_load(mem32(0));
                    sink.i32_const(ca.resume_generation as i32);
                    sink.i32_gt_u();
                    sink.if_(BlockType::Empty);
                    let jump_args = op.getarglist();
                    for (i, jump_arg) in jump_args.iter().enumerate() {
                        sink.local_get(0);
                        let opref = jump_arg.to_opref();
                        if !opref.is_constant() && value_types.ty(opref.raw()) == ValType::F64 {
                            emit_resolve_f64(&mut sink, value_types, opref);
                            sink.i64_reinterpret_f64();
                        } else {
                            emit_resolve(&mut sink, value_types, opref);
                        }
                        sink.i64_store(mem64(frame.spill_slot_ofs(i as u64)));
                    }
                    // Peeled: key = label ordinal + 1 lands on that LABEL's
                    // resume loader. Header included. No local label, or a
                    // non-peeled loop whose entry is the loop, uses key 0.
                    let dispatch_key = jump_label_ordinal(ops, op)
                        .filter(|&j| key_dispatch && j < num_labels)
                        .map(|j| j + 1)
                        .unwrap_or(0);
                    sink.local_get(0);
                    sink.i64_const(dispatch_key as i64);
                    sink.i64_store(mem64(frame.dispatch_key_ofs));
                    sink.local_get(0);
                    sink.i32_const((ca.resume_entry_addr + 4) as i32);
                    sink.i32_load(mem32(0));
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.return_call_indirect(0, types.loop_entry());
                    sink.end();
                }
                // The jump rebinds the loop's label args to the jump args — a
                // parallel move. A jump arg may read a target local that another
                // pair overwrites (e.g. the swap `x, y = y, x` → x<-y, y<-x), so
                // resolving-then-storing each pair in turn would feed a clobbered
                // value to a later read. Do all reads first (push every resolved
                // jump arg onto the operand stack), then all writes (pop into the
                // targets in reverse, the stack being LIFO).
                let label_args = find_label_args(ops, op);
                let jump_args = op.getarglist();
                let n = jump_args.len().min(label_args.len());
                // A pair whose jump arg IS its label arg rebinds the local to
                // the value it already holds, so its read/write contributes
                // nothing: every read precedes every write, and no other pair
                // writes the same target (a LABEL's args are distinct boxes,
                // asserted below), so dropping the pair leaves every remaining
                // read and write unchanged.
                let moved: Vec<usize> = (0..n)
                    .filter(|&i| {
                        let jarg = jump_args[i].to_opref();
                        if jarg.is_constant() {
                            return true;
                        }
                        let larg = label_args[i];
                        if larg.is_constant() {
                            return true;
                        }
                        jarg.raw() != larg.raw()
                            && value_types.local(jarg.raw()) != value_types.local(larg.raw())
                    })
                    .collect();
                debug_assert!(
                    {
                        let mut seen: Vec<u32> = label_args[..n].iter().map(|a| a.raw()).collect();
                        seen.sort_unstable();
                        seen.windows(2).all(|w| w[0] != w[1])
                    },
                    "LABEL args must be distinct for the identity-pair skip to be a no-op"
                );
                for &i in &moved {
                    let label_arg = label_args[i];
                    if value_types.ty(label_arg.raw()) == ValType::F64 {
                        emit_resolve_f64(&mut sink, value_types, jump_args[i].to_opref());
                    } else {
                        emit_resolve(&mut sink, value_types, jump_args[i].to_opref());
                    }
                }
                for &i in moved.iter().rev() {
                    sink.local_set(value_types.local(label_args[i].raw()));
                }
                // Locals only. A rebound LABEL-arg home still holds the
                // pre-JUMP value; the first collecting site after that
                // LABEL stores it (`regalloc.py` `before_call` /
                // `_sync_var_to_stack` / `get_gcmap`). Identity self-moves
                // are already dropped from `moved`.
                // A region closing at a LABEL it has no `br` to re-enters the
                // dispatch at the key that lands past that label's resume
                // loader: the parallel move above already left the label args
                // in their locals, so none of them goes through a frame slot.
                // The captures still take the loader's restore. A preamble
                // region sits past the `end` of the header `loop`, so it leaves
                // that way even when it names the header itself.
                let resume_at = if !resume_dispatch {
                    None
                } else if in_outside_region {
                    Some(
                        jump_label_ordinal(ops, op)
                            .filter(|&j| j < num_labels)
                            .ok_or_else(|| {
                                BackendError::Unsupported(
                                    "wasm backend: an outside-loop inline region closes at \
                                     no resumable LABEL"
                                        .into(),
                                )
                            })?,
                    )
                } else {
                    jump_resume_ordinal(ops, op, num_labels)
                };
                match resume_at {
                    Some(j) => {
                        emit_label_capture_restore(
                            &mut sink,
                            label_resume,
                            value_types,
                            ref_homes,
                            frame,
                            j,
                        );
                        sink.i32_const((num_labels + 1 + j) as i32);
                        sink.local_set(resume_key_local);
                        sink.br(block_exit_depth - 1);
                    }
                    None => {
                        sink.br(open_bridge_blocks);
                    }
                }
            }

            OpCode::Finish => {
                // x86 `genop_finish` else-arm stores `jf_gcmap = 0` when
                // there is no `_finish_gcmap`, and calls that store
                // redundant. `_finish_gcmap` is only retained for
                // `GUARD_NOT_FORCED_2`. A leftover `jf_force_descr` from
                // the `GUARD_NOT_FORCED` after `CALL_ASSEMBLER` is not
                // that map, and the CA caller footer on this path is
                // only `_call_footer_shadowstack` (`SUB`). The nursery
                // bump already wrote the callee gcmap; leaving it until
                // the pop is what the collector sees in the window
                // before the frame is unrooted. A host-entered loop
                // still publishes in `execute_token`.
                //
                // `pending_finish` copies GNF2's `force_ref_home_indices`
                // into this exit's gcmap (`_finish_gcmap`). Those slots
                // are indices; the collector reads their contents. Store
                // the GNF2 failarg homes before the publish.
                if let Some(gnf2) = ops[..op_idx]
                    .iter()
                    .rev()
                    .find(|op| op.opcode == OpCode::GuardNotForced2)
                {
                    let homes = live_failarg_homes(gnf2, ref_homes);
                    emit_store_site_homes(&mut sink, value_types, &homes, None, frame);
                }
                emit_guard_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                    // Emitted at statement level: this exit is unconditional,
                    // so no `if` stands between it and the region blocks.
                    0,
                );
                guard_idx += 1;
            }

            // ── Guards ──
            OpCode::GuardTrue | OpCode::VecGuardTrue => {
                emit_guard_true(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardFalse | OpCode::VecGuardFalse => {
                emit_guard_false(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardValue => {
                // GUARD_VALUE checks bit-equality against the promoted constant:
                // Value::eq (value.rs) compares floats by to_bits() (0.0 != -0.0,
                // NaN == same-bit NaN, per history.py same_constant), which the
                // dynasm/cranelift siblings implement as an integer bit-compare.
                // emit_resolve pushes an F64 operand's i64 bits, so i64_ne is the
                // correct compare for both int and float — an IEEE f64.ne would
                // wrongly pass -0.0 == +0.0 (and fail NaN == same-bit NaN).
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                emit_resolve(&mut sink, value_types, op.arg(1).to_opref());
                sink.i64_ne();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardNonnull => {
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                sink.i64_eqz();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardIsnull => {
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                sink.i64_const(0);
                sink.i64_ne();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardClass => {
                // x86/assembler.py _cmp_guard_class:
                //   offset = self.cpu.vtable_offset
                //   if offset is not None: CMP(mem(loc_ptr, offset), classptr)
                //   else:
                //       assert isinstance(loc_classptr, ImmedLoc)
                //       expected_typeid = gc_ll_descr.
                //           get_typeid_from_classptr_if_gcremovetypeptr(...)
                //       _cmp_guard_gc_type(loc_ptr, ImmedLoc(expected_typeid))
                let Some(off_usize) = vtable_offset else {
                    return Err(gcremovetypeptr_class_guard_unsupported(op.opcode));
                };
                let off = off_usize as u64;
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                sink.i32_wrap_i64(); // struct ptr (i64) → i32 address
                // The typeptr (`ob_type`) is a pointer-width field: 4
                // bytes on wasm32. Reading it as i64 would fold in the
                // following field's bytes and never match the class
                // immediate. Load 4 bytes and zero-extend.
                sink.i64_load32_u(memarg(off, 2));
                emit_resolve(&mut sink, value_types, op.arg(1).to_opref());
                sink.i64_ne();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardNonnullClass => {
                // x86/assembler.py genop_guard_guard_nonnull_class:
                //   CMP(ptr, 1); forward JB to the failure path;
                //   _cmp_guard_class; success CC is E (class matches).
                // A NULL receiver never has its class word read. The wasm
                // shape is the same skip: `$fail` on eqz, `$ok` on class
                // match, and one shared exit body after the inner block.
                let Some(off_usize) = vtable_offset else {
                    return Err(gcremovetypeptr_class_guard_unsupported(op.opcode));
                };
                let off = off_usize as u64;
                let ptr = op.arg(0).to_opref();
                let class = op.arg(1).to_opref();
                emit_guard_exit_after_fail_block(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                    |sink, value_types| {
                        emit_resolve(sink, value_types, ptr);
                        sink.i64_eqz();
                        sink.br_if(0);
                        emit_resolve(sink, value_types, ptr);
                        sink.i32_wrap_i64();
                        sink.i64_load32_u(memarg(off, 2));
                        emit_resolve(sink, value_types, class);
                        sink.i64_eq();
                        sink.br_if(1);
                    },
                );
                guard_idx += 1;
            }
            OpCode::GuardNoOverflow => {
                // RPython: 0 args — overflow flag implicit from preceding ovf op.
                // If the optimizer proved the operation cannot overflow, the
                // overflow op is absent and this guard is redundant.
                if !ovf_flag_live {
                    guard_idx += 1;
                    continue;
                }
                ovf_flag_live = false;
                sink.local_get(ovf_flag_local);
                sink.i64_const(0);
                sink.i64_ne();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardOverflow => {
                assert!(ovf_flag_live, "GuardOverflow without preceding overflow op");
                ovf_flag_live = false;
                sink.local_get(ovf_flag_local);
                sink.i64_eqz();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardNotInvalidated => {
                // PRE-EXISTING-ADAPTATION.  `opassembler.py
                // emit_op_guard_not_invalidated` leaves a same-width no-op that
                // `aarch64/runner.py invalidate_loop` overwrites with a branch, so
                // the guard costs nothing per iteration; the dynasm backends do
                // that.  A wasm module is code the host engine compiles, and
                // nothing in the guest can rewrite an instruction of it, so the
                // guard site observes the owning loop token's invalidation flag
                // on every entry instead.  On wasm32 the Arc allocation lives
                // in shared linear memory, so its pointer is addressable by the
                // trace.  There is no convergence path while the module is the
                // unit of compilation.
                if invalidated_flag_addr != 0 {
                    sink.i32_const(invalidated_flag_addr as i32);
                    // The flag byte is the test: `emit_guard_if_exit` opens
                    // with an `if`, which is already `!= 0`.
                    sink.i32_load8_u(memarg(0, 0));
                    emit_guard_if_exit(
                        &mut sink,
                        value_types,
                        guard_idx,
                        op,
                        block_exit_depth,
                        guard_dispatch,
                    );
                }
                guard_idx += 1;
            }
            OpCode::GuardNotForced => {
                // x86/assembler.py genop_guard_guard_not_forced:
                // `CMP [rbp + jf_descr], 0`, fail when nonzero. `Backend::force`
                // stamps that mark on its way out, so this guard is what turns a
                // force that landed inside the preceding call into a deopt: the
                // trace must not run on holding virtualized fields the force has
                // already written back, and the virtuals `handle_async_forcing`
                // materialized are attached for THIS exit's resume to consume.
                // `exit_table_base == 0` is a direct codegen test whose frame
                // sits at address 0: the taken bit lives in `frame[0]`. A real
                // compile compares `jf_descr` (`genop_guard_guard_not_forced`).
                if guard_dispatch.exit_table_base == 0 {
                    const FORCE_TAKEN_BIT: i64 = 1 << 32;
                    const FORCE_TAKEN_HALF_OFS: u64 = 4;
                    const _: () = assert!(FORCE_TAKEN_BIT == 1 << 32);
                    sink.local_get(0);
                    sink.i32_load(memarg(FORCE_TAKEN_HALF_OFS, 2));
                    sink.i32_const(1);
                    sink.i32_and();
                } else {
                    emit_header_base(&mut sink);
                    sink.i32_load(memarg(majit_backend::jitframe::JF_DESCR_OFS as u64, 2));
                }
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardNotForced2 => {
                // x86/regalloc.py consider_guard_not_forced_2 answers with
                // `assembler.store_force_descr`, not with a branch: unlike
                // GUARD_NOT_FORCED this one is not paired with a preceding call
                // to test, it is what `store_token_in_vable` emits before a
                // FINISH so a force arriving while the virtualizable is still
                // armed can still rebuild a deadframe. Arm, do not test.
                // `ForceLoc::Home` names a home, not its contents; store the
                // failarg homes first so `force_arg_word` / `_finish_gcmap`
                // read the current pointers.
                let homes = live_failarg_homes(op, ref_homes);
                emit_store_site_homes(&mut sink, value_types, &homes, None, frame);
                emit_force_arm(&mut sink, value_types, op, guard_idx, guard_dispatch);
                guard_idx += 1;
            }
            OpCode::GuardNoException => {
                // x86/assembler.py generate_guard_no_exception:
                // `CMP(pos_exception, imm0)` — fail the guard when a pending
                // exception is present, keyed on the exception TYPE slot
                // (pos_exception), the same slot GuardException reads and the
                // one llgraph's `last_exception is not None` tests. The slot
                // lives in the host's shared linear memory; load it by absolute
                // address (the trace imports env.memory).
                sink.i32_const(runtime_addr(crate::jit_exc_type_addr));
                sink.i64_load(mem64(0));
                sink.i64_const(0);
                sink.i64_ne();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            OpCode::GuardException => {
                // x86/assembler.py genop_guard_guard_exception:
                //   load pos_exception; CMP expected; guard on equal; then
                //   _store_and_reset_exception: resloc = pos_exc_value;
                //   pos_exception = 0; pos_exc_value = 0.
                let exc_type_addr = runtime_addr(crate::jit_exc_type_addr);
                let exc_value_addr = runtime_addr(crate::jit_exc_value_addr);
                sink.i32_const(exc_type_addr);
                sink.i64_load(mem64(0));
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                sink.i64_ne();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
                // Success path: capture the caught exception into the result
                // var, then clear both slots.
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    sink.i32_const(exc_value_addr);
                    sink.i64_load(mem64(0));
                    sink.local_set(value_types.local(vi));
                }
                sink.i32_const(exc_type_addr);
                sink.i64_const(0);
                sink.i64_store(mem64(0));
                sink.i32_const(exc_value_addr);
                sink.i64_const(0);
                sink.i64_store(mem64(0));
            }

            // ── Integer arithmetic ──
            OpCode::IntAdd => emit_binop(&mut sink, value_types, op, BinOp::I64Add),
            OpCode::IntSub => emit_binop(&mut sink, value_types, op, BinOp::I64Sub),
            OpCode::IntMul => emit_binop(&mut sink, value_types, op, BinOp::I64Mul),
            OpCode::IntAnd => emit_binop(&mut sink, value_types, op, BinOp::I64And),
            OpCode::IntOr => emit_binop(&mut sink, value_types, op, BinOp::I64Or),
            OpCode::IntXor => emit_binop(&mut sink, value_types, op, BinOp::I64Xor),
            OpCode::IntLshift => emit_binop(&mut sink, value_types, op, BinOp::I64Shl),
            OpCode::IntRshift => emit_binop(&mut sink, value_types, op, BinOp::I64ShrS),
            OpCode::UintRshift => emit_binop(&mut sink, value_types, op, BinOp::I64ShrU),
            // High 64 bits of the unsigned 64×64→128 product. The optimizer
            // emits this for division/modulo-by-constant strength reduction.
            OpCode::UintMulHigh => {
                emit_umulhi(&mut sink, value_types, op, value_types.last_local())
            }

            // Overflow variants: compute result + overflow flag
            OpCode::IntAddOvf | OpCode::IntSubOvf | OpCode::IntMulOvf => {
                let binop = match op.opcode {
                    OpCode::IntAddOvf => BinOp::I64Add,
                    OpCode::IntSubOvf => BinOp::I64Sub,
                    OpCode::IntMulOvf => BinOp::I64Mul,
                    _ => unreachable!(),
                };
                // Add/sub leave a one-bit predicate on the stack. Mul's fused
                // form tests signed-32 fit with `br_if` and emits the guard
                // itself (`FusedEmitted`); unpaired mul still yields the bit.
                let fused_guard = next_ovf_guard(ops, op_idx);
                ovf_flag_live = match emit_ovf_binop(
                    &mut sink,
                    value_types,
                    op,
                    binop,
                    value_types.last_local(),
                    ovf_flag_local,
                    fused_guard.map(|guard| guard.opcode),
                    fused_guard.map(|guard| (guard, guard_idx, block_exit_depth, guard_dispatch)),
                ) {
                    OvfFlag::Absent => false,
                    OvfFlag::InLocal => true,
                    OvfFlag::FusedCond => {
                        let guard = fused_guard.expect("fused overflow condition requires guard");
                        emit_guard_if_exit(
                            &mut sink,
                            value_types,
                            guard_idx,
                            guard,
                            block_exit_depth,
                            guard_dispatch,
                        );
                        guard_idx += 1;
                        fused_guard_at = Some(op_idx + 1);
                        false
                    }
                    OvfFlag::FusedEmitted => {
                        guard_idx += 1;
                        fused_guard_at = Some(op_idx + 1);
                        false
                    }
                };
            }

            // ── Unary ops ──
            OpCode::IntNeg => emit_unary_vi(
                &mut sink,
                value_types,
                op,
                |s| {
                    s.i64_const(0);
                },
                |s| {
                    s.i64_sub();
                },
            ),
            OpCode::IntInvert => emit_unary_vi(
                &mut sink,
                value_types,
                op,
                |s| {
                    s.i64_const(-1);
                },
                |s| {
                    s.i64_xor();
                },
            ),
            // resoperation.py `int_between(a, b, c)` is the three-operand
            // range test `a <= b < c`, signed on all three. jtransform lowers
            // the name directly (`jtransform_opname.rs`), and the bigint
            // compare path mints it as `int_between(-1, i2 >> 48, 1)`, so a
            // trace can carry it.
            OpCode::IntBetween => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    emit_resolve(&mut sink, value_types, op.arg(1).to_opref());
                    sink.i64_le_s();
                    emit_resolve(&mut sink, value_types, op.arg(1).to_opref());
                    emit_resolve(&mut sink, value_types, op.arg(2).to_opref());
                    sink.i64_lt_s();
                    sink.i32_and();
                    sink.i64_extend_i32_u();
                    sink.local_set(value_types.local(vi));
                }
            }

            // `float_mod` is C `fmod`: the interpreter evaluates it as Rust's
            // `a % b`, which truncates toward zero. Wasm has no float
            // remainder instruction, and synthesizing it from div/floor is
            // observably wrong. Call the interpreter module's exact helper
            // through the shared table, staying guest-side rather than
            // declining the whole trace or crossing the host trampoline.
            OpCode::FloatMod => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let type_idx =
                        types.typed(vec![ValType::F64, ValType::F64], Some(ValType::F64));
                    emit_resolve_f64(&mut sink, value_types, op.arg(0).to_opref());
                    emit_resolve_f64(&mut sink, value_types, op.arg(1).to_opref());
                    sink.i32_const(alloc.fmod_fn_ptr as i32);
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, type_idx);
                    sink.local_set(value_types.local(vi));
                }
            }

            // ── Extended integer ops ──
            OpCode::IntSignext => {
                // int_signext(val, num_bytes): sign-extend from num_bytes width
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let arg1 = op.arg(1).to_opref();
                    if let Some(num_bytes) = const_operand_value(arg1) {
                        emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                        let shift = 64 - num_bytes * 8;
                        if shift > 0 && shift < 64 {
                            sink.i64_const(shift);
                            sink.i64_shl();
                            sink.i64_const(shift);
                            sink.i64_shr_s();
                        }
                    } else {
                        // support.py `int_signext`: widths 1..=8 sign-extend;
                        // larger positive widths are the identity.  The IR
                        // producer guarantees a positive width. Wasm shifts
                        // mask their count, so compute both candidates and
                        // select the shifted one only inside the valid range.
                        let value = op.arg(0).to_opref();
                        let emit_shift = |sink: &mut PeepSink<'_, '_>| {
                            sink.i64_const(8);
                            emit_resolve(sink, value_types, arg1);
                            sink.i64_sub();
                            sink.i64_const(3);
                            sink.i64_shl();
                        };
                        emit_resolve(&mut sink, value_types, value);
                        emit_shift(&mut sink);
                        sink.i64_shl();
                        emit_shift(&mut sink);
                        sink.i64_shr_s();
                        emit_resolve(&mut sink, value_types, value);
                        emit_resolve(&mut sink, value_types, arg1);
                        sink.i64_const(8);
                        sink.i64_le_s();
                        sink.select();
                    }
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::IntForceGeZero => {
                // max(val, 0)
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    // `select` answers with the FIRST value when its condition
                    // holds, so the condition is the one that keeps `val`.
                    let tmp_local = value_types.local(vi); // reuse result local as temp
                    sink.local_tee(tmp_local);
                    sink.i64_const(0);
                    sink.local_get(tmp_local);
                    sink.i64_const(0);
                    sink.i64_ge_s();
                    sink.select();
                    sink.local_set(value_types.local(vi));
                }
            }

            // ── Float floor/mod ──
            OpCode::FloatFloorDiv => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve_f64(&mut sink, value_types, op.arg(0).to_opref());
                    emit_resolve_f64(&mut sink, value_types, op.arg(1).to_opref());
                    sink.f64_div();
                    sink.f64_floor();
                    sink.local_set(value_types.local(vi));
                }
            }

            // ── Float/Int conversions ──
            OpCode::CastFloatToInt => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve_f64(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i64_trunc_sat_f64_s();
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::CastIntToFloat => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.f64_convert_i64_s();
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::ConvertFloatBytesToLonglong => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::ConvertLonglongBytesToFloat => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.f64_reinterpret_i64();
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::CastFloatToSinglefloat => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve_f64(&mut sink, value_types, op.arg(0).to_opref());
                    sink.f32_demote_f64();
                    sink.i32_reinterpret_f32();
                    sink.i64_extend_i32_u();
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::CastSinglefloatToFloat => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i32_wrap_i64();
                    sink.f32_reinterpret_i32();
                    sink.f64_promote_f32();
                    sink.local_set(value_types.local(vi));
                }
            }

            // ── Pointer/Int conversions ──
            OpCode::CastPtrToInt => {
                // `cast_ptr_to_int` produces `Signed` (a machine word). On
                // wasm32 a pointer is 4 bytes, so the value carried in the i64
                // value ABI must be the 32-bit pointer reinterpreted as a
                // signed word — a sign-extending widen, not the zero-extension
                // a Ref receives on entry (`i64_extend_i32_u` loads, or a Rust
                // residual shim's `ptr as i64`). Without this, a tagged small
                // int with the top payload bit set (`(v<<1)|1` for v<0 or large
                // v, rtagged.py `ll_unboxed_to_int`) reads back with a zero
                // high half, and the trailing arithmetic `IntRshift(,1)` untag
                // (a 64-bit `i64.shr_s`) recovers the wrong value. `i32.wrap` +
                // `i64.extend_i32_s` is a no-op for a real heap pointer (top bit
                // clear on a <2GB linear memory), so this is the width-correct
                // lowering for both tagged and boxed operands.
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i32_wrap_i64();
                    sink.i64_extend_i32_s();
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::CastIntToPtr | OpCode::CastOpaquePtr => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    if op.opcode == OpCode::CastIntToPtr {
                        // The word is a sign-extended address
                        // (`CastPtrToInt`); a Ref is zero-extended.
                        sink.i32_wrap_i64();
                        sink.i64_extend_i32_u();
                    }
                    sink.local_set(value_types.local(vi));
                }
            }

            OpCode::VirtualRefI | OpCode::VirtualRefR | OpCode::VirtualRefFinish => {
                // OptSimplify.optimize_VIRTUAL_REF owns this rewrite; backend
                // aliases would conceal a missing frontend transformation.
                return Err(BackendError::Unsupported(format!(
                    "wasm backend: {:?} must be lowered by the optimizer",
                    op.opcode
                )));
            }

            // ── SameAs (forwarding) ──
            OpCode::SameAsI | OpCode::SameAsR => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let source = op.arg(0).to_opref();
                    if source.is_none()
                        || source.is_constant()
                        || value_types.local(source.raw()) != value_types.local(vi)
                    {
                        emit_resolve(&mut sink, value_types, source);
                        sink.local_set(value_types.local(vi));
                    }
                }
            }
            OpCode::SameAsF => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let source = op.arg(0).to_opref();
                    if source.is_none()
                        || source.is_constant()
                        || value_types.local(source.raw()) != value_types.local(vi)
                    {
                        emit_resolve_f64(&mut sink, value_types, source);
                        sink.local_set(value_types.local(vi));
                    }
                }
            }

            // ── Field access (direct memory operations) ──
            OpCode::GetfieldGcI | OpCode::GetfieldRawI => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref()); // struct ptr (i64)
                    sink.i32_wrap_i64(); // convert to i32 address
                    let field_offset = field_offset_from_descr(op);
                    let (size, signed) = field_size_sign_from_descr(op);
                    // Imported memory is not shared, so this stays a
                    // plain sized load when the descr's `load_is_acquire`
                    // is set, and a plain sized store when
                    // `store_is_release` is set. The host sample of that
                    // field is `bh_getfield_gc_i` / `bh_setfield_gc_i`.
                    emit_sized_int_load(&mut sink, field_offset, size, signed);
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::GetfieldGcR | OpCode::GetfieldRawR => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i32_wrap_i64();
                    let field_offset = field_offset_from_descr(op);
                    // Pointer load. The imported memory is not shared, so
                    // this stays `i64.load32_u` when the descr's
                    // `load_is_acquire` is set, and a plain store when
                    // `store_is_release` is set. The host sample of that
                    // field is `bh_getfield_gc_r` / `bh_setfield_gc_r`.
                    sink.i64_load32_u(memarg(field_offset, 2));
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::SetfieldGc | OpCode::SetfieldRaw => {
                // Imported memory is not shared, so this stays a plain
                // sized store when the descr's `store_is_release` is set.
                // Ordered SETFIELD_GC survives rewrite with its FieldDescr
                // (`GcRewriterAssembler.transform_to_gc_load`); the rewriter
                // still emits COND_CALL_GC_WB ahead of a ref store.
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref()); // struct ptr
                sink.i32_wrap_i64();
                let field_offset = field_offset_from_descr(op);
                if field_is_float_from_descr(op) {
                    emit_resolve_f64(&mut sink, value_types, op.arg(1).to_opref());
                    emit_float_store(&mut sink, field_offset, field_size_sign_from_descr(op).0)?;
                } else {
                    emit_resolve(&mut sink, value_types, op.arg(1).to_opref()); // value
                    let size = setfield_store_size_from_descr(op);
                    emit_sized_int_store(&mut sink, field_offset, size);
                }
            }

            // ── Float field access ──
            OpCode::GetfieldGcF | OpCode::GetfieldRawF => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i32_wrap_i64();
                    let field_offset = field_offset_from_descr(op);
                    emit_float_load(&mut sink, field_offset, field_size_sign_from_descr(op).0)?;
                    sink.local_set(value_types.local(vi));
                }
            }

            // ── Array access ──
            OpCode::ArraylenGc => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref()); // array ptr
                    sink.i32_wrap_i64();
                    let (len_offset, len_size) = array_len_layout_from_descr(op);
                    // The length is a word-sized field (`Signed`/`WORD`): read it
                    // at its real width, like `bh_arraylen_gc`. A fixed i64_load
                    // would fold the next field into the high half on wasm32.
                    // `bh_arraylen_gc` passes sign=1 to `read_int_at_mem`.
                    emit_sized_int_load(&mut sink, len_offset, len_size, true);
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::GetarrayitemGcI | OpCode::GetarrayitemGcPureI | OpCode::GetarrayitemRawI => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let base_size = emit_array_addr(&mut sink, value_types, op);
                    let (item_size, signed) = array_item_access_size_sign(op);
                    emit_sized_int_load(&mut sink, base_size, item_size, signed);
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::GetarrayitemGcR | OpCode::GetarrayitemGcPureR | OpCode::GetarrayitemRawR => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let base_size = emit_array_addr(&mut sink, value_types, op);
                    let (item_size, signed) = array_item_access_size_sign(op);
                    emit_sized_int_load(&mut sink, base_size, item_size, signed);
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::GetarrayitemGcF | OpCode::GetarrayitemGcPureF | OpCode::GetarrayitemRawF => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let base_size = emit_array_addr(&mut sink, value_types, op);
                    emit_float_load(&mut sink, base_size, array_item_access_size_sign(op).0)?;
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::SetarrayitemGc => {
                panic!("wasm codegen: SetarrayitemGc must have been lowered by rewrite_ops_for_gc");
            }
            OpCode::SetarrayitemRaw => {
                let base_size = emit_array_addr(&mut sink, value_types, op);
                if array_item_is_float_from_descr(op) {
                    emit_resolve_f64(&mut sink, value_types, op.arg(2).to_opref());
                    emit_float_store(&mut sink, base_size, array_item_access_size_sign(op).0)?;
                } else {
                    emit_resolve(&mut sink, value_types, op.arg(2).to_opref()); // value
                    // A Ref item is pointer-width (4 bytes on wasm32). Storing a
                    // fixed 8 bytes would clobber the next item, or run past the
                    // array end on the last item and corrupt the heap.
                    let (item_size, _signed) = array_item_access_size_sign(op);
                    emit_sized_int_store(&mut sink, base_size, item_size);
                }
            }

            // Same contract as unordered `SetarrayitemGc`: a Ref interior
            // store must have been rewritten to COND_CALL_GC_WB plus a raw
            // store. Reaching here would write the pointer without the
            // barrier. Ordered SETFIELD_GC is emitted above after the
            // rewriter's COND_CALL_GC_WB.
            OpCode::SetinteriorfieldGc => {
                panic!(
                    "wasm codegen: SetinteriorfieldGc must have been lowered by rewrite_ops_for_gc"
                );
            }
            // Pre-rewrite interior-field, string and raw-memory ops. The rewriter
            // consumes these; reaching codegen with one is a producer bug.
            OpCode::GetinteriorfieldGcI
            | OpCode::GetinteriorfieldGcR
            | OpCode::GetinteriorfieldGcF
            | OpCode::SetinteriorfieldRaw
            | OpCode::Strlen
            | OpCode::Unicodelen
            | OpCode::Strgetitem
            | OpCode::Unicodegetitem
            | OpCode::Strsetitem
            | OpCode::Unicodesetitem
            | OpCode::Strhash
            | OpCode::Unicodehash
            | OpCode::Copystrcontent
            | OpCode::Copyunicodecontent
            | OpCode::RawLoadI
            | OpCode::RawLoadF
            | OpCode::RawStore
            | OpCode::GuardAlwaysFails => {
                return Err(BackendError::Unsupported(format!(
                    "wasm codegen: {:?} reached codegen without the GC rewrite",
                    op.opcode
                )));
            }
            // ── GC rewrite memory ops ──
            // These descriptor-free forms carry their complete layout in
            // operands. Supporting them here lets wasm consume the same
            // `GcRewriterImpl` output as the native backends.
            OpCode::GcLoadIndexedI | OpCode::GcLoadIndexedR | OpCode::GcLoadIndexedF => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    if op.num_args() < 5 {
                        return Err(BackendError::Unsupported(format!(
                            "wasm codegen: {:?} expects [base, index, scale, offset, size]",
                            op.opcode
                        )));
                    }
                    let offset = emit_gc_indexed_addr(&mut sink, value_types, op, 2, 3)?;
                    let (size, signed) = gc_rewrite_access_size(op, 4)?;
                    let size = wasm_ref_access_size(op.opcode == OpCode::GcLoadIndexedR, size);
                    if op.opcode == OpCode::GcLoadIndexedF {
                        // `get_type_flag`: a float-kind load is 8 bytes.
                        if size == 8 {
                            sink.f64_load(mem64(offset));
                        } else {
                            return Err(BackendError::Unsupported(format!(
                                "wasm codegen: {:?} float load has size {size} (get_type_flag: lltype.Float is 8 bytes)",
                                op.opcode
                            )));
                        }
                    } else {
                        emit_sized_int_load(&mut sink, offset, size, signed);
                    }
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::GcLoadI | OpCode::GcLoadR | OpCode::GcLoadF => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    if op.num_args() < 3 {
                        return Err(BackendError::Unsupported(format!(
                            "wasm codegen: {:?} expects [base, offset, size]",
                            op.opcode
                        )));
                    }
                    let offset = emit_gc_offset_addr(
                        &mut sink,
                        value_types,
                        op.arg(0).to_opref(),
                        op.arg(1).to_opref(),
                    );
                    let (size, signed) = gc_rewrite_access_size(op, 2)?;
                    let size = wasm_ref_access_size(op.opcode == OpCode::GcLoadR, size);
                    if op.opcode == OpCode::GcLoadF {
                        // `get_type_flag`: a float-kind load is 8 bytes.
                        if size == 8 {
                            sink.f64_load(mem64(offset));
                        } else {
                            return Err(BackendError::Unsupported(format!(
                                "wasm codegen: {:?} float load has size {size} (get_type_flag: lltype.Float is 8 bytes)",
                                op.opcode
                            )));
                        }
                    } else {
                        emit_sized_int_load(&mut sink, offset, size, signed);
                    }
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::GcStore => {
                if op.num_args() < 4 {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: GcStore expects [base, offset, value, size]".into(),
                    ));
                }
                let offset = emit_gc_offset_addr(
                    &mut sink,
                    value_types,
                    op.arg(0).to_opref(),
                    op.arg(1).to_opref(),
                );
                let (size, _) = gc_rewrite_access_size(op, 3)?;
                let val = op.arg(2).to_opref();
                let size = wasm_ref_access_size(val.ty() == Some(Type::Ref), size);
                // Size 8 stays the bit-preserving integer store below.
                // `get_type_flag` never pairs a float value with another width.
                if value_is_f64(value_types, val) && size != 8 {
                    return Err(BackendError::Unsupported(format!(
                        "wasm codegen: float memory store has size {size} (get_type_flag: lltype.Float is 8 bytes)"
                    )));
                }
                emit_resolve(&mut sink, value_types, val);
                emit_sized_int_store(&mut sink, offset, size);
            }
            OpCode::GcStoreIndexed => {
                if op.num_args() < 6 {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: GcStoreIndexed expects \
                         [base, index, value, scale, offset, size]"
                            .into(),
                    ));
                }
                let offset = emit_gc_indexed_addr(&mut sink, value_types, op, 3, 4)?;
                let (size, _) = gc_rewrite_access_size(op, 5)?;
                let val = op.arg(2).to_opref();
                let size = wasm_ref_access_size(val.ty() == Some(Type::Ref), size);
                // Size 8 stays the bit-preserving integer store below.
                // `get_type_flag` never pairs a float value with another width.
                if value_is_f64(value_types, val) && size != 8 {
                    return Err(BackendError::Unsupported(format!(
                        "wasm codegen: float memory store has size {size} (get_type_flag: lltype.Float is 8 bytes)"
                    )));
                }
                emit_resolve(&mut sink, value_types, val);
                emit_sized_int_store(&mut sink, offset, size);
            }

            // ── Exception handling ──
            OpCode::SaveException => {
                // x86/assembler.py genop_save_exception:
                //   _store_and_reset_exception → resloc = [pos_exc_value];
                //   [pos_exception] = 0; [pos_exc_value] = 0.
                // The result is the caught exception the resumed handler reads,
                // so it must be written even though the slots themselves are
                // shared with the host: skipping the op leaves the local null.
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    sink.i32_const(runtime_addr(crate::jit_exc_value_addr));
                    sink.i64_load(mem64(0));
                    sink.local_set(value_types.local(vi));
                }
                sink.i32_const(runtime_addr(crate::jit_exc_type_addr));
                sink.i64_const(0);
                sink.i64_store(mem64(0));
                sink.i32_const(runtime_addr(crate::jit_exc_value_addr));
                sink.i64_const(0);
                sink.i64_store(mem64(0));
            }
            OpCode::SaveExcClass => {
                // x86/assembler.py genop_save_exc_class:
                //   MOV resloc, [pos_exception]
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    sink.i32_const(runtime_addr(crate::jit_exc_type_addr));
                    sink.i64_load(mem64(0));
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::RestoreException => {
                // x86/assembler.py _restore_exception:
                //   MOV [pos_exc_value], excvalloc
                //   MOV [pos_exception], exctploc
                sink.i32_const(runtime_addr(crate::jit_exc_value_addr));
                emit_resolve(&mut sink, value_types, op.arg(1).to_opref());
                sink.i64_store(mem64(0));
                sink.i32_const(runtime_addr(crate::jit_exc_type_addr));
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                sink.i64_store(mem64(0));
            }

            // ── Conditional calls ──
            OpCode::CondCallGcWb => {
                // rewrite.py `gen_write_barrier`: one-arg COND_CALL_GC_WB
                // before the store (GC_STORE, or ordered SETFIELD_GC).
                emit_write_barrier(
                    &mut sink,
                    value_types,
                    residual_types,
                    wb,
                    op.arg(0).to_opref(),
                    None,
                    site_gcmap.get(op_idx).copied().unwrap_or(0),
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                )?;
            }
            OpCode::CondCallGcWbArray => {
                // rewrite.py `gen_write_barrier_array`: cards_set == 0
                // falls through to the plain remembered barrier.
                let card =
                    (wb.cards_set != 0 && wb.array_fn_ptr != 0).then(|| op.arg(1).to_opref());
                emit_write_barrier(
                    &mut sink,
                    value_types,
                    residual_types,
                    wb,
                    op.arg(0).to_opref(),
                    card,
                    site_gcmap.get(op_idx).copied().unwrap_or(0),
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                )?;
            }
            OpCode::CondCallN => {
                // x86/assembler.py `genop_discard_cond_call`: TEST cond; JZ
                // skip; CALL. The predicate is arg 0, the callee is arg 1, and
                // the rest are the call's own arguments. The call descr's
                // word, true-void, or table signature is a direct
                // `call_indirect`. A descr the table does not confirm
                // declines the trace.
                //
                // `do_conditional_call` asserts the callee forces no virtual or
                // virtualizable, so unlike the CALL arm this needs no force
                // bracket.
                let func = op.arg(1).to_opref();
                let call_args = &op.getarglist()[2..];
                let cond_on_stack = fused_condcall_at == Some(op_idx);
                if cond_on_stack {
                    fused_condcall_at = None;
                }
                // A fused comparison already left the nonzero-means-call i32
                // on the stack. The unfused word test cannot `i32.wrap_i64`
                // (bits above 32 would read as false), so it uses `i64.eqz`
                // and puts the call in the else arm.
                if cond_on_stack {
                    sink.if_(BlockType::Empty);
                } else {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i64_eqz();
                    sink.if_(BlockType::Empty);
                    sink.else_();
                }
                if let (Some(base), Some(nargs)) = (residual_types, conditional_call_i64_arity(op))
                {
                    for arg in call_args {
                        emit_resolve(&mut sink, value_types, arg.to_opref());
                    }
                    emit_resolve(&mut sink, value_types, func);
                    sink.i32_wrap_i64();
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        None,
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(nargs));
                    // COND_CALL_N ignores the historical dummy word.
                    sink.drop();
                } else if let (Some(tv), Some(nargs)) =
                    (true_void_types, conditional_call_true_void_arity(op))
                {
                    for arg in call_args {
                        emit_resolve(&mut sink, value_types, arg.to_opref());
                    }
                    emit_resolve(&mut sink, value_types, func);
                    sink.i32_wrap_i64();
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        None,
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, tv.true_void_arity(nargs));
                } else if let Some(sig) = conditional_call_typed_sig(op) {
                    let type_idx = types.typed(sig.0.clone(), sig.1);
                    let (params, result_ty) = &sig;
                    emit_typed_residual_call(
                        &mut sink,
                        value_types,
                        call_args,
                        params,
                        func,
                        &site_gcmap,
                        &site_store_homes,
                        op_idx,
                        None,
                        type_idx,
                        frame,
                        true,
                    );
                    if result_ty.is_some() {
                        sink.drop();
                    }
                } else if op.getdescr().is_some() {
                    // Both `wasm-host` and browser `jit_glue.js` (with
                    // `jit_init_module_sigs`) preserve `i32`/`i64`/`f32`/`f64`
                    // and `sret` signatures across `jit_call`.
                    let jit_call = jit_call_idx.expect("COND_CALL needs jit_call");
                    let arg_refs: Vec<OpRef> = call_args.iter().map(|arg| arg.to_opref()).collect();
                    emit_residual_trampoline_call(
                        &mut sink,
                        value_types,
                        jit_call,
                        func,
                        &arg_refs,
                        &site_gcmap,
                        &site_store_homes,
                        op_idx,
                        op,
                        None,
                        frame,
                        true,
                    )?;
                } else {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: COND_CALL has no direct residual signature".into(),
                    ));
                }
                // COND_CALL sits inside the CALL opcode range, so a Ref living
                // across it already owns a home. Only the arm that called can
                // have collected, so the reload belongs on it: after the `if`
                // it would run on the untaken arm too, re-reading slots that
                // nothing moved, once per iteration of a loop whose whole
                // reason for a COND_CALL is that the call is rare.
                if call_can_collect(op) {
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        None,
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                }
                sink.end();
            }
            OpCode::CondCallValueI | OpCode::CondCallValueR => {
                // x86/regalloc.py `consider_cond_call`, COND_CALL_VALUE arm:
                // "Calls the function when args[0] is equal to 0 or NULL.
                // Returns the result from the function call if done, or args[0]
                // if it was not 0/NULL." Upstream forces the result into
                // args[0]'s register and lets the call overwrite it; the result
                // local plays that register's part here.
                //
                // The operand roles are COND_CALL's: predicate, callee, then the
                // call's own arguments. Sharing the generic CALL arm read args[0]
                // as the callee and args[1] as the first argument, and called
                // unconditionally.
                //
                // `do_conditional_call` asserts the callee forces no virtual or
                // virtualizable, so unlike the CALL arm this needs no force
                // bracket.
                let vi = op.pos().get().raw();
                let has_result = !OpRef::raw_is_constant(vi);
                let cond = op.arg(0).to_opref();
                let func = op.arg(1).to_opref();
                let call_args = &op.getarglist()[2..];
                let cond_on_stack = fused_condcall_at == Some(op_idx);
                if cond_on_stack {
                    fused_condcall_at = None;
                }

                if cond_on_stack {
                    // Comparison left a 0/1 i32. CondCallValue calls on zero
                    // and otherwise returns that predicate.
                    sink.i64_extend_i32_u();
                    if has_result {
                        sink.local_tee(value_types.local(vi));
                    }
                    sink.i64_eqz();
                } else {
                    if has_result {
                        emit_resolve(&mut sink, value_types, cond);
                        sink.local_set(value_types.local(vi));
                    }
                    // The predicate is a full word: `i32.wrap_i64` would read a
                    // value whose only set bits are above 32 as NULL and call on a
                    // live one, so the test has to be `i64.eqz`.
                    emit_resolve(&mut sink, value_types, cond);
                    sink.i64_eqz();
                }
                sink.if_(BlockType::Empty);
                if let (Some(base), Some(nargs)) = (residual_types, conditional_call_i64_arity(op))
                {
                    for arg in call_args {
                        emit_resolve(&mut sink, value_types, arg.to_opref());
                    }
                    emit_resolve(&mut sink, value_types, func);
                    sink.i32_wrap_i64();
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        has_result.then_some(vi),
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(nargs));
                    if has_result {
                        sink.local_set(value_types.local(vi));
                    } else {
                        sink.drop();
                    }
                } else if let Some((sig, type_idx)) = conditional_call_typed_sig(op).map(|sig| {
                    let type_idx = types.typed(sig.0.clone(), sig.1);
                    (sig, type_idx)
                }) {
                    let (params, result_ty) = &sig;
                    emit_typed_residual_call(
                        &mut sink,
                        value_types,
                        call_args,
                        params,
                        func,
                        &site_gcmap,
                        &site_store_homes,
                        op_idx,
                        has_result.then_some(vi),
                        type_idx,
                        frame,
                        true,
                    );
                    if has_result {
                        widen_direct_call_result(&mut sink, op, *result_ty);
                        sink.local_set(value_types.local(vi));
                    } else if result_ty.is_some() {
                        sink.drop();
                    }
                } else if op.getdescr().is_some() {
                    let jit_call = jit_call_idx.expect("COND_CALL_VALUE needs jit_call");
                    let arg_refs: Vec<OpRef> = call_args.iter().map(|arg| arg.to_opref()).collect();
                    emit_residual_trampoline_call(
                        &mut sink,
                        value_types,
                        jit_call,
                        func,
                        &arg_refs,
                        &site_gcmap,
                        &site_store_homes,
                        op_idx,
                        op,
                        has_result.then_some(vi),
                        frame,
                        true,
                    )?;
                } else {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: COND_CALL_VALUE has no direct residual signature".into(),
                    ));
                }
                // Only the arm that called can have collected, so the reload
                // sits on it rather than after the `if`.
                if call_can_collect(op) {
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        has_result.then_some(vi),
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                }
                sink.end();
            }

            // x86/assembler.py genop_guard_guard_gc_type:
            // GUARD_GC_TYPE: args[0] = object ref, args[1] = expected
            // type_id. The majit runtime stores the typeid in the GC
            // header word placed immediately before the object payload
            // (`majit_gc::header::GcHeader::tid_and_flags`, lower
            // `TYPE_ID_BITS`). The cranelift backend lowers the same op this way
            // (compiler.rs GuardGcType branch). This is NOT the RPython
            // gcremovetypeptr layout — pyre's GC keeps the typeid in the
            // header, not at `obj[0]`.
            OpCode::GuardGcType => {
                let _ = classptr_to_typeid; // typeid is already an immediate
                if op.num_args() >= 2 {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    // header address = obj - GcHeader::SIZE
                    sink.i64_const(GcHeader::SIZE as i64);
                    sink.i64_sub();
                    sink.i32_wrap_i64();
                    // Load the physical header prefix. On wasm32 its upper
                    // four bytes are ABI padding; TYPE_ID_MASK selects the
                    // 16-bit type-id half of the logical RPython word.
                    sink.i64_load(mem64(0));
                    // Mask lower TYPE_ID_BITS to extract the type id
                    sink.i64_const(TYPE_ID_MASK as i64);
                    sink.i64_and();
                    // Compare against expected_typeid (arg1 — already an
                    // i64 Const operand or a frame slot).
                    emit_resolve(&mut sink, value_types, op.arg(1).to_opref());
                    sink.i64_ne();
                    emit_guard_if_exit(
                        &mut sink,
                        value_types,
                        guard_idx,
                        op,
                        block_exit_depth,
                        guard_dispatch,
                    );
                }
                guard_idx += 1;
            }
            // x86/assembler.py genop_guard_guard_is_object.
            //     assert self.cpu.supports_guard_gc_type
            //     [loc_object, loc_typeid] = locs
            //     if IS_X86_32:
            //         self.mc.MOVZX16(loc_typeid, mem(loc_object, 0))
            //     else:
            //         self.mc.MOV32(loc_typeid, mem(loc_object, 0))
            //     base_type_info, shift_by, sizeof_ti = (
            //         self.cpu.gc_ll_descr
            //             .get_translated_info_for_typeinfo())
            //     infobits_offset, IS_OBJECT_FLAG = (
            //         self.cpu.gc_ll_descr
            //             .get_translated_info_for_guard_is_object())
            //     loc_infobits = addr_add(imm(base_type_info),
            //                             loc_typeid,
            //                             scale=shift_by,
            //                             offset=infobits_offset)
            //     self.mc.TEST8(loc_infobits, imm(IS_OBJECT_FLAG))
            //     self.guard_success_cc = rx86.Conditions['NZ']
            //     self.implement_guard(guard_token)
            OpCode::GuardIsObject => {
                // assembler.py:1925 assert self.cpu.supports_guard_gc_type
                assert!(
                    guard_gc_type_info.supports_guard_gc_type,
                    "x86/assembler.py:1925: assert self.cpu.\
                     supports_guard_gc_type (GcAllocator has not \
                     installed a TYPE_INFO layout)"
                );
                // assembler.py MOV32 loc_typeid, mem(loc_object, 0).
                // majit's GC header sits at obj - GcHeader::SIZE; the
                // typeid occupies the lower TYPE_ID_BITS of that word.
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                sink.i64_const(GcHeader::SIZE as i64);
                sink.i64_sub();
                sink.i32_wrap_i64();
                sink.i64_load(mem64(0));
                sink.i64_const(TYPE_ID_MASK as i64);
                sink.i64_and();
                // Stack: [..., loc_typeid]

                // assembler.py:1938-1939 addr_add(imm(base_type_info),
                //     loc_typeid, scale=shift_by, offset=infobits_offset)
                if guard_gc_type_info.shift_by > 0 {
                    sink.i64_const(guard_gc_type_info.shift_by as i64);
                    sink.i64_shl();
                }
                sink.i64_const(guard_gc_type_info.base_type_info as i64);
                sink.i64_add();
                sink.i32_wrap_i64();
                // Stack: [..., loc_type_info(i32 addr)]

                // assembler.py:1940 TEST8 [loc_infobits], IS_OBJECT_FLAG. The
                // `offset=infobits_offset` of the address computation above is
                // a constant, so it rides in the load's own MemArg.
                sink.i32_load8_u(memarg(guard_gc_type_info.infobits_offset as u64, 0));
                sink.i32_const(guard_gc_type_info.is_object_flag as i32);
                sink.i32_and();
                // assembler.py:1942 guard_success_cc = Conditions['NZ']:
                // guard passes when byte & flag != 0; fail when == 0.
                sink.i32_eqz();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            // x86/assembler.py genop_guard_guard_subclass.
            //     assert self.cpu.supports_guard_gc_type
            //     [loc_object, loc_check_against_class, loc_tmp] = locs
            //     offset = self.cpu.vtable_offset
            //     offset2 = self.cpu.subclassrange_min_offset
            //     if offset is not None:
            //         self.mc.MOV_rm(loc_tmp, (loc_object, offset))
            //         self.mc.MOV_rm(loc_tmp, (loc_tmp, offset2))
            //     else:
            //         self.mc.MOV32(loc_tmp, mem(loc_object, 0))
            //         base_type_info, shift_by, sizeof_ti = (
            //             gc_ll_descr.get_translated_info_for_typeinfo())
            //         self.mc.MOV(loc_tmp, addr_add(
            //             imm(base_type_info), loc_tmp,
            //             scale=shift_by,
            //             offset=sizeof_ti + offset2))
            //     vtable_ptr = loc_check_against_class.getint()
            //     vtable_ptr = rffi.cast(rclass.CLASSTYPE, vtable_ptr)
            //     check_min = vtable_ptr.subclassrange_min
            //     check_max = vtable_ptr.subclassrange_max
            //     self.mc.SUB_ri(loc_tmp, check_min)
            //     self.mc.CMP_ri(loc_tmp, check_max - check_min)
            //     self.guard_success_cc = Conditions['B']
            //     self.implement_guard(guard_token)
            OpCode::GuardSubclass => {
                // assembler.py:1946 assert self.cpu.supports_guard_gc_type
                assert!(
                    guard_gc_type_info.supports_guard_gc_type,
                    "x86/assembler.py:1946: assert self.cpu.\
                     supports_guard_gc_type (GcAllocator has not \
                     installed a TYPE_INFO / rclass.CLASSTYPE layout)"
                );

                // assembler.py:1971 vtable_ptr = loc_check_against_class
                //   .getint(): the bounds are resolved at codegen time,
                //   so arg1 must be an immediate class pointer.
                let class_arg = op.arg(1).to_opref();
                // history.py — inline-Const carries its class pointer directly.
                let loc_check_against_class = class_arg.const_int_value().unwrap_or_else(|| {
                    panic!(
                        "x86/assembler.py:1971 vtable_ptr = \
                             loc_check_against_class.getint(): \
                             GUARD_SUBCLASS requires arg1 to be a \
                             ConstInt immediate class pointer"
                    )
                });
                // assembler.py:1973-1974: vtable_ptr.subclassrange_{min,max}
                let (check_min, check_max) = guard_gc_type_info
                    .subclass_ranges
                    .get(&loc_check_against_class)
                    .copied()
                    .unwrap_or((0, 0));

                // assembler.py:1950-1951 offset / offset2.
                let offset2 = guard_gc_type_info.subclassrange_min_offset;
                if let Some(vtable_off) = vtable_offset {
                    // assembler.py:1953-1956
                    //     MOV_rm(loc_tmp, (loc_object, offset))
                    //     MOV_rm(loc_tmp, (loc_tmp, offset2))
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i32_wrap_i64();
                    sink.i64_load(mem64(vtable_off as u64));
                    sink.i32_wrap_i64();
                    // subclassrange_min is an 8-byte i64 on every target
                    // (pyobject.rs `PyType::subclassrange_min: AtomicI64`); read
                    // the full field width, not the wasm32 4-byte `usize`, or the
                    // guard truncates/sign-extends the object's min.
                    emit_sized_int_load(
                        &mut sink,
                        offset2 as u64,
                        std::mem::size_of::<i64>(),
                        true,
                    );
                } else {
                    // assembler.py:1957-1969 gcremovetypeptr path.
                    //     MOV32 loc_tmp, mem(loc_object, 0)
                    //     base_type_info, shift_by, sizeof_ti = ...
                    //     MOV loc_tmp, [base_type_info
                    //         + (loc_tmp << shift_by)
                    //         + sizeof_ti + offset2]
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i64_const(GcHeader::SIZE as i64);
                    sink.i64_sub();
                    sink.i32_wrap_i64();
                    sink.i64_load(mem64(0));
                    sink.i64_const(TYPE_ID_MASK as i64);
                    sink.i64_and();
                    if guard_gc_type_info.shift_by > 0 {
                        sink.i64_const(guard_gc_type_info.shift_by as i64);
                        sink.i64_shl();
                    }
                    sink.i64_const(guard_gc_type_info.base_type_info as i64);
                    sink.i64_add();
                    sink.i64_const((guard_gc_type_info.sizeof_ti + offset2) as i64);
                    sink.i64_add();
                    sink.i32_wrap_i64();
                    // 8-byte i64 subclassrange_min (see the vtable path above).
                    emit_sized_int_load(&mut sink, 0, std::mem::size_of::<i64>(), true);
                }
                // Stack: [..., loc_tmp (i64)]

                // assembler.py:1976-1978 unsigned comparison:
                //     (loc_tmp - check_min) <u (check_max - check_min)
                sink.i64_const(check_min);
                sink.i64_sub();
                sink.i64_const(check_max - check_min);
                // assembler.py:1979 guard_success_cc = Conditions['B']:
                // guard passes when sub <u limit; fail when sub >=u limit.
                sink.i64_ge_u();
                emit_guard_if_exit(
                    &mut sink,
                    value_types,
                    guard_idx,
                    op,
                    block_exit_depth,
                    guard_dispatch,
                );
                guard_idx += 1;
            }
            // `reached_loop_header` mints this op only to donate its
            // `rd_resume_position` to the guards `jump_to_existing_trace` and
            // `inline_short_preamble` stamp; both `optimize_GUARD_FUTURE_CONDITION`
            // arms then consume it into `patchguardop` and emit nothing, which is
            // why nothing under `rpython/jit/backend` lowers it. Reaching a
            // backend means the optimizer did not consume it, and there is
            // nothing correct to lower it to: it is nullary, so there is no
            // condition to test, and an exit publishing neither `frame[0]` nor
            // the fail args leaves the resume reading whatever the frame last
            // held.
            OpCode::GuardFutureCondition => {
                return Err(BackendError::Unsupported(
                    "wasm backend: GuardFutureCondition is unsupported (the optimizer \
                     consumes it into patchguardop and no backend lowers it); \
                     declining the trace"
                        .to_string(),
                ));
            }

            // ── Quasi-immutable / record / assert ──
            OpCode::QuasiimmutField
            | OpCode::RecordExactClass
            | OpCode::RecordExactValueI
            | OpCode::RecordExactValueR
            | OpCode::RecordKnownResult
            | OpCode::AssertNotNone => {
                // Metadata-only ops, no codegen needed. `RecordKnownResult`
                // is an optimizer hint with no backend arm upstream at all —
                // `optimize_RECORD_KNOWN_RESULT` consumes it and simplify
                // drops it — so one that still reaches here owes no code.
            }

            OpCode::Newstr | OpCode::Newunicode => {
                let vi = op.pos().get().raw();
                let Some(base) = residual_types else {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: Newstr/Newunicode needs a residual alloc helper".into(),
                    ));
                };
                let descr = op.getdescr().ok_or_else(|| {
                    BackendError::Unsupported(
                        "wasm codegen: Newstr/Newunicode is missing its ArrayDescr".into(),
                    )
                })?;
                let ad = descr.as_array_descr().ok_or_else(|| {
                    BackendError::Unsupported(
                        "wasm codegen: Newstr/Newunicode descr is not an ArrayDescr".into(),
                    )
                })?;
                let len_offset = ad.len_descr().map_or(0i64, |ld| ld.offset() as i64);
                sink.i64_const(ad.type_id() as i64);
                sink.i64_const(ad.base_size() as i64);
                sink.i64_const(ad.item_size() as i64);
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                sink.i64_const(len_offset);
                sink.i32_const(alloc.new_array_fn_ptr as i32);
                emit_store_site_homes(
                    &mut sink,
                    value_types,
                    site_store_homes
                        .get(op_idx)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]),
                    (!OpRef::raw_is_constant(vi)).then_some(vi),
                    frame,
                );
                emit_push_site(&mut sink, &site_gcmap, op_idx);
                sink.call_indirect(0, base.i64_arity(5));
                if !OpRef::raw_is_constant(vi) {
                    sink.local_set(value_types.local(vi));
                } else {
                    sink.drop();
                }
                emit_memory_error_check(
                    &mut sink,
                    value_types,
                    op.pos().get(),
                    residual_types,
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                    ca.attached.propagate_exception_descr,
                );
                // rewrite.py `clear_varsize_gc_fields` FLAG_STR / FLAG_UNICODE:
                // `emit_setfield(result, 0, descr=hash_descr)`. Both layouts
                // keep `hash` at offset 0 (`rewrite.rs clear_varsize_gc_fields`).
                if !OpRef::raw_is_constant(vi) {
                    sink.local_get(value_types.local(vi));
                    sink.i32_wrap_i64();
                    sink.i32_const(0);
                    sink.i32_store(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                }
                let skip = (!OpRef::raw_is_constant(vi)).then_some(vi);
                emit_reload_frame_if_necessary(
                    &mut sink,
                    residual_types,
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                );
                emit_reload_refs_from_homes(
                    &mut sink,
                    value_types,
                    site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                    skip,
                    frame,
                    &site_gcmap,
                    op_idx,
                );
            }
            // ── Misc ops ──
            OpCode::NurseryPtrIncrement => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    emit_resolve(&mut sink, value_types, op.arg(1).to_opref());
                    sink.i64_add();
                    sink.local_set(value_types.local(vi));
                }
            }
            // rewrite.py `CALL_MALLOC_NURSERY(ConstInt(size))`: size is the
            // already-rounded header+payload total. Fast path is malloc_cond
            // (bump, write the physical header word, return free+HDR). Slow
            // path is `wasm_jit_alloc(0, payload)`. When the following
            // `gen_initialize_tid` store is the next op, the fast path writes
            // the tid in the same physical header store (flags and padding
            // stay zero) and the tid store runs only on this slow arm.
            OpCode::CallMallocNursery => {
                let vi = op.pos().get().raw();
                let size_const = const_operand_value(op.arg(0).to_opref());
                let bump_size = size_const.and_then(|size| u32::try_from(size).ok());
                let payload =
                    bump_size.map(|size| i64::from(size.saturating_sub(GcHeader::SIZE as u32)));
                let Some(base) = residual_types else {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: CallMallocNursery needs a residual alloc helper".into(),
                    ));
                };
                let inlined = matches!((nursery, bump_size, payload), (Some(_), Some(_), Some(_)));
                if let (Some(na), Some(bump_size), Some(payload)) = (nursery, bump_size, payload) {
                    let header_tid = if !OpRef::raw_is_constant(vi) {
                        ops.get(op_idx + 1)
                            .and_then(|next| nursery_header_tid_store(next, op.pos().get()))
                    } else {
                        None
                    };
                    let header_word = header_tid.as_ref().map(|s| s.tid).unwrap_or(0);
                    if header_tid.is_some() {
                        skip_nursery_tid_store_at = Some(op_idx + 1);
                    }
                    sink.i32_const(na.free_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.local_tee(alloc_scratch_local);
                    sink.i32_const(bump_size as i32);
                    sink.i32_add();
                    sink.local_tee(alloc_size_local);
                    sink.i32_const(na.top_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.i32_gt_u();
                    sink.if_(BlockType::Result(ValType::I64));
                    sink.i64_const(0);
                    sink.i64_const(payload);
                    sink.i32_const(alloc.new_fn_ptr as i32);
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(2));
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                    if let Some(tid_store) = header_tid {
                        sink.local_tee(value_types.local(vi));
                        sink.i64_eqz();
                        sink.if_(BlockType::Empty);
                        sink.else_();
                        emit_resolve(&mut sink, value_types, op.pos().get());
                        sink.i32_wrap_i64();
                        sink.i32_const(tid_store.offset as i32);
                        sink.i32_add();
                        sink.i64_const(tid_store.tid);
                        emit_sized_int_store(&mut sink, 0, tid_store.width);
                        sink.end();
                        sink.local_get(value_types.local(vi));
                    }
                    sink.else_();
                    sink.i32_const(na.free_addr as i32);
                    sink.local_get(alloc_size_local);
                    sink.i32_store(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    // Physical header word. Tid is the low half when the
                    // following tid store was folded in; otherwise zero.
                    // Payload stays dirty (`malloc_zero_filled = False`).
                    sink.local_get(alloc_scratch_local);
                    sink.i64_const(header_word);
                    sink.i64_store(MemArg {
                        offset: 0,
                        align: 3,
                        memory_index: 0,
                    });
                    sink.local_get(alloc_scratch_local);
                    sink.i32_const(GcHeader::SIZE as i32);
                    sink.i32_add();
                    sink.i64_extend_i32_u();
                    sink.end();
                } else {
                    sink.i64_const(0);
                    if let Some(payload) = payload {
                        sink.i64_const(payload);
                    } else {
                        emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                        sink.i64_const(GcHeader::SIZE as i64);
                        sink.i64_sub();
                    }
                    sink.i32_const(alloc.new_fn_ptr as i32);
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(2));
                }
                if !OpRef::raw_is_constant(vi) {
                    sink.local_set(value_types.local(vi));
                } else {
                    sink.drop();
                }
                emit_memory_error_check(
                    &mut sink,
                    value_types,
                    op.pos().get(),
                    residual_types,
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                    ca.attached.propagate_exception_descr,
                );
                if !inlined {
                    let skip = (!OpRef::raw_is_constant(vi)).then_some(vi);
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        skip,
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                }
                // `wasm_jit_alloc` can return old-gen when the nursery cannot
                // hold the request.
            }
            OpCode::CallMallocNurseryHeaderless => {
                let vi = op.pos().get().raw();
                let size_const = const_operand_value(op.arg(0).to_opref());
                let bump_size = size_const.and_then(aligned_varsize_frame_bump);
                let Some(base) = residual_types else {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: CallMallocNurseryHeaderless needs a residual alloc helper"
                            .into(),
                    ));
                };
                if alloc.headerless_fn_ptr == 0 {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: CallMallocNurseryHeaderless has no headerless helper".into(),
                    ));
                }
                let inlined = matches!((nursery, bump_size), (Some(_), Some(_)));
                if let (Some(na), Some(bump_size)) = (nursery, bump_size) {
                    sink.i32_const(na.free_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.local_tee(alloc_scratch_local);
                    sink.i32_const(bump_size as i32);
                    sink.i32_add();
                    sink.local_tee(alloc_size_local);
                    sink.i32_const(na.top_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.i32_gt_u();
                    sink.if_(BlockType::Result(ValType::I64));
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i32_const(alloc.headerless_fn_ptr as i32);
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(1));
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                    sink.else_();
                    sink.i32_const(na.free_addr as i32);
                    sink.local_get(alloc_size_local);
                    sink.i32_store(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.local_get(alloc_scratch_local);
                    sink.i64_extend_i32_u();
                    sink.end();
                } else {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i32_const(alloc.headerless_fn_ptr as i32);
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(1));
                }
                if !OpRef::raw_is_constant(vi) {
                    sink.local_set(value_types.local(vi));
                } else {
                    sink.drop();
                }
                emit_memory_error_check(
                    &mut sink,
                    value_types,
                    op.pos().get(),
                    residual_types,
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                    ca.attached.propagate_exception_descr,
                );
                if !inlined {
                    let skip = (!OpRef::raw_is_constant(vi)).then_some(vi);
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        skip,
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                }
            }
            // Wasm does not install a headerless allocator.
            OpCode::CallMallocNurseryVarsizeHeaderless => {
                return Err(BackendError::Unsupported(format!(
                    "wasm codegen: unhandled opcode {:?}",
                    op.opcode
                )));
            }
            OpCode::CallMallocNurseryVarsize => {
                // x86 `malloc_cond_varsize`: bump `nursery_free` by the
                // 8-aligned `length * itemsize + basesize + header` when the
                // length is young-sized, write tid, and return the payload.
                // Oversize / a full nursery falls through to the arity-5
                // array helper (which may return old-gen).
                let vi = op.pos().get().raw();
                let Some(base) = residual_types else {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: CallMallocNurseryVarsize needs a residual alloc helper"
                            .into(),
                    ));
                };
                let descr = op.getdescr().ok_or_else(|| {
                    BackendError::Unsupported(
                        "wasm codegen: CallMallocNurseryVarsize is missing its ArrayDescr".into(),
                    )
                })?;
                let ad = descr.as_array_descr().ok_or_else(|| {
                    BackendError::Unsupported(
                        "wasm codegen: CallMallocNurseryVarsize descr is not an ArrayDescr".into(),
                    )
                })?;
                let len_offset = ad.len_descr().map_or(0i64, |ld| ld.offset() as i64);
                let type_id = ad.type_id() as i64;
                let base_size = ad.base_size() as i64;
                let itemsize = op.arg(1).to_opref();
                let length = op.arg(2).to_opref();
                let header = GcHeader::SIZE as i64;
                let word = std::mem::size_of::<usize>() as i64;
                let inlined = nursery.is_some();
                if let Some(na) = nursery {
                    let max_length = na.large_threshold.saturating_sub(2 * word as usize) as i64;
                    emit_resolve(&mut sink, value_types, length);
                    sink.i64_const(max_length);
                    sink.i64_gt_u();
                    sink.if_(BlockType::Result(ValType::I64));
                    emit_alloc_array_helper(
                        &mut sink,
                        value_types,
                        type_id,
                        base_size,
                        itemsize,
                        length,
                        len_offset,
                        alloc.new_array_fn_ptr,
                        base,
                        &site_gcmap,
                        &site_store_homes,
                        op_idx,
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                    sink.else_();
                    sink.i32_const(na.free_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.local_tee(alloc_scratch_local);
                    emit_resolve(&mut sink, value_types, length);
                    emit_resolve(&mut sink, value_types, itemsize);
                    sink.i64_mul();
                    sink.i64_const(base_size + header + 7);
                    sink.i64_add();
                    sink.i64_const(!7i64);
                    sink.i64_and();
                    sink.i32_wrap_i64();
                    sink.i32_add();
                    sink.local_tee(alloc_size_local);
                    sink.i32_const(na.top_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.i32_gt_u();
                    sink.if_(BlockType::Result(ValType::I64));
                    emit_alloc_array_helper(
                        &mut sink,
                        value_types,
                        type_id,
                        base_size,
                        itemsize,
                        length,
                        len_offset,
                        alloc.new_array_fn_ptr,
                        base,
                        &site_gcmap,
                        &site_store_homes,
                        op_idx,
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                    sink.else_();
                    sink.i32_const(na.free_addr as i32);
                    sink.local_get(alloc_size_local);
                    sink.i32_store(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    // Fast path writes tid (`malloc_cond_varsize`); rewrite
                    // does not emit `gen_initialize_tid` after a varsize bump.
                    sink.local_get(alloc_scratch_local);
                    sink.i64_const(type_id);
                    sink.i64_store(MemArg {
                        offset: 0,
                        align: 3,
                        memory_index: 0,
                    });
                    sink.local_get(alloc_scratch_local);
                    sink.i32_const(GcHeader::SIZE as i32);
                    sink.i32_add();
                    sink.i64_extend_i32_u();
                    sink.end();
                    sink.end();
                } else {
                    emit_alloc_array_helper(
                        &mut sink,
                        value_types,
                        type_id,
                        base_size,
                        itemsize,
                        length,
                        len_offset,
                        alloc.new_array_fn_ptr,
                        base,
                        &site_gcmap,
                        &site_store_homes,
                        op_idx,
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                }
                if !OpRef::raw_is_constant(vi) {
                    sink.local_set(value_types.local(vi));
                } else {
                    sink.drop();
                }
                emit_memory_error_check(
                    &mut sink,
                    value_types,
                    op.pos().get(),
                    residual_types,
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                    ca.attached.propagate_exception_descr,
                );
                if !inlined {
                    let skip = (!OpRef::raw_is_constant(vi)).then_some(vi);
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        skip,
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                }
            }
            OpCode::CallMallocNurseryVarsizeFrame => {
                let vi = op.pos().get().raw();
                let size_const = const_operand_value(op.arg(0).to_opref());
                let bump_size = size_const.and_then(aligned_varsize_frame_bump);
                let payload =
                    bump_size.map(|size| i64::from(size.saturating_sub(GcHeader::SIZE as u32)));
                let Some(base) = residual_types else {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: CallMallocNurseryVarsizeFrame needs a residual alloc helper"
                            .into(),
                    ));
                };
                let inlined = nursery.is_some();
                if let (Some(na), Some(bump_size), Some(payload)) = (nursery, bump_size, payload) {
                    sink.i32_const(na.free_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.local_tee(alloc_scratch_local);
                    sink.i32_const(bump_size as i32);
                    sink.i32_add();
                    sink.local_tee(alloc_size_local);
                    sink.i32_const(na.top_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.i32_gt_u();
                    sink.if_(BlockType::Result(ValType::I64));
                    sink.i64_const(0);
                    sink.i64_const(payload);
                    sink.i32_const(alloc.new_fn_ptr as i32);
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(2));
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                    sink.else_();
                    sink.i32_const(na.free_addr as i32);
                    sink.local_get(alloc_size_local);
                    sink.i32_store(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    // Header word only: `CallMallocNurseryVarsizeFrame`
                    // `mov QWORD [rcx], 0`. Payload stays dirty.
                    sink.local_get(alloc_scratch_local);
                    sink.i64_const(0);
                    sink.i64_store(MemArg {
                        offset: 0,
                        align: 3,
                        memory_index: 0,
                    });
                    sink.local_get(alloc_scratch_local);
                    sink.i32_const(GcHeader::SIZE as i32);
                    sink.i32_add();
                    sink.i64_extend_i32_u();
                    sink.end();
                } else if let Some(na) = nursery {
                    // `jfi_frame_size` is not a rewrite-time constant.
                    // `malloc_cond_varsize_frame` bumps that runtime total;
                    // a total at or above `large_threshold` takes the helper
                    // (`can_use_nursery_malloc`'s exclusive bound).
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i64_const(7);
                    sink.i64_add();
                    sink.i64_const(!7i64);
                    sink.i64_and();
                    sink.i64_const(na.large_threshold as i64);
                    sink.i64_ge_u();
                    sink.if_(BlockType::Result(ValType::I64));
                    sink.i64_const(0);
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i64_const(7);
                    sink.i64_add();
                    sink.i64_const(!7i64);
                    sink.i64_and();
                    sink.i64_const(GcHeader::SIZE as i64);
                    sink.i64_sub();
                    sink.i32_const(alloc.new_fn_ptr as i32);
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(2));
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                    sink.else_();
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i64_const(7);
                    sink.i64_add();
                    sink.i64_const(!7i64);
                    sink.i64_and();
                    sink.i32_wrap_i64();
                    sink.local_set(alloc_size_local);
                    sink.i32_const(na.free_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.local_tee(alloc_scratch_local);
                    sink.local_get(alloc_size_local);
                    sink.i32_add();
                    sink.i32_const(na.top_addr as i32);
                    sink.i32_load(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.i32_gt_u();
                    sink.if_(BlockType::Result(ValType::I64));
                    sink.i64_const(0);
                    sink.local_get(alloc_size_local);
                    sink.i64_extend_i32_u();
                    sink.i64_const(GcHeader::SIZE as i64);
                    sink.i64_sub();
                    sink.i32_const(alloc.new_fn_ptr as i32);
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(2));
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                    sink.else_();
                    sink.i32_const(na.free_addr as i32);
                    sink.local_get(alloc_scratch_local);
                    sink.local_get(alloc_size_local);
                    sink.i32_add();
                    sink.i32_store(MemArg {
                        offset: 0,
                        align: 2,
                        memory_index: 0,
                    });
                    sink.local_get(alloc_scratch_local);
                    sink.i64_const(0);
                    sink.i64_store(MemArg {
                        offset: 0,
                        align: 3,
                        memory_index: 0,
                    });
                    sink.local_get(alloc_scratch_local);
                    sink.i32_const(GcHeader::SIZE as i32);
                    sink.i32_add();
                    sink.i64_extend_i32_u();
                    sink.end();
                    sink.end();
                } else {
                    sink.i64_const(0);
                    if let Some(payload) = payload {
                        sink.i64_const(payload);
                    } else {
                        emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                        sink.i64_const(GcHeader::SIZE as i64);
                        sink.i64_sub();
                    }
                    sink.i32_const(alloc.new_fn_ptr as i32);
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        (!OpRef::raw_is_constant(vi)).then_some(vi),
                        frame,
                    );
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(2));
                }
                if !OpRef::raw_is_constant(vi) {
                    sink.local_set(value_types.local(vi));
                } else {
                    sink.drop();
                }
                emit_memory_error_check(
                    &mut sink,
                    value_types,
                    op.pos().get(),
                    residual_types,
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                    ca.attached.propagate_exception_descr,
                );
                if !inlined {
                    let skip = (!OpRef::raw_is_constant(vi)).then_some(vi);
                    emit_reload_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.jf_top_addr,
                    );
                    emit_reload_refs_from_homes(
                        &mut sink,
                        value_types,
                        site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                        skip,
                        frame,
                        &site_gcmap,
                        op_idx,
                    );
                }
                // `wasm_jit_alloc` can return old-gen when the nursery cannot
                // hold the frame.
            }
            // `GcRewriterImpl::_gen_call_malloc_gc` emits this after a residual
            // malloc. Address zero is valid linear memory, so omitting the
            // check would turn OOM into silent heap corruption.
            OpCode::CheckMemoryError => {
                emit_memory_error_check(
                    &mut sink,
                    value_types,
                    op.arg(0).to_opref(),
                    residual_types,
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                    ca.attached.propagate_exception_descr,
                );
            }
            OpCode::ZeroArray => {
                if op.num_args() < 5 {
                    return Err(BackendError::Unsupported(
                        "wasm codegen: ZeroArray expects \
                         [base, start, size, scale_start, scale_size]"
                            .into(),
                    ));
                }
                let descr = op.getdescr().ok_or_else(|| {
                    BackendError::Unsupported(
                        "wasm codegen: ZeroArray is missing its ArrayDescr".into(),
                    )
                })?;
                let ad = descr.as_array_descr().ok_or_else(|| {
                    BackendError::Unsupported(
                        "wasm codegen: ZeroArray descr is not an ArrayDescr".into(),
                    )
                })?;
                let scale_start = const_operand_value(op.arg(3).to_opref()).ok_or_else(|| {
                    BackendError::Unsupported(
                        "wasm codegen: ZeroArray scale_start is not constant".into(),
                    )
                })?;
                let scale_size = const_operand_value(op.arg(4).to_opref()).ok_or_else(|| {
                    BackendError::Unsupported(
                        "wasm codegen: ZeroArray scale_size is not constant".into(),
                    )
                })?;
                let scale_start = u64::try_from(scale_start).map_err(|_| {
                    BackendError::Unsupported(
                        "wasm codegen: ZeroArray has a negative start scale".into(),
                    )
                })?;
                let scale_size = u64::try_from(scale_size).map_err(|_| {
                    BackendError::Unsupported(
                        "wasm codegen: ZeroArray has a negative size scale".into(),
                    )
                })?;

                // x86/regalloc.py `consider_zero_array`: a constant length of
                // at most `16 * 8` bytes is stores, the rest is `memset()`.
                // `memory.fill` is that call here: the engine leaves the
                // guest for it whatever the length is.
                let constbytes = const_operand_value(op.arg(2).to_opref())
                    .and_then(|length| u64::try_from(length).ok())
                    .and_then(|length| length.checked_mul(scale_size))
                    .filter(|bytes| *bytes <= 16 * 8);
                if let Some(nbytes) = constbytes {
                    // x86/assembler.py `genop_discard_zero_array`.
                    let mut i = 0;
                    while i < nbytes {
                        let offset = emit_scaled_index_addr(
                            &mut sink,
                            value_types,
                            op.arg(0).to_opref(),
                            op.arg(1).to_opref(),
                            scale_start,
                            ad.base_size() as u64 + i,
                        );
                        sink.i64_const(0);
                        i += match nbytes - i {
                            8.. => {
                                sink.i64_store(mem64(offset));
                                8
                            }
                            4.. => {
                                sink.i64_store32(mem32(offset));
                                4
                            }
                            2.. => {
                                sink.i64_store16(memarg(offset, 1));
                                2
                            }
                            _ => {
                                sink.i64_store8(memarg(offset, 0));
                                1
                            }
                        };
                    }
                } else {
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i32_wrap_i64();
                    emit_resolve(&mut sink, value_types, op.arg(1).to_opref());
                    sink.i32_wrap_i64();
                    emit_scale_index(&mut sink, scale_start);
                    sink.i32_add();
                    sink.i32_const(ad.base_size() as i32);
                    sink.i32_add();
                    sink.i32_const(0);
                    emit_resolve(&mut sink, value_types, op.arg(2).to_opref());
                    sink.i32_wrap_i64();
                    emit_scale_index(&mut sink, scale_size);
                    sink.memory_fill(0);
                }
            }
            OpCode::LoadFromGcTable => {
                // `assembler.py` `genop_load_from_gc_table`: the arg is a
                // `ConstInt(index)` into the per-loop `GcTable`
                // (`remove_ref_constants`, rewrite.py `remove_constptr`)
                // whose base is baked absolute. The table is a plain guest heap
                // allocation, so `base + index*WORD` is an ordinary linear-memory
                // address; the collector forwards the slot in place, so the load
                // reads the reference at its current address.
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let index = resolve_const_bits(op.arg(0).to_opref());
                    let base = gc_table_bases.get(&vi).copied().unwrap_or(gc_table_base);
                    emit_gc_table_load(&mut sink, base, index);
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::ThreadlocalrefGet => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let Some(base) = residual_types.filter(|_| alloc.threadlocal_fn_ptr != 0)
                    else {
                        return Err(BackendError::Unsupported(
                            "wasm backend: ThreadlocalrefGet needs a residual TLS helper".into(),
                        ));
                    };
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i32_const(alloc.threadlocal_fn_ptr as i32);
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(1));
                    sink.local_set(value_types.local(vi));
                }
            }
            // resoperation.py `LoadEffectiveAddress`:
            // base + (index << shift) + base_offset. Keep the calculation in
            // the IR's i64 address carrier; memory ops wrap only when loading.
            OpCode::LoadEffectiveAddress => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve(&mut sink, value_types, op.arg(1).to_opref());
                    emit_resolve(&mut sink, value_types, op.arg(3).to_opref());
                    sink.i64_shl();
                    emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                    sink.i64_add();
                    emit_resolve(&mut sink, value_types, op.arg(2).to_opref());
                    sink.i64_add();
                    sink.local_set(value_types.local(vi));
                }
            }

            // ── CALL_ASSEMBLER ──
            // Lower the call into an in-module `call_indirect` into its compiled
            // callee loop instead of a
            // host round-trip. A fresh callee frame is allocated as a real
            // GC-managed nursery `JitFrame` (push_jf-rooted on the jitframe
            // shadow stack; traced by its OWN per-frame gcmap covering
            // its input + home Ref slots), the descriptor inputs are written to its
            // input slots, the loop runs on it (recursing through this same arm
            // for deeper levels), then the result Ref is read back from output
            // slot 0. `compile_loop` and `compile_bridge` validate the descriptor
            // and target metadata before enabling this arm. The callee
            // `call_indirect` runs a full compiled loop, which allocates and
            // collects; each live callee frame is
            // self-described by its gcmap so a collection forwards its Refs (no
            // shared-arena single-stride walker). This bridge's own wasm-local
            // Refs still hold pre-call (from-space) addresses on return, so
            // reload them from the (forwarded) homes after the call.
            opcode if opcode.is_call_assembler() && ca.emit_ca => {
                let vi = op.pos().get().raw();
                // The site's own result, not `pos().raw()`. A void CA is
                // `VoidOp(_count)`; that count collides with a value-box
                // `_index` and must not skip a live Ref home.
                let skip = result_value_raw(op);
                emit_store_site_homes(
                    &mut sink,
                    value_types,
                    site_store_homes
                        .get(op_idx)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]),
                    skip,
                    frame,
                );
                emit_force_bracket_before_call(
                    &mut sink,
                    value_types,
                    ops,
                    op_idx,
                    guard_idx,
                    guard_dispatch,
                );
                let descr = op
                    .getdescr()
                    .expect("CALL_ASSEMBLER op must carry a descriptor");
                let op_token = call_assembler_token_key(&descr)
                    .expect("CALL_ASSEMBLER op must carry a callee token");
                let tgt = ca
                    .targets
                    .get(&op_token)
                    .expect("CA op target must be registered");
                let dispatch_entry = tgt.dispatch_entry as i32;
                sink.i32_const(dispatch_entry);
                sink.i32_load(mem32(crate::failguard::WASM_CA_DISPATCH_TARGET_PTR_OFS));
                sink.local_tee(ca_target_local);
                sink.i32_eqz();
                sink.if_(BlockType::Empty);
                sink.unreachable();
                sink.end();

                // A terminally-declined target cannot be restarted from the
                // CALL_ASSEMBLER reds: these are loop-header live-ins, not a
                // function-entry PyFrame or necessarily the function's call
                // arguments.  Continue through the orthodox CA frame path
                // below instead.  It marshals every live-in into a callee
                // JitFrame and its non-finish path blackhole-resumes the
                // callee correctly.  This is temporarily more expensive in
                // the bounded caller-invalidation window; deopting the outer
                // trace at the Python CALL needs resume metadata that a
                // CALL_ASSEMBLER op does not currently carry.

                // The rewriter's `CallMallocNurseryVarsizeFrame` allocated the
                // frame and `GcStore`d each input at `_ll_initial_locs`.
                // Arg 0 is that object base. A virtualizable, when present,
                // is arg 1 and was also stored into its frame slot.
                if op.num_args() == 0 {
                    return Err(BackendError::Unsupported(
                        "wasm backend: CALL_ASSEMBLER is missing its frame argument".into(),
                    ));
                }
                emit_resolve(&mut sink, value_types, op.arg(0).to_opref());
                sink.i32_wrap_i64();
                sink.local_tee(ca_cfp_local);
                emit_memory_error_if_i32_zero(
                    &mut sink,
                    residual_types,
                    ca.ca_reload_fn_ptr,
                    ca.jf_top_addr,
                    ca.attached.propagate_exception_descr,
                );
                // Recycled nursery bytes. A leftover non-null `jf_gcmap`
                // would make `jitframe_trace_gcmap` walk a garbage length,
                // so the caller stores 0. `rewrite.py` `gen_malloc_frame`
                // zeros only the named header GC fields (`jf_savedata`,
                // `jf_force_descr`, `jf_descr`, `jf_guard_exc`,
                // `jf_forward`), not `jf_gcmap` and not `jf_frame` items.
                // x86 `_call_assembler_emit_call` does not clear callee
                // homes. IncrementalMiniMark `malloc_zero_filled` is
                // False, so the nursery payload stays dirty. Precise
                // `emit_push_site` maps name only homes `stored_before`
                // the site (`site_live_homes`); `jitframe_trace` walks
                // `jf_gcmap` only. Unwritten reserved homes are therefore
                // never traced.
                sink.local_get(ca_cfp_local);
                sink.i64_const(0);
                emit_word_store(&mut sink, majit_backend::jitframe::JF_GCMAP_OFS as u64);
                emit_push_site(&mut sink, &site_gcmap, op_idx);
                emit_ca_push_frame(
                    &mut sink,
                    ca.inline.as_ref(),
                    residual_types,
                    ca.ca_push_fn_ptr,
                    jit_call_idx,
                    ca_cfp_local,
                    alloc_scratch_local,
                )?;
                sink.local_get(ca_cfp_local);
                sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
                sink.i32_add();
                sink.local_set(ca_cfp_local);
                // dispatch key = 0: run the loop from its entry (preamble), not a
                // LABEL resume — this is a fresh call. The offset is loaded
                // from the dispatch entry because redirect can move it.
                sink.local_get(ca_cfp_local);
                sink.local_get(ca_target_local);
                sink.i32_load(mem32(crate::failguard::WASM_CA_TARGET_DISPATCH_KEY_OFS_OFS));
                sink.i32_add();
                sink.i64_const(0);
                sink.i64_store(mem64(0));
                // Run the callee loop on F'; discard the returned frame_ptr.
                sink.local_get(ca_cfp_local);
                // The immutable target snapshot was loaded before allocating
                // F', so this function is exactly the one whose geometry and
                // gcmap initialized that frame.
                sink.local_get(ca_target_local);
                sink.i32_load(mem32(crate::failguard::WASM_CA_TARGET_FUNC_HANDLE_OFS));
                sink.local_tee(ca_fi_local);
                sink.i32_eqz();
                sink.if_(BlockType::Empty);
                sink.unreachable();
                sink.end();
                sink.local_get(ca_fi_local);
                emit_push_site(&mut sink, &site_gcmap, op_idx);
                sink.call_indirect(0, types.loop_entry());
                sink.drop();
                // The recursive call may minor-collect and move this nursery
                // callee frame. Deeper levels have already popped, so the
                // jitframe shadow-stack top is this level's frame; reload its
                // ITEMS base before reading F'[0] or F'[1].
                if let (Some(_base), Some(inline)) = (residual_types, ca.inline) {
                    emit_ca_reload_top(&mut sink, inline.jf_top_addr);
                    sink.i64_extend_i32_u();
                } else if let Some(base) = residual_types {
                    sink.i32_const(ca.ca_reload_fn_ptr as i32);
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(0));
                } else {
                    let jit_call =
                        jit_call_idx.expect("CA arm needs jit_call for the frame trampolines");
                    emit_call_area_addr(&mut sink);
                    sink.i64_const(ca.ca_reload_fn_ptr);
                    sink.i64_store(mem64(STATIC_CALL_FUNC_OFS));
                    emit_call_area_addr(&mut sink);
                    sink.i64_const(0);
                    sink.i64_store(mem64(STATIC_CALL_NARGS_OFS));
                    emit_store_call_result_facts(&mut sink, 8);
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    emit_jit_call(&mut sink, jit_call);
                    emit_call_area_addr(&mut sink);
                    sink.i64_load(mem64(STATIC_CALL_RESULT_OFS));
                }
                sink.i32_wrap_i64();
                sink.local_set(ca_cfp_local);
                // `jf_descr` is the callee's exit descr cell. A clean finish
                // writes the one `done_with_this_frame` cell for this result
                // kind (`_call_assembler_check_descr`). The result is already
                // in F'[1]. Any other cell is a guard deopt or a raising
                // finish; `wasm_ca_resume_deopt` blackhole-resumes it.
                let finish_ptr = ca
                    .attached
                    .done_with_this_frame_descr_ptr_for_type(op.opcode.result_type());
                sink.local_get(ca_cfp_local);
                sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
                sink.i32_sub();
                sink.i32_load(memarg(majit_backend::jitframe::JF_DESCR_OFS as u64, 2));
                // `0` is the unattached answer (`AttachedDescrPtrs`). It must
                // not compare equal to an unset `jf_descr`.
                if finish_ptr == 0 {
                    sink.drop();
                    sink.i32_const(0);
                } else {
                    sink.i32_const(finish_ptr as i32);
                    sink.i32_eq();
                }
                sink.if_(BlockType::Result(ValType::I64));
                // clean finish: result Ref = F'[1] (output slot 0).
                sink.local_get(ca_cfp_local);
                sink.i64_load(mem64(FRAME_SLOT_BASE));
                sink.else_();
                // deopt: wasm_ca_resume_deopt(frame_ptr: i64, compiled_ptr: i64).
                sink.local_get(ca_cfp_local);
                sink.i64_extend_i32_u();
                sink.local_get(ca_target_local);
                sink.i64_load32_u(memarg(crate::failguard::WASM_CA_TARGET_COMPILED_PTR_OFS, 2));
                sink.i32_const(ca.deopt_helper_slot as i32);
                // call_indirect(table_index, type_index): the shared table is 0.
                emit_push_site(&mut sink, &site_gcmap, op_idx);
                sink.call_indirect(0, types.i64_arity(2));
                sink.end();
                // The recursive call or deopt helper may have collected and
                // moved this invocation's own frame. Reload it before the pop
                // trampoline and post-call home loads address local 0. As above,
                // the trampoline-only configuration retains its earlier stale-
                // local-0 limitation because its scratch writes cannot reload it
                // safely.
                if let (Some(_base), Some(inline)) = (residual_types, ca.inline) {
                    emit_ca_reload_caller(&mut sink, inline.jf_top_addr);
                    sink.local_set(0);
                    emit_frame_write_barrier(&mut sink);
                } else if let Some(base) = residual_types {
                    sink.i32_const(ca.ca_reload_caller_fn_ptr as i32);
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(0));
                    sink.i32_wrap_i64();
                    sink.local_set(0);
                    sink.sync_gcmap_frame();
                    emit_frame_write_barrier(&mut sink);
                }
                // The frame ABI carries every scalar result as i64 bits. Ref
                // and Int use those bits directly; Float crosses the local
                // boundary with a reinterpret; Void discards the placeholder
                // produced by the common clean/deopt expression.
                match op.opcode.result_type() {
                    Type::Float if !OpRef::raw_is_constant(vi) => {
                        sink.f64_reinterpret_i64();
                        sink.local_set(value_types.local(vi));
                    }
                    Type::Int | Type::Ref if !OpRef::raw_is_constant(vi) => {
                        sink.local_set(value_types.local(vi));
                    }
                    Type::Void | Type::Int | Type::Ref | Type::Float => {
                        sink.drop();
                    }
                }
                // Pop the callee frame off the jitframe shadow stack (strict
                // LIFO).  `assembler.py` `_call_footer_shadowstack` is
                // `SUB [rootstacktop], 2*WORD`; the helper pops only when
                // the inline shadow-stack cells are not published.
                if let Some(inline) = ca.inline {
                    emit_ca_pop_footer(&mut sink, inline, alloc_scratch_local, dispatch_entry);
                } else if let Some(base) = residual_types {
                    sink.local_get(ca_cfp_local);
                    sink.i64_extend_i32_u();
                    sink.i32_const(ca.ca_pop_fn_ptr as i32);
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(1));
                    sink.drop(); // returns 0; ignored
                } else {
                    let jit_call =
                        jit_call_idx.expect("CA arm needs jit_call for the frame trampolines");
                    emit_call_area_addr(&mut sink);
                    sink.i64_const(ca.ca_pop_fn_ptr);
                    sink.i64_store(mem64(STATIC_CALL_FUNC_OFS));
                    emit_call_area_addr(&mut sink);
                    sink.i64_const(1);
                    sink.i64_store(mem64(STATIC_CALL_NARGS_OFS));
                    emit_call_area_addr(&mut sink);
                    sink.local_get(ca_cfp_local);
                    sink.i64_extend_i32_u();
                    sink.i64_store(mem64(STATIC_CALL_ARGS_OFS));
                    emit_store_call_result_facts(&mut sink, 8);
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    emit_jit_call(&mut sink, jit_call);
                }
                // The callee recursion minor-collected; this bridge's other live
                // Ref locals are now stale. Reload them from the forwarded homes.
                // Skip the site's own result: its local holds the just-read
                // callee output and its home is first written at the next
                // collecting site. A void CA has no result; `pos().raw()` is
                // `_count` and must not skip a colliding live Ref.
                let skip = result_value_raw(op);
                // Simple `_call_footer_shadowstack` does not collect, and
                // local 0 already holds the caller from the post-call reload.
                // The helper path can collect; that is a property of the
                // callee snapshot, not of this module's ops.
                if ca.inline.is_none() {
                    emit_reload_ca_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.inline,
                    );
                } else {
                    sink.i32_const(dispatch_entry);
                    sink.i32_load(mem32(crate::failguard::WASM_CA_DISPATCH_HAS_GNF2_OFS));
                    sink.if_(BlockType::Empty);
                    emit_reload_ca_frame_if_necessary(
                        &mut sink,
                        residual_types,
                        ca.ca_reload_fn_ptr,
                        ca.inline,
                    );
                    sink.end();
                }
                emit_reload_refs_from_homes(
                    &mut sink,
                    value_types,
                    site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                    skip,
                    frame,
                    &site_gcmap,
                    op_idx,
                );
            }

            // ── CALL operations (via trampoline) ──
            OpCode::CallI
            | OpCode::CallR
            | OpCode::CallN
            | OpCode::CallF
            | OpCode::CallPureI
            | OpCode::CallPureR
            | OpCode::CallPureN
            | OpCode::CallMayForceI
            | OpCode::CallMayForceR
            | OpCode::CallMayForceN
            | OpCode::CallAssemblerI
            | OpCode::CallAssemblerR
            | OpCode::CallAssemblerN
            | OpCode::CallReleaseGilI
            | OpCode::CallReleaseGilN
            | OpCode::CallLoopinvariantI
            | OpCode::CallLoopinvariantR
            | OpCode::CallLoopinvariantN
            | OpCode::CallLoopinvariantF
            | OpCode::CallPureF
            | OpCode::CallMayForceF
            | OpCode::CallAssemblerF
            | OpCode::CallReleaseGilF => {
                // llgraph `runner.py` `_do_math_sqrt` / x86 `genop_math_sqrt`:
                // OS_MATH_SQRT is `f64.sqrt`, not a residual call.
                // SAFETY: op's descr is not set or cleared while this view lives.
                if (unsafe { op.with_call_descr(|cd| cd.get_extra_info().oopspecindex) })
                    == Some(majit_ir::OopSpecIndex::MathSqrt)
                {
                    let vi = op.pos().get().raw();
                    if !OpRef::raw_is_constant(vi) {
                        emit_resolve_f64(&mut sink, value_types, op.arg(1).to_opref());
                        sink.f64_sqrt();
                        sink.local_set(value_types.local(vi));
                    }
                    continue;
                }
                // `[savebox, funcbox] + argboxes` for CALL_RELEASE_GIL: its
                // `save_err` owns an errno save/restore around the raw call
                // even though there is no GIL to release on wasm.
                let save_err = if residual_func_ofs(op.opcode) == 1 {
                    let Some(save_err) = const_operand_value(op.arg(0).to_opref()) else {
                        return Err(BackendError::Unsupported(
                            "wasm backend: CALL_RELEASE_GIL save_err is not a constant".into(),
                        ));
                    };
                    save_err
                } else {
                    0
                };
                let errno_helpers = if save_err == 0 {
                    None
                } else {
                    let Some(base) = residual_types.filter(|_| {
                        alloc.write_real_errno_fn_ptr != 0 && alloc.read_real_errno_fn_ptr != 0
                    }) else {
                        return Err(BackendError::Unsupported(
                            "wasm backend: CALL_RELEASE_GIL save_err needs the errno helpers"
                                .into(),
                        ));
                    };
                    Some(base)
                };
                let vi = op.pos().get().raw();
                let can_collect = call_can_collect(op);
                // The site's own result. Void `CallMayForceN` / `CallReleaseGilN`
                // have none: `pos().raw()` is opencoder `_count` and collides
                // with a value-box `_index` (`value_id_space_skips_void_count`).
                let skip = result_value_raw(op);
                // CallMayForce* / CallReleaseGil* / CALL_ASSEMBLER: one store
                // before `emit_force_arm`. Nothing between the force arm and
                // the call redefines a live Ref local (`emit_resolve` reads;
                // errno helpers and `emit_force_arm` write force slots).
                let force_publishes = call_publishes_force_descr(op.opcode);
                if force_publishes {
                    emit_store_site_homes(
                        &mut sink,
                        value_types,
                        site_store_homes
                            .get(op_idx)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                        skip,
                        frame,
                    );
                }
                emit_force_bracket_before_call(
                    &mut sink,
                    value_types,
                    ops,
                    op_idx,
                    guard_idx,
                    guard_dispatch,
                );

                // pyjitpl.py `direct_call_release_gil` records CALL_RELEASE_GIL_*
                // as `[savebox, funcbox] + argboxes[1:]`, so its callee is arg 1
                // and its own arguments start at 2. Every other CALL keeps the
                // callee at arg 0.
                let func_ofs = usize::from(matches!(
                    op.opcode,
                    OpCode::CallReleaseGilI | OpCode::CallReleaseGilF | OpCode::CallReleaseGilN
                ));
                let func_ptr_ref = op.arg(func_ofs).to_opref();

                // llsupport/callbuilder.py `emit_call_release_gil`:
                // write_real_errno(); emit_raw_call(); read_real_errno(),
                // with the read ahead of any frame reload in each arm below.
                if let Some(base) = errno_helpers {
                    emit_errno_helper_call(
                        &mut sink,
                        base,
                        save_err,
                        alloc.write_real_errno_fn_ptr,
                    );
                }
                let read_real_errno = |sink: &mut PeepSink<'_, '_>| {
                    if let Some(base) = errno_helpers {
                        emit_errno_helper_call(sink, base, save_err, alloc.read_real_errno_fn_ptr);
                    }
                };

                // Direct in-module residual call: skip the `jit_call` host hop and
                // `call_indirect` the callee's table slot with a static
                // `(i64×n)->i64` type. The residual ABI is uniformly i64 for
                // Int/Ref args+result, so args/result move on the wasm stack with
                // no marshalling and no call-area traffic. A direct target may
                // collect or force, so reload local 0 and its live Ref homes on
                // return. Falls back below when ineligible.
                if let (Some(base), Some(nargs)) = (residual_types, residual_call_i64_arity(op)) {
                    let call_args = &op.getarglist()[func_ofs + 1..];
                    for arg in call_args {
                        emit_resolve(&mut sink, value_types, arg.to_opref());
                    }
                    // func_ptr (arg 0) is the table slot — wrap to i32 index.
                    emit_resolve(&mut sink, value_types, func_ptr_ref);
                    sink.i32_wrap_i64();
                    // call_indirect(table_index, type_index): table 0, type for arity n.
                    if !force_publishes {
                        emit_store_site_homes(
                            &mut sink,
                            value_types,
                            site_store_homes
                                .get(op_idx)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]),
                            skip,
                            frame,
                        );
                    }
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(nargs));
                    if !OpRef::raw_is_constant(vi) {
                        sink.local_set(value_types.local(vi));
                    } else {
                        sink.drop(); // value-producing call whose result is unused
                    }
                    read_real_errno(&mut sink);
                    if can_collect {
                        emit_reload_frame_if_necessary(
                            &mut sink,
                            residual_types,
                            ca.ca_reload_fn_ptr,
                            ca.jf_top_addr,
                        );
                        emit_reload_refs_from_homes(
                            &mut sink,
                            value_types,
                            site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                            (!OpRef::raw_is_constant(vi)).then_some(vi),
                            frame,
                            &site_gcmap,
                            op_idx,
                        );
                    }
                    // A Ref result is first homed at the next collecting site
                    // (`emit_store_site_homes`), not here.
                } else if let (Some(base), Some(nargs)) =
                    (residual_types, residual_call_void_word_arity(op))
                {
                    // Direct in-module word-ABI void residual call: the callee
                    // really is `(i64×n)->i64` (descr result_size == 8), so use
                    // the i64 family and drop the dummy result.
                    let call_args = &op.getarglist()[func_ofs + 1..];
                    for arg in call_args {
                        emit_resolve(&mut sink, value_types, arg.to_opref());
                    }
                    emit_resolve(&mut sink, value_types, func_ptr_ref);
                    sink.i32_wrap_i64();
                    if !force_publishes {
                        emit_store_site_homes(
                            &mut sink,
                            value_types,
                            site_store_homes
                                .get(op_idx)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]),
                            None,
                            frame,
                        );
                    }
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, base.i64_arity(nargs));
                    sink.drop();
                    read_real_errno(&mut sink);
                    if can_collect {
                        emit_reload_frame_if_necessary(
                            &mut sink,
                            residual_types,
                            ca.ca_reload_fn_ptr,
                            ca.jf_top_addr,
                        );
                        emit_reload_refs_from_homes(
                            &mut sink,
                            value_types,
                            site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                            None,
                            frame,
                            &site_gcmap,
                            op_idx,
                        );
                    }
                } else if let Some(sig) = residual_call_typed_sig(op) {
                    let type_idx = types.typed(sig.0.clone(), sig.1);
                    // Direct in-module typed residual call. The `call_indirect`
                    // type is the descr FUNC (`'i'`/`'r'` → i64, `'f'` → f64,
                    // `'S'` → f32).
                    let (params, result_ty) = &sig;
                    let call_args = &op.getarglist()[func_ofs + 1..];
                    debug_assert_eq!(call_args.len(), params.len());
                    emit_typed_residual_call(
                        &mut sink,
                        value_types,
                        call_args,
                        params,
                        func_ptr_ref,
                        &site_gcmap,
                        &site_store_homes,
                        op_idx,
                        skip,
                        type_idx,
                        frame,
                        !force_publishes,
                    );
                    let is_void_op = matches!(
                        op.opcode,
                        OpCode::CallN
                            | OpCode::CallPureN
                            | OpCode::CallMayForceN
                            | OpCode::CallAssemblerN
                            | OpCode::CallReleaseGilN
                            | OpCode::CallLoopinvariantN
                    );
                    // A void callee leaves nothing on the stack, so there is
                    // neither a local to home it in nor a value to drop.
                    let homed = if result_ty.is_none() {
                        None
                    } else if is_void_op {
                        sink.drop();
                        None
                    } else if !OpRef::raw_is_constant(vi) {
                        widen_direct_call_result(&mut sink, op, *result_ty);
                        sink.local_set(value_types.local(vi));
                        Some(vi)
                    } else {
                        sink.drop();
                        None
                    };
                    read_real_errno(&mut sink);
                    if can_collect {
                        emit_reload_frame_if_necessary(
                            &mut sink,
                            residual_types,
                            ca.ca_reload_fn_ptr,
                            ca.jf_top_addr,
                        );
                        emit_reload_refs_from_homes(
                            &mut sink,
                            value_types,
                            site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                            homed,
                            frame,
                            &site_gcmap,
                            op_idx,
                        );
                    }
                } else if let (Some(tv), Some(nargs)) =
                    (true_void_types, residual_call_void_true_arity(op))
                {
                    // Direct in-module true-void residual call: the callee is
                    // `(i64×n)->()` (descr result_size == 0), so the call has no
                    // result to drop.
                    let call_args = &op.getarglist()[func_ofs + 1..];
                    for arg in call_args {
                        emit_resolve(&mut sink, value_types, arg.to_opref());
                    }
                    emit_resolve(&mut sink, value_types, func_ptr_ref);
                    sink.i32_wrap_i64();
                    if !force_publishes {
                        emit_store_site_homes(
                            &mut sink,
                            value_types,
                            site_store_homes
                                .get(op_idx)
                                .map(Vec::as_slice)
                                .unwrap_or(&[]),
                            None,
                            frame,
                        );
                    }
                    emit_push_site(&mut sink, &site_gcmap, op_idx);
                    sink.call_indirect(0, tv.true_void_arity(nargs));
                    read_real_errno(&mut sink);
                    if can_collect {
                        emit_reload_frame_if_necessary(
                            &mut sink,
                            residual_types,
                            ca.ca_reload_fn_ptr,
                            ca.jf_top_addr,
                        );
                        emit_reload_refs_from_homes(
                            &mut sink,
                            value_types,
                            site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                            None,
                            frame,
                            &site_gcmap,
                            op_idx,
                        );
                    }
                } else {
                    let jit_call = jit_call_idx.expect("CALL op present but jit_call not imported");
                    let call_args = &op.getarglist()[func_ofs + 1..];
                    let arg_refs: Vec<OpRef> = call_args.iter().map(|arg| arg.to_opref()).collect();
                    let is_void = matches!(
                        op.opcode,
                        OpCode::CallN
                            | OpCode::CallPureN
                            | OpCode::CallMayForceN
                            | OpCode::CallAssemblerN
                            | OpCode::CallReleaseGilN
                            | OpCode::CallLoopinvariantN
                    );
                    let home = (!OpRef::raw_is_constant(vi) && !is_void).then_some(vi);
                    emit_residual_trampoline_call(
                        &mut sink,
                        value_types,
                        jit_call,
                        func_ptr_ref,
                        &arg_refs,
                        &site_gcmap,
                        &site_store_homes,
                        op_idx,
                        op,
                        home,
                        frame,
                        !force_publishes,
                    )?;
                    // Mirror the direct path: a trampoline residual call may force and collect.
                    read_real_errno(&mut sink);
                    if can_collect {
                        emit_reload_frame_if_necessary(
                            &mut sink,
                            residual_types,
                            ca.ca_reload_fn_ptr,
                            ca.jf_top_addr,
                        );
                        emit_reload_refs_from_homes(
                            &mut sink,
                            value_types,
                            site_homes.get(op_idx).map(Vec::as_slice).unwrap_or(&[]),
                            (!is_void && !OpRef::raw_is_constant(vi)).then_some(vi),
                            frame,
                            &site_gcmap,
                            op_idx,
                        );
                    }
                }
            }

            // ── Allocation (via trampoline — treated as CALL) ──
            // rewrite_ops_for_gc lowers every New / NewWithVtable /
            // NewArray / NewArrayClear before this match. Production
            // compile_loop / compile_bridge always run that rewrite.
            OpCode::New | OpCode::NewWithVtable | OpCode::NewArray | OpCode::NewArrayClear => {
                panic!(
                    "wasm codegen: {:?} must have been lowered by rewrite_ops_for_gc",
                    op.opcode
                );
            }
            // ── Misc ──
            OpCode::ForceToken => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    // `FORCE_TOKEN/0/r` — "nowadays, returns the jitframe".
                    // The token is what the SETFIELD_GC that follows parks in
                    // the virtualizable's `vable_token`, and what
                    // `Backend::force` is handed to rebuild a deadframe from,
                    // so it has to NAME this frame. A zero here reads as "no
                    // JIT frame is holding this virtualizable", which makes
                    // `force_virtualizable_if_necessary` skip the force and
                    // leaves an `f_locals` read to answer out of whatever the
                    // frame's own array last received.
                    //
                    // Answer the `JitFrame` BASE, not the items base local 0
                    // holds: the result of this op is Ref-typed, so it takes a
                    // Ref home slot, and both `build_home_gcmap` and
                    // `build_callee_gcmap` mark those slots for the collector.
                    // An items base is an interior pointer; traced as an object
                    // it reads its type id out of the frame's `jf_forward` word.
                    // The object base is a real GCREF, so a CA callee frame that
                    // moves out of the nursery under the very call this token
                    // brackets is forwarded here like any other reference.
                    sink.local_get(0);
                    sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
                    sink.i32_sub();
                    sink.i64_extend_i32_u();
                    sink.local_set(value_types.local(vi));
                }
            }

            // Float operations
            OpCode::FloatAdd | OpCode::FloatSub | OpCode::FloatMul | OpCode::FloatTrueDiv => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve_f64(&mut sink, value_types, op.arg(0).to_opref());
                    emit_resolve_f64(&mut sink, value_types, op.arg(1).to_opref());
                    match op.opcode {
                        OpCode::FloatAdd => {
                            sink.f64_add();
                        }
                        OpCode::FloatSub => {
                            sink.f64_sub();
                        }
                        OpCode::FloatMul => {
                            sink.f64_mul();
                        }
                        OpCode::FloatTrueDiv => {
                            sink.f64_div();
                        }
                        _ => unreachable!(),
                    }
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::FloatNeg => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve_f64(&mut sink, value_types, op.arg(0).to_opref());
                    sink.f64_neg();
                    sink.local_set(value_types.local(vi));
                }
            }
            OpCode::FloatAbs => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    emit_resolve_f64(&mut sink, value_types, op.arg(0).to_opref());
                    sink.f64_abs();
                    sink.local_set(value_types.local(vi));
                }
            }

            // Debug / metadata / no-op
            OpCode::DebugMergePoint
            | OpCode::JitDebug
            | OpCode::IncrementDebugCounter
            | OpCode::EnterPortalFrame
            | OpCode::LeavePortalFrame
            | OpCode::ForceSpill
            | OpCode::Keepalive => {
                // `JitDebug` realizes its effect in the recorded trace, not in
                // emitted code: `consider_jit_debug` is `pass`.
            }

            _ => {
                // An opcode with no codegen arm declines the whole trace and
                // lets the metainterp fall back to the interpreter (correct,
                // unaccelerated). That covers a void opcode too: its `pos` is
                // `OpRef::NONE`, whose raw is `u32::MAX`, and
                // `raw_is_constant` rejects the sentinel range. So the only op
                // that reaches here and emits nothing is one the optimizer
                // folded into the constant namespace, which by then is pure and
                // has no side effect left to drop.
                //
                // An opcode that must emit nothing belongs in one of the no-op
                // arms above, where the reason it owes no code is written down;
                // a side-effecting op put there is dropped in silence, which is
                // what `CondCallN` was.
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    return Err(BackendError::Unsupported(format!(
                        "wasm codegen: unhandled opcode {:?}",
                        op.opcode
                    )));
                }
            }
        }
    }

    if in_loop_body {
        sink.end(); // end loop
    }
    if resume_dispatch {
        sink.end(); // end R $resume
    }
    // A well-formed trace exits through a guard or Finish. Preserve the old
    // malformed/natural-fallthrough behavior without reaching bridge dispatch
    // with a stale frame fail index.
    sink.local_get(0);
    sink.return_();
    sink.end(); // end A $hot_exit

    // Frame-entry bridge dispatch for exits that branch out of the hot exit
    // block. Parameter-entry bridges tail-call from their own guard arm: that
    // arm knows the fixed failure arity and therefore the fixed wasm type.
    // The shared epilogue remains only for the established frame-entry form.
    if has_frame_guards {
        // The guard arm left its bridge's table slot in the local, 0 when no
        // bridge is attached (`emit_guard_exit`).
        sink.local_get(bridge_slot_local);
        sink.if_(BlockType::Empty);
        // `patch_jump_for_descr`: jump to the attached bridge without writing
        // `jf_descr` / `jf_gcmap` / `jf_guard_exc`.
        sink.local_get(0); // frame_ptr argument to the bridge
        sink.local_get(bridge_slot_local); // table slot
        sink.return_call_indirect(0, types.loop_entry()); // tail call (i32) -> i32
        sink.end();
        // `_build_failure_recovery`: write descr, gcmap, and (when the
        // identity low bit is set) `must_save_exception`, then return to
        // the host. `bridge_slot_local` is 0 here and holds the pair address.
        if let Some(ident_local) = exit_ident_local {
            emit_recovery_header_from_identity(&mut sink, ident_local, bridge_slot_local);
        }
    }

    sink.local_get(0);
    sink.end(); // end function
    sink.flush();
    drop(sink);

    Ok(func)
}

// ── Helpers ──

/// A peeled loop — real work (the unrolled first iteration = preamble) precedes
/// the loop-header LABEL — whether it carries one LABEL or several. `loop` is
/// emitted at the last LABEL before the owner's JUMP (the peeled body token),
/// so `build_function` wraps the trace in the resume-at-LABEL entry `br_table`
/// (keyed on the frame dispatch-key slot, key = label ordinal + 1) and a
/// loop-closing bridge re-enters at any of the loop's labels up to and
/// including the header, in-module (`resumable_label_count`). A JUMP that
/// names an earlier LABEL re-enters that label through `jump_resume_ordinal`.
/// `build_function` keys its wrapper on this predicate; `compile_loop` records
/// it on `CompiledWasmLoop` as `has_preamble`. `compile_bridge` accepts a
/// loop-closing bridge only when its JUMP's descr identifies one of the source
/// loop's OWN labels (`label_descrs`) with matching arity and a resume-safe
/// live set.
pub fn is_resumable_peeled(ops: &[Op]) -> bool {
    let Some(loop_label) = find_loop_label_index(ops) else {
        return false;
    };
    ops[..loop_label]
        .iter()
        .any(|op| op.opcode != OpCode::Label)
}

/// How many of a peeled loop's LABELs the entry `br_table` can re-enter at:
/// those at or before the loop header. Each resume point costs a
/// (past_loader, loader) block pair opened before the wasm `loop`, so a pair
/// belonging to a label INSIDE the loop body would have to close inside the
/// loop — which structured control flow forbids. Such a label stays an in-body
/// marker: it emits nothing and is not published as a target.
pub fn resumable_label_count(ops: &[Op]) -> usize {
    let Some(loop_label) = find_loop_label_index(ops) else {
        return 0;
    };
    ops[..=loop_label]
        .iter()
        .filter(|op| op.opcode == OpCode::Label)
        .count()
}

/// Number of entry-dispatch keys an armed trace module can observe. Ordinary
/// traces have only the fresh-entry bucket; a resumable peeled loop has key 0
/// plus one bucket for each `br_table` resume arm.
pub fn entry_dispatch_key_count(ops: &[Op]) -> usize {
    if is_resumable_peeled(ops) {
        resumable_label_count(ops) + 1
    } else {
        1
    }
}

/// `counter += 1; if counter == threshold { trip(pending_slot) }`, at the entry
/// of an out-of-line bridge whose merge into its owner is waiting on this
/// count. Equality rather than `>=` so the callback fires exactly once.
///
/// The source guard's cell is left alone. `assembler.py`
/// `patch_jump_for_descr` rewrites the guard's jump in place and never
/// leaves it without a target; zeroing the cell here would make the next
/// failure leave the guest while the old bridge is still the valid
/// continuation. The host installs the merged owner after this compiled
/// run returns (`execute_assembler`), and until that publish the cell keeps
/// dispatching to the bridge.
///
/// Operand-stack-neutral, and it reads no frame slot.
fn emit_inline_trip_probe(sink: &mut PeepSink<'_, '_>, probe: InlineTripProbe, type_idx: u32) {
    sink.i32_const(probe.counter_addr as i32);
    sink.i32_const(probe.counter_addr as i32);
    sink.i64_load(mem64(0));
    sink.i64_const(1);
    sink.i64_add();
    sink.i64_store(mem64(0));
    sink.i32_const(probe.counter_addr as i32);
    sink.i64_load(mem64(0));
    sink.i64_const(probe.threshold as i64);
    sink.i64_eq();
    sink.if_(BlockType::Empty);
    // Install from here. The probe runs in the bridge module; the parent
    // stays on the stack and is not re-entered. The parent's next back-edge
    // reads the resume cell and tail-calls the replacement.
    sink.i64_const(probe.pending_slot);
    sink.i32_const(probe.trip_fn_ptr as i32);
    sink.call_indirect(0, type_idx);
    sink.drop(); // returns 0; ignored
    sink.end();
}

/// Increment one module's guest-memory entry counter. `key_local` holds the
/// i32 value consumed by the entry `br_table`; out-of-range values retain that
/// table's normal default-to-fresh-entry behaviour but do not index beyond the
/// fixed counter array.
fn emit_trace_entry_census(
    sink: &mut PeepSink<'_, '_>,
    census: crate::TraceEntryCensusStorage,
    scratch_local: u32,
    key_local: Option<u32>,
) {
    if let Some(key_local) = key_local {
        sink.local_get(key_local);
        sink.i32_const(census.key_count as i32);
        sink.i32_lt_u();
        sink.if_(BlockType::Empty);
        sink.i32_const(census.base as i32);
        sink.local_get(key_local);
        sink.i32_const(std::mem::size_of::<u64>() as i32);
        sink.i32_mul();
        sink.i32_add();
        sink.local_set(scratch_local);
        sink.local_get(scratch_local);
        sink.local_get(scratch_local);
        sink.i64_load(mem64(0));
        sink.i64_const(1);
        sink.i64_add();
        sink.i64_store(mem64(0));
        sink.end();
    } else {
        sink.i32_const(census.base as i32);
        sink.local_set(scratch_local);
        sink.local_get(scratch_local);
        sink.local_get(scratch_local);
        sink.i64_load(mem64(0));
        sink.i64_const(1);
        sink.i64_add();
        sink.i64_store(mem64(0));
    }
}

/// The single-label subset of `is_resumable_peeled`: exactly one LABEL.
/// No longer consulted by the bridge accept-condition (which resolves the
/// JUMP's target label by descr identity uniformly); kept as a shape
/// predicate for tests.
pub fn is_single_label_peeled(ops: &[Op]) -> bool {
    let label_count = ops.iter().filter(|op| op.opcode == OpCode::Label).count();
    is_resumable_peeled(ops) && label_count == 1
}

/// Argument count of each `LABEL`, in ordinal order (the same ordinals
/// `compile_loop` stamps via `set_label_block_id`). `compile_bridge` declines
/// a loop-closing bridge whose JUMP arity differs from its target label's
/// count, since the resume loader reads exactly that many positional frame
/// slots.
pub fn label_arg_counts(ops: &[Op]) -> Vec<usize> {
    ops.iter()
        .filter(|op| op.opcode == OpCode::Label)
        .map(|op| op.num_args())
        .collect()
}

pub fn has_label_param_entry(
    inputargs: &[InputArgRc],
    ops: &[Op],
    bridge_entry_arity: Option<usize>,
) -> bool {
    if bridge_entry_arity.is_some() || !is_resumable_peeled(ops) {
        return false;
    }
    let resumable = resumable_label_count(ops);
    let labels_fit = label_arg_counts(ops)
        .into_iter()
        .take(resumable)
        .all(|arity| arity <= crate::MAX_LABEL_PARAM_ARITY);
    // 24 is a cap, not the type width. An owner freezes
    // `max(inputargs, resumable LABEL arities)` on first compile.
    // `build_label_param_shim` zero-pads parameters whose spill slots would
    // reach this frame's dispatch key, so a compact frame smaller than that
    // arity still publishes (`jfi_frame_size` does not follow the type width).
    labels_fit && inputargs.len() <= crate::MAX_LABEL_PARAM_ARITY
}

/// Width this owner would publish on a first compile: `max(inputargs.len(),
/// every resumable LABEL's arg count)`. `0` when [`has_label_param_entry`]
/// is false.
pub fn label_param_arity_of(inputargs: &[InputArgRc], ops: &[Op]) -> usize {
    let resumable = resumable_label_count(ops);
    label_arg_counts(ops)
        .into_iter()
        .take(resumable)
        .max()
        .unwrap_or(0)
        .max(inputargs.len())
}

/// Frozen width when `frozen` is `Some`; otherwise the first-compile width
/// (or `0` when the shape is ineligible). A re-emit must pass the stored
/// value so the `trace_wide` type cannot change.
pub fn resolved_label_param_arity(
    inputargs: &[InputArgRc],
    ops: &[Op],
    bridge_entry_arity: Option<usize>,
    frozen: Option<usize>,
) -> usize {
    if let Some(frozen) = frozen {
        return frozen;
    }
    if has_label_param_entry(inputargs, ops, bridge_entry_arity) {
        label_param_arity_of(inputargs, ops)
    } else {
        0
    }
}

/// For each wide parameter, whether every entry that reads it reads a Ref:
/// input `k` of the entry path and argument `k` of each resumable LABEL.
///
/// A Ref store into a frame slot has pointer width and leaves the high half of
/// the slot alone, so the shim has to load such a slot at pointer width too. A
/// slot that one entry reads as a Ref and another as an Int is loaded whole,
/// and the reader that wants a Ref drops the high half itself.
fn label_param_ref_slots(inputargs: &[InputArgRc], ops: &[Op], arity: usize) -> Vec<bool> {
    let mut slots: Vec<Option<bool>> = vec![None; arity];
    let mut read = |k: usize, is_ref: bool| {
        if let Some(slot) = slots.get_mut(k) {
            *slot = Some(slot.unwrap_or(true) && is_ref);
        }
    };
    for (k, ia) in inputargs.iter().enumerate() {
        read(k, ia.tp.get() == Type::Ref);
    }
    for label in ops
        .iter()
        .filter(|op| op.opcode == OpCode::Label)
        .take(resumable_label_count(ops))
    {
        for (k, arg) in label.getarglist().iter().enumerate() {
            read(k, arg.to_opref().ty() == Some(Type::Ref));
        }
    }
    slots.into_iter().map(|slot| slot == Some(true)).collect()
}

/// Per-label `(resume_safe, requires_own_frame)` metadata in ordinal order.
/// Missing pre-LABEL live-ins are safe when the source prefix contains the
/// capture plan (`extend` keeps those offsets). Such a plan is tied to the
/// physical frame on which the owning loop populated it; a sibling
/// specialization may share the same geometry but not those values, so bridge
/// chaining must then stay on the owner.
pub fn label_resume_info(
    inputargs: &[InputArgRc],
    ops: &[Op],
    frame: FrameGeometry,
) -> Vec<(bool, bool)> {
    let resume = LabelResumeData::collect(inputargs, ops);
    let storage_supported = resume.supported_by(frame);
    resume
        .per_label
        .iter()
        .enumerate()
        .map(|(j, missing)| {
            (
                !resume.uncapturable[j] && (missing.is_empty() || storage_supported),
                !missing.is_empty(),
            )
        })
        .collect()
}

fn find_jump_target_label_index(ops: &[Op], jump: &Op) -> Option<usize> {
    let target = jump.getdescr()?;
    ops.iter().position(|op| {
        op.opcode == OpCode::Label
            && op
                .getdescr()
                .is_some_and(|descr| std::sync::Arc::ptr_eq(&descr, &target))
    })
}

pub(crate) fn find_loop_label_index(ops: &[Op]) -> Option<usize> {
    // The FIRST JUMP, not the last: a merged stream appends each inlined region
    // after the owner's ops, so the owner's terminal JUMP — the one that
    // defines the loop — precedes every region's. Reading the last JUMP would
    // let a region closing at an earlier LABEL move the `loop` onto that label.
    match ops.iter().find(|op| op.opcode == OpCode::Jump) {
        // x86/assembler.py:2463 `if target_token in
        // self.target_tokens_currently_compiling` — the TOKEN decides. A JUMP
        // that names a token this compilation does not define is upstream's
        // `else` arm at :2467 (`JMP(imm(target))`, an absolute jump into
        // another trace), even when this trace defines labels of its own.
        // That is exactly a `jump_to_preamble` retrace: compile.py:381 keeps
        // the retrace's own label_op in the middle while unroll.py:238-242
        // retargets the JUMP at the ORIGINAL loop's start descr. Answering
        // with the trailing label here would turn that JUMP into a back-edge
        // to a label it does not name.
        Some(jump) if jump.has_descr() => {
            let target = find_jump_target_label_index(ops, jump)?;
            // The JUMP names a local LABEL. The wasm `loop` header is the last
            // LABEL before that JUMP — the peeled body token
            // (`unroll.py` `finalize_short_preamble`) — not necessarily the
            // JUMP's own descr. `jump_to_preamble` names `start_descr`;
            // cranelift `set_dispatch_target` and dynasm `fixup_target_tokens`
            // still stamp the body token so `_jump_to_existing_trace` can
            // JUMP to it. Labels after the owner's JUMP belong to inlined
            // regions and must not become the header.
            let jump_idx = ops
                .iter()
                .position(|op| op.opcode == OpCode::Jump)
                .expect("Jump just found");
            Some(
                ops[..jump_idx]
                    .iter()
                    .rposition(|op| op.opcode == OpCode::Label)
                    .unwrap_or(target),
            )
        }
        // No descr to decide with (legacy IR whose JUMP carries none), or no
        // JUMP at all: keep the historical last-LABEL answer.
        _ => ops.iter().rposition(|op| op.opcode == OpCode::Label),
    }
}

/// Ordinal of the resumable LABEL a JUMP names, when that label is not the loop
/// header. `None` for the header, for a label past the resumable prefix, and
/// for a JUMP naming no local label. An inlined region with `Some(j)` has no
/// `br` target: the `loop` opens at the header, so branching there would skip
/// the segment between label `j` and the header.
fn jump_resume_ordinal(ops: &[Op], jump: &Op, num_labels: usize) -> Option<usize> {
    let ordinal = jump_label_ordinal(ops, jump)?;
    (ordinal + 1 < num_labels).then_some(ordinal)
}

/// Ordinal of the LABEL a JUMP names among this stream's LABELs. `None` when
/// the JUMP names no local label at all.
fn jump_label_ordinal(ops: &[Op], jump: &Op) -> Option<usize> {
    let label_idx = find_jump_target_label_index(ops, jump)?;
    Some(
        ops[..label_idx]
            .iter()
            .filter(|op| op.opcode == OpCode::Label)
            .count(),
    )
}

/// JUMP args that can occupy their LABEL-arg wasm local and Ref home.
///
/// x86 `RegisterManager` colors a loop-closing def into the LABEL
/// register only when that location is free (`llsupport/regalloc.py`
/// `RegisterManager` / `FrameManager`, `x86/regalloc.py`
/// `consider_jump`, `_compute_hint_locations_from_descr`). Two values
/// interfere if either is live at the other's definition, so refuse
/// both directions of `HomeLiveness::live_across`. A non-label-arg JUMP
/// arg defined before the LABEL and read after it (the JUMP, or a
/// failarg) has `def_j < def_l` and `last_use_j > def_l`, which is
/// `live_across(jid, def_l)`.
fn jump_phi_coalesce_pairs(ops: &[Op]) -> Vec<(u32, u32)> {
    let liveness = HomeLiveness::collect_with_regions(&[], ops, &[]);
    let mut pairs = Vec::new();
    let mut taken_j = Vec::new();
    let mut taken_l = Vec::new();
    for jump in ops.iter().filter(|op| op.opcode == OpCode::Jump) {
        if find_jump_target_label_index(ops, jump).is_none() {
            continue;
        }
        let label_args = find_label_args(ops, jump);
        let jump_args = jump.getarglist();
        let n = jump_args.len().min(label_args.len());
        // LABEL args are simultaneous phis. `live_across` dates each at
        // the LABEL (or at -1 for an inputarg), so it does not see two
        // phis as interfering. A swap `JUMP(p1, p0)` / rotate then
        // accepts every pair; ValueLocals walks the alias cycle and
        // falls back to distinct locals, but RefHomes remaps sequentially
        // and both values keep one home. Refuse a JUMP arg that is
        // itself a target LABEL arg.
        let label_arg_ids: Vec<u32> = label_args
            .iter()
            .copied()
            .filter(|a| *a != OpRef::NONE && !a.is_constant())
            .map(OpRef::raw)
            .collect();
        for i in 0..n {
            let jarg = jump_args[i].to_opref();
            let larg = label_args[i];
            if jarg.is_constant()
                || larg.is_constant()
                || jarg == OpRef::NONE
                || larg == OpRef::NONE
                || jarg.raw() == larg.raw()
                || jarg.ty() != larg.ty()
            {
                continue;
            }
            let jid = jarg.raw();
            let lid = larg.raw();
            if taken_j.contains(&jid) || taken_l.contains(&lid) {
                continue;
            }
            if label_arg_ids.contains(&jid) {
                continue;
            }
            let def_j = liveness.defined_at(jid);
            if def_j == i32::MAX || def_j < 0 {
                continue;
            }
            let def_l = liveness.defined_at(lid);
            if liveness.live_across(lid, def_j as usize) {
                continue;
            }
            if def_l >= 0 && liveness.live_across(jid, def_l as usize) {
                continue;
            }
            pairs.push((jid, lid));
            taken_j.push(jid);
            taken_l.push(lid);
        }
    }
    pairs
}

fn find_label_args(ops: &[Op], jump: &Op) -> Vec<OpRef> {
    // A multi-label trace's JUMP does not necessarily target its last label.
    // LABEL and JUMP share the loop-target descr, so resolve the target by Arc
    // identity just like compile_bridge's external-JUMP path. Falling back to
    // the last label preserves the historical behavior for legacy IR whose
    // JUMP carries no descr.
    if let Some(label_idx) = find_jump_target_label_index(ops, jump) {
        return ops[label_idx]
            .getarglist()
            .iter()
            .map(|arg| arg.to_opref())
            .collect();
    }
    for op in ops.iter().rev() {
        if op.opcode == OpCode::Label {
            return op.getarglist().iter().map(|a| a.to_opref()).collect();
        }
    }
    Vec::new()
}

/// A Const operand with no inline bits at emit time is a producer bug —
/// panic loudly, matching `collect_constants_from_ops`' `missing_legacy_const`,
/// instead of emitting a silent `0`. On native a null Ref traps on the first
/// dereference; wasm's offset 0 is valid linear memory, so a silent `0` is
/// read as garbage and miscompiles quietly rather than crashing.
#[cold]
#[inline(never)]
fn missing_emit_const(opref: OpRef) -> ! {
    panic!(
        "wasm emit_resolve: Const OpRef (raw={}) has no inline payload — the \
         optimizer producer must mint an inline Const instead of emitting a \
         silent 0.",
        opref.raw()
    );
}

/// A memory-access or allocation op reached codegen without the layout descr it
/// must carry (Field/Array/Size). Emitting a default offset/size/type_id would
/// silently miscompile — on wasm, offset 0 is valid linear memory, so a bogus
/// address reads/writes garbage instead of trapping. Fail loud instead. Dead on
/// valid traces: every such op carries its descr (RPython invariant), and the
/// native x86 backend defaults identically without ever hitting the default.
#[cold]
#[inline(never)]
fn missing_layout_descr(what: &str, op: &Op) -> ! {
    panic!(
        "wasm codegen: {what} is absent for {:?} — a memory-access/allocation op \
         must carry its layout descr; a default offset/size/type_id would \
         silently miscompile.",
        op.opcode
    );
}

/// Resolve a constant operand's i64 bits from the inline `Const` payload
/// (`history.py` `ConstInt.value`). A Const with no payload panics via
/// [`missing_emit_const`] rather than falling back to a silent `0`.
fn resolve_const_bits(opref: OpRef) -> i64 {
    opref
        .inline_const_bits()
        .unwrap_or_else(|| missing_emit_const(opref))
}

/// Reload the backend-only live-ins captured at `label` into their locals and
/// store their Ref homes. JUMP fall-through does not run this; dating a
/// LABEL arg must not treat these stores as "stored" on that path
/// (`HomeStoreAt` uses the first collecting site after the LABEL:
/// `before_call` / `_sync_var_to_stack`). Both resume paths need it: the
/// entry `br_table` arrives with every local zero-initialised, and an
/// inlined region arrives after the loop's own back edge may have rebound
/// one of these locals since the peeled pass wrote it.
fn emit_label_capture_restore(
    sink: &mut PeepSink<'_, '_>,
    label_resume: &LabelResumeData,
    value_types: &ValueLocals,
    ref_homes: &RefHomes,
    frame: FrameGeometry,
    label: usize,
) {
    for &r in &label_resume.per_label[label] {
        let storage = label_resume
            .storage(r)
            .expect("LABEL live-in has assigned capture storage");
        sink.local_get(0);
        sink.i64_load(mem64(label_resume.frame_offset(storage, frame)));
        if value_types.ty(r.raw()) == ValType::F64 {
            sink.f64_reinterpret_i64();
        }
        sink.local_set(value_types.local(r.raw()));
        if let Some(h) = ref_homes.home(r) {
            sink.local_get(0);
            sink.local_get(value_types.local(r.raw()));
            sink.i64_store(mem64(frame.home_ofs(h as u64)));
        }
    }
}

fn emit_gc_table_load(sink: &mut PeepSink<'_, '_>, base: u32, index: i64) {
    let slot = base as u64 + index as u64 * std::mem::size_of::<majit_ir::GcRef>() as u64;
    sink.i32_const(slot as i32);
    sink.i64_load32_u(memarg(0, 2));
}

/// Failarg counterpart of cranelift `resolve_failarg_opref`: rematerialize a
/// preamble `LoadFromGcTable` (or SameAs of one) instead of spilling the
/// local the back edge does not refresh. A homed Ref is read from its wasm
/// local (`emit_resolve`), matching x86 `regalloc.py` `locs_for_fail` /
/// `assembler.py` `genop_guard_*` / `_build_failure_recovery`: failargs are
/// read from their current locations. After a collecting site,
/// `emit_reload_refs_from_homes` has already rewritten that local. GC-table
/// / `ConstPtr` rematerialize as before. Outlined exits copy home → spill
/// (`outline_guard_record` / `build_guard_exit_helper`) after the fail edge
/// stores those homed failargs from their locals.
fn emit_resolve_failarg(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    opref: OpRef,
    gc_table_slots: &IndexMap<u32, (u32, i64)>,
    _ref_homes: &RefHomes,
    _frame: FrameGeometry,
    const_tables: &ConstPtrTables,
    const_table_base: u32,
) {
    // rewrite.py leaves a ConstPtr failarg as a constant. Load it from
    // the table on this path only — the collector forwards the slot —
    // rather than baking the compile-time address as `i64.const`.
    if let Some(g) = opref.as_const_ptr()
        && !g.is_null()
        && let Some((base, index)) = const_tables.slot(const_table_base, g.0)
    {
        emit_gc_table_load(sink, base, i64::from(index));
        return;
    }
    if !opref.is_none()
        && !opref.is_constant()
        && let Some(&(base, index)) = gc_table_slots.get(&opref.raw())
    {
        emit_gc_table_load(sink, base, index);
        return;
    }
    emit_resolve(sink, value_types, opref);
}

fn gc_table_failarg_slots(
    ops: &[Op],
    gc_table_base: u32,
    gc_table_bases: &IndexMap<u32, u32>,
) -> IndexMap<u32, (u32, i64)> {
    let mut slots = IndexMap::new();
    for op in ops {
        match op.opcode {
            OpCode::LoadFromGcTable => {
                let vi = op.pos().get().raw();
                if !OpRef::raw_is_constant(vi) {
                    let index = resolve_const_bits(op.arg(0).to_opref());
                    let base = gc_table_bases.get(&vi).copied().unwrap_or(gc_table_base);
                    slots.insert(vi, (base, index));
                }
            }
            OpCode::SameAsI | OpCode::SameAsR | OpCode::CastOpaquePtr => {
                let vi = op.pos().get().raw();
                let src = op.arg(0).to_opref();
                if !OpRef::raw_is_constant(vi)
                    && !src.is_none()
                    && !src.is_constant()
                    && let Some(&slot) = slots.get(&src.raw())
                {
                    slots.insert(vi, slot);
                }
            }
            _ => {}
        }
    }
    slots
}

fn emit_resolve(sink: &mut PeepSink<'_, '_>, value_types: &ValueLocals, opref: OpRef) {
    if opref.is_constant() {
        let val = resolve_const_bits(opref);
        sink.i64_const(val);
    } else if opref.is_none() {
        // A `NONE` fail-arg is a dead deopt slot: the optimizer numbered no
        // value for it, so the blackhole never reads it back (its resume data
        // carries the live values). Spill a zero placeholder — matching the
        // native backends, whose deadframe slot for an unmapped fail-arg is
        // never consumed. Resolving it as a local would index `value_types`
        // out of bounds (`raw() == u32::MAX`).
        sink.i64_const(0);
    } else {
        sink.local_get(value_types.local(opref.raw()));
        if value_types.ty(opref.raw()) == ValType::F64 {
            sink.i64_reinterpret_f64();
        }
    }
}

/// Resolve a Float operand as f64. Constants retain their i64 bit encoding on
/// the Const operand and are converted at the local boundary.
fn emit_resolve_f64(sink: &mut PeepSink<'_, '_>, value_types: &ValueLocals, opref: OpRef) {
    if opref.is_constant() {
        let val = resolve_const_bits(opref);
        sink.i64_const(val);
        sink.f64_reinterpret_i64();
    } else {
        debug_assert_eq!(value_types.ty(opref.raw()), ValType::F64);
        sink.local_get(value_types.local(opref.raw()));
    }
}

/// Whether this JUMP lands on a LABEL in the same stream.
///
/// A leftover InputArg on a self-loop is dummy plumbing (dynasm parks it in
/// a frame slot). The same leftover on a JUMP whose descr is not a local
/// LABEL is a live transfer into another trace; synthesizing 0 there would
/// hand the target a null/zero instead of the runtime value.
fn jump_targets_local_label(ops: &[Op], jump: &Op) -> bool {
    let Some(descr) = jump.getdescr() else {
        return true;
    };
    ops.iter().any(|op| {
        op.opcode.is_label()
            && op
                .getdescr()
                .is_some_and(|label| std::sync::Arc::ptr_eq(&label, &descr))
    })
}

/// Decline compilation when an operand is read that no inputarg, earlier op
/// result, or LABEL parameter defines.
///
/// wasm locals start at zero; `LLFrame.lookup` raises on an undefined box.
fn check_unbound_reads(
    inputargs: &[InputArgRc],
    ops: &[Op],
    num_vars: u32,
) -> Result<(), BackendError> {
    use std::collections::HashSet;
    let mut defined: HashSet<u32> = inputargs.iter().map(|ia| ia.index).collect();
    for op in ops {
        if let Some(id) = result_value_raw(op) {
            defined.insert(id);
        }
        // `consider_label` / `LabelResumeData`: LABEL args are block
        // parameters. A peeled header carries loop live-ins as InputArgs
        // that are not portal inputargs and have no producing op in the
        // stream — they are defined at the LABEL, not missing. Declining
        // them made every peeled Python loop (`fib_loop`) fall back.
        //
        // A producerless LABEL *RefOp* is a residual virtualizable
        // slot, not a phi. wasm locals start at zero; treating it as
        // defined compiles a null that failarg writeback stores as
        // bytecode state. Leave it unresolved so the trace declines.
        // A peeled InputArgRef live-in is a real LABEL parameter
        // (`consider_label`) and must stay defined.
        if op.opcode == OpCode::Label {
            for a in op.getarglist() {
                let r = a.to_opref();
                if let Some(id) = value_box_raw(r)
                    && !matches!(r, OpRef::RefOp(_))
                {
                    defined.insert(id);
                }
            }
        }
    }
    let mut unresolved: Vec<u32> = Vec::new();
    let mut readers: Vec<String> = Vec::new();
    let mut seen: HashSet<u32> = HashSet::new();
    // A zero Ref in a guard snapshot is a null identity / pycode at
    // deopt (`consume_vable_info` / `BytecodeCorruption`). LABEL/JUMP can
    // still carry a dummy leftover; failargs cannot.
    let mut failarg_stray_refs: HashSet<u32> = HashSet::new();
    for op in ops {
        if let Some(fa) = op.getfailargs() {
            // Only the live arguments `emit_guard_fail_args_spill` stores
            // are reads. Recording a logical hole here would make a later
            // JUMP leftover of the same id look unresolved.
            let live = live_fail_arg_mask(op.getdescr().as_ref(), fa.len());
            let extent = live_fail_arg_extent(op.getdescr().as_ref(), fa.len());
            for (i, a) in fa.iter().take(extent).enumerate() {
                if !live.get(i).copied().unwrap_or(true) {
                    continue;
                }
                if a.is_constant() {
                    continue;
                }
                let opref = a.to_opref();
                if opref == OpRef::NONE || opref.is_constant() {
                    continue;
                }
                if !matches!(opref, OpRef::InputArgRef(_)) && opref.ty() != Some(Type::Ref) {
                    continue;
                }
                let raw = opref.raw();
                if defined.contains(&raw) || inputargs.iter().any(|ia| ia.index == raw) {
                    continue;
                }
                failarg_stray_refs.insert(raw);
            }
        }
    }
    let mut consider = |op: &Op, slot: &str, a: &Operand, seen: &mut HashSet<u32>| {
        if a.is_constant() {
            return;
        }
        let opref = a.to_opref();
        if opref == OpRef::NONE || opref.is_constant() {
            return;
        }
        let raw = opref.raw();
        if raw >= num_vars || defined.contains(&raw) {
            return;
        }
        if !seen.insert(raw) {
            if unresolved.contains(&raw) {
                readers.push(format!("{:?}.{slot} {opref:?}", op.opcode));
            }
            return;
        }
        // A peeled-loop fallthrough scan can append a resume live-in
        // (`assemble_peeled_trace_with_jump_args`) that is an InputArg
        // not in the token's input list and has no producer — leftover
        // of a residualized interior slot (`FrameLocalsRoot` keeps that
        // address out of compiled Ref homes). Dynasm `RegisterManager.loc`
        // allocates a dummy frame slot. A leftover on a JUMP that lands
        // on a local LABEL is dummy plumbing; wasm locals start at zero.
        // LABEL args are skipped above (`consider_label`). A body read of
        // the same hole is a real unbound operand and must decline. A Ref
        // that also sits in failargs is the virtualizable identity /
        // pycode: compiling null there panics at deopt, so decline and
        // let the interpreter run the loop.
        if a.is_inputarg() && !inputargs.iter().any(|ia| ia.index == raw) {
            if failarg_stray_refs.contains(&raw) {
                unresolved.push(raw);
                readers.push(format!("{:?}.{slot} {opref:?}", op.opcode));
                return;
            }
            if op.opcode == OpCode::Jump && jump_targets_local_label(ops, op) {
                return;
            }
        }
        // No producer, no leftover box value: the local would read as the
        // zero wasm initializes it to. Decline the trace (the interpreter
        // runs it correctly, unaccelerated).
        unresolved.push(raw);
        readers.push(format!("{:?}.{slot} {opref:?}", op.opcode));
    };
    for op in ops {
        // rewrite.py `keep` — JIT_DEBUG / DebugMergePoint keep their
        // constants inline and never execute as values. LABEL args are
        // phi destinations (`consider_label` / `LabelResumeData`), not
        // reads. An unbound remint sitting only on those ops must not
        // decline the trace. A later real operand of the same id is
        // still considered.
        if op.opcode.is_label() || op.opcode.is_jit_debug() {
            continue;
        }
        for (i, a) in op.getarglist().iter().enumerate() {
            consider(op, &format!("arg{i}"), a, &mut seen);
        }
        // Only the live arguments `emit_guard_fail_args_spill` stores are
        // reads. Logical holes, including trailing ones, own no spill slot.
        let fail_args = exit_fail_args(op);
        let live = live_fail_arg_mask(op.getdescr().as_ref(), fail_args.len());
        let extent = live_fail_arg_extent(op.getdescr().as_ref(), fail_args.len());
        if let Some(fa) = op.getfailargs() {
            for (i, a) in fa.iter().take(extent).enumerate() {
                if live.get(i).copied().unwrap_or(true) {
                    consider(op, &format!("fail{i}"), a, &mut seen);
                }
            }
        }
    }
    if !unresolved.is_empty() {
        let labels: Vec<Vec<OpRef>> = ops
            .iter()
            .filter(|op| op.opcode == OpCode::Label)
            .map(|op| op.getarglist().iter().map(|a| a.to_opref()).collect())
            .collect();
        let sameas: Vec<OpRef> = ops
            .iter()
            .filter(|op| {
                matches!(
                    op.opcode,
                    OpCode::SameAsI | OpCode::SameAsR | OpCode::SameAsF
                )
            })
            .map(|op| op.pos().get())
            .collect();
        let in_idx: Vec<u32> = inputargs.iter().map(|ia| ia.index).collect();
        return Err(BackendError::Unsupported(format!(
            "wasm codegen: value{unresolved:?} read with no producing op; \
             readers=[{}]; inputargs={in_idx:?} \
             labels={labels:?} sameas={sameas:?}",
            readers.join(" | "),
        )));
    }
    Ok(())
}

/// Compile-time value of a constant operand (what `emit_resolve` would push
/// as `i64.const`), or `None` for a runtime value.
fn const_operand_value(opref: OpRef) -> Option<i64> {
    opref.is_constant().then(|| resolve_const_bits(opref))
}

/// `llsupport/regalloc.py valid_addressing_size`: the scales x86 SIB (and a
/// wasm `i32.shl`) can form without a multiply.
fn valid_addressing_size(size: u64) -> bool {
    matches!(size, 1 | 2 | 4 | 8)
}

/// `llsupport/regalloc.py get_scale`: 1,2,4,8 → shift 0,1,2,3.
fn get_scale(size: u64) -> u32 {
    debug_assert!(valid_addressing_size(size));
    if size < 4 {
        (size as u32) - 1
    } else {
        (size as u32 >> 2) + 1
    }
}

/// Scale the i32 index already on the stack by `item_size`.
///
/// `x86/assembler.py` getarrayitem skips the scale when `itemsize == 1`.
/// `valid_addressing_size` / `get_scale` turn 2/4/8 into `i32.shl`; every
/// other stride keeps `i32.mul`, matching the IMUL fallback of
/// `_imul_const_scaled`.
fn emit_scale_index(sink: &mut PeepSink<'_, '_>, item_size: u64) {
    if item_size == 1 {
        return;
    }
    if valid_addressing_size(item_size) {
        sink.i32_const(get_scale(item_size) as i32);
        sink.i32_shl();
    } else {
        sink.i32_const(item_size as i32);
        sink.i32_mul();
    }
}

/// Leave `base + index * item_size` on the wasm stack as an i32 address, and
/// return the remaining displacement (`extra_offset`).
///
/// A ConstInt index is folded into that displacement — `rewrite.py
/// emit_gc_load_or_indexed` picks the non-indexed `GC_LOAD` arm for the
/// same case. The header / interior-field offset stays in the access's own
/// MemArg, the same place the `getfield` arms put `field_offset_from_descr`.
fn emit_scaled_index_addr(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    base: OpRef,
    index: OpRef,
    item_size: u64,
    extra_offset: u64,
) -> u64 {
    emit_resolve(sink, value_types, base);
    sink.i32_wrap_i64();
    // Only a constant that really lands inside the addressable range folds: a
    // MemArg displacement is unsigned and traps past the end of memory, so a
    // negative or overflowing index has to keep the run-time `i32` arithmetic,
    // which wraps instead.
    if let Some(idx) = const_operand_value(index)
        && let Some(offset) = u64::try_from(idx)
            .ok()
            .and_then(|idx| idx.checked_mul(item_size))
            .and_then(|scaled| scaled.checked_add(extra_offset))
            .filter(|offset| u32::try_from(*offset).is_ok())
    {
        return offset;
    }
    emit_resolve(sink, value_types, index);
    sink.i32_wrap_i64();
    emit_scale_index(sink, item_size);
    sink.i32_add();
    extra_offset
}

/// Leave `base + index * item_size` on the wasm stack as an i32 address, and
/// return the `base_size` displacement the access still owes.
fn emit_array_addr(sink: &mut PeepSink<'_, '_>, value_types: &ValueLocals, op: &Op) -> u64 {
    // SAFETY: op's descr is not set or cleared while this view lives.
    let (base_size, item_size) =
        unsafe { op.with_array_descr(|ad| (ad.base_size() as u64, ad.item_size() as u64)) }
            .unwrap_or_else(|| missing_layout_descr("array descr (base/item size)", op));
    emit_scaled_index_addr(
        sink,
        value_types,
        op.arg(0).to_opref(),
        op.arg(1).to_opref(),
        item_size,
        base_size,
    )
}

/// The width of a GC pointer in the wasm32 guest heap.
///
/// A descriptor mints its width from the compiling target, so for a pyre descr
/// this is already what `field_size` / `item_size` says. It stays as its own
/// constant for the descr that does not: a pointer is four bytes here whatever
/// the descr claims, and a reading arm and its writing arm must take the width
/// from ONE place — the two spellings agreeing today is not the same as them
/// being one rule.
const GUEST_PTR_SIZE: usize = 4;

/// The width an access to one array item moves, and how a read of it extends.
/// Every remaining `GETARRAYITEM_RAW_R` arm reads it from here.
///
/// The address stride still comes from the descriptor's own `item_size`
/// (`emit_array_addr`), which is what the allocation laid the array out with.
fn array_item_access_size_sign(op: &Op) -> (usize, bool) {
    // SAFETY: op's descr is not set or cleared while this view lives.
    unsafe {
        op.with_array_descr(|ad| {
            if ad.is_array_of_pointers() {
                (GUEST_PTR_SIZE, false)
            } else {
                (ad.item_size(), ad.is_item_signed())
            }
        })
    }
    .unwrap_or_else(|| missing_layout_descr("array descr (item size/sign)", op))
}

// ── Guard emission helpers ──

#[derive(Clone, Copy)]
struct InlineGuard<'a> {
    guard_idx: u32,
    inputargs: &'a [InputArgRc],
    /// Ordinal within this region's family, region 0 attached first. NOT a
    /// branch depth on its own: a family's blocks close one per region as the
    /// walk reaches each region's ops, so the depth of region N's block is this
    /// ordinal less however many of the family have already closed where the
    /// branching guard sits. `BridgeDispatch` carries that running count, and
    /// `emit_guard_exit` does the subtraction.
    region_ordinal: u32,
    outside_loop: bool,
}

#[derive(Clone, Copy)]
struct BridgeDispatch<'a> {
    cells_base: u32,
    /// Per-guard cell addresses, indexed by `guard_idx - fail_index_base`.
    /// A zero entry falls back to `cells_base + index * 4`.
    cell_addrs: &'a [u32],
    /// The module's exits, indexed like `cell_addrs`.
    guard_exits: &'a [GuardExit],
    fail_index_base: u32,
    bridge_slot_local: u32,
    enabled: bool,
    /// Interner used to intern a guard's fail-arg arity as
    /// `(i32, i64×arity)->i32` at the parameter tail-call site.
    types: &'a TypeInterner,
    /// Whether the guard being emitted enters its bridge with parameters
    /// (`InlinedRegionSpan::param_dispatch_at`). Off means frame-entry
    /// dispatch, including when THIS module itself is a parameter-entered
    /// bridge.
    param_dispatch: bool,
    /// Whether this module carries the shared frame-entry epilogue, which
    /// every recovering exit then reaches with a cell address or 0.
    has_frame_guards: bool,
    inline_guards: &'a [InlineGuard<'a>],
    /// Depth of the innermost still-open preamble-region block, at the
    /// statement level of the operation being emitted.
    outside_region_base: u32,
    /// Regions of each family whose block has already been closed at the
    /// operation being emitted — one closes at each region's first op. A guard
    /// in the owner's own stream sees zero of both; a guard nested inside
    /// region P sees P+1 of P's family.
    closed_body_regions: u32,
    closed_outside_regions: u32,
    ref_homes: &'a RefHomes,
    /// Per exit, the homed fail args the fail edge writes to their homes
    /// (`build_site_store_homes`). Indexed like `cell_addrs`.
    exit_store_homes: &'a [Vec<(u32, u32)>],
    frame: FrameGeometry,
    /// The trace's one GUARD_VALUE counter slot (`counter_slot`), or `None`
    /// when no guard needs one.
    counter_slot: Option<u64>,
    /// Fail-argument count -> the module function that spills that many
    /// arguments, for the counts `spill_helper_arities` admitted. An exit whose
    /// count is absent writes its own stores.
    spill_helpers: &'a indexmap::IndexMap<usize, u32>,
    /// See [`CaParams::exit_table_base`].
    exit_table_base: u32,
    /// Preamble `LoadFromGcTable` results (and SameAs of them) that a
    /// later guard may spill. Keyed by value id; the pair is the baked
    /// table base and slot index.
    gc_table_slots: &'a IndexMap<u32, (u32, i64)>,
    /// ConstPtr compile keys of every GC table this function emits, and the
    /// base of the table that owns the operation currently being emitted.
    const_tables: &'a ConstPtrTables,
    const_table_base: u32,
    /// See [`CaParams::attached`].
    attached: majit_backend::AttachedDescrPtrs,
    /// Outlined cold exit, when the module admitted one helper for every
    /// home-backed spill. `None` keeps each exit inline.
    guard_exit: Option<GuardExitOutline<'a>>,
    /// Frame-entry recovery identity: exit-table pair address with the low
    /// bit `must_save_exception`. `None` stores `jf_descr` / `jf_gcmap` at
    /// the guard (FINISH, `exit_table_base == 0`, or no frame-entry dispatch).
    exit_ident_local: Option<u32>,
}

fn emit_guard_true(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    guard_idx: u32,
    op: &Op,
    block_exit_depth: u32,
    dispatch: BridgeDispatch<'_>,
) {
    emit_resolve(sink, value_types, op.arg(0).to_opref());
    sink.i64_eqz();
    emit_guard_if_exit(sink, value_types, guard_idx, op, block_exit_depth, dispatch);
}

fn emit_guard_false(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    guard_idx: u32,
    op: &Op,
    block_exit_depth: u32,
    dispatch: BridgeDispatch<'_>,
) {
    emit_resolve(sink, value_types, op.arg(0).to_opref());
    sink.i64_const(0);
    sink.i64_ne();
    emit_guard_if_exit(sink, value_types, guard_idx, op, block_exit_depth, dispatch);
}

/// `llsupport/regalloc.py next_op_can_accept_cc` — the comparison at `i`
/// may hand its condition straight to the op at `i + 1` instead of
/// materialising a boolean, when that op is the condition's only reader. x86
/// leaves the condition in the flags (`x86/regalloc.py force_allocate_reg_or_cc
/// force_allocate_reg_or_cc`, ported to the dynasm sibling at
/// `next_op_can_accept_cc` in `majit-backend-dynasm/src/regalloc.rs`); wasm's
/// operand stack plays that role — [`push_cond`]'s i32 stays on the stack and
/// the guard's `if` tests it, so the `i64.extend_i32_u`/`local.set` and the
/// guard's own `local.get`/re-test disappear.
///
/// Matches the dynasm port: `GuardTrue`/`GuardFalse`/`GuardIsnull`/
/// `GuardNonnull`, whose wasm arms do nothing but re-test the boolean,
/// and `CondCallN`/`CondCallValue*`, whose predicate is the same word
/// and whose arm can consume the i32 directly.
fn next_op_can_accept_cc<'a>(
    ops: &'a [Op],
    i: usize,
    result: OpRef,
    liveness: &HomeLiveness,
    label_resume: &LabelResumeData,
    ref_homes: &RefHomes,
) -> Option<&'a Op> {
    if result == OpRef::NONE || result.is_constant() {
        return None;
    }
    let next_op = ops.get(i + 1)?;
    if !matches!(
        next_op.opcode,
        OpCode::GuardTrue
            | OpCode::VecGuardTrue
            | OpCode::GuardFalse
            | OpCode::VecGuardFalse
            | OpCode::GuardIsnull
            | OpCode::GuardNonnull
            | OpCode::CondCallN
            | OpCode::CondCallValueI
            | OpCode::CondCallValueR
    ) {
        return None;
    }
    // history.py `Const.is_constant()` — a Const operand is not an
    // op-result identity, so comparing raw positions against it is invalid.
    if next_op.num_args() == 0 || next_op.arg(0).is_constant() {
        return None;
    }
    if next_op.arg(0).to_opref().raw() != result.raw() {
        return None;
    }
    // BaseRegalloc.next_op_can_accept_cc: COND_CALL's callee and arguments
    // still read locals, even when their last use is this same operation.
    if matches!(
        next_op.opcode,
        OpCode::CondCallN | OpCode::CondCallValueI | OpCode::CondCallValueR
    ) && (1..next_op.num_args()).any(|arg| next_op.arg(arg).to_opref() == result)
    {
        return None;
    }
    // Any later reader (including this guard's own fail args, which
    // `HomeLiveness` records as uses at `i + 1`) needs the materialised local.
    if liveness.last_use(result.raw()) > i as i32 + 1 {
        return None;
    }
    if next_op
        .getfailargs()
        .is_some_and(|fa| fa.iter().any(|a| a.to_opref() == result))
    {
        return None;
    }
    // A LABEL resume loader restores its capture set from the frame, so a
    // captured value must have been bound; skipping the `local.set` would leave
    // wasm's zero-init in its place.
    if label_resume.storage(result).is_some() {
        return None;
    }
    // `emit_store_site_homes` reads the result local for a Ref-homed value
    // (`before_call` / `_sync_var_to_stack`). A comparison result is never
    // a Ref, so this only pins the invariant.
    if ref_homes.home(result).is_some() {
        return None;
    }
    Some(next_op)
}

/// The overflow guard immediately following an overflow op. The flag is not an
/// SSA value — it has no local, no home slot, no LABEL capture, and can never be
/// a fail argument — so unlike `next_op_can_accept_cc` this needs no liveness
/// test: adjacency is the whole condition.
fn next_ovf_guard(ops: &[Op], i: usize) -> Option<&Op> {
    let next = ops.get(i + 1)?;
    matches!(next.opcode, OpCode::GuardNoOverflow | OpCode::GuardOverflow).then_some(next)
}

/// Common guard exit: condition is on stack (i32), spill and leave on failure.
///
/// The spill belongs in this arm rather than in one shared exit handler after
/// the trace. x86/assembler.py `write_pending_failure_recoveries` can
/// place its recovery stubs after the hot code because `GuardToken.fail_locs`
/// (llsupport/assembler.py) freezes the register or stack location the
/// allocator gave each fail argument *at the guard*, so a stub reads a fixed
/// home and nothing keeps the value live past its own guard. Wasm has no way
/// to record such a location: the allocator is the engine's, and it derives
/// liveness from where the emitted code reads a local. Routing every guard to
/// one handler block therefore makes it a join point whose live-in set is the
/// union of every guard's fail arguments, so each becomes live at every guard
/// in the trace, and the resulting long ranges spill in the hot body. Reading
/// them here ends each range at the guard that needs it.
///
/// `block_exit_depth` is the statement-level depth of the enclosing exit
/// `block` (preamble = 0, loop body = 1); the `+ 1` accounts for the `if`
/// this opens. The stores run only on the failing edge, so the fallthrough
/// carries no frame traffic. With bridge dispatch enabled, the failing arm
/// writes its fail index to `frame[0]`, records its constant bridge-cell
/// address in a local, and branches to the shared dispatch epilogue.
fn emit_guard_if_exit(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    guard_idx: u32,
    op: &Op,
    block_exit_depth: u32,
    dispatch: BridgeDispatch<'_>,
) {
    sink.if_(BlockType::Empty);
    emit_guard_exit(
        sink,
        value_types,
        guard_idx,
        op,
        block_exit_depth + 1,
        dispatch,
        1,
    );
    sink.end();
}

/// GuardNonnullClass skip-the-load shape: `$ok { $fail { tests } exit }`.
///
/// `emit_tests` runs inside `$fail`. `br_if 0` is the inner end (fail);
/// `br_if 1` is `$ok` (success, class matches). After `$fail` closes, the
/// exit body sits inside `$ok` — the same single enclosing frame
/// `emit_guard_if_exit` opens with its `if`. `block_exit_depth + 1` and
/// `enclosing_frames = 1` are therefore the same numbers an `if` would
/// give, so inlined-bridge `br`, outlined exits, param-dispatch tail
/// calls, and the guard-value counter all keep their existing depths.
fn emit_guard_exit_after_fail_block(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    guard_idx: u32,
    op: &Op,
    block_exit_depth: u32,
    dispatch: BridgeDispatch<'_>,
    emit_tests: impl FnOnce(&mut PeepSink<'_, '_>, &ValueLocals),
) {
    sink.block(BlockType::Empty);
    sink.block(BlockType::Empty);
    emit_tests(sink, value_types);
    sink.end();
    emit_guard_exit(
        sink,
        value_types,
        guard_idx,
        op,
        block_exit_depth + 1,
        dispatch,
        1,
    );
    sink.end();
}

fn gcremovetypeptr_class_guard_unsupported(opcode: OpCode) -> BackendError {
    // x86/assembler.py `_cmp_guard_class` hands the gcremovetypeptr case
    // to `_cmp_guard_gc_type`, whose layout keeps the type id in the
    // object's first word. majit keeps it in the GC header word placed
    // immediately before the payload — the lower `TYPE_ID_BITS` of
    // `majit_gc::header::GcHeader`'s `tid_and_flags`, the address the
    // `GuardGcType`, `GuardIsObject` and `GuardSubclass` arms read.
    // Under that layout `obj[0]` is a payload field, so comparing it
    // against a type id answers a different question. A frontend that
    // emits GUARD_CLASS configures the vtable offset (pyre passes
    // `OB_TYPE_OFFSET`), so no trace pays for the decline.
    BackendError::Unsupported(format!(
        "wasm backend: {opcode:?} with cpu.vtable_offset = None \
         (gcremovetypeptr) is unsupported; the type id lives \
         in the GC header and this arm has no header compare"
    ))
}

/// Branch depth from the emitting instruction out to the `block` opened for
/// `inline`'s region.
///
/// A family's blocks close one per region as the walk reaches each region's
/// ops, so the ordinal counts from whichever of them are still open here.
/// `build_function` refuses any region whose source guard does not precede its
/// own ops, which is what keeps this subtraction from going negative.
///
/// `enclosing_frames` is what the caller opened between those blocks and this
/// instruction — one for the failing `if` of a conditional guard, one for
/// GuardNonnullClass's `$ok` block around the same exit body, none for an
/// exit emitted at statement level. Charging a statement-level exit for a
/// frame it never opened sends the branch one too far out: for a region
/// inside the header `loop`, to the `loop` itself, which turns the exit into
/// a back edge over the owner's ops alone and leaves the region unreachable.
fn inline_region_br_depth(
    inline: &InlineGuard<'_>,
    dispatch: &BridgeDispatch<'_>,
    enclosing_frames: u32,
) -> u32 {
    let ordinal = if inline.outside_loop {
        inline.region_ordinal - dispatch.closed_outside_regions
    } else {
        inline.region_ordinal - dispatch.closed_body_regions
    };
    let depth = if inline.outside_loop {
        dispatch.outside_region_base + ordinal
    } else {
        ordinal
    };
    depth + enclosing_frames
}

fn emit_guard_exit(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    guard_idx: u32,
    op: &Op,
    block_exit_depth: u32,
    dispatch: BridgeDispatch<'_>,
    enclosing_frames: u32,
) {
    if let Some(inline) = dispatch
        .inline_guards
        .iter()
        .find(|g| g.guard_idx == guard_idx)
    {
        emit_guard_inline_bridge_move(
            sink,
            value_types,
            dispatch.ref_homes,
            dispatch.frame,
            op,
            inline.inputargs,
            dispatch.gc_table_slots,
            dispatch.const_tables,
            dispatch.const_table_base,
        );
        sink.br(inline_region_br_depth(inline, &dispatch, enclosing_frames));
        return;
    }
    // A parameter-entered module (`bridge_entry_arity`) is not itself
    // parameter-dispatch for its guards: that family is interned at the
    // tail-call site. Off, or no cell array, is the frame-entry recovery path
    // (Assembler386.generate_quick_failure).
    // No bridge is ever attached to a FINISH.
    let has_bridge_cell = op.opcode != OpCode::Finish;
    let param_guard = has_bridge_cell && dispatch.enabled && dispatch.param_dispatch;
    if param_guard {
        // The recovery spill below is deliberately after the cell test, so a
        // bridge crossing performs no frame spill.
        emit_guard_param_tail_call(sink, value_types, guard_idx, op, dispatch);
    }
    if dispatch.has_frame_guards {
        // The arm loads its own cell, before the spill, and hands the shared
        // epilogue the table slot. Were the epilogue the first to read linear
        // memory, the memory base would stay live and unused through every
        // arm; the register allocator then ranks it below the loop's other
        // values and reloads it at each use on the hot path. The epilogue
        // calls the slot with the frame-entry type, so a parameter-entry
        // guard hands it 0, as does a guard with no cell.
        let cell_addr = if param_guard || !has_bridge_cell {
            0
        } else {
            dispatch_cell_addr(dispatch, guard_idx)
        };
        sink.i32_const(cell_addr as i32);
        if cell_addr != 0 {
            sink.i32_load(memarg(0, 2));
        }
        sink.local_set(dispatch.bridge_slot_local);
    }
    emit_guard_spill(
        sink,
        value_types,
        guard_idx,
        op,
        dispatch.counter_slot,
        dispatch.spill_helpers,
        dispatch.gc_table_slots,
        dispatch.ref_homes,
        dispatch.frame,
        dispatch.const_tables,
        dispatch.const_table_base,
        dispatch,
    );
    sink.br(block_exit_depth);
}

fn dispatch_cell_addr(dispatch: BridgeDispatch<'_>, guard_idx: u32) -> u32 {
    let index = guard_idx.wrapping_sub(dispatch.fail_index_base) as usize;
    if let Some(&addr) = dispatch.cell_addrs.get(index) {
        if addr != 0 {
            return addr;
        }
    }
    if dispatch.cells_base == 0 {
        return 0;
    }
    dispatch.cells_base + index as u32 * std::mem::size_of::<u32>() as u32
}

/// Tail-call this guard's bridge directly when its cell is armed. The guard's
/// failure list fixes both the values and the wasm function type, so this path
/// needs neither an arity tag nor staging locals.
fn emit_guard_param_tail_call(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    guard_idx: u32,
    op: &Op,
    dispatch: BridgeDispatch<'_>,
) {
    // Same live list `GuardExit` records (`exit_fail_args` +
    // `live_fail_arg_count`). FINISH is not a
    // GuardResOp, so `getfailargs()` is None while the exit writes
    // `getarglist()`.
    let fail_args: Vec<OpRef> = live_exit_fail_args(op);
    let arity = fail_args.len();
    let type_idx = dispatch.types.frame_params(arity);
    debug_assert!(dispatch.enabled);
    debug_assert!(guard_idx >= dispatch.fail_index_base);
    let cell_addr = dispatch_cell_addr(dispatch, guard_idx);
    if cell_addr == 0 {
        return;
    }
    sink.i32_const(cell_addr as i32);
    sink.i32_load(memarg(0, 2));
    sink.local_tee(dispatch.bridge_slot_local);
    sink.if_(BlockType::Empty);
    // `patch_jump_for_descr`: the attached path writes neither `jf_descr`
    // nor `jf_gcmap`. Fail-arg spill and `must_save_exception` stay on the
    // recovery fall-through (`emit_guard_spill` below).
    sink.local_get(0);
    for arg in fail_args {
        if arg.ty() == Some(Type::Float) {
            emit_resolve_f64(sink, value_types, arg);
            sink.i64_reinterpret_f64();
        } else {
            emit_resolve_failarg(
                sink,
                value_types,
                arg,
                dispatch.gc_table_slots,
                dispatch.ref_homes,
                dispatch.frame,
                dispatch.const_tables,
                dispatch.const_table_base,
            );
        }
    }
    sink.local_get(dispatch.bridge_slot_local);
    sink.return_call_indirect(0, type_idx);
    sink.end();
}

/// Transfer a failing guard directly into an inlined bridge.  All sources are
/// pushed before any destination local is written, preserving parallel-move
/// semantics when fail arguments overlap bridge input locals. Homes are
/// stored at the first in-region collecting site (`regalloc.py`
/// `before_call` / `_sync_var_to_stack` / `get_gcmap`, `assembler.py`
/// `_build_malloc_slowpath`), not here.
fn emit_guard_inline_bridge_move(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    ref_homes: &RefHomes,
    frame: FrameGeometry,
    op: &Op,
    inputargs: &[InputArgRc],
    gc_table_slots: &IndexMap<u32, (u32, i64)>,
    const_tables: &ConstPtrTables,
    const_table_base: u32,
) {
    let fail_args: Vec<OpRef> = live_exit_fail_args(op);
    assert_eq!(
        fail_args.len(),
        inputargs.len(),
        "guard and bridge input arity diverged"
    );
    for (arg, input) in fail_args.iter().zip(inputargs) {
        if value_types.ty(input.index) == ValType::F64 {
            emit_resolve_f64(sink, value_types, *arg);
        } else {
            emit_resolve_failarg(
                sink,
                value_types,
                *arg,
                gc_table_slots,
                ref_homes,
                frame,
                const_tables,
                const_table_base,
            );
        }
    }
    for input in inputargs.iter().rev() {
        sink.local_set(value_types.local(input.index));
    }
}

/// Opcodes whose assembler publishes `jf_force_descr` before the call.
///
/// `aarch64/assembler.rs _store_force_index_if_next_guard` runs only for
/// `CallMayForce*`, `CallReleaseGil*`, and `CallAssembler*`. A plain `CallN`
/// followed by `GuardNotForced` does not arm the frame. Arming it anyway
/// makes a callee that reads `f_lineno` (`force` once `jf_force_descr` is
/// set) fail that guard on every iteration, and `is_guard_forced` never
/// bridges the exit.
fn call_publishes_force_descr(opcode: OpCode) -> bool {
    matches!(
        opcode,
        OpCode::CallMayForceI
            | OpCode::CallMayForceR
            | OpCode::CallMayForceF
            | OpCode::CallMayForceN
            | OpCode::CallReleaseGilI
            | OpCode::CallReleaseGilF
            | OpCode::CallReleaseGilN
            | OpCode::CallAssemblerI
            | OpCode::CallAssemblerR
            | OpCode::CallAssemblerF
            | OpCode::CallAssemblerN
    )
}

/// x86 `_store_force_index_if_next_guard`: a call that may force is bracketed
/// by the `GUARD_NOT_FORCED` immediately after it, so publish that guard's
/// coordinate before the call runs.
fn emit_force_bracket_before_call(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    ops: &[Op],
    op_idx: usize,
    guard_idx: u32,
    dispatch: BridgeDispatch<'_>,
) {
    if !call_publishes_force_descr(ops[op_idx].opcode) {
        return;
    }
    let Some(next_op) = ops.get(op_idx + 1) else {
        return;
    };
    if !matches!(
        next_op.opcode,
        OpCode::GuardNotForced | OpCode::GuardNotForced2
    ) {
        return;
    }
    emit_force_arm(sink, value_types, next_op, guard_idx, dispatch);
}

/// x86 `store_force_descr` / `_store_force_index`: publish where a force that
/// lands while this frame is still reachable reads its state from — the guard's
/// descr in `jf_force_descr`. The descr's [`ForceLoc`]s say where each fail
/// argument is; only the ones with no location of their own are stored here.
/// This is written unconditionally, not on a failure branch, because the reader
/// runs while the bracketed call is still on the stack.
fn emit_force_arm(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    guard_op: &Op,
    guard_idx: u32,
    dispatch: BridgeDispatch<'_>,
) {
    let exit_local = guard_idx.wrapping_sub(dispatch.fail_index_base) as usize;
    let locs = &dispatch.guard_exits[exit_local].force_locs;
    for (arg, loc) in exit_fail_args(guard_op).into_iter().zip(locs) {
        if let ForceLoc::Word(ofs) = *loc {
            sink.local_get(0);
            emit_resolve(sink, value_types, arg);
            sink.i64_store(mem64(ofs as u64));
        }
    }
    // The guard's descr cell, separate from `jf_descr`. Zero remains the
    // unarmed sentinel. `force` copies this word into `jf_descr`.
    if dispatch.exit_table_base == 0 {
        let exit_idx = exit_index(guard_op, guard_idx, dispatch.attached);
        sink.local_get(0);
        sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
        sink.i32_sub();
        sink.i32_const(exit_idx.wrapping_add(1) as i32);
        sink.i32_store(memarg(
            majit_backend::jitframe::JF_FORCE_DESCR_OFS as u64,
            2,
        ));
        sink.local_get(0);
        sink.i64_const(exit_idx as i64);
        sink.i64_store(mem64(0));
    } else {
        emit_store_loaded_header(
            sink,
            majit_backend::jitframe::JF_FORCE_DESCR_OFS as u64,
            dispatch.exit_table_base,
            exit_local,
            0,
        );
    }
}

fn emit_outlined_guard_exit(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    op: &Op,
    guard_idx: u32,
    dispatch: BridgeDispatch<'_>,
) -> bool {
    let Some(outline) = dispatch.guard_exit else {
        return false;
    };
    let local = guard_idx.wrapping_sub(dispatch.fail_index_base) as usize;
    let Some(&addr) = outline.addrs.get(local) else {
        return false;
    };
    if addr == 0 {
        return false;
    }
    // The helper copies home → spill and cannot see wasm locals. A homed
    // failarg is current in its local; unless a collecting site already
    // stored it on this path, the home may still hold a previous occupant.
    // Publish those from the local first (`regalloc.py` `locs_for_fail`).
    emit_store_site_homes(
        sink,
        value_types,
        &dispatch.exit_store_homes[local],
        None,
        dispatch.frame,
    );
    sink.local_get(0);
    sink.i32_const(addr as i32);
    if let Some(operand) = counter_value_spill(op, &exit_fail_args(op))
        .zip(dispatch.counter_slot)
        .map(|(operand, _)| operand)
    {
        emit_resolve_failarg(
            sink,
            value_types,
            operand,
            dispatch.gc_table_slots,
            dispatch.ref_homes,
            dispatch.frame,
            dispatch.const_tables,
            dispatch.const_table_base,
        );
    } else {
        sink.i64_const(0);
    }
    sink.call(outline.func);
    true
}

fn emit_guard_spill(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    guard_idx: u32,
    op: &Op,
    counter_slot: Option<u64>,
    spill_helpers: &indexmap::IndexMap<usize, u32>,
    gc_table_slots: &IndexMap<u32, (u32, i64)>,
    ref_homes: &RefHomes,
    frame: FrameGeometry,
    const_tables: &ConstPtrTables,
    const_table_base: u32,
    dispatch: BridgeDispatch<'_>,
) {
    if emit_outlined_guard_exit(sink, value_types, op, guard_idx, dispatch) {
        if defers_recovery_header(dispatch, op) {
            emit_set_exit_identity(sink, dispatch, op, guard_idx);
        }
        return;
    }
    emit_guard_fail_args_spill(
        sink,
        value_types,
        op,
        counter_slot,
        spill_helpers,
        gc_table_slots,
        ref_homes,
        frame,
        const_tables,
        const_table_base,
    );
    if defers_recovery_header(dispatch, op) {
        emit_set_exit_identity(sink, dispatch, op, guard_idx);
        return;
    }
    emit_guard_fail_index_store(sink, dispatch, op, guard_idx);
    // `_build_failure_recovery(exc=True)`: stage pos_exc_value into
    // jf_guard_exc and clear pos_exception / pos_exc_value. Frame-entry
    // dispatch defers this to the epilogue so `patch_jump_for_descr` does
    // not clear the globals an attached bridge's `SAVE_EXCEPTION` reads.
    emit_store_guard_exc(sink, op);
}

/// `llsupport/assembler.py` `must_save_exception`: GUARD_EXCEPTION,
/// GUARD_NO_EXCEPTION, GUARD_NOT_FORCED. `grab_exc_value` reads `jf_guard_exc`.
fn emit_store_guard_exc(sink: &mut PeepSink<'_, '_>, op: &Op) {
    if !matches!(
        op.opcode,
        OpCode::GuardNoException | OpCode::GuardException | OpCode::GuardNotForced
    ) {
        return;
    }
    emit_store_guard_exc_raw(sink);
}

/// `llsupport/assembler.py` `must_save_exception` body. The outlined helper
/// calls this when the record's exc flag is set; the opcode test stays at
/// the inline site.
fn emit_store_guard_exc_raw(sink: &mut PeepSink<'_, '_>) {
    let exc_value_addr = runtime_addr(crate::jit_exc_value_addr);
    let exc_type_addr = runtime_addr(crate::jit_exc_type_addr);
    sink.local_get(0);
    sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
    sink.i32_sub();
    sink.i32_const(exc_value_addr);
    sink.i64_load(mem64(0));
    sink.i32_wrap_i64();
    sink.i32_store(memarg(majit_backend::jitframe::JF_GUARD_EXC_OFS as u64, 2));
    sink.i32_const(exc_value_addr);
    sink.i64_const(0);
    sink.i64_store(mem64(0));
    sink.i32_const(exc_type_addr);
    sink.i64_const(0);
    sink.i64_store(mem64(0));
}

/// The exit a failing `op` writes into `frame[0]`.
///
/// `compile_done_with_this_frame` / `compile_exit_frame_with_exception` stamp
/// the FINISH with the singleton the cpu was handed, so every trace that
/// finishes the same way names the same exit and `_call_assembler_check_descr`
/// can recognise it with one compare. Guards, and the N-ary finishes pyre adds
/// on top of the `_DoneWithThisFrameDescr` family's 0/1-result classes, have no
/// shared identity and keep their own exit.
fn exit_index(op: &Op, guard_idx: u32, attached: majit_backend::AttachedDescrPtrs) -> u32 {
    if op.opcode != OpCode::Finish {
        return guard_idx;
    }
    crate::failguard::attached_finish_exit_index(&attached, &op.getdescr()).unwrap_or(guard_idx)
}

fn emit_guard_fail_args_spill(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    op: &Op,
    counter_slot: Option<u64>,
    spill_helpers: &indexmap::IndexMap<usize, u32>,
    gc_table_slots: &IndexMap<u32, (u32, i64)>,
    ref_homes: &RefHomes,
    frame: FrameGeometry,
    const_tables: &ConstPtrTables,
    const_table_base: u32,
) {
    // Store the live values at their descriptor's physical locations. A hole
    // in ResumeDataLoopMemo's numbering is not a frame location.
    let fail_args = live_exit_fail_args(op);

    // The shared function writes the same slots in the same order; the call
    // site pushes the frame pointer once and each value once. The counter slot
    // below is per-trace rather than positional, so it stays inline.
    if let Some(&helper) = spill_helpers.get(&fail_args.len()) {
        sink.local_get(0);
        for &arg_ref in &fail_args {
            emit_resolve_failarg(
                sink,
                value_types,
                arg_ref,
                gc_table_slots,
                ref_homes,
                frame,
                const_tables,
                const_table_base,
            );
        }
        sink.call(helper);
    } else {
        for (i, &arg_ref) in fail_args.iter().enumerate() {
            let offset = frame.spill_slot_ofs(i as u64);
            sink.local_get(0);
            emit_resolve_failarg(
                sink,
                value_types,
                arg_ref,
                gc_table_slots,
                ref_homes,
                frame,
                const_tables,
                const_table_base,
            );
            sink.i64_store(mem64(offset));
        }
    }
    if let Some((operand, slot)) = counter_value_spill(op, &exit_fail_args(op)).zip(counter_slot) {
        let offset = frame.spill_slot_ofs(slot);
        sink.local_get(0);
        emit_resolve_failarg(
            sink,
            value_types,
            operand,
            gc_table_slots,
            ref_homes,
            frame,
            const_tables,
            const_table_base,
        );
        sink.i64_store(mem64(offset));
    }
}

/// The GUARD_VALUE operand `op` must park in the trace's counter slot so that
/// `make_a_counter_per_value`'s index is readable, or `None` when the operand
/// already occupies a live fail-argument slot, or is a constant the optimizer has
/// already decided the guard on.
///
/// `regalloc.py prepare_op_guard_value` hands `cpu.all_reg_indexes[arg.value]`
/// — the operand's index in the register save area every guard exit writes, so
/// upstream always has a slot for a box the guard does not carry among its
/// fail args. An exit here writes its fail args and nothing else, so the
/// operand needs a slot of its own.
///
/// That slot is ONE per trace (`counter_slot`), past every exit's fail args
/// and past the inputargs. A per-guard "one past MY fail args" index would
/// land inside a wider guard's fail-arg range, where the parked word would be
/// read back as that guard's fail argument.
fn counter_value_spill(op: &Op, fail_args: &[OpRef]) -> Option<OpRef> {
    if op.opcode != OpCode::GuardValue {
        return None;
    }
    let arg0 = op.arg(0).to_opref();
    if arg0 == OpRef::NONE
        || arg0.is_constant()
        || live_fail_arg_position(op, fail_args, arg0).is_some()
    {
        return None;
    }
    Some(arg0)
}

/// Find a readable logical position, skipping holes even when they still
/// name the same box. Like x86 regalloc.consider_guard_value, the counter
/// must name a location whose exit actually saves the compared value.
fn live_fail_arg_position(op: &Op, fail_args: &[OpRef], value: OpRef) -> Option<usize> {
    let live = live_fail_arg_mask(op.getdescr().as_ref(), fail_args.len());
    fail_args
        .iter()
        .zip(live)
        .position(|(&arg, live)| live && arg == value)
}

/// This op's fail arguments as the exit writes them, in slot order.
///
/// FINISH reads `getarglist()` (`genop_finish`). A guard reads
/// `getfailargs()` (`x86/regalloc.py` `locs_for_fail`). An absent guard
/// list skipped `store_final_boxes_in_guard` /
/// `ResumeDataVirtualAdder.finish`.
fn exit_fail_args(op: &Op) -> Vec<OpRef> {
    if op.opcode == OpCode::Finish {
        return op.getarglist().iter().map(|a| a.to_opref()).collect();
    }
    match op.getfailargs() {
        Some(fa) => fa.iter().map(|a| a.to_opref()).collect(),
        None if op.opcode.is_guard() => {
            panic!("{:?} reached the backend without fail args", op.opcode)
        }
        None => Vec::new(),
    }
}

/// x86/assembler.py `genop_discard_check_memory_error`: the NULL test
/// `rewrite.py` `_gen_call_malloc_gc` attaches to every collecting malloc.
/// Address 0 is ordinary linear memory here, so stores that follow an
/// allocation would corrupt it silently rather than fault.
///
/// The failing arm is `_build_propagate_exception_path`:
/// `_store_and_reset_exception` moves the `MemoryError` the allocation
/// helper published (`lib.rs` `oom_signal_if_zero`) into `jf_guard_exc`,
/// `jf_descr` becomes `propagate_exception_descr`, and the function returns
/// its frame pointer. The metainterp reader runs
/// `PropagateExceptionDescr.handle_fail` (null cell → `memory_error`).
/// It returns rather than branching to the hot-exit block because the
/// epilogue there dispatches on a per-guard bridge cell, and this exit
/// belongs to no guard.
///
/// A collecting helper can move the frame before it fails, so local 0 is
/// reloaded on this arm; the reload reads the shadow-stack top, so a caller
/// that already reloaded pays nothing for the second one.
///
/// A cpu that was never handed `propagate_exception_descr` traps, the same
/// choice the cranelift sibling's `emit_memory_error_check` makes for an
/// unattached descr.
fn emit_memory_error_check(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    value: OpRef,
    residual_types: Option<&TypeInterner>,
    ca_reload_fn_ptr: i64,
    jf_top_addr: Option<u32>,
    propagate_exception_descr: usize,
) {
    emit_resolve(sink, value_types, value);
    sink.i64_eqz();
    emit_memory_error_on_truthy(
        sink,
        residual_types,
        ca_reload_fn_ptr,
        jf_top_addr,
        propagate_exception_descr,
    );
}

fn emit_memory_error_if_i32_zero(
    sink: &mut PeepSink<'_, '_>,
    residual_types: Option<&TypeInterner>,
    ca_reload_fn_ptr: i64,
    jf_top_addr: Option<u32>,
    propagate_exception_descr: usize,
) {
    sink.i32_eqz();
    emit_memory_error_on_truthy(
        sink,
        residual_types,
        ca_reload_fn_ptr,
        jf_top_addr,
        propagate_exception_descr,
    );
}

fn emit_memory_error_on_truthy(
    sink: &mut PeepSink<'_, '_>,
    residual_types: Option<&TypeInterner>,
    ca_reload_fn_ptr: i64,
    jf_top_addr: Option<u32>,
    propagate_exception_descr: usize,
) {
    sink.if_(BlockType::Empty);
    if propagate_exception_descr != 0 {
        emit_reload_frame_if_necessary(sink, residual_types, ca_reload_fn_ptr, jf_top_addr);
        // `_store_and_reset_exception`: JIT_EXC_VALUE → jf_guard_exc, then
        // clear both globals. `grab_exc_value` reads jf_guard_exc.
        sink.local_get(0);
        sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
        sink.i32_sub();
        sink.i32_const(runtime_addr(crate::jit_exc_value_addr));
        sink.i64_load(mem64(0));
        sink.i32_wrap_i64();
        sink.i32_store(memarg(majit_backend::jitframe::JF_GUARD_EXC_OFS as u64, 2));
        sink.i32_const(runtime_addr(crate::jit_exc_value_addr));
        sink.i64_const(0);
        sink.i64_store(mem64(0));
        sink.i32_const(runtime_addr(crate::jit_exc_type_addr));
        sink.i64_const(0);
        sink.i64_store(mem64(0));
        emit_store_header_word(
            sink,
            majit_backend::jitframe::JF_DESCR_OFS as u64,
            propagate_exception_descr,
        );
        sink.local_get(0);
        sink.return_();
    } else {
        sink.unreachable();
    }
    sink.end();
}

/// `store_info_on_descr`: a fail location is the physical item the guest
/// stored, so `FRAME_SLOT_BASE + loc * 8` reloads it. A geometry with no
/// tail leaves the compact index unchanged.
fn record_physical_fail_locs(guards: &mut [GuardExit], frame: FrameGeometry) {
    if !frame.has_tail() {
        return;
    }
    for guard in guards {
        for loc in &mut guard.fail_locs {
            if let Some(slot) = loc.as_mut() {
                *slot = frame.spill_slot_index(*slot as u64) as usize;
            }
        }
    }
}

fn physical_fail_slot(guard: &GuardExit, index: usize) -> Option<usize> {
    if guard.fail_locs.is_empty() {
        return (index < guard.fail_arg_types.len()).then_some(index);
    }
    guard.fail_locs.get(index).copied().flatten()
}

/// Parked gcmap of this entry's Ref inputs at `spill_slot_ofs(k)`. Zero when
/// no input is a Ref.
fn realloc_entry_gcmap(frame: FrameGeometry, inputargs: &[InputArgRc], sink: usize) -> i64 {
    let sign = std::mem::size_of::<isize>();
    let mut indices = Vec::new();
    for (k, ia) in inputargs.iter().enumerate() {
        if ia.tp.get() != Type::Ref {
            continue;
        }
        let slot = frame.spill_slot_index(k as u64) as usize;
        indices.push(((FRAME_SLOT_BASE as usize + slot * 8) / sign) as u32);
    }
    if indices.is_empty() {
        return 0;
    }
    crate::release::park_gcmap(sink, gcmap_for_item_indices(&indices)) as i64
}

fn ref_spill_item_indices(guard: &GuardExit, sign: usize) -> Vec<u32> {
    let mut indices = Vec::new();
    for (i, ty) in guard.fail_arg_types.iter().enumerate() {
        if *ty != Type::Ref {
            continue;
        }
        let Some(slot) = physical_fail_slot(guard, i) else {
            continue;
        };
        indices.push(((FRAME_SLOT_BASE as usize + slot * 8) / sign) as u32);
    }
    indices
}

fn gcmap_for_item_indices(indices: &[u32]) -> Box<[usize]> {
    let bits_per_word = usize::BITS as usize;
    let num_words = indices
        .iter()
        .copied()
        .max()
        .map_or(1, |last| last as usize / bits_per_word + 1);
    let mut gcmap = vec![0usize; 1 + num_words];
    gcmap[0] = num_words;
    for &index in indices {
        let index = index as usize;
        gcmap[1 + index / bits_per_word] |= 1usize << (index % bits_per_word);
    }
    gcmap.into_boxed_slice()
}

/// `local 0` is the items base. Header pointer fields are wasm32 `i32`s:
/// the module always runs as wasm32, where a `GcRef` and a cell address
/// are four bytes (`emit_force_arm`'s `i32.store` of `jf_force_descr`).
fn emit_header_base(sink: &mut PeepSink<'_, '_>) {
    sink.local_get(0);
    sink.i32_const(majit_backend::jitframe::FIRST_ITEM_OFFSET as i32);
    sink.i32_sub();
}

fn emit_store_header_word(sink: &mut PeepSink<'_, '_>, offset: u64, value: usize) {
    emit_header_base(sink);
    sink.i32_const(value as i32);
    sink.i32_store(memarg(offset, 2));
}

/// Frame-entry dispatch stores `jf_descr` / `jf_gcmap` only after the cell
/// test has said no (`_build_failure_recovery`). `patch_jump_for_descr`
/// jumps to an attached bridge without writing either field. The dispatch
/// cell (`cells_base`) and the descr pair (`exit_table_base`) are different
/// words, so the pair address rides in `ident_local` until that test; the
/// low bit is `must_save_exception`. Identity 0 is FINISH (already stored)
/// or an exit that did not defer. `exit_table_base == 0` keeps storing the
/// fail index at offset 0 at the guard.
fn emit_recovery_header_from_identity(
    sink: &mut PeepSink<'_, '_>,
    ident_local: u32,
    addr_local: u32,
) {
    sink.local_get(ident_local);
    sink.if_(BlockType::Empty);
    sink.local_get(ident_local);
    sink.i32_const(!1i32);
    sink.i32_and();
    sink.local_set(addr_local);
    emit_header_base(sink);
    sink.local_get(addr_local);
    sink.i32_load(memarg(0, 2));
    sink.i32_store(memarg(majit_backend::jitframe::JF_DESCR_OFS as u64, 2));
    emit_header_base(sink);
    sink.local_get(addr_local);
    sink.i32_load(memarg(4, 2));
    sink.i32_store(memarg(majit_backend::jitframe::JF_GCMAP_OFS as u64, 2));
    sink.local_get(ident_local);
    sink.i32_const(1);
    sink.i32_and();
    sink.if_(BlockType::Empty);
    emit_store_guard_exc_raw(sink);
    sink.end();
    sink.end();
}

fn defers_recovery_header(dispatch: BridgeDispatch<'_>, op: &Op) -> bool {
    dispatch.exit_ident_local.is_some() && op.opcode != OpCode::Finish
}

fn emit_set_exit_identity(
    sink: &mut PeepSink<'_, '_>,
    dispatch: BridgeDispatch<'_>,
    op: &Op,
    guard_idx: u32,
) {
    let Some(ident_local) = dispatch.exit_ident_local else {
        return;
    };
    let local = (guard_idx - dispatch.fail_index_base) as usize;
    let exit_addr = dispatch
        .exit_table_base
        .wrapping_add((local * 2 * 4) as u32);
    debug_assert_eq!(
        exit_addr & 1,
        0,
        "exit-table pair must be even for the exc bit"
    );
    let exc = matches!(
        op.opcode,
        OpCode::GuardNoException | OpCode::GuardException | OpCode::GuardNotForced
    );
    sink.i32_const((exit_addr | u32::from(exc)) as i32);
    sink.local_set(ident_local);
}

/// Pair `local` of the exit table: word 0 is the descr cell, word 1 the gcmap.
/// Each word is a wasm32 pointer.
fn emit_load_exit_word(sink: &mut PeepSink<'_, '_>, table_base: u32, local: usize, word: usize) {
    let byte = (local * 2 + word) * 4;
    sink.i32_const(table_base as i32);
    if byte != 0 {
        sink.i32_const(byte as i32);
        sink.i32_add();
    }
    sink.i32_load(memarg(0, 2));
}

fn emit_store_loaded_header(
    sink: &mut PeepSink<'_, '_>,
    offset: u64,
    table_base: u32,
    local: usize,
    word: usize,
) {
    emit_header_base(sink);
    emit_load_exit_word(sink, table_base, local, word);
    sink.i32_store(memarg(offset, 2));
}

fn emit_guard_fail_index_store(
    sink: &mut PeepSink<'_, '_>,
    dispatch: BridgeDispatch<'_>,
    op: &Op,
    guard_idx: u32,
) {
    let local = (guard_idx - dispatch.fail_index_base) as usize;
    // Direct codegen tests pass frame address 0 and read the exit index at
    // offset 0. A real compile sets `exit_table_base` and stores the descr
    // cell in `jf_descr` plus the guard gcmap in `jf_gcmap`
    // (`_build_failure_recovery`).
    if dispatch.exit_table_base == 0 {
        sink.local_get(0);
        sink.i64_const(exit_index(op, guard_idx, dispatch.attached) as i64);
        sink.i64_store(mem64(0));
        return;
    }
    if op.opcode == OpCode::Finish
        && let Some(index) =
            crate::failguard::attached_finish_exit_index(&dispatch.attached, &op.getdescr())
    {
        emit_store_header_word(
            sink,
            majit_backend::jitframe::JF_DESCR_OFS as u64,
            crate::failguard::finish_cell_ptr(&dispatch.attached, index),
        );
    } else if dispatch.exit_table_base == 0 {
        emit_store_header_word(sink, majit_backend::jitframe::JF_DESCR_OFS as u64, 0);
    } else {
        emit_store_loaded_header(
            sink,
            majit_backend::jitframe::JF_DESCR_OFS as u64,
            dispatch.exit_table_base,
            local,
            0,
        );
    }
    if dispatch.exit_table_base == 0 {
        // A direct codegen test has no table. Storing 0 keeps the exit from
        // loading address 0 when the module is executed.
        emit_store_header_word(sink, majit_backend::jitframe::JF_GCMAP_OFS as u64, 0);
    } else {
        emit_store_loaded_header(
            sink,
            majit_backend::jitframe::JF_GCMAP_OFS as u64,
            dispatch.exit_table_base,
            local,
            1,
        );
    }
}

// ── Binary ops ──

#[derive(Clone, Copy, Debug)]
enum BinOp {
    I64Add,
    I64Sub,
    I64Mul,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrS,
    I64ShrU,
}

fn apply_binop(sink: &mut PeepSink<'_, '_>, op: BinOp) {
    match op {
        BinOp::I64Add => {
            sink.i64_add();
        }
        BinOp::I64Sub => {
            sink.i64_sub();
        }
        BinOp::I64Mul => {
            sink.i64_mul();
        }
        BinOp::I64And => {
            sink.i64_and();
        }
        BinOp::I64Or => {
            sink.i64_or();
        }
        BinOp::I64Xor => {
            sink.i64_xor();
        }
        BinOp::I64Shl => {
            sink.i64_shl();
        }
        BinOp::I64ShrS => {
            sink.i64_shr_s();
        }
        BinOp::I64ShrU => {
            sink.i64_shr_u();
        }
    }
}

fn emit_binop(sink: &mut PeepSink<'_, '_>, value_types: &ValueLocals, op: &Op, binop: BinOp) {
    let vi = op.pos().get().raw();
    if OpRef::raw_is_constant(vi) {
        return;
    }
    emit_resolve(sink, value_types, op.arg(0).to_opref());
    emit_resolve(sink, value_types, op.arg(1).to_opref());
    apply_binop(sink, binop);
    sink.local_set(value_types.local(vi));
}

/// `UintMulHigh`: high 64 bits of the unsigned 64×64→128 product. A host with
/// the wide-arithmetic proposal computes both words with `i64.mul_wide_u`.
/// Core wasm has only `i64.mul` (low 64 bits), so compute via the classic
/// 32-bit split there:
/// a = ah·2³²+al, b = bh·2³²+bl, with carry-safe intermediates
///   mid1 = ah·bl + (al·bl >> 32)
///   high = ah·bh + (mid1 >> 32) + ((al·bh + (mid1 & 0xFFFFFFFF)) >> 32)
/// Uses the five scratch locals reserved after the dense value-local range.
fn emit_umulhi(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    op: &Op,
    value_local_count: u32,
) {
    let vi = op.pos().get().raw();
    if OpRef::raw_is_constant(vi) {
        return;
    }
    emit_umulhi_to_local(
        sink,
        value_types,
        op,
        value_local_count,
        value_types.local(vi),
    );
}

fn emit_umulhi_to_local(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    op: &Op,
    value_local_count: u32,
    output_local: u32,
) {
    if sink.wide_arithmetic {
        emit_resolve(sink, value_types, op.arg(0).to_opref());
        emit_resolve(sink, value_types, op.arg(1).to_opref());
        // Pushes the low word, then the high word.
        sink.i64_mul_wide_u();
        sink.local_set(output_local);
        sink.drop();
        return;
    }
    const MASK32: i64 = 0xFFFF_FFFF;
    let al = value_local_count + 1;
    let ah = value_local_count + 2;
    let bl = value_local_count + 3;
    let bh = value_local_count + 4;
    let mid1 = value_local_count + 5;

    // al = a & 0xFFFFFFFF
    emit_resolve(sink, value_types, op.arg(0).to_opref());
    sink.i64_const(MASK32);
    sink.i64_and();
    sink.local_set(al);
    // ah = a >>u 32
    emit_resolve(sink, value_types, op.arg(0).to_opref());
    sink.i64_const(32);
    sink.i64_shr_u();
    sink.local_set(ah);
    // bl = b & 0xFFFFFFFF
    emit_resolve(sink, value_types, op.arg(1).to_opref());
    sink.i64_const(MASK32);
    sink.i64_and();
    sink.local_set(bl);
    // bh = b >>u 32
    emit_resolve(sink, value_types, op.arg(1).to_opref());
    sink.i64_const(32);
    sink.i64_shr_u();
    sink.local_set(bh);

    // mid1 = ah*bl + ((al*bl) >>u 32)
    sink.local_get(al);
    sink.local_get(bl);
    sink.i64_mul();
    sink.i64_const(32);
    sink.i64_shr_u();
    sink.local_get(ah);
    sink.local_get(bl);
    sink.i64_mul();
    sink.i64_add();
    sink.local_set(mid1);

    // high = ah*bh + (mid1 >>u 32) + ((al*bh + (mid1 & MASK32)) >>u 32)
    sink.local_get(ah);
    sink.local_get(bh);
    sink.i64_mul();
    sink.local_get(mid1);
    sink.i64_const(32);
    sink.i64_shr_u();
    sink.i64_add();
    sink.local_get(al);
    sink.local_get(bh);
    sink.i64_mul();
    sink.local_get(mid1);
    sink.i64_const(MASK32);
    sink.i64_and();
    sink.i64_add();
    sink.i64_const(32);
    sink.i64_shr_u();
    sink.i64_add();

    sink.local_set(output_local);
}

/// The overflow condition for `a + c` / `a - c` against a constant `c`, as
/// `(limit, greater_than)`: the operation overflows exactly when `a > limit`
/// (`greater_than`) or when `a < limit`. `None` means it cannot overflow.
///
/// The general form needs both operands and the result to compare sign bits.
/// Against a constant the same predicate is one comparison against a bound
/// folded here, which also drops the dependency on the result. Each bound is
/// taken from the opposite extreme, so none of them can itself overflow:
/// `MAX - c` only for `c > 0`, `MIN - c` only for `c < 0`, and so on.
fn ovf_const_bound(binop: BinOp, c: i64) -> Option<(i64, bool)> {
    use std::cmp::Ordering;
    match binop {
        BinOp::I64Add => match c.cmp(&0) {
            Ordering::Greater => Some((i64::MAX - c, true)),
            Ordering::Less => Some((i64::MIN - c, false)),
            Ordering::Equal => None,
        },
        BinOp::I64Sub => match c.cmp(&0) {
            Ordering::Greater => Some((i64::MIN + c, false)),
            Ordering::Less => Some((i64::MAX + c, true)),
            Ordering::Equal => None,
        },
        _ => None,
    }
}

/// The variable operand and constant operand of an add/sub whose overflow can
/// take the [`ovf_const_bound`] test. Addition is commutative, so either side
/// may supply the constant; for subtraction only the subtrahend does, since
/// `c - a` has a different bound shape and keeps the general form.
fn ovf_const_operand(op: &Op, binop: BinOp) -> Option<(OpRef, i64)> {
    let (a, b) = (op.arg(0).to_opref(), op.arg(1).to_opref());
    match binop {
        BinOp::I64Add if a.is_constant() && !b.is_constant() => Some((b, resolve_const_bits(a))),
        BinOp::I64Add | BinOp::I64Sub if !a.is_constant() && b.is_constant() => {
            Some((a, resolve_const_bits(b)))
        }
        _ => None,
    }
}

/// What an overflow op left for the guard that follows it.
enum OvfFlag {
    /// The op was constant-folded and emitted nothing; there is no flag.
    Absent,
    /// `ovf_flag_local` holds the flag — nonzero means the op overflowed.
    InLocal,
    /// The following guard's failure condition is on the stack as an i32,
    /// ready for `emit_guard_if_exit`.
    FusedCond,
    /// The overflow op already emitted the fused guard's `$ok`/`$fail` frame
    /// (`emit_guard_exit_after_fail_block`). The caller only advances
    /// `guard_idx` and skips the next op.
    FusedEmitted,
}

/// The comparison a fused guard makes on the overflow predicate.
/// `GuardNoOverflow` exits when the op overflowed and so takes the predicate as
/// it stands; `GuardOverflow` exits when it did not, and flipping the
/// comparison costs nothing where negating its result would cost an
/// instruction.
fn overflow_failure_cmp(cmp: CmpOp, fused_guard: OpCode) -> CmpOp {
    match fused_guard {
        OpCode::GuardNoOverflow => cmp,
        OpCode::GuardOverflow => match cmp {
            CmpOp::I64GtS => CmpOp::I64LeS,
            CmpOp::I64LtS => CmpOp::I64GeS,
            CmpOp::I64Ne => CmpOp::I64Eq,
            _ => unreachable!(
                "overflow comparison must be a constant bound or a sign-word inequality"
            ),
        },
        _ => unreachable!("overflow fusion requires an overflow guard"),
    }
}

/// `br_if 0` out of the enclosing block for each factor of `op` outside signed
/// 32-bit, as `i64.ne(i64.extend32_s(x), x)`. A square tests its factor once.
fn emit_br_if_not_signed32(sink: &mut PeepSink<'_, '_>, value_types: &ValueLocals, op: &Op) {
    let (a, b) = (op.arg(0).to_opref(), op.arg(1).to_opref());
    for arg in std::iter::once(a).chain((b != a).then_some(b)) {
        emit_resolve(sink, value_types, arg);
        sink.i64_extend32_s();
        emit_resolve(sink, value_types, arg);
        sink.i64_ne();
        sink.br_if(0);
    }
}

/// `smulhi`, from the unsigned high word, versus `result >>s 63`, leaving the two i64s for `apply_cmp`.
fn emit_mul_ovf_high_and_sign(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    op: &Op,
    value_local_count: u32,
    result_local: u32,
) {
    let high_local = value_local_count + 1;
    emit_umulhi_to_local(sink, value_types, op, value_local_count, high_local);
    sink.local_get(high_local);
    emit_resolve(sink, value_types, op.arg(0).to_opref());
    sink.i64_const(63);
    sink.i64_shr_s();
    emit_resolve(sink, value_types, op.arg(1).to_opref());
    sink.i64_and();
    sink.i64_sub();
    emit_resolve(sink, value_types, op.arg(1).to_opref());
    sink.i64_const(63);
    sink.i64_shr_s();
    emit_resolve(sink, value_types, op.arg(0).to_opref());
    sink.i64_and();
    sink.i64_sub();
    sink.local_get(result_local);
    sink.i64_const(63);
    sink.i64_shr_s();
}

/// Overflow binary op: stores the wrapping result in pos and either leaves the
/// overflow flag for a following guard or writes it to the scratch local.
fn emit_ovf_binop(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    op: &Op,
    binop: BinOp,
    value_local_count: u32,
    ovf_flag_local: u32,
    fused_guard: Option<OpCode>,
    fused_exit: Option<(&Op, u32, u32, BridgeDispatch<'_>)>,
) -> OvfFlag {
    let vi = op.pos().get().raw();
    if OpRef::raw_is_constant(vi) {
        return OvfFlag::Absent;
    }
    let result_local = value_types.local(vi);

    emit_resolve(sink, value_types, op.arg(0).to_opref());
    emit_resolve(sink, value_types, op.arg(1).to_opref());
    apply_binop(sink, binop);
    sink.local_set(result_local);

    if let Some((var, c)) = ovf_const_operand(op, binop) {
        match ovf_const_bound(binop, c) {
            Some((limit, greater_than)) => {
                let cmp = if greater_than {
                    CmpOp::I64GtS
                } else {
                    CmpOp::I64LtS
                };
                emit_resolve(sink, value_types, var);
                sink.i64_const(limit);
                if let Some(guard) = fused_guard {
                    apply_cmp(sink, overflow_failure_cmp(cmp, guard));
                    return OvfFlag::FusedCond;
                }
                apply_cmp(sink, cmp);
                sink.i64_extend_i32_u();
            }
            // Adding or subtracting zero: the flag stays live so the paired
            // guard still finds it, and folds against a constant zero. There
            // is no predicate to hand a fused guard, so this answers in the
            // local whether or not one was offered.
            None => {
                sink.i64_const(0);
            }
        }
        sink.local_set(ovf_flag_local);
        return OvfFlag::InLocal;
    }

    match binop {
        BinOp::I64Add => {
            // (a ^ result) & (b ^ result) — negative exactly when it overflowed
            emit_resolve(sink, value_types, op.arg(0).to_opref());
            sink.local_get(result_local);
            sink.i64_xor();
            emit_resolve(sink, value_types, op.arg(1).to_opref());
            sink.local_get(result_local);
            sink.i64_xor();
            sink.i64_and();
        }
        BinOp::I64Sub => {
            // (a ^ b) & (a ^ result) — negative exactly when it overflowed
            emit_resolve(sink, value_types, op.arg(0).to_opref());
            emit_resolve(sink, value_types, op.arg(1).to_opref());
            sink.i64_xor();
            emit_resolve(sink, value_types, op.arg(0).to_opref());
            sink.local_get(result_local);
            sink.i64_xor();
            sink.i64_and();
        }
        BinOp::I64Mul => {
            // Multiplying two signed-32-bit integers cannot overflow i64: the
            // largest magnitude is 2^62. This is the common Python-loop shape
            // (e.g. nested_loop's 0..19999 counters), and avoids expanding
            // every multiplication into a software 64x64->128 product. The
            // exact sign-extension checks preserve the full-width slow path
            // for every value outside that proven-safe domain.
            //
            // `i64.eq(extend32_s x, x)` plus `i32.and` plus `if (result i32)`
            // lowers to `sxtw`/`cmp`/`cset eq` twice, then `and`/`tst`.
            // `i64.ne` + `br_if` is the same test as `cmp`/`b.ne` without
            // materializing the bit. A fused overflow guard goes further:
            // both-fit is no overflow, so the fast path `br`s to `$ok` and
            // never yields a value; the slow arm's sign-word compare
            // `br_if`s to `$ok` or falls into the fail body.
            if let Some((guard, guard_idx, block_exit_depth, dispatch)) = fused_exit {
                emit_guard_exit_after_fail_block(
                    sink,
                    value_types,
                    guard_idx,
                    guard,
                    block_exit_depth,
                    dispatch,
                    |sink, value_types| {
                        sink.block(BlockType::Empty);
                        emit_br_if_not_signed32(sink, value_types, op);
                        if matches!(guard.opcode, OpCode::GuardNoOverflow) {
                            sink.br(2);
                        } else {
                            sink.br(1);
                        }
                        sink.end();
                        emit_mul_ovf_high_and_sign(
                            sink,
                            value_types,
                            op,
                            value_local_count,
                            result_local,
                        );
                        let success = match guard.opcode {
                            OpCode::GuardNoOverflow => CmpOp::I64Eq,
                            OpCode::GuardOverflow => CmpOp::I64Ne,
                            _ => unreachable!("overflow fusion requires an overflow guard"),
                        };
                        apply_cmp(sink, success);
                        sink.br_if(1);
                    },
                );
                return OvfFlag::FusedEmitted;
            }

            sink.block(BlockType::Result(ValType::I32));
            sink.block(BlockType::Empty);
            emit_br_if_not_signed32(sink, value_types, op);
            sink.i32_const(0);
            sink.br(1);
            sink.end();
            emit_mul_ovf_high_and_sign(sink, value_types, op, value_local_count, result_local);
            apply_cmp(sink, CmpOp::I64Ne);
            sink.end();
            sink.i64_extend_i32_u();
            sink.local_set(ovf_flag_local);
            return OvfFlag::InLocal;
        }
        _ => unreachable!("overflow emitter requires add, sub, or mul"),
    }

    // The sign bit of the word both arms left on the stack is the answer, so a
    // fused guard reads it with the comparison it was going to make anyway.
    if let Some(guard) = fused_guard {
        sink.i64_const(0);
        apply_cmp(sink, overflow_failure_cmp(CmpOp::I64LtS, guard));
        OvfFlag::FusedCond
    } else {
        sink.i64_const(63);
        sink.i64_shr_s();
        sink.local_set(ovf_flag_local);
        OvfFlag::InLocal
    }
}

// ── Comparison ops ──

#[derive(Clone, Copy)]
enum CmpOp {
    I64LtS,
    I64LeS,
    I64Eq,
    I64Ne,
    I64GtS,
    I64GeS,
    I64LtU,
    I64LeU,
    I64GtU,
    I64GeU,
}

fn apply_cmp(sink: &mut PeepSink<'_, '_>, op: CmpOp) {
    match op {
        CmpOp::I64LtS => {
            sink.i64_lt_s();
        }
        CmpOp::I64LeS => {
            sink.i64_le_s();
        }
        CmpOp::I64Eq => {
            sink.i64_eq();
        }
        CmpOp::I64Ne => {
            sink.i64_ne();
        }
        CmpOp::I64GtS => {
            sink.i64_gt_s();
        }
        CmpOp::I64GeS => {
            sink.i64_ge_s();
        }
        CmpOp::I64LtU => {
            sink.i64_lt_u();
        }
        CmpOp::I64LeU => {
            sink.i64_le_u();
        }
        CmpOp::I64GtU => {
            sink.i64_gt_u();
        }
        CmpOp::I64GeU => {
            sink.i64_ge_u();
        }
    }
}

// ── Float comparison helper ──

#[derive(Clone, Copy)]
enum FloatCmp {
    Lt,
    Le,
    Eq,
    Ne,
    Gt,
    Ge,
}

/// An op whose result is a 0/1 boolean produced by a single wasm comparison.
/// [`push_cond`] leaves that comparison's i32 on the operand stack; [`emit_cond`]
/// is the ordinary spelling that widens and binds it to the result local.
#[derive(Clone, Copy)]
enum CondKind {
    Int(CmpOp),
    Float(FloatCmp),
    IsTrue,
    IsZero,
}

fn cond_kind_of(opcode: OpCode) -> Option<CondKind> {
    Some(match opcode {
        // ── Integer comparisons (signed) ──
        OpCode::IntLt => CondKind::Int(CmpOp::I64LtS),
        OpCode::IntLe => CondKind::Int(CmpOp::I64LeS),
        OpCode::IntEq => CondKind::Int(CmpOp::I64Eq),
        OpCode::IntNe => CondKind::Int(CmpOp::I64Ne),
        OpCode::IntGt => CondKind::Int(CmpOp::I64GtS),
        OpCode::IntGe => CondKind::Int(CmpOp::I64GeS),
        // ── Integer comparisons (unsigned) ──
        OpCode::UintLt => CondKind::Int(CmpOp::I64LtU),
        OpCode::UintLe => CondKind::Int(CmpOp::I64LeU),
        OpCode::UintGt => CondKind::Int(CmpOp::I64GtU),
        OpCode::UintGe => CondKind::Int(CmpOp::I64GeU),
        // ── Pointer comparisons ──
        OpCode::PtrEq | OpCode::InstancePtrEq => CondKind::Int(CmpOp::I64Eq),
        OpCode::PtrNe | OpCode::InstancePtrNe => CondKind::Int(CmpOp::I64Ne),
        // ── Float comparisons ──
        OpCode::FloatLt => CondKind::Float(FloatCmp::Lt),
        OpCode::FloatLe => CondKind::Float(FloatCmp::Le),
        OpCode::FloatEq => CondKind::Float(FloatCmp::Eq),
        OpCode::FloatNe => CondKind::Float(FloatCmp::Ne),
        OpCode::FloatGt => CondKind::Float(FloatCmp::Gt),
        OpCode::FloatGe => CondKind::Float(FloatCmp::Ge),
        // ── Truth tests ──
        OpCode::IntIsTrue => CondKind::IsTrue,
        OpCode::IntIsZero => CondKind::IsZero,
        _ => return None,
    })
}

/// Push the comparison's i32 result (0 or 1) onto the operand stack.
fn push_cond(sink: &mut PeepSink<'_, '_>, value_types: &ValueLocals, op: &Op, kind: CondKind) {
    match kind {
        CondKind::Int(cmpop) => {
            emit_resolve(sink, value_types, op.arg(0).to_opref());
            emit_resolve(sink, value_types, op.arg(1).to_opref());
            apply_cmp(sink, cmpop);
        }
        CondKind::Float(cmp) => {
            emit_resolve_f64(sink, value_types, op.arg(0).to_opref());
            emit_resolve_f64(sink, value_types, op.arg(1).to_opref());
            match cmp {
                FloatCmp::Lt => {
                    sink.f64_lt();
                }
                FloatCmp::Le => {
                    sink.f64_le();
                }
                FloatCmp::Eq => {
                    sink.f64_eq();
                }
                FloatCmp::Ne => {
                    sink.f64_ne();
                }
                FloatCmp::Gt => {
                    sink.f64_gt();
                }
                FloatCmp::Ge => {
                    sink.f64_ge();
                }
            }
        }
        CondKind::IsTrue => {
            emit_resolve(sink, value_types, op.arg(0).to_opref());
            sink.i64_const(0);
            sink.i64_ne();
        }
        CondKind::IsZero => {
            emit_resolve(sink, value_types, op.arg(0).to_opref());
            sink.i64_eqz();
        }
    }
}

/// Push whether a fused GuardTrue/GuardFalse fails. Native backends invert the
/// integer condition code in place (`x86/assembler.py genop_guard_guard_true`); spelling the
/// inverse Wasm comparison directly avoids materialising `cmp; i32.eqz` at the
/// hot guard site. Float ordered comparisons deliberately keep `i32.eqz`:
/// their apparent inverse is not equivalent for NaN/unordered operands.
fn push_guard_failure_cond(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    op: &Op,
    kind: CondKind,
    guard_opcode: OpCode,
) {
    if matches!(
        guard_opcode,
        OpCode::GuardFalse | OpCode::VecGuardFalse | OpCode::GuardIsnull
    ) {
        push_cond(sink, value_types, op, kind);
        return;
    }
    debug_assert!(
        matches!(
            guard_opcode,
            OpCode::GuardTrue | OpCode::VecGuardTrue | OpCode::GuardNonnull
        ),
        "fused guard must be a boolean or nullness test"
    );
    let inverse = match kind {
        CondKind::Int(cmp) => Some(CondKind::Int(match cmp {
            CmpOp::I64LtS => CmpOp::I64GeS,
            CmpOp::I64LeS => CmpOp::I64GtS,
            CmpOp::I64Eq => CmpOp::I64Ne,
            CmpOp::I64Ne => CmpOp::I64Eq,
            CmpOp::I64GtS => CmpOp::I64LeS,
            CmpOp::I64GeS => CmpOp::I64LtS,
            CmpOp::I64LtU => CmpOp::I64GeU,
            CmpOp::I64LeU => CmpOp::I64GtU,
            CmpOp::I64GtU => CmpOp::I64LeU,
            CmpOp::I64GeU => CmpOp::I64LtU,
        })),
        CondKind::IsTrue => Some(CondKind::IsZero),
        CondKind::IsZero => Some(CondKind::IsTrue),
        CondKind::Float(_) => None,
    };
    if let Some(inverse) = inverse {
        push_cond(sink, value_types, op, inverse);
    } else {
        push_cond(sink, value_types, op, kind);
        sink.i32_eqz();
    }
}

fn emit_cond(sink: &mut PeepSink<'_, '_>, value_types: &ValueLocals, op: &Op, kind: CondKind) {
    let vi = op.pos().get().raw();
    if OpRef::raw_is_constant(vi) {
        return;
    }
    push_cond(sink, value_types, op, kind);
    sink.i64_extend_i32_u();
    sink.local_set(value_types.local(vi));
}

// ── Unary op helper ──

fn emit_unary_vi(
    sink: &mut PeepSink<'_, '_>,
    value_types: &ValueLocals,
    op: &Op,
    prefix: impl FnOnce(&mut PeepSink<'_, '_>),
    suffix: impl FnOnce(&mut PeepSink<'_, '_>),
) {
    let vi = op.pos().get().raw();
    if !OpRef::raw_is_constant(vi) {
        prefix(sink);
        emit_resolve(sink, value_types, op.arg(0).to_opref());
        suffix(sink);
        sink.local_set(value_types.local(vi));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu() -> crate::failguard::CpuTestGuard {
        crate::failguard::lock_cpu()
    }

    #[test]
    fn aligned_varsize_frame_bump_rejects_u32_overflow() {
        let _cpu = cpu();
        assert_eq!(aligned_varsize_frame_bump(20), Some(24));
        assert_eq!(aligned_varsize_frame_bump(0xffff_fffc), None);
    }

    #[test]
    fn site_map_marks_a_value_at_the_first_collecting_site_after_def() {
        // `get_gcmap` at site S names `site_live_homes`. `emit_store_site_homes`
        // writes `site_store_homes ⊆ site_live_homes` (`_sync_var_to_stack` /
        // `before_call`). A producer is dated at the first collecting site
        // after its def, so a value defined between two sites and live across
        // the second is marked at the second and not at the first.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let first = Op::new(OpCode::CallMallocNursery, &[rb(OpRef::const_int(32))]);
        first.pos().set(OpRef::ref_op(1));
        let second = Op::new(OpCode::CallMallocNursery, &[rb(OpRef::const_int(32))]);
        second.pos().set(OpRef::ref_op(2));
        let finish = Op::new(OpCode::Finish, &[rb(OpRef::ref_op(1))]);
        let ops = vec![first, second, finish];
        assert!(collecting_site(&ops[0]));
        assert!(collecting_site(&ops[1]));
        assert!(!collecting_site(&ops[2]));
        assert!(!collecting_site(&Op::new(OpCode::Jump, &[])));
        let inputargs: &[InputArgRc] = &[];
        let liveness = HomeLiveness::collect_with_regions(inputargs, &ops, &[]);
        let store_at = HomeStoreAt::build(inputargs, &ops, &[]);
        assert_eq!(store_at.threshold(1), 1);
        assert_eq!(store_at.threshold(2), i32::MAX);
        let ref_homes = RefHomes::collect(inputargs, &ops, true, &[], &[]);
        let h1 = ref_homes
            .home(OpRef::ref_op(1))
            .expect("r1 lives across the second malloc");
        assert!(ref_homes.home(OpRef::ref_op(2)).is_none());
        let at_first = site_live_homes(&ref_homes, &liveness, &store_at, &ops, &[], 0);
        let at_second = site_live_homes(&ref_homes, &liveness, &store_at, &ops, &[], 1);
        assert!(
            at_first.is_empty(),
            "the first site must not mark a home written only at the second: {at_first:?}"
        );
        assert_eq!(at_second, vec![(1, h1)]);
    }

    #[test]
    fn site_map_marks_a_label_arg_at_the_first_collecting_site_after_label() {
        // JUMP fall-through skips the resume loader, so a LABEL-arg home
        // holds the pre-JUMP value until the first collecting site after
        // that LABEL (`before_call` / `_sync_var_to_stack`). Dating at 0
        // (entry loader) would claim the home is already stored between
        // LABEL and that site. Per-LABEL dating puts the arg in the map
        // at the first collecting site, which is also where
        // `emit_store_site_homes` writes it.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let p0 = OpRef::input_arg_ref(0);
        let label = Op::new(OpCode::Label, &[rb(p0)]);
        let malloc = Op::new(OpCode::CallMallocNursery, &[rb(OpRef::const_int(32))]);
        malloc.pos().set(OpRef::ref_op(1));
        let finish = Op::new(OpCode::Finish, &[rb(p0)]);
        let ops = vec![label, malloc, finish];
        assert!(collecting_site(&ops[1]));
        let inputargs = vec![InputArg::from_type_rc(Type::Ref, 0)];
        let liveness = HomeLiveness::collect_with_regions(&inputargs, &ops, &[]);
        let store_at = HomeStoreAt::build(&inputargs, &ops, &[]);
        assert_eq!(
            store_at.threshold(0),
            0,
            "entry loader still dates inputs at 0"
        );
        assert!(
            !store_at.stored_before(0, 0),
            "the LABEL-arg home is not stored on JUMP fall-through at the LABEL"
        );
        assert!(
            store_at.stored_before(0, 1),
            "the first collecting site after LABEL stores the LABEL arg"
        );
        let ref_homes = RefHomes::collect(&inputargs, &ops, true, &[], &[]);
        let h0 = ref_homes.home(p0).expect("p0 lives across the malloc");
        let at_label = site_live_homes(&ref_homes, &liveness, &store_at, &ops, &[], 0);
        let at_malloc = site_live_homes(&ref_homes, &liveness, &store_at, &ops, &[], 1);
        assert!(
            at_label.is_empty(),
            "LABEL is not a collecting site: {at_label:?}"
        );
        assert_eq!(
            at_malloc,
            vec![(0, h0)],
            "the malloc site map names the LABEL arg that site stores"
        );
    }

    #[test]
    fn site_map_skips_check_memory_error_between_def_and_collect() {
        // CheckMemoryError sits in the CALL range and has no descr, so
        // call_can_collect is true, but the arm is an inline null test, not
        // a safepoint (`assembler.py` genop_discard_check_memory_error).
        // Dating and the interned map must skip it and use the next real
        // collecting site (CallMayForceN here).
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let malloc = Op::new(OpCode::CallMallocNursery, &[rb(OpRef::const_int(32))]);
        malloc.pos().set(OpRef::ref_op(1));
        let check = Op::new(OpCode::CheckMemoryError, &[rb(OpRef::ref_op(1))]);
        let force = Op::new(
            OpCode::CallMayForceN,
            &[rb(OpRef::const_int(2)), rb(OpRef::ref_op(1))],
        );
        let finish = Op::new(OpCode::Finish, &[rb(OpRef::ref_op(1))]);
        let ops = vec![malloc, check, force, finish];
        assert!(collecting_site(&ops[0]));
        assert!(!collecting_site(&ops[1]));
        assert!(collecting_site(&ops[2]));
        assert!(!collecting_site(&Op::new(OpCode::RecordKnownResult, &[])));
        let inputargs: &[InputArgRc] = &[];
        let liveness = HomeLiveness::collect_with_regions(inputargs, &ops, &[]);
        let store_at = HomeStoreAt::build(inputargs, &ops, &[]);
        assert_eq!(
            store_at.threshold(1),
            2,
            "r1 is dated at CallMayForceN, not at CheckMemoryError"
        );
        assert!(
            !store_at.stored_before(1, 1),
            "CheckMemoryError does not store r1"
        );
        assert!(
            store_at.stored_before(1, 2),
            "CallMayForceN is the first collecting site after def"
        );
        let ref_homes = RefHomes::collect(inputargs, &ops, true, &[], &[]);
        let h1 = ref_homes
            .home(OpRef::ref_op(1))
            .expect("r1 lives across CallMayForceN");
        let at_check = site_live_homes(&ref_homes, &liveness, &store_at, &ops, &[], 1);
        let at_force = site_live_homes(&ref_homes, &liveness, &store_at, &ops, &[], 2);
        assert!(
            at_check.is_empty(),
            "CheckMemoryError must intern no map: {at_check:?}"
        );
        assert_eq!(at_force, vec![(1, h1)]);
    }

    #[test]
    fn site_map_skips_check_memory_error_between_label_and_collect() {
        // JUMP fall-through skips the resume loader. A CheckMemoryError
        // between LABEL and the first malloc is not that malloc's
        // `before_call` store, so the LABEL overlay must date at the malloc.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let p0 = OpRef::input_arg_ref(0);
        let label = Op::new(OpCode::Label, &[rb(p0)]);
        let check = Op::new(OpCode::CheckMemoryError, &[rb(OpRef::const_int(1))]);
        let malloc = Op::new(OpCode::CallMallocNursery, &[rb(OpRef::const_int(32))]);
        malloc.pos().set(OpRef::ref_op(1));
        let finish = Op::new(OpCode::Finish, &[rb(p0)]);
        let ops = vec![label, check, malloc, finish];
        assert!(!collecting_site(&ops[1]));
        assert!(collecting_site(&ops[2]));
        let inputargs = vec![InputArg::from_type_rc(Type::Ref, 0)];
        let liveness = HomeLiveness::collect_with_regions(&inputargs, &ops, &[]);
        let store_at = HomeStoreAt::build(&inputargs, &ops, &[]);
        assert_eq!(
            store_at.threshold(0),
            0,
            "entry loader still dates inputs at 0"
        );
        assert!(
            !store_at.stored_before(0, 1),
            "CheckMemoryError is not the first collecting site after LABEL"
        );
        assert!(
            store_at.stored_before(0, 2),
            "the malloc after CheckMemoryError stores the LABEL arg"
        );
        let ref_homes = RefHomes::collect(&inputargs, &ops, true, &[], &[]);
        let h0 = ref_homes.home(p0).expect("p0 lives across the malloc");
        let at_check = site_live_homes(&ref_homes, &liveness, &store_at, &ops, &[], 1);
        let at_malloc = site_live_homes(&ref_homes, &liveness, &store_at, &ops, &[], 2);
        assert!(
            at_check.is_empty(),
            "CheckMemoryError must intern no map: {at_check:?}"
        );
        assert_eq!(
            at_malloc,
            vec![(0, h0)],
            "the malloc site map names the LABEL arg that site stores"
        );
    }

    fn force_call_op(pos: u32, arena: &CompileArena) -> Op {
        use majit_ir::forwarding::bound_operand_from_opref;
        let call = Op::new(
            OpCode::CallMayForceI,
            &[bound_operand_from_opref(OpRef::const_int(42), arena)],
        );
        call.pos().set(OpRef::int_op(pos));
        call
    }

    fn malloc_op(pos: u32, arena: &CompileArena) -> Op {
        use majit_ir::forwarding::bound_operand_from_opref;
        let op = Op::new(
            OpCode::CallMallocNursery,
            &[bound_operand_from_opref(OpRef::const_int(32), arena)],
        );
        op.pos().set(OpRef::ref_op(pos));
        op
    }

    fn live_and_store_homes(
        inputargs: &[InputArgRc],
        ops: &[Op],
        regions: &[InlinedRegionSpan],
        nursery: bool,
    ) -> (Vec<Vec<(u32, u32)>>, Vec<Vec<(u32, u32)>>) {
        let (live, store, _) = live_store_and_exit_homes(inputargs, ops, regions, nursery);
        (live, store)
    }

    fn live_store_and_exit_homes(
        inputargs: &[InputArgRc],
        ops: &[Op],
        regions: &[InlinedRegionSpan],
        nursery: bool,
    ) -> (
        Vec<Vec<(u32, u32)>>,
        Vec<Vec<(u32, u32)>>,
        Vec<Vec<(u32, u32)>>,
    ) {
        let liveness = HomeLiveness::collect_with_regions(inputargs, ops, regions);
        let store_at = HomeStoreAt::build(inputargs, ops, regions);
        let ref_homes = RefHomes::collect(inputargs, ops, true, &[], regions);
        let mut site_homes = Vec::with_capacity(ops.len());
        for at in 0..ops.len() {
            if collecting_site(&ops[at]) {
                site_homes.push(site_live_homes(
                    &ref_homes, &liveness, &store_at, ops, regions, at,
                ));
            } else {
                site_homes.push(Vec::new());
            }
        }
        let num_vars = collect_guards_and_vars(inputargs, ops).1;
        let value_types = ValueLocals::collect(inputargs, ops, num_vars, 1);
        let (store, exits) =
            build_site_store_homes(ops, &site_homes, regions, &ref_homes, &value_types, nursery);
        (site_homes, store, exits)
    }

    #[test]
    fn exit_store_homes_skips_a_fail_arg_already_in_its_home() {
        // Guard, call, guard, LABEL, guard. p0's home is written at the call
        // only, and a LABEL ends the scope.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let p0 = OpRef::input_arg_ref(0);
        let guard = || {
            let guard = Op::new(OpCode::GuardNonnull, &[rb(p0)]);
            guard.setfailargs(vec![rb(p0)].into());
            guard
        };
        let ops = vec![
            guard(),
            force_call_op(1, &arena),
            guard(),
            malloc_op(2, &arena),
            guard(),
            Op::new(OpCode::Label, &[]),
            guard(),
            force_call_op(3, &arena),
            Op::new(OpCode::Finish, &[rb(p0)]),
        ];
        let inputargs = vec![InputArg::from_type_rc(Type::Ref, 0)];
        let (live, _, exits) = live_store_and_exit_homes(&inputargs, &ops, &[], true);
        let home = live[1].clone();
        assert_eq!(home.len(), 1, "p0 is site-live at the call");
        let none = Vec::new();
        assert_eq!(exits[..4], [home.clone(), none.clone(), none, home]);
        assert_eq!(exits.len(), 5, "one entry per exit, the FINISH included");
    }

    #[test]
    fn site_store_homes_skips_a_ref_already_stored_on_the_straight_line() {
        // Two unconditional CallMayForce sites, input Ref live across both.
        // `_sync_var_to_stack` / `before_call`: the second site's gcmap still
        // names the home; only the STORE is skipped.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let p0 = OpRef::input_arg_ref(0);
        let ops = vec![
            force_call_op(1, &arena),
            force_call_op(2, &arena),
            Op::new(OpCode::Finish, &[rb(p0)]),
        ];
        let inputargs = vec![InputArg::from_type_rc(Type::Ref, 0)];
        let (live, store) = live_and_store_homes(&inputargs, &ops, &[], false);
        assert_eq!(live[0].len(), 1, "p0 is site-live at the first call");
        assert_eq!(
            live[1], live[0],
            "gcmap/reload set is unchanged at the second call"
        );
        assert_eq!(store[0], live[0], "the first unconditional site stores p0");
        assert!(
            store[1].is_empty(),
            "the second site skips the already-clean home: {store:?}"
        );
    }

    #[test]
    fn site_store_homes_malloc_overflow_does_not_make_a_home_clean() {
        // Call, inlined malloc (overflow arm only), call. p0 is clean from
        // the first call so the second skips it; the malloc result is born
        // after the first call and is stored at the second.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let p0 = OpRef::input_arg_ref(0);
        let r2 = OpRef::ref_op(2);
        let ops = vec![
            force_call_op(1, &arena),
            malloc_op(2, &arena),
            force_call_op(3, &arena),
            Op::new(OpCode::Finish, &[rb(p0), rb(r2)]),
        ];
        let inputargs = vec![InputArg::from_type_rc(Type::Ref, 0)];
        assert!(
            !site_store_runs_unconditionally(&ops[1], true),
            "inlined CallMallocNursery stores only on the overflow arm"
        );
        let (live, store) = live_and_store_homes(&inputargs, &ops, &[], true);
        let p0_pair = live[0][0];
        assert_eq!(store[0], vec![p0_pair]);
        assert!(
            !store[1].contains(&p0_pair),
            "overflow arm may skip a home already clean from the first call"
        );
        assert!(
            live[2].contains(&p0_pair),
            "the second call's gcmap still marks p0"
        );
        assert!(
            !store[2].contains(&p0_pair),
            "p0 stays clean across the conditional malloc: {store:?}"
        );
        let r2_pair = live[2]
            .iter()
            .copied()
            .find(|&(raw, _)| raw == 2)
            .expect("r2 is site-live at the second call");
        assert!(
            store[2].contains(&r2_pair),
            "r2 is defined after the first call and must be stored at the second: {store:?}"
        );
    }

    #[test]
    fn site_store_homes_label_ends_the_scope_for_every_value() {
        // A LABEL with no args still ends the clean scope (JUMP fall-through
        // rebinds label args; dating already treats a LABEL as a rebinding
        // point). Simplest safe rule: every value, not just the args.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let p0 = OpRef::input_arg_ref(0);
        let ops = vec![
            force_call_op(1, &arena),
            Op::new(OpCode::Label, &[]),
            force_call_op(2, &arena),
            Op::new(OpCode::Finish, &[rb(p0)]),
        ];
        let inputargs = vec![InputArg::from_type_rc(Type::Ref, 0)];
        let (live, store) = live_and_store_homes(&inputargs, &ops, &[], false);
        assert_eq!(live[0].len(), 1);
        assert_eq!(live[2], live[0]);
        assert_eq!(store[0], live[0]);
        assert_eq!(
            store[2], live[2],
            "the call after LABEL stores p0 again: {store:?}"
        );
    }

    #[test]
    fn site_store_homes_region_start_ends_the_scope() {
        // An inlined region is a separate entry: the region move writes
        // locals only, so a region start drops every clean pair even when
        // `site_live_homes` still names the same (raw, h) at both sites.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let p0 = OpRef::input_arg_ref(0);
        let ops = vec![
            force_call_op(1, &arena),
            malloc_op(2, &arena),
            Op::new(OpCode::Finish, &[rb(p0)]),
        ];
        let inputargs = vec![InputArg::from_type_rc(Type::Ref, 0)];
        let num_vars = collect_guards_and_vars(&inputargs, &ops).1;
        let value_types = ValueLocals::collect(&inputargs, &ops, num_vars, 1);
        let pair = (0, 0);
        let site_homes = vec![vec![pair], vec![pair], Vec::new()];
        let ref_homes = RefHomes::collect(&inputargs, &ops, true, &[], &[]);
        let (without, _) =
            build_site_store_homes(&ops, &site_homes, &[], &ref_homes, &value_types, false);
        assert_eq!(without[0], vec![pair]);
        assert!(
            without[1].is_empty(),
            "without a region the second site skips the clean home"
        );
        let regions = [InlinedRegionSpan {
            param_dispatch: false,
            gc_table_base: 0,
            ops_start: 1,
            inputarg_ids: vec![0],
        }];
        let (with, _) =
            build_site_store_homes(&ops, &site_homes, &regions, &ref_homes, &value_types, false);
        assert_eq!(with[0], vec![pair]);
        assert_eq!(
            with[1],
            vec![pair],
            "a region live-in is stored at the first in-region site"
        );
    }

    #[test]
    fn value_id_space_skips_void_count() {
        // Value boxes are opencoder `_index`; voids are `_count` and must
        // not widen the wasm local namespace to the all-ops sequence.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let inputargs = vec![InputArg::from_type_rc(Type::Int, 0)];
        let guard = Op::new(OpCode::GuardTrue, &[rb(OpRef::input_arg_int(0))]);
        guard.pos().set(OpRef::void_op(1));
        guard.setfailargs(vec![].into());
        let add = Op::new(
            OpCode::IntAdd,
            &[rb(OpRef::input_arg_int(0)), rb(OpRef::const_int(1))],
        );
        add.pos().set(OpRef::int_op(1));
        let finish = Op::new(OpCode::Finish, &[rb(OpRef::int_op(1))]);
        finish.pos().set(OpRef::void_op(3));
        let ops = vec![guard, add, finish];
        assert_eq!(value_id_end(&inputargs, &ops), 2);
        assert_eq!(collect_guards_and_vars(&inputargs, &ops).1, 2);
    }

    #[test]
    fn param_dispatch_arity_uses_exit_fail_args_for_finish_and_guards() {
        // FINISH is not GuardResOp: getfailargs() is None, while the exit
        // writes getarglist() (`genop_finish` / `exit_fail_args`). A guard
        // reads getfailargs() (`locs_for_fail`).
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let i0 = rb(OpRef::input_arg_int(0));
        let finish = Op::new(OpCode::Finish, std::slice::from_ref(&i0));
        assert!(finish.getfailargs().is_none());
        assert_eq!(exit_fail_args(&finish).len(), 1);
        assert_eq!(live_exit_fail_args(&finish).len(), 1);
        assert_eq!(
            live_exit_fail_args(&finish).len(),
            live_fail_arg_count(finish.getdescr().as_ref(), exit_fail_args(&finish).len()),
        );

        let guard = Op::new(OpCode::GuardTrue, std::slice::from_ref(&i0));
        guard.setfailargs(vec![i0.clone()].into());
        assert_eq!(live_exit_fail_args(&guard).len(), 1);

        let inputargs = vec![InputArg::from_type_rc(Type::Int, 0)];
        let ops = vec![guard, finish];
        let inputs = ModuleBuildInputs {
            inputargs,
            arg_producers: arg_producers(&ops),
            arg_inputargs: arg_inputargs(&ops),
            ops,
            inlined_bridges: Vec::new(),
            vtable_offset: Some(0),
            classptr_to_typeid: IndexMap::new(),
            guard_gc_type_info: GuardGcTypeInfo::default(),
            alloc: AllocHelpers::default(),
            wb: WriteBarrierHelpers::for_current_gc(0, 0),
            nursery: None,
            invalidated_flag_addr: 0,
            gc_table_base: 0,
            gc_const_keys: Vec::new(),
            fail_index_base: 0,
            bridge_cells_base: 4,
            guard_cell_addrs: Vec::new(),
            bridge_entry_arity: None,
            bridge_param_dispatch: true,
            trace_entry_census: None,
            wide_arithmetic: false,
            inline_trip: None,
            external_jump_slot: 0,
            external_jump_wide_slot: 0,
            external_jump_wide_arity: 0,
            frozen_label_param_arity: None,
            external_jump_key: 0,
            frame: FrameGeometry::fixed(),
            ca: CaParams::default(),
            arena: Rc::clone(&arena),
        };
        build_wasm_module(&inputs).expect("FINISH getarglist arity must find a param type");
    }

    #[test]
    #[should_panic(expected = "GuardTrue reached the backend without fail args")]
    fn absent_guard_fail_args_are_malformed() {
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let i0 = rb(OpRef::input_arg_int(0));
        let guard_no_fa = Op::new(OpCode::GuardTrue, std::slice::from_ref(&i0));
        assert!(guard_no_fa.getfailargs().is_none());
        let _ = exit_fail_args(&guard_no_fa);
    }

    #[test]
    fn void_count_does_not_claim_a_colliding_float_local() {
        // A later VoidOp(_count) must not retag the FloatOp(_index) that
        // already owns that payload; the wasm local stays f64.
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let inputargs = vec![InputArg::from_type_rc(Type::Float, 0)];
        let add = Op::new(
            OpCode::FloatAdd,
            &[rb(OpRef::input_arg_float(0)), rb(OpRef::input_arg_float(0))],
        );
        add.pos().set(OpRef::float_op(1));
        let guard = Op::new(OpCode::GuardTrue, &[rb(OpRef::const_int(1))]);
        guard.pos().set(OpRef::void_op(1));
        guard.setfailargs(vec![].into());
        let finish = Op::new(OpCode::Finish, &[rb(OpRef::float_op(1))]);
        finish.pos().set(OpRef::void_op(3));
        let ops = vec![add, guard, finish];
        let num_vars = collect_guards_and_vars(&inputargs, &ops).1;
        let locals = ValueLocals::collect(&inputargs, &ops, num_vars, 1);
        assert_eq!(locals.ty(1), ValType::F64);
        assert_eq!(num_vars, 2);
    }

    #[test]
    fn jump_phi_coalesces_new_onto_dead_label_slot() {
        let _cpu = cpu();
        use majit_ir::descr::SimpleSizeDescr;
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let descr: majit_ir::DescrRef = std::sync::Arc::new(SimpleSizeDescr::new(0, 24, 1));
        let p0 = OpRef::input_arg_ref(0);
        let label = Op::new(OpCode::Label, &[rb(p0)]);
        label.setdescr(descr.clone());
        let new = Op::new(OpCode::NewWithVtable, &[]);
        new.pos().set(OpRef::ref_op(10));
        new.setdescr(descr.clone());
        let jump = Op::new(OpCode::Jump, &[rb(OpRef::ref_op(10))]);
        jump.setdescr(descr);
        let ops = vec![label, new, jump];
        assert_eq!(jump_phi_coalesce_pairs(&ops), vec![(10, 0)]);
        let inputargs = vec![InputArg::from_type_rc(Type::Ref, 0)];
        let locals = ValueLocals::collect(&inputargs, &ops, 16, 1);
        assert_eq!(
            locals.local(10),
            locals.local(0),
            "New that only closes the JUMP must share the LABEL local"
        );
    }

    #[test]
    fn loop_invariant_keeps_its_local_across_the_backedge() {
        let _cpu = cpu();
        use majit_ir::descr::SimpleSizeDescr;
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let descr: majit_ir::DescrRef = std::sync::Arc::new(SimpleSizeDescr::new(0, 24, 1));
        let label = Op::new(OpCode::Label, &[]);
        label.setdescr(descr.clone());
        let use_inv = Op::new(
            OpCode::IntAdd,
            &[rb(OpRef::input_arg_int(0)), rb(OpRef::const_int(1))],
        );
        use_inv.pos().set(OpRef::int_op(2));
        let later = Op::new(
            OpCode::IntAdd,
            &[rb(OpRef::int_op(2)), rb(OpRef::const_int(1))],
        );
        later.pos().set(OpRef::int_op(3));
        let jump = Op::new(OpCode::Jump, &[]);
        jump.setdescr(descr);
        let ops = vec![label, use_inv, later, jump];
        let inputargs = vec![InputArg::from_type_rc(Type::Int, 0)];
        let locals = ValueLocals::collect(&inputargs, &ops, 16, 1);
        assert_ne!(
            locals.local(0),
            locals.local(3),
            "a body result must not reuse a loop invariant's local"
        );
    }

    #[test]
    fn jump_phi_does_not_coalesce_jump_arg_defined_before_label() {
        let _cpu = cpu();
        use majit_ir::descr::SimpleSizeDescr;
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let descr: majit_ir::DescrRef = std::sync::Arc::new(SimpleSizeDescr::new(0, 24, 1));
        let p0 = OpRef::input_arg_ref(0);
        let new = Op::new(OpCode::NewWithVtable, &[]);
        new.pos().set(OpRef::ref_op(10));
        new.setdescr(descr.clone());
        let label = Op::new(OpCode::Label, &[rb(p0)]);
        label.setdescr(descr.clone());
        let keep = Op::new(OpCode::GuardNonnull, &[rb(p0)]);
        keep.setfailargs(vec![rb(OpRef::ref_op(10)), rb(p0)].into());
        let jump = Op::new(OpCode::Jump, &[rb(OpRef::ref_op(10))]);
        jump.setdescr(descr);
        let ops = vec![new, label, keep, jump];
        let liveness = HomeLiveness::collect_with_regions(&[], &ops, &[]);
        let def_j = liveness.defined_at(10);
        let def_l = liveness.defined_at(0);
        assert!(
            def_j <= def_l,
            "JUMP arg defined at {def_j} must precede LABEL arg at {def_l}"
        );
        assert!(
            !liveness.live_across(0, def_j as usize),
            "one-way live_across(lid, def_j) misses a JUMP arg defined before the LABEL"
        );
        assert!(
            def_l >= 0 && liveness.live_across(10, def_l as usize),
            "JUMP arg defined before LABEL and read after it is live_across the LABEL"
        );
        assert!(
            jump_phi_coalesce_pairs(&ops).is_empty(),
            "JUMP arg defined before LABEL must not share the LABEL home"
        );
    }

    #[test]
    fn jump_phi_does_not_coalesce_when_label_slot_is_still_live() {
        let _cpu = cpu();
        use majit_ir::descr::SimpleSizeDescr;
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let descr: majit_ir::DescrRef = std::sync::Arc::new(SimpleSizeDescr::new(0, 24, 1));
        let p0 = OpRef::input_arg_ref(0);
        let label = Op::new(OpCode::Label, &[rb(p0)]);
        label.setdescr(descr.clone());
        let new = Op::new(OpCode::NewWithVtable, &[]);
        new.pos().set(OpRef::ref_op(10));
        new.setdescr(descr.clone());
        let keep = Op::new(OpCode::GuardNonnull, &[rb(p0)]);
        let jump = Op::new(OpCode::Jump, &[rb(OpRef::ref_op(10))]);
        jump.setdescr(descr);
        let ops = vec![label, new, keep, jump];
        assert!(
            jump_phi_coalesce_pairs(&ops).is_empty(),
            "LABEL slot still read after the New must keep its own local"
        );
    }

    #[test]
    fn jump_phi_does_not_coalesce_swapped_label_args() {
        let _cpu = cpu();
        use majit_ir::descr::SimpleSizeDescr;
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let descr: majit_ir::DescrRef = std::sync::Arc::new(SimpleSizeDescr::new(0, 24, 1));
        let p0 = OpRef::input_arg_ref(0);
        let p1 = OpRef::input_arg_ref(1);
        let label = Op::new(OpCode::Label, &[rb(p0), rb(p1)]);
        label.setdescr(descr.clone());
        let jump = Op::new(OpCode::Jump, &[rb(p1), rb(p0)]);
        jump.setdescr(descr);
        let ops = vec![label, jump];
        assert!(
            jump_phi_coalesce_pairs(&ops).is_empty(),
            "JUMP(p1, p0) onto LABEL(p0, p1) must not alias the two phis"
        );
    }

    #[test]
    fn jump_phi_does_not_coalesce_rotated_label_args() {
        let _cpu = cpu();
        use majit_ir::descr::SimpleSizeDescr;
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let descr: majit_ir::DescrRef = std::sync::Arc::new(SimpleSizeDescr::new(0, 24, 1));
        let p0 = OpRef::input_arg_ref(0);
        let p1 = OpRef::input_arg_ref(1);
        let p2 = OpRef::input_arg_ref(2);
        let label = Op::new(OpCode::Label, &[rb(p0), rb(p1), rb(p2)]);
        label.setdescr(descr.clone());
        let jump = Op::new(OpCode::Jump, &[rb(p1), rb(p2), rb(p0)]);
        jump.setdescr(descr);
        let ops = vec![label, jump];
        assert!(
            jump_phi_coalesce_pairs(&ops).is_empty(),
            "JUMP(p1, p2, p0) onto LABEL(p0, p1, p2) must not alias the rotate"
        );
    }

    #[test]
    fn ref_homes_keep_distinct_slots_for_swapped_label_args() {
        let _cpu = cpu();
        use majit_ir::descr::SimpleSizeDescr;
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let descr: majit_ir::DescrRef = std::sync::Arc::new(SimpleSizeDescr::new(0, 24, 1));
        let p0 = OpRef::input_arg_ref(0);
        let p1 = OpRef::input_arg_ref(1);
        let label = Op::new(OpCode::Label, &[rb(p0), rb(p1)]);
        label.setdescr(descr.clone());
        let new = Op::new(OpCode::NewWithVtable, &[]);
        new.pos().set(OpRef::ref_op(10));
        new.setdescr(descr.clone());
        let jump = Op::new(OpCode::Jump, &[rb(p1), rb(p0)]);
        jump.setdescr(descr);
        let ops = vec![label, new, jump];
        let inputargs = vec![
            InputArg::from_type_rc(Type::Ref, 0),
            InputArg::from_type_rc(Type::Ref, 1),
        ];
        let homes = RefHomes::collect(&inputargs, &ops, true, &[], &[]);
        let h0 = homes.home(p0).expect("p0 lives across NewWithVtable");
        let h1 = homes.home(p1).expect("p1 lives across NewWithVtable");
        assert_ne!(h0, h1, "swapped LABEL refs must keep distinct GC homes");
    }

    fn ref_new(id: u32) -> Op {
        use majit_ir::descr::SimpleSizeDescr;
        let op = Op::new(OpCode::NewWithVtable, &[]);
        op.pos().set(OpRef::ref_op(id));
        op.setdescr(std::sync::Arc::new(SimpleSizeDescr::new(0, 24, 1)));
        op
    }

    fn ptr_eq(a: u32, b: u32, result: u32, arena: &CompileArena) -> Op {
        use majit_ir::forwarding::bound_operand_from_opref;
        let eq = Op::new(
            OpCode::PtrEq,
            &[
                bound_operand_from_opref(OpRef::ref_op(a), arena),
                bound_operand_from_opref(OpRef::ref_op(b), arena),
            ],
        );
        eq.pos().set(OpRef::int_op(result));
        eq
    }

    /// FINISH reading `ids`, so the operations that produce them are not dead.
    fn finish_reading(ids: &[u32], arena: &CompileArena) -> Op {
        use majit_ir::forwarding::bound_operand_from_opref;
        let args: Vec<_> = ids
            .iter()
            .map(|&id| bound_operand_from_opref(OpRef::int_op(id), arena))
            .collect();
        Op::new(OpCode::Finish, &args)
    }

    #[test]
    fn an_unread_op_without_side_effects_is_dead() {
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let token = |id| {
            let op = Op::new(OpCode::ForceToken, &[]);
            op.pos().set(OpRef::ref_op(id));
            op
        };
        let guard = Op::new(
            OpCode::GuardTrue,
            &[bound_operand_from_opref(OpRef::int_op(21), &arena)],
        );
        guard.setfailargs(vec![bound_operand_from_opref(OpRef::ref_op(12), &arena)].into());
        // r10 feeds only the unread i20; r11 is read by i21, r12 by the guard.
        let mut ops = vec![
            token(10),
            ptr_eq(10, 10, 20, &arena),
            token(11),
            token(12),
            ptr_eq(11, 11, 21, &arena),
            guard,
            ref_new(13),
        ];
        // A call stays even when nothing reads its result.
        let call = Op::new(OpCode::CallI, &[]);
        call.pos().set(OpRef::int_op(22));
        ops.push(call);
        let liveness = HomeLiveness::collect_with_regions(&[], &ops, &[]);
        let kept: Vec<OpRef> = ops
            .iter()
            .filter(|op| !liveness.is_dead(op))
            .map(|op| op.pos().get())
            .collect();
        assert_eq!(
            kept,
            [
                OpRef::ref_op(11),
                OpRef::ref_op(12),
                OpRef::int_op(21),
                ops[5].pos().get(),
                OpRef::int_op(22),
            ]
        );
    }

    #[test]
    fn an_owner_op_read_only_in_an_appended_region_is_not_dead() {
        let _cpu = cpu();
        let arena = CompileArena::new();
        let ops = vec![
            ref_new(10),
            ref_new(11),
            Op::new(OpCode::Finish, &[]),
            ptr_eq(10, 10, 20, &arena),
            finish_reading(&[20], &arena),
        ];
        let region = InlinedRegionSpan {
            ops_start: 3,
            param_dispatch: false,
            gc_table_base: 0,
            inputarg_ids: Vec::new(),
        };
        let liveness = HomeLiveness::collect_with_regions(&[], &ops, &[region]);
        assert!(!liveness.is_dead(&ops[0]));
        assert!(liveness.is_dead(&ops[1]));
        // The region's read does not carry r10 across the owner's own ops.
        assert!(!liveness.live_across(10, 1));
    }

    #[test]
    fn ref_homes_reuse_disjoint_live_intervals() {
        let _cpu = cpu();
        let arena = CompileArena::new();
        // r10 live across dummy 100; r20 live across dummy 101; intervals
        // [0,2] and [3,5] do not overlap, so they share one recycled home.
        let ops = vec![
            ref_new(10),
            ref_new(100),
            ptr_eq(10, 10, 11, &arena),
            ref_new(20),
            ref_new(101),
            ptr_eq(20, 20, 21, &arena),
            finish_reading(&[11, 21], &arena),
        ];
        assert_eq!(count_ref_homes(&[], &ops), 1);
        let homes = RefHomes::collect(&[], &ops, true, &[], &[]);
        assert_eq!(homes.home(OpRef::ref_op(10)), homes.home(OpRef::ref_op(20)));
        assert_eq!(homes.len(), 1);
    }

    #[test]
    fn ref_homes_keep_overlapping_live_intervals_distinct() {
        let _cpu = cpu();
        let arena = CompileArena::new();
        // r10 and r20 are both live across dummy 100.
        let ops = vec![
            ref_new(10),
            ref_new(20),
            ref_new(100),
            ptr_eq(10, 20, 11, &arena),
            finish_reading(&[11], &arena),
        ];
        assert_eq!(count_ref_homes(&[], &ops), 2);
        let homes = RefHomes::collect(&[], &ops, true, &[], &[]);
        let h10 = homes.home(OpRef::ref_op(10)).expect("r10 is homed");
        let h20 = homes.home(OpRef::ref_op(20)).expect("r20 is homed");
        assert_ne!(h10, h20);
        assert_eq!(homes.len(), 2);
    }

    #[test]
    fn ref_homes_recycle_guard_not_forced_fail_arg_after_its_interval() {
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let guard = Op::new(OpCode::GuardNotForced, &[]);
        guard.setfailargs(vec![rb(OpRef::ref_op(10))].into());
        // r10's last_use is the guard; r20 is defined after that and lives
        // across dummy 100. The intervals are disjoint, so they share.
        let ops = vec![
            ref_new(10),
            guard,
            ref_new(20),
            ref_new(100),
            ptr_eq(20, 20, 21, &arena),
            finish_reading(&[21], &arena),
        ];
        let homes = RefHomes::collect(&[], &ops, true, &[], &[]);
        assert_eq!(
            homes.home(OpRef::ref_op(10)),
            homes.home(OpRef::ref_op(20)),
            "GUARD_NOT_FORCED fail arg reuses its home after last_use"
        );
        assert_eq!(homes.len(), 1);
        assert_eq!(count_ref_homes(&[], &ops), homes.len());
    }

    #[test]
    fn ref_homes_pin_guard_not_forced_2_fail_arg() {
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let guard = Op::new(OpCode::GuardNotForced2, &[]);
        guard.setfailargs(vec![rb(OpRef::ref_op(10))].into());
        // r10 is a GUARD_NOT_FORCED_2 fail arg; r20 is defined after that
        // and lives across dummy 100. The pin keeps them on distinct homes.
        let ops = vec![
            ref_new(10),
            guard,
            ref_new(20),
            ref_new(100),
            ptr_eq(20, 20, 21, &arena),
            finish_reading(&[21], &arena),
        ];
        let homes = RefHomes::collect(&[], &ops, true, &[], &[]);
        let h_fail = homes
            .home(OpRef::ref_op(10))
            .expect("GUARD_NOT_FORCED_2 fail arg is homed");
        let h20 = homes.home(OpRef::ref_op(20)).expect("r20 is homed");
        assert_ne!(h_fail, h20);
        for (id, h) in homes.iter() {
            if id != 10 {
                assert_ne!(
                    h, h_fail,
                    "later value {id} must not reuse the pinned fail-arg home"
                );
            }
        }
        assert_eq!(count_ref_homes(&[], &ops), homes.len());
    }

    #[test]
    fn ref_homes_recycle_call_assembler_arg_after_its_interval() {
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let ca = Op::new(OpCode::CallAssemblerN, &[rb(OpRef::ref_op(10))]);
        // r10's last_use is the CALL_ASSEMBLER; r20 is defined after that
        // and lives across dummy 100. The intervals are disjoint, so they share.
        let ops = vec![
            ref_new(10),
            ca,
            ref_new(20),
            ref_new(100),
            ptr_eq(20, 20, 21, &arena),
            finish_reading(&[21], &arena),
        ];
        let homes = RefHomes::collect(&[], &ops, true, &[], &[]);
        assert_eq!(
            homes.home(OpRef::ref_op(10)),
            homes.home(OpRef::ref_op(20)),
            "CALL_ASSEMBLER arg reuses its home after last_use"
        );
        assert_eq!(homes.len(), 1);
        assert_eq!(count_ref_homes(&[], &ops), homes.len());
    }

    #[test]
    fn label_arg_import_hole_is_not_an_unbound_read() {
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let inputargs = vec![
            InputArg::from_type_rc(Type::Int, 0),
            InputArg::from_type_rc(Type::Int, 1),
        ];
        let ops = vec![
            Op::new(
                OpCode::Label,
                &[rb(OpRef::input_arg_int(0)), rb(OpRef::input_arg_ref(101))],
            ),
            Op::new(
                OpCode::IntAdd,
                &[rb(OpRef::input_arg_int(0)), rb(OpRef::const_int(1))],
            ),
        ];
        check_unbound_reads(&inputargs, &ops, 256)
            .expect("stale LABEL import hole must not decline");
    }

    #[test]
    fn debug_merge_point_import_hole_is_not_an_unbound_read() {
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let inputargs = vec![
            InputArg::from_type_rc(Type::Int, 0),
            InputArg::from_type_rc(Type::Int, 1),
        ];
        let ops = vec![
            Op::new(
                OpCode::Label,
                &[rb(OpRef::input_arg_int(0)), rb(OpRef::input_arg_ref(101))],
            ),
            Op::new(OpCode::DebugMergePoint, &[rb(OpRef::input_arg_ref(101))]),
            Op::new(
                OpCode::IntAdd,
                &[rb(OpRef::input_arg_int(0)), rb(OpRef::const_int(1))],
            ),
        ];
        check_unbound_reads(&inputargs, &ops, 256)
            .expect("stale debug_merge_point import hole must not decline");
    }

    #[test]
    fn guard_failarg_import_hole_is_not_an_unbound_read() {
        let _cpu = cpu();
        use majit_ir::forwarding::bound_operand_from_opref;
        let arena = CompileArena::new();
        let rb = |r| bound_operand_from_opref(r, &arena);
        let inputargs = vec![
            InputArg::from_type_rc(Type::Int, 0),
            InputArg::from_type_rc(Type::Int, 1),
        ];
        let guard = Op::new(OpCode::GuardNotInvalidated, &[]);
        guard.setfailargs(vec![rb(OpRef::input_arg_ref(101))].into());
        let ops = vec![
            Op::new(
                OpCode::Label,
                &[rb(OpRef::input_arg_int(0)), rb(OpRef::input_arg_ref(101))],
            ),
            guard,
            Op::new(
                OpCode::IntAdd,
                &[rb(OpRef::input_arg_int(0)), rb(OpRef::const_int(1))],
            ),
        ];
        check_unbound_reads(&inputargs, &ops, 256)
            .expect("stale guard failarg import hole must not decline");
    }

    #[test]
    fn peep_sink_applies_all_local_folds() {
        let _cpu = cpu();
        let mut bytes = Vec::new();
        {
            let mut raw_sink = InstructionSink::new(&mut bytes);
            let mut sink = PeepSink::new(&mut raw_sink);

            sink.local_set(1)
                .local_get(1)
                .i64_const(0)
                .i32_wrap_i64()
                .i32_const(4)
                .i32_mul()
                .i32_add();
            sink.flush();
        }

        assert_eq!(bytes, [0x22, 0x01]);
    }

    #[test]
    fn peep_sink_folds_i64_constants_and_right_identities() {
        let _cpu = cpu();
        let mut bytes = Vec::new();
        {
            let mut raw_sink = InstructionSink::new(&mut bytes);
            let mut sink = PeepSink::new(&mut raw_sink);

            sink.i64_const(6)
                .i64_const(7)
                .i64_add()
                .i64_const(1)
                .i64_mul()
                .i64_const(0)
                .i64_xor()
                .local_get(3)
                .i64_const(0)
                .i64_add();
            sink.flush();
        }

        assert_eq!(bytes, [0x42, 0x0d, 0x20, 0x03]);
    }

    #[test]
    fn peep_sink_folds_i32_constants_and_right_identities() {
        let _cpu = cpu();
        let mut bytes = Vec::new();
        {
            let mut raw_sink = InstructionSink::new(&mut bytes);
            let mut sink = PeepSink::new(&mut raw_sink);

            sink.i32_const(6)
                .i32_const(7)
                .i32_add()
                .i32_const(1)
                .i32_mul()
                .i32_const(0)
                .i32_or()
                .local_get(3)
                .i32_const(0)
                .i32_shl();
            sink.flush();
        }

        assert_eq!(bytes, [0x41, 0x0d, 0x20, 0x03]);
    }

    /// A guard exit that jumps into a merged region counts only the frames its
    /// own emission opened. A conditional guard branches from inside its
    /// failing `if` (or GuardNonnullClass's `$ok` block, the same one
    /// enclosing frame); `GUARD_ALWAYS_FAILS` and `FINISH` branch at statement
    /// level, and charging them for a frame they never open would send the
    /// branch to the enclosing `loop` instead of the region's block.
    #[test]
    fn inline_region_br_depth_counts_only_the_frames_the_caller_opened() {
        let _cpu = cpu();
        let ref_homes = RefHomes {
            by_id: Vec::new(),
            len: 0,
        };
        let types = TypeInterner::new();
        let spill_helpers = indexmap::IndexMap::new();
        let const_tables = ConstPtrTables {
            entries: Vec::new(),
        };
        let inline = InlineGuard {
            guard_idx: 0,
            inputargs: &[],
            region_ordinal: 0,
            outside_loop: false,
        };
        let dispatch = BridgeDispatch {
            cells_base: 0,
            cell_addrs: &[],
            guard_exits: &[],
            fail_index_base: 0,
            bridge_slot_local: 0,
            enabled: false,
            types: &types,
            param_dispatch: false,
            has_frame_guards: false,
            inline_guards: std::slice::from_ref(&inline),
            outside_region_base: 4,
            closed_body_regions: 0,
            closed_outside_regions: 0,
            ref_homes: &ref_homes,
            exit_store_homes: &[],
            frame: FrameGeometry::compact(1, 0, 0, 0),
            counter_slot: None,
            spill_helpers: &spill_helpers,
            exit_table_base: 0,
            gc_table_slots: &IndexMap::new(),
            const_tables: &const_tables,
            const_table_base: 0,
            attached: majit_backend::AttachedDescrPtrs::default(),
            guard_exit: None,
            exit_ident_local: None,
        };

        assert_eq!(inline_region_br_depth(&inline, &dispatch, 0), 0);
        assert_eq!(inline_region_br_depth(&inline, &dispatch, 1), 1);

        // A preamble region is reached from the outside-loop base instead.
        let outside = InlineGuard {
            outside_loop: true,
            ..inline
        };
        assert_eq!(inline_region_br_depth(&outside, &dispatch, 0), 4);
        assert_eq!(inline_region_br_depth(&outside, &dispatch, 1), 5);
    }

    #[test]
    fn extended_geometry_keeps_source_offsets_and_tails_the_overflow() {
        let source = FrameGeometry::compact(8, 4, 1, 3);
        assert_eq!(source.extend(8, source.ordinary_home_slots(), 3), source);
        let ext = source.extend(11, source.ordinary_home_slots() + 2, 5);
        assert!(ext.has_tail());
        assert_eq!(ext.dispatch_key_ofs, source.dispatch_key_ofs);
        assert_eq!(ext.home_slot_base, source.home_slot_base);
        assert_eq!(ext.force_slot_base, source.force_slot_base);
        assert_eq!(ext.call_result_ofs, source.call_result_ofs);
        assert_eq!(ext.spill_slot_ofs(0), FRAME_SLOT_BASE);
        assert_eq!(ext.spill_slot_ofs(7), FRAME_SLOT_BASE + 7 * SLOT_SIZE);
        assert_eq!(ext.spill_slot_ofs(8), source.frame_bytes as u64);
        let prefix_homes = source.ordinary_home_slots() as u64;
        assert_eq!(ext.home_ofs(0), source.home_slot_base);
        assert_eq!(
            ext.home_ofs(prefix_homes - 1),
            source.home_slot_base + (prefix_homes - 1) * SLOT_SIZE
        );
        let tail_base = source.frame_bytes as u64;
        assert_eq!(ext.spill_slot_ofs(8), tail_base);
        assert_eq!(ext.spill_slot_ofs(9), tail_base + 3 * SLOT_SIZE);
        assert_eq!(ext.spill_slot_ofs(10), tail_base + 6 * SLOT_SIZE);
        assert_eq!(ext.force_slot_ofs(0), source.force_slot_base);
        assert_eq!(
            ext.force_slot_ofs(2),
            source.force_slot_base + 2 * SLOT_SIZE
        );
        assert_eq!(ext.force_slot_ofs(3), tail_base + SLOT_SIZE);
        assert_eq!(ext.force_slot_ofs(4), tail_base + 4 * SLOT_SIZE);
        assert_eq!(ext.home_ofs(prefix_homes), tail_base + 2 * SLOT_SIZE);
        assert_eq!(ext.home_ofs(prefix_homes + 1), tail_base + 5 * SLOT_SIZE);
        let tail_home = ext.home_ofs(prefix_homes);
        assert!(tail_home >= source.frame_bytes as u64);
        let map = build_home_gcmap(ext, source.ordinary_home_slots() + 2, 1);
        let sign = std::mem::size_of::<isize>();
        let bits = std::mem::size_of::<usize>() * 8;
        let marked = |offset: usize| {
            let index = offset / sign;
            map[1 + index / bits] & (1usize << (index % bits)) != 0
        };
        assert!(marked(tail_home as usize), "gcmap marks the tail Ref home");
        assert!(marked(ext.home_ofs(prefix_homes + 1) as usize));
        assert!(marked(source.home_slot_base as usize));
    }

    /// A second extend keeps every offset the first tail published. Tail
    /// value, force, and home words of the grown geometry do not alias.
    #[test]
    fn ca_frame_depth_covers_tail_initial_locs() {
        let source = FrameGeometry::compact(8, 4, 1, 0);
        assert_eq!(source.ca_frame_depth(), source.signed_item_count());
        let tailed = source.extend(11, source.ordinary_home_slots(), 0);
        assert!(tailed.has_tail());
        assert_eq!(tailed.ca_frame_depth(), tailed.signed_item_count());
        let items_bytes = (tailed.ca_frame_depth() * std::mem::size_of::<isize>()) as u64;
        for k in 0..tailed.value_slots as u64 {
            assert!(
                tailed.spill_slot_ofs(k) + SLOT_SIZE <= items_bytes,
                "initial loc {k} past the CALL_ASSEMBLER frame"
            );
        }
        let map = build_home_gcmap(tailed, tailed.addressable_ordinary_homes(), 1);
        let bits = usize::BITS as usize;
        let mut max_bit = 0usize;
        for (i, &w) in map[1..].iter().enumerate() {
            if w != 0 {
                max_bit = max_bit.max(i * bits + (bits - 1 - w.leading_zeros() as usize));
            }
        }
        assert!(
            max_bit < tailed.ca_frame_depth(),
            "home gcmap bit {max_bit} past ca_frame_depth {}",
            tailed.ca_frame_depth()
        );
    }

    #[test]
    fn ca_frame_depth_covers_compact_home_gcmap() {
        let frame = FrameGeometry::compact(32, 18, 2, 0);
        assert_eq!(frame.ca_frame_depth(), frame.signed_item_count());
        assert_eq!(
            frame.ca_frame_depth(),
            frame.ca_frame_bytes as usize / std::mem::size_of::<isize>()
        );
        let map = build_home_gcmap(frame, frame.ordinary_home_slots(), 2);
        let bits = usize::BITS as usize;
        let mut max_bit = 0usize;
        for (i, &w) in map[1..].iter().enumerate() {
            if w != 0 {
                max_bit = max_bit.max(i * bits + (bits - 1 - w.leading_zeros() as usize));
            }
        }
        assert!(
            max_bit < frame.ca_frame_depth(),
            "home gcmap bit {max_bit} past ca_frame_depth {}",
            frame.ca_frame_depth()
        );
    }

    #[test]
    fn second_extend_keeps_published_tail_offsets() {
        let source = FrameGeometry::compact(8, 4, 1, 3);
        let first = source.extend(11, source.ordinary_home_slots() + 2, 5);
        let second = first.extend(14, source.ordinary_home_slots() + 5, 8);
        assert_eq!(second.tail_base, first.tail_base);
        assert_eq!(second.prefix_value_slots, first.prefix_value_slots);
        assert_eq!(second.prefix_force_slots, first.prefix_force_slots);
        assert_eq!(second.prefix_ordinary_homes, first.prefix_ordinary_homes);
        for k in 0..first.value_slots as u64 {
            assert_eq!(
                second.spill_slot_ofs(k),
                first.spill_slot_ofs(k),
                "value {k}"
            );
        }
        for k in 0..first.force_slots as u64 {
            assert_eq!(
                second.force_slot_ofs(k),
                first.force_slot_ofs(k),
                "force {k}"
            );
        }
        for h in 0..first.addressable_ordinary_homes() as u64 {
            assert_eq!(second.home_ofs(h), first.home_ofs(h), "home {h}");
        }
        let mut offs = Vec::new();
        let mut push = |ofs: u64| {
            assert!(!offs.contains(&ofs), "tail offset {ofs:#x} is shared");
            offs.push(ofs);
        };
        let prefix_v = second.prefix_value_slots as u64;
        let prefix_f = second.prefix_force_slots as u64;
        let prefix_h = second.prefix_ordinary_homes as u64;
        for k in prefix_v..second.value_slots as u64 {
            push(second.spill_slot_ofs(k));
        }
        for k in prefix_f..second.force_slots as u64 {
            push(second.force_slot_ofs(k));
        }
        for h in prefix_h..second.addressable_ordinary_homes() as u64 {
            push(second.home_ofs(h));
        }
        let extra_force = second.force_slots - second.prefix_force_slots;
        let rows = (second.value_slots - second.prefix_value_slots)
            .max(extra_force)
            .max(second.extra_ordinary_homes) as u64;
        assert_eq!(
            second.frame_bytes as u64,
            second.tail_base + 3 * rows * SLOT_SIZE
        );
    }

    #[test]
    fn compact_geometry_omits_the_residual_call_area() {
        let _cpu = cpu();
        let frame = FrameGeometry::compact(32, 16, 0, 0);
        assert_eq!(frame.dispatch_key_ofs, 32 * SLOT_SIZE);
        assert_eq!(frame.home_slot_base, 33 * SLOT_SIZE);
        assert_eq!(frame.force_slot_base, 49 * SLOT_SIZE);
        assert_eq!(frame.ca_frame_bytes as u64, frame.force_slot_base);
        assert_eq!(frame.call_result_ofs, frame.ca_frame_bytes as u64);
        assert_eq!(frame.frame_bytes, frame.ca_frame_bytes);
    }

    #[test]
    fn zero_force_slots_end_at_force_slot_base_and_extend_tails_them() {
        let source = FrameGeometry::compact(8, 4, 1, 0);
        assert_eq!(source.force_slots, 0);
        assert_eq!(source.prefix_force_slots, 0);
        assert_eq!(source.ca_frame_bytes as u64, source.force_slot_base);
        let dispatch = source.dispatch_key_ofs;
        let homes = source.home_slot_base;
        let force_base = source.force_slot_base;
        let prefix_bytes = source.ca_frame_bytes;
        let ext = source.extend(8, source.ordinary_home_slots(), 3);
        assert!(ext.has_tail());
        assert_eq!(ext.dispatch_key_ofs, dispatch);
        assert_eq!(ext.home_slot_base, homes);
        assert_eq!(ext.force_slot_base, force_base);
        assert_eq!(ext.ca_frame_bytes, prefix_bytes);
        assert_eq!(ext.spill_slot_ofs(0), FRAME_SLOT_BASE);
        assert_eq!(ext.spill_slot_ofs(7), FRAME_SLOT_BASE + 7 * SLOT_SIZE);
        assert_eq!(ext.home_ofs(0), source.home_slot_base);
        assert_eq!(ext.prefix_force_slots, 0);
        assert_eq!(ext.force_slots, 3);
        assert_eq!(ext.force_slot_ofs(0), ext.tail_base + SLOT_SIZE);
        assert_eq!(ext.force_slot_ofs(1), ext.tail_base + 4 * SLOT_SIZE);
        assert_eq!(ext.force_slot_ofs(2), ext.tail_base + 7 * SLOT_SIZE);
        assert_eq!(ext.frame_bytes as u64, ext.tail_base + 3 * 3 * SLOT_SIZE);
    }

    /// The constant-operand bound must answer exactly what the wrapping
    /// arithmetic does, including at the extremes where the bound itself is
    /// closest to overflowing (`c` = `MIN` makes `MAX + c` and `MIN - c` the
    /// interesting cases).
    #[test]
    fn ovf_const_bound_agrees_with_checked_arithmetic() {
        let _cpu = cpu();
        let edges = [
            i64::MIN,
            i64::MIN + 1,
            -3,
            -1,
            0,
            1,
            3,
            i64::MAX - 1,
            i64::MAX,
        ];
        for &c in &edges {
            for &a in &edges {
                for (binop, expected) in [
                    (BinOp::I64Add, a.checked_add(c).is_none()),
                    (BinOp::I64Sub, a.checked_sub(c).is_none()),
                ] {
                    let got = match ovf_const_bound(binop, c) {
                        None => false,
                        Some((limit, true)) => a > limit,
                        Some((limit, false)) => a < limit,
                    };
                    assert_eq!(got, expected, "{binop:?}: a={a} c={c}");
                }
            }
        }
    }
}

/// `(field_size, is_signed)` from an op's FieldDescr. A field op always carries
/// a FieldDescr; a missing one is an invariant violation, so panic rather than
/// emit a silently-wrong width.
fn field_size_sign_from_descr(op: &Op) -> (usize, bool) {
    let descr = op.getdescr();
    if let Some(fd) = descr.as_ref().and_then(|d| d.as_field_descr()) {
        return (fd.field_size(), fd.is_field_signed());
    }
    missing_layout_descr("field descr (size/sign)", op)
}

/// Store width for a `SetfieldGc`/`SetfieldRaw`. A pointer (`Type::Ref`) field
/// is stored at machine-word width regardless of the descr's recorded size: a
/// pointer is 4 bytes on wasm32, so a fixed 8-byte store would clobber the
/// adjacent field. There is no `SetfieldGcR` opcode, so the field type is the
/// only signal — mirroring the `GetfieldGcR` read, which always loads pointers
/// at i32 width. Non-pointer fields use the descr's true field width.
fn setfield_store_size_from_descr(op: &Op) -> usize {
    let descr = op.getdescr();
    if let Some(fd) = descr.as_ref().and_then(|d| d.as_field_descr()) {
        if fd.is_pointer_field() {
            return std::mem::size_of::<usize>();
        }
        return fd.field_size();
    }
    missing_layout_descr("field descr (store size)", op)
}

fn field_is_float_from_descr(op: &Op) -> bool {
    let descr = op.getdescr();
    match descr.as_ref().and_then(|d| d.as_field_descr()) {
        Some(fd) => fd.is_float_field(),
        None => missing_layout_descr("field descr (is_float)", op),
    }
}

fn emit_float_load(
    sink: &mut PeepSink<'_, '_>,
    offset: u64,
    size: usize,
) -> Result<(), BackendError> {
    // `get_type_flag`: only `lltype.Float` is FLAG_FLOAT, and it is 8 bytes.
    // A singlefloat load is an integer load, not `f32.load` + `f64.promote`.
    if size != 8 {
        return Err(BackendError::Unsupported(format!(
            "wasm codegen: float load has size {size} (get_type_flag: lltype.Float is 8 bytes)"
        )));
    }
    sink.f64_load(mem64(offset));
    Ok(())
}

fn array_item_is_float_from_descr(op: &Op) -> bool {
    // SAFETY: op's descr is not set or cleared while this view lives.
    unsafe { op.with_array_descr(|ad| ad.item_type() == Type::Float) }
        .unwrap_or_else(|| missing_layout_descr("array descr (item is_float)", op))
}

/// Argument index of the stored value for a GC ref-storing op. `SetfieldRaw` /
/// `SetarrayitemRaw` store into non-GC memory and never need a write barrier,
/// so only the `*Gc` variants are listed (rewrite.py only routes `SETFIELD_GC`
/// / `SETARRAYITEM_GC` / `SETINTERIORFIELD_GC` through the barrier).
fn ref_store_value_arg(op: &Op) -> Option<usize> {
    match op.opcode {
        OpCode::SetfieldGc => Some(1),
        OpCode::SetarrayitemGc | OpCode::SetinteriorfieldGc => Some(2),
        _ => None,
    }
}

/// Extract field offset from op's descr (FieldDescr).
fn field_offset_from_descr(op: &Op) -> u64 {
    let __descr_arc_descr = op.getdescr();
    if let Some(descr) = __descr_arc_descr.as_ref()
        && let Some(fd) = descr.as_field_descr()
    {
        return fd.offset() as u64;
    }
    missing_layout_descr("field descr (offset)", op)
}

/// `(length-field offset, length-field size)` from an op's ArrayDescr length
/// descriptor, mirroring `bh_arraylen_gc`, which reads the length at
/// `len_descr().offset()` at machine-word width. The offset is taken from the
/// registered descr (not hardcoded) so it tracks the real per-target layout,
/// and the size lets the caller load at the field's true width — a word-sized
/// length is 4 bytes on wasm32, so a fixed 8-byte read would pull the adjacent
/// field into the high half. Falls back to the conventional offset / word
/// width when no length descr is registered.
fn array_len_layout_from_descr(op: &Op) -> (u64, usize) {
    // SAFETY: op's descr is not set or cleared while this view lives.
    unsafe {
        op.with_array_descr(|ad| {
            ad.len_descr()
                .map(|ld| (ld.offset() as u64, ld.field_size()))
        })
    }
    .flatten()
    .unwrap_or_else(|| missing_layout_descr("array descr (len layout)", op))
}
