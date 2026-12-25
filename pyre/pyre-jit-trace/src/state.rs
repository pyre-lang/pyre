//! JitState implementation for pyre.
//!
//! `PyreJitState` bridges the interpreter's `PyFrame` with majit's JIT
//! infrastructure. It extracts live values from the frame, restores them
//! after compiled code runs, and provides the meta/sym types for tracing.

use crate::pypyjit_driver_layout;
use majit_ir::{DescrRef, OpCode, OpRef, Type, Value};
use majit_metainterp::virtualizable::VirtualizableInfo;
use majit_metainterp::{
    BridgeInlineCarrier, BridgeVirtualCache, GreenRefPin, JitDriverStaticData, JitState,
    MetaInterpRef, PendingRefArrayWrite, ReconstructRecipe, TraceAction, TraceCtx, decode_fieldnum,
    materialize_bridge_virtual,
};
#[cfg(test)]
use pyre_interpreter::{locals_w, locals_w_mut};

use pyre_interpreter::bytecode::{CodeObject, Instruction, OpArg};
use pyre_interpreter::pyframe::{FRAME_TYPE, PyFrame};
use pyre_object::PyObjectRef;
use pyre_object::boolobject::w_bool_get_value;
use pyre_object::pyobject::{
    FLOAT_TYPE, INT_TYPE, is_bool, is_dict, is_float, is_int, py_type_check,
};
use pyre_object::{PY_NULL, w_float_get_value, w_int_get_value, w_int_new};

/// jitcode.py / codewriter.py:68: JitCode — compiled bytecode unit.
///
/// MetaInterpStaticData-side wrapper around the shared
/// [`crate::PyJitCode`] payload. The payload `Arc` is the same heap
/// allocation that `pyre_jit::jit::call::CallControl.jitcodes` holds
/// for the same CodeObject — RPython's `MetaInterpStaticData.jitcodes`
/// list and `CallControl.jitcodes` dict reference identical
/// `JitCode` Python objects through Python's refcount semantics, and
/// pyre mirrors that with a shared `Arc`. The wrapper keeps only
/// `index` (the SD-local `jitcode.index = len(all_jitcodes)` from
/// codewriter.py:68) on the SD side; `code_for_jitcode_index` recovers
/// the wrapping `PyObjectRef` from `payload.w_code`, so the wrapper no
/// longer stores a `code` field.
// SAFETY: JitCode is only written once (during creation) and then
// read-only. The code pointer is stable for the program lifetime.
unsafe impl Sync for JitCode {}

pub(crate) struct JitCode {
    /// codewriter.py:68: jitcode.index = len(all_jitcodes).
    pub index: i32,
    /// Shared `PyJitCode` payload. Same `Arc` instance also lives in
    /// `CallControl.jitcodes`. A rebuild (a later primary compile
    /// re-queuing an inlined callee graph) replaces this `Arc` so cached
    /// `*const JitCode` pointers see the refreshed payload on the next
    /// field access.
    pub payload: std::sync::Arc<crate::PyJitCode>,
}

impl JitCode {
    /// Extract raw CodeObject from this JitCode's payload.
    #[inline]
    /// # Safety
    /// The caller must uphold every validity, runtime-type, aliasing, and lifetime
    /// invariant required by the object and pointer arguments for the entire call.
    pub unsafe fn raw_code(&self) -> *const CodeObject {
        self.payload.code_ptr
    }
}

/// warmspot.py:148-282: MetaInterpStaticData — per-driver compile-time data.
///
/// RPython: created by WarmRunnerDesc, holds jitcodes list populated
/// by codewriter.make_jitcodes(). Accessed as MetaInterp.staticdata.
///
/// pyre: per-thread equivalent (no-GIL runtime). Populated from the
/// authoritative `CodeWriter.make_jitcodes()` result before tracing.
///
/// TODO: the RPython-orthodox
/// `MetaInterpStaticData` lives in
/// `majit_metainterp::pyjitpl::MetaInterpStaticData`.  pyre embeds it
/// as the `canonical` field below and delegates every RPython method
/// (`setup_indirectcalltargets`, `bytecode_for_address`, …) through
/// it, so there is exactly one port of each of those methods.  The
/// pyre-local fields (`jitcodes`, `finish_setup_done`, `op_*`,
/// `liveness_info`) stay here because the surrounding runtime still
/// stores Python-code metadata outside the canonical staticdata.
struct MetaInterpStaticData {
    /// warmspot.py:282: self.metainterp_sd.jitcodes = jitcodes.
    /// Box<JitCode> for address stability across vec growth.
    jitcodes: Vec<Box<JitCode>>,
    /// `incminimark.py old_objects_pointing_to_young` for the off-GC
    /// `JitCode.constants_r` arrays above. RPython's `JitCode` is a GC
    /// object, so publishing its freshly-filled `constants_r` field takes the
    /// normal write barrier and puts that one object on the remembered set.
    /// Pyre's body lives in an `Arc`, outside the managed heap; record the
    /// corresponding jitcode index at the same publication boundary. The next
    /// minor walk consumes the entries after forwarding their nursery
    /// referents, while a major walk still visits every jitcode.
    ///
    /// `RefCell` supplies the same interior mutability as the collector-owned
    /// AddressStack upstream: a stop-the-world root walk reaches this
    /// thread-local state through a shared opaque area pointer. Publication
    /// and collection cannot overlap on the owning mutator.
    jitcodes_with_young_constants: RefCell<Vec<usize>>,
    /// pyjitpl.py `self.liveness_info = "".join(asm.all_liveness)`.
    /// The assembler keeps appending, so each publish is [`SharedLiveness::set`]
    /// on this lock. The tracing `MetaInterp` adopts the same lock
    /// (`liveness_handle`) before it clones `staticdata`; capture then
    /// indexes the bytes the jitcode's `-live-` offset names.
    liveness_info: majit_metainterp::SharedLiveness,
    /// pyjitpl.py `finish_setup` is per MetaInterpStaticData instance.
    /// `METAINTERP_SD` is thread-local in pyre, so this guard must live on
    /// the thread-local object rather than in a process-global `Once`.
    ///
    /// Unlike RPython, pyre assembles lazily and the writer-side
    /// `Assembler.insns` table grows over time. The guard therefore marks
    /// "initial finish_setup done" only; later snapshots still refresh the
    /// cached opcode ids and liveness bytes in place.
    finish_setup_done: bool,

    /// `Assembler.insns` length the cached `op_*` ids above were read off.
    /// Paired with `liveness_info.len()` it decides whether a refresh would
    /// observe anything new — both writer-side buffers are append-only
    /// (`assembler.py:29-31`), so equal lengths mean equal contents.
    insns_len: usize,

    // pyjitpl.py opcode number cache filled by `setup_insns`.
    // RPython stores every field even when the runtime currently does
    // not read them, so the structural parity is preserved. Sentinel
    // `u8::MAX` matches `insns.get('…', -1)` for lookups that happen
    // before `setup_insns` runs (e.g. early fallback paths).
    /// pyjitpl.py `self.op_live = insns.get('live/', -1)`.
    op_live: u8,
    /// pyjitpl.py `self.op_goto = insns.get('goto/L', -1)`.
    op_goto: u8,
    /// pyjitpl.py `self.op_catch_exception = insns.get('catch_exception/L', -1)`.
    op_catch_exception: u8,
    /// pyjitpl.py `self.op_rvmprof_code = insns.get('rvmprof_code/ii', -1)`.
    op_rvmprof_code: u8,
    /// pyjitpl.py `self.op_int_return = insns.get('int_return/i', -1)`.
    op_int_return: u8,
    /// pyjitpl.py `self.op_ref_return = insns.get('ref_return/r', -1)`.
    op_ref_return: u8,
    /// pyjitpl.py `self.op_float_return = insns.get('float_return/f', -1)`.
    op_float_return: u8,
    /// pyjitpl.py `self.op_void_return = insns.get('void_return/', -1)`.
    op_void_return: u8,

    /// pyjitpl.py `class MetaInterpStaticData` — the canonical,
    /// RPython-orthodox port.  Owns `indirectcalltargets`,
    /// `globaldata.indirectcall_dict`, and every RPython staticdata
    /// method (`setup_indirectcalltargets`, `bytecode_for_address`,
    /// `setup_descrs`, `setup_list_of_addr2name`, …).  Reached from
    /// pyre's module-level wrappers (`state::setup_indirectcalltargets`,
    /// `state::bytecode_for_address`) and from future callers that
    /// hold a `&mut MetaInterpStaticData` directly.
    canonical: majit_metainterp::MetaInterpStaticData,
    /// Translated-mode `pyjitpl.py bytecode_for_address indirectcall_dict` values for
    /// frozen source-translation targets. The artifact-level dictionary maps
    /// fnaddr to dense index without decoding bodies; this owner memoizes only
    /// bodies actually requested, preserving upstream's stable JitCode object
    /// identity within this interpreter/JIT state.
    ///
    /// This memo is load-bearing rather than a convenience cache:
    /// `jitcode_runtime::indirectcalltarget_by_index` rebuilds a fresh
    /// `Arc<JitCode>` from the canonical body on every call, so without a memo
    /// two lookups of one fnaddr would hand out two distinct objects and
    /// `indirectcall_dict`'s identity contract would be lost.
    ///
    /// It stays on the one process-global `MetaInterpStaticData`, beside the
    /// process-global canonical jitcode cells, matching the module-level dict
    /// semantics and preserving one identity per function address.
    frozen_indirectcall_dict:
        indexmap::IndexMap<usize, std::sync::Arc<majit_metainterp::jitcode::JitCode>>,
}

impl MetaInterpStaticData {
    fn new() -> Self {
        Self {
            jitcodes: Vec::new(),
            jitcodes_with_young_constants: RefCell::new(Vec::new()),
            liveness_info: majit_metainterp::SharedLiveness::default(),
            finish_setup_done: false,
            insns_len: 0,
            op_live: u8::MAX,
            op_goto: u8::MAX,
            op_catch_exception: u8::MAX,
            op_rvmprof_code: u8::MAX,
            op_int_return: u8::MAX,
            op_ref_return: u8::MAX,
            op_float_return: u8::MAX,
            op_void_return: u8::MAX,
            canonical: majit_metainterp::MetaInterpStaticData::new(),
            frozen_indirectcall_dict: indexmap::IndexMap::new(),
        }
    }

    /// pyjitpl.py `setup_indirectcalltargets(indirectcalltargets)`.
    /// Thin delegate to the canonical port; exists solely so callers
    /// that hold `&mut state::MetaInterpStaticData` can reach the
    /// method without constructing a reference to the canonical
    /// field themselves.
    fn setup_indirectcalltargets(
        &mut self,
        targets: Vec<std::sync::Arc<majit_metainterp::jitcode::JitCode>>,
    ) {
        self.canonical.setup_indirectcalltargets(targets);
    }

    fn frozen_bytecode_for_address(
        &mut self,
        fnaddress: usize,
    ) -> Option<std::sync::Arc<majit_metainterp::jitcode::JitCode>> {
        if let Some(jitcode) = self.frozen_indirectcall_dict.get(&fnaddress) {
            return Some(std::sync::Arc::clone(jitcode));
        }
        // `pyjitpl.py bytecode_for_address` is `indirectcall_dict.get`
        // (`Assembler.indirectcalltargets`). A translator symbolic hash
        // is `getfunctionptr(graph)` only for a graph in that set; a
        // direct residual (`getitem_slot`, `RDict::ll_keyhash_custom`) stays a
        // residual (`do_residual_call`).
        let index = crate::jitcode_runtime::indirectcalltarget_index_for_address(fnaddress)?;
        let jitcode = crate::jitcode_runtime::indirectcalltarget_by_index(index)?;
        self.frozen_indirectcall_dict
            .insert(fnaddress, std::sync::Arc::clone(&jitcode));
        Some(jitcode)
    }

    /// pyjitpl.py `bytecode_for_address(fnaddress)`.
    /// Thin delegate to the canonical port.
    fn bytecode_for_address(
        &mut self,
        fnaddress: usize,
    ) -> Option<std::sync::Arc<majit_metainterp::jitcode::JitCode>> {
        self.canonical.bytecode_for_address(fnaddress)
    }
}

impl MetaInterpStaticData {
    /// pyjitpl.py `MetaInterpStaticData.setup_insns(self, insns)`:
    /// copy opcode numbers for the well-known bytecodes out of the
    /// assembler's `insns` dict in the same order as upstream.
    fn setup_insns(&mut self, insns: &indexmap::IndexMap<String, u8>) {
        self.op_live = insns.get("live/").copied().unwrap_or(u8::MAX);
        self.op_goto = insns.get("goto/L").copied().unwrap_or(u8::MAX);
        self.op_catch_exception = insns.get("catch_exception/L").copied().unwrap_or(u8::MAX);
        self.op_rvmprof_code = insns.get("rvmprof_code/ii").copied().unwrap_or(u8::MAX);
        self.op_int_return = insns.get("int_return/i").copied().unwrap_or(u8::MAX);
        self.op_ref_return = insns.get("ref_return/r").copied().unwrap_or(u8::MAX);
        self.op_float_return = insns.get("float_return/f").copied().unwrap_or(u8::MAX);
        self.op_void_return = insns.get("void_return/").copied().unwrap_or(u8::MAX);
        self.insns_len = insns.len();
    }

    /// Whether a `finish_setup_if_needed` call with these writer-side buffer
    /// lengths would republish anything. `ensure_finish_setup` runs on every
    /// `jitcode_for`, and building its arguments copies both buffers whole;
    /// `assembler.py:29-31` seeds them from the build-time tables, so that
    /// copy is proportional to the whole opcode and liveness universe rather
    /// than to what the call would change.
    fn finish_setup_would_republish(&self, insns_len: usize, all_liveness_len: usize) -> bool {
        !self.finish_setup_done
            || insns_len != self.insns_len
            || all_liveness_len != self.liveness_info.len()
    }

    /// pyjitpl.py `finish_setup`: wire the assembler's opcode table
    /// into this staticdata object and snapshot the current `all_liveness`.
    fn finish_setup_if_needed(
        &mut self,
        insns: &indexmap::IndexMap<String, u8>,
        all_liveness: Vec<u8>,
    ) {
        let was_done = self.finish_setup_done;
        self.setup_insns(insns);
        self.liveness_info.set(all_liveness);
        self.finish_setup_done = true;
        // pyjitpl.py `finish_setup_descrs`: PyPy invokes this
        // immediately after `finish_setup(codewriter)` from
        // `warmspot.py:289`. Pyre's `ensure_finish_setup` is the lazy
        // first-trace gate, so the descr bitstring compaction runs
        // exactly once on the very first JIT entry — the
        // `finish_setup_done` flag above this block keeps subsequent
        // calls idempotent. Bitstring writes land directly on each
        // descr's `ei_index` slot via `effectinfo::compute_bitstrings`
        // (`effectinfo.py descr.ei_index = …`); no process-global
        // side table.
        //
        // This staticdata is not the one the tracing `MetaInterp` owns —
        // pyre carries two — so the `all_descrs` list this publishes has to
        // be the process-wide one `descr_index` is stamped against
        // (`MetaInterpStaticData::all_descrs`), or `bridgeopt.py:155
        // metainterp_sd.all_descrs[descr_index]` indexes an empty list.
        if !was_done {
            self.canonical.finish_setup_descrs_frozen();
        }
    }

    /// pyjitpl.py `self.liveness_info = "".join(asm.all_liveness)` —
    /// refreshes the staticdata mirror after each writer-side append.
    pub(crate) fn set_liveness_info(&mut self, bytes: Vec<u8>) {
        self.liveness_info.set(bytes);
    }
}

/// Crate-local helper so sibling modules can refresh
/// `MetaInterpStaticData.liveness_info` without leaking the private
/// type through public API signatures.
pub(crate) fn publish_liveness_info(bytes: Vec<u8>) {
    METAINTERP_SD.with(|r| r.borrow_mut().set_liveness_info(bytes));
}

impl MetaInterpStaticData {
    #[inline]
    fn canonical_code_key_opt(code: *const ()) -> Option<usize> {
        if code.is_null() {
            return None;
        }
        // Wrapper in → `w_code_get_ptr`. A raw `CodeObject*` here would
        // be read as a `PyCode` (`w_code_get_ptr` loads `PyCode.code_ptr`).
        // Callers that already hold the body use
        // `installed_jitcode_pos_for_raw_key` / `pyjitcode_for_jitcode_index`.
        #[cfg(debug_assertions)]
        debug_assert!(
            unsafe { pyre_interpreter::pycode::is_code(code as pyre_object::PyObjectRef) },
            "canonical_code_key_opt `code` must be a PyCode wrapper"
        );
        let raw = unsafe { pyre_interpreter::w_code_get_ptr(code as pyre_object::PyObjectRef) };
        if raw.is_null() {
            None
        } else {
            Some(raw as usize)
        }
    }

    /// codewriter.py:67-68 parity — stamp the SD-local `idx` onto the
    /// shared `Arc<majit_metainterp::jitcode::JitCode>` carried by the
    /// payload.  Upstream RPython unconditionally writes
    /// `jitcode.index = index`; a mismatch between an existing
    /// canonical stamp and the SD-local slot is a parity violation, so
    /// rely on `JitCode::set_index`'s own assert (same value: OK,
    /// different value: panic) instead of silently skipping.
    fn stamp_payload_index(idx: i32, payload: &std::sync::Arc<crate::PyJitCode>) {
        payload.jitcode.set_index(idx as usize);
    }

    /// Write-barrier half of [`Self::jitcodes_with_young_constants`].
    ///
    /// The pool is immutable after publication except for GC forwarding, so
    /// one pending entry is sufficient until the next minor collection. The
    /// linear duplicate check matches incminimark's flag-gated remembered-set
    /// insertion and stays over the small population of newly-published
    /// jitcodes, not the thousands of frozen placeholder slots.
    fn remember_jitcode_constants_write(&self, index: usize) {
        let Some(jitcode) = self.jitcodes.get(index) else {
            return;
        };
        let Some(body) = jitcode.payload.jitcode.try_body() else {
            return;
        };
        let metadata = &jitcode.payload.metadata;
        let has_const_ref_slots = !metadata.const_ref_slots_by_jit_pc.is_empty()
            || !metadata.const_ref_trivia_marker_by_jit_pc.is_empty()
            || !metadata.const_ref_trivia_pred_by_jit_pc.is_empty();
        // `JitCode.constants_ptr` is one GC field. Registerless
        // `const_ref_slots` GCREFs are the same objects stored again for
        // rematerialize; an empty `constants_r` must not drop them from
        // the remembered set.
        if body.constants_r.is_empty() && !has_const_ref_slots {
            return;
        }
        let mut pending = self.jitcodes_with_young_constants.borrow_mut();
        if !pending.contains(&index) {
            pending.push(index);
        }
    }

    /// warmspot.py:281-282:
    ///
    /// ```python
    /// jitcodes = self.codewriter.make_jitcodes(verbose=verbose)
    /// self.metainterp_sd.jitcodes = jitcodes
    /// ```
    ///
    /// RPython runs `make_jitcodes()` once before tracing, so existing
    /// frame pointers and jitcode indices never move. Pyre still reaches
    /// this boundary from lazy portal-entry setup, so merge new payloads
    /// into the existing trace-side list instead of replacing the list.
    /// This preserves RPython's stable `metainterp_sd.jitcodes` invariant
    /// for already-captured resume data.
    fn set_jitcodes_from_make_result(&mut self, payloads: Vec<std::sync::Arc<crate::PyJitCode>>) {
        self.reserve_build_time_index_space();
        for payload in payloads {
            assert!(
                !payload.code_ptr.is_null(),
                "make_jitcodes returned a JitCode without PyCode identity"
            );
            assert!(
                !payload.is_skeleton(),
                "make_jitcodes returned an unpopulated JitCode skeleton"
            );
            #[cfg(debug_assertions)]
            debug_assert_python_jitcode_carries_wrapper(&payload);
            let raw_key = payload.code_ptr as usize;
            let existing_pos = self.installed_jitcode_pos_for_raw_key(raw_key);
            match existing_pos {
                Some(pos) if Self::slot_accepts_payload(&self.jitcodes[pos], &payload) => {
                    let index = self.jitcodes[pos].index;
                    Self::stamp_payload_index(index, &payload);
                    self.jitcodes[pos].payload = payload;
                    self.remember_jitcode_constants_write(pos);
                }
                _ => {
                    let index = self.jitcodes.len() as i32;
                    Self::stamp_payload_index(index, &payload);
                    self.jitcodes.push(Box::new(JitCode { index, payload }));
                    self.remember_jitcode_constants_write(index as usize);
                }
            }
        }
    }

    /// May `slot`'s payload be replaced by `payload` in place (keeping
    /// the slot's jitcode index)?
    ///
    /// RPython's `metainterp_sd.jitcodes[i]` entries are immutable after
    /// `warmspot.py:282`: every `rd_numb` frame records `(jitcode_index,
    /// pc)` and the blackhole decoder re-derives the per-frame value
    /// count from that index's liveness tables, so a populated
    /// entry must never change shape under an index that live resume
    /// data already references. Pyre's runtime codewriter can re-splice
    /// a graph (when a later primary compile re-queues an inlined
    /// callee's graph at the drain
    /// boundary); such a rebuild must take a FRESH index, leaving the
    /// old entry intact for old resume data. Only not-yet-populated skeletons
    /// (with no liveness any rd_numb could reference) are filled in place, matching RPython's
    /// "same JitCode object is filled later" setup-time flow.
    fn slot_accepts_payload(slot: &JitCode, payload: &std::sync::Arc<crate::PyJitCode>) -> bool {
        !slot.payload.is_populated() || std::sync::Arc::ptr_eq(&slot.payload, payload)
    }

    fn installed_jitcode_pos_for_raw_key(&self, raw_key: usize) -> Option<usize> {
        // A re-spliced graph appends a fresh entry (see
        // `slot_accepts_payload`); new frames must bind the newest build,
        // while old indices keep resolving to their original entries.
        self.jitcodes
            .iter()
            .rposition(|jitcode| unsafe { jitcode.raw_code() as usize } == raw_key)
    }

    /// codewriter.py:67-68 / call.py get_jitcode adapter: install or return the  allow-line-citation
    /// trace-side wrapper for `code`. When `supplied` is present it is the
    /// populated PyJitCode Arc from CodeWriter's pending-graph drain; otherwise
    /// this creates the same empty skeleton shape as CallControl.get_jitcode()
    /// before the drain fills it.
    fn jitcode_for(
        &mut self,
        code: *const (),
        supplied: Option<std::sync::Arc<crate::PyJitCode>>,
    ) -> *const JitCode {
        self.reserve_build_time_index_space();
        if let Some(payload) = supplied.as_ref() {
            #[cfg(debug_assertions)]
            if !payload.is_skeleton() {
                debug_assert_python_jitcode_carries_wrapper(payload);
            }
        }
        let raw_key = Self::canonical_code_key_opt(code).unwrap_or(0);
        if let Some(pos) = self.installed_jitcode_pos_for_raw_key(raw_key) {
            match supplied {
                Some(payload) if Self::slot_accepts_payload(&self.jitcodes[pos], &payload) => {
                    let index = self.jitcodes[pos].index;
                    Self::stamp_payload_index(index, &payload);
                    self.jitcodes[pos].payload = payload;
                    self.remember_jitcode_constants_write(pos);
                }
                Some(payload) => {
                    // Re-spliced build of an already-populated entry:
                    // append under a fresh index (see `slot_accepts_payload`).
                    let index = self.jitcodes.len() as i32;
                    Self::stamp_payload_index(index, &payload);
                    self.jitcodes.push(Box::new(JitCode { index, payload }));
                    let pos = self.jitcodes.len() - 1;
                    self.remember_jitcode_constants_write(pos);
                    return &*self.jitcodes[pos] as *const JitCode;
                }
                None => {}
            }
            return &*self.jitcodes[pos] as *const JitCode;
        }

        let payload = supplied.unwrap_or_else(|| {
            let raw_code = if raw_key == 0 {
                std::ptr::null()
            } else {
                raw_key as *const CodeObject
            };
            std::sync::Arc::new(crate::PyJitCode::skeleton(raw_code))
        });
        #[cfg(debug_assertions)]
        if !payload.is_skeleton() {
            debug_assert_python_jitcode_carries_wrapper(&payload);
        }
        let index = self.jitcodes.len() as i32;
        Self::stamp_payload_index(index, &payload);
        let jitcode = Box::new(JitCode { index, payload });
        let ptr = &*jitcode as *const JitCode;
        self.jitcodes.push(jitcode);
        self.remember_jitcode_constants_write(index as usize);
        ptr
    }

    /// Keep the leading `jitcodes` slots that a build-time jitcode's baked
    /// `JitCode::index` can name out of the runtime append space.
    ///
    /// The build-time table is dense (`get_jitcode_by_index(i).index == i`), so its
    /// length is exactly that range, and
    /// [`install_build_time_jitcode_at`] writes into it verbatim — a resume
    /// frame records the baked index and resolves it as `sd.jitcodes[index]`.
    /// Runtime PyCode entries append at `len()`, so without the reservation
    /// the first one takes slot 0, the build-time install overwrites it, and
    /// [`Self::compiled_jitcode_lookup`] answers `None` for a code the
    /// codewriter still reports as drained.
    ///
    /// Idempotent: a no-op once the leading slots exist.
    fn reserve_build_time_index_space(&mut self) {
        // Snapshot the build -> runtime address correspondences here, at the
        // instant the whole-table loader used to take them, rather than
        // wherever the first lazy body decode lands.
        crate::runtime_fnaddr_patch::prime_address_correspondences();
        let reserved = crate::jitcode_runtime::jitcode_count();
        // Pyre has two JitCode producers (the frozen source-translation table
        // and the lazy per-PyCode writer), so it must reserve the frozen
        // table's dense index range before appending runtime entries. RPython
        // needs no placeholder objects: its one codewriter has already
        // produced the complete list at `warmspot.py:281-282`. These slots
        // therefore share one inert null skeleton until an actual frozen body
        // is installed, instead of manufacturing thousands of heavyweight
        // skeletons solely to occupy indices.
        let placeholder = std::sync::Arc::new(crate::PyJitCode::skeleton(std::ptr::null()));
        while self.jitcodes.len() < reserved {
            let index = self.jitcodes.len() as i32;
            self.jitcodes.push(Box::new(JitCode {
                index,
                payload: std::sync::Arc::clone(&placeholder),
            }));
        }
    }

    /// Return the installed SD entry for a `PyCode`.
    /// RPython's runtime lookup never compiles and never creates a
    /// skeleton here: every entry must already have arrived through
    /// `make_jitcodes()` and `warmspot.py:282`.
    fn compiled_jitcode_lookup(&self, code: *const ()) -> Option<*const JitCode> {
        let key = Self::canonical_code_key_opt(code)?;
        self.jitcodes
            .iter()
            .rev()
            .find(|jitcode| unsafe { jitcode.raw_code() as usize } == key)
            .filter(|jitcode| !jitcode.payload.is_skeleton())
            .map(|jitcode| &**jitcode as *const JitCode)
    }
}

/// RPython assembler.py `Assembler._encode_liveness` parity:
/// intern one `[live_i, live_r, live_f]` triple in the assembler's
/// `all_liveness` buffer and return its 2-byte offset.
///
/// Writes land on `AssemblerState` (the writer side); `MetaInterpStaticData`
/// receives a fresh snapshot via the final `METAINTERP_SD.liveness_info`
/// assignment — matching `pyjitpl.py`'s
/// `self.liveness_info = "".join(asm.all_liveness)` after each append.
pub fn intern_liveness(live_i: &[u8], live_r: &[u8], live_f: &[u8]) -> Option<u16> {
    use crate::assembler::ASSEMBLER_STATE;
    use majit_jitcode::liveness::encode_liveness;

    ensure_finish_setup();

    let snapshot = ASSEMBLER_STATE.with(|r| -> Option<(u16, Vec<u8>)> {
        let mut asm = r.borrow_mut();
        // assembler.py `self.num_liveness_ops += 1` — counted once per
        // `-live-` instruction in `write_insn`, before the dedup lookup
        // inside `_encode_liveness`. The counter measures write-insn call
        // frequency, not unique-entry count.
        asm.num_liveness_ops += 1;
        // `assembler.py:238` keys on the three frozensets. `encode_liveness`
        // sorts and dedups before writing, so two argument orderings of one
        // set encode to identical bytes; keying on the raw slice order would
        // miss the dedup and append a second copy of a record already in the
        // buffer. Canonicalise to the same sorted/deduped form the writer side
        // (`VecSet`) and `decode_liveness_records` produce.
        let canonical = |live: &[u8]| {
            let mut v = live.to_vec();
            v.sort_unstable();
            v.dedup();
            v
        };
        let key = (canonical(live_i), canonical(live_r), canonical(live_f));
        // The dict is derived from the buffer on first use after each
        // `publish_state`, which installs bytes without one. See
        // `assembler::liveness_positions_of`.
        if asm.all_liveness_positions.is_none() {
            let positions = crate::assembler::liveness_positions_of(&asm.all_liveness);
            asm.all_liveness_positions = Some(positions);
        }
        let positions = asm
            .all_liveness_positions
            .as_ref()
            .expect("derived just above");
        if let Some(&pos) = positions.get(&key) {
            return Some((pos, asm.all_liveness.clone()));
        }
        let pos = asm.all_liveness_length;
        // `assembler.py` counts `len(live_i)` on the set
        // `get_liveness_info` returns (`assembler.py`), so the count byte
        // is the same cardinality `encode_liveness` packs into the bitset.
        // Take both the counts and the bytes off the canonical form for that
        // reason: `LivenessIterator` is driven by the count, so a raw slice
        // length inflated by a repeated index would read more bits than this
        // record holds, run into the next record's bytes, and desync every
        // record after it. The sibling producers get the invariant from their
        // argument type (`_register_liveness_offset` in
        // `codewriter/assembler.rs` counts a `VecSet`); this one
        // takes plain slices, so it establishes the set here.
        let (len_i, len_r, len_f) = (key.0.len(), key.1.len(), key.2.len());
        let encoded_i = encode_liveness(&key.0);
        let encoded_r = encode_liveness(&key.1);
        let encoded_f = encode_liveness(&key.2);
        if len_i > u8::MAX as usize
            || len_r > u8::MAX as usize
            || len_f > u8::MAX as usize
            || pos > u16::MAX as usize
        {
            return None;
        }
        let pos_u16 = pos as u16;
        asm.all_liveness_positions
            .as_mut()
            .expect("derived above")
            .insert(key, pos_u16);
        asm.all_liveness.push(len_i as u8);
        asm.all_liveness.push(len_r as u8);
        asm.all_liveness.push(len_f as u8);
        asm.all_liveness.extend(encoded_i);
        asm.all_liveness.extend(encoded_r);
        asm.all_liveness.extend(encoded_f);
        asm.all_liveness_length = asm.all_liveness.len();
        // The mirror now holds a record no writer published, so the next
        // `publish_state_from` must replace it wholesale.
        asm.synced_with = None;
        Some((pos_u16, asm.all_liveness.clone()))
    })?;

    let (pos, all_liveness) = snapshot;
    METAINTERP_SD.with(|r| {
        r.borrow_mut().liveness_info.set(all_liveness);
    });
    invalidate_finish_setup();
    Some(pos)
}

/// `resume.py` `ResumeDataDirectReader` reads `metainterp_sd.liveness_info`;
/// this is a snapshot of those bytes
/// at this moment, for a reader that cannot hold the lock
/// (`ResumeDataDirectReader`).
///
/// The `Arc<[u8]>` is a copy. Holders of [`liveness_handle`] see later
/// `intern_liveness` publishes without taking another snapshot.
pub fn liveness_info_snapshot() -> std::sync::Arc<[u8]> {
    let fast = METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.finish_setup_done
            .then(|| sd.liveness_info.snapshot_arc())
    });
    if let Some(arc) = fast {
        return arc;
    }
    ensure_finish_setup();
    METAINTERP_SD.with(|r| r.borrow().liveness_info.snapshot_arc())
}

/// The lock [`intern_liveness`] publishes into. The tracing `MetaInterp`
/// adopts it once, before `staticdata` is cloned, so capture and the
/// jitcode's `-live-` offsets share one table (`resume.py`
/// `metainterp.staticdata`).
pub fn liveness_handle() -> majit_metainterp::SharedLiveness {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| r.borrow().liveness_info.clone())
}

/// pyjitpl.py:2236 parity: expose the staticdata `live/` opcode for callers
/// that need to decode inline liveness offsets from a JitCode.
pub fn op_live() -> u8 {
    let fast = METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        (sd.finish_setup_done && sd.op_live != u8::MAX).then_some(sd.op_live)
    });
    if let Some(v) = fast {
        return v;
    }
    ensure_finish_setup();
    METAINTERP_SD.with(|r| r.borrow().op_live)
}

/// blackhole.py:72-74 cached control opcodes consumed by pyre's
/// blackhole-resume adapters. Returns the same `insns.get(..., -1)`
/// values RPython would have stored on `BlackholeInterpBuilder`.
pub fn blackhole_control_opcodes() -> (i32, i32, i32) {
    use crate::assembler::ASSEMBLER_STATE;

    let needs_refresh = METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        let missing_live = sd.op_live == u8::MAX;
        let missing_catch_exception = sd.op_catch_exception == u8::MAX;
        let missing_rvmprof_code = sd.op_rvmprof_code == u8::MAX;
        if !sd.finish_setup_done {
            return true;
        }
        if !(missing_live || missing_catch_exception || missing_rvmprof_code) {
            return false;
        }
        ASSEMBLER_STATE.with(|a| {
            let asm = a.borrow();
            (missing_live && asm.insns.contains_key("live/"))
                || (missing_catch_exception && asm.insns.contains_key("catch_exception/L"))
                || (missing_rvmprof_code && asm.insns.contains_key("rvmprof_code/ii"))
        })
    });
    if needs_refresh {
        ensure_finish_setup();
    }
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        let decode = |opcode: u8| -> i32 { if opcode == u8::MAX { -1 } else { opcode as i32 } };
        (
            decode(sd.op_live),
            decode(sd.op_catch_exception),
            decode(sd.op_rvmprof_code),
        )
    })
}

/// pyjitpl.py setup_indirectcalltargets module-level entry point for
/// `MetaInterpStaticData::setup_indirectcalltargets`.
///
/// RPython sets this at `pyjitpl.py` during
/// `finish_setup(codewriter, optimizer)` by piping
/// `codewriter.assembler.indirectcalltargets` straight through.  pyre's
/// codewriter driver calls this after every `Assembler::assemble`
/// session so the staticdata reflects the assembler's latest target
/// set.  Matching shape: `Vec<Arc<JitCode>>` comes from
/// `Assembler::indirectcalltargets_vec` in `pyre-jit`.
pub fn setup_indirectcalltargets(targets: Vec<std::sync::Arc<majit_metainterp::jitcode::JitCode>>) {
    ensure_finish_setup();
    // Frozen source-translation targets stay in the artifact-backed lazy
    // dictionary used by `bytecode_for_address`; only runtime-writer targets
    // need concrete objects in the canonical staticdata list.
    METAINTERP_SD.with(|r| r.borrow_mut().setup_indirectcalltargets(targets));
}

/// pyjitpl.py bytecode_for_address module-level entry point for
/// `MetaInterpStaticData::bytecode_for_address`.
///
/// RPython calls this from `MIFrame.do_residual_or_indirect_call`
/// (`pyjitpl.py`) to check whether a `funcbox.getaddr()`
/// Const corresponds to a known indirect-call target.  pyre's tracer
/// consumer routes through here.
pub fn bytecode_for_address(
    fnaddress: usize,
) -> Option<std::sync::Arc<majit_metainterp::jitcode::JitCode>> {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let mut sd = r.borrow_mut();
        sd.frozen_bytecode_for_address(fnaddress)
            .or_else(|| sd.bytecode_for_address(fnaddress))
    })
}

use std::cell::RefCell;

/// `WarmRunnerDesc.metainterp_sd`: one process-global staticdata object,
/// serialized by the GIL.
pub(crate) static METAINTERP_SD: majit_gc::rgil::GilCell<
    std::cell::LazyCell<RefCell<MetaInterpStaticData>>,
> = majit_gc::rgil::GilCell::new(std::cell::LazyCell::new(|| {
    RefCell::new(MetaInterpStaticData::new())
}));

thread_local! {
    /// Set when a guard's frame reports a resume coordinate the jitcode
    /// resume markers cannot resolve — the cross-frame snapshot gap (an inlined
    /// callee + exception-resume shape whose parent resume pc was never
    /// recorded; #124/#130).  `get_list_of_active_boxes` raises it instead of
    /// panicking; `metainterp::interpret` polls it each step and aborts the
    /// trace.  The trace is discarded before any code is installed, so the
    /// abort is side-effect free and the location interprets rather than the
    /// process crashing.
    static TRACE_ABORT_REQUESTED: std::cell::Cell<bool> = std::cell::Cell::new(false);

    /// Fast-path flag for [`ensure_finish_setup`]: `true` once the current
    /// thread's `METAINTERP_SD` matches `ASSEMBLER_STATE`, cleared whenever
    /// either side mutates.
    static FINISH_SETUP_CURRENT: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

/// Mark this thread's `METAINTERP_SD` as needing a re-check in
/// [`ensure_finish_setup`] after `ASSEMBLER_STATE` or `METAINTERP_SD` changes.
#[inline]
pub(crate) fn invalidate_finish_setup() {
    FINISH_SETUP_CURRENT.with(|c| c.set(false));
}

/// Request that the in-progress trait-tracer trace abort at the next step
/// boundary.  See [`TRACE_ABORT_REQUESTED`].
pub fn request_trace_abort() {
    TRACE_ABORT_REQUESTED.with(|c| c.set(true));
}

/// Read-and-clear the trace-abort request.  `metainterp::interpret` calls
/// this after every step; `trace_bytecode` calls it once at entry to drop a
/// flag a prior aborted trace may have left set.
pub fn take_trace_abort_requested() -> bool {
    TRACE_ABORT_REQUESTED.with(|c| c.replace(false))
}

/// pyjitpl.py `MetaInterpStaticData.finish_setup` parity entry point.
///
/// RPython runs `finish_setup` once per `MetaInterpStaticData` object. Pyre's
/// `METAINTERP_SD` is the single process-global staticdata object, so the
/// opcode/liveness setup guard also lives on `MetaInterpStaticData`. The
/// build-time descr pool is the frozen `Assembler.descrs` artifact
/// (`setup_descrs` / blackhole.py `BlackholeInterpBuilder.setup_descrs`) and
/// is process-global.
pub fn ensure_finish_setup() {
    if FINISH_SETUP_CURRENT.with(std::cell::Cell::get) {
        return;
    }
    // pyjitpl.py `self.setup_descrs(asm.descrs)` and blackhole.py
    // `BlackholeInterpBuilder.setup_descrs(asm.descrs)` share one list.
    // This is the single owner; every other path runs this function
    // rather than installing the pool itself.
    let already = METAINTERP_SD.with(|r| r.borrow().finish_setup_done);
    if !already {
        crate::jitcode_runtime::install_global_build_descr_pool();
        use std::sync::Once;
        static FRAME_VALUE_COUNT_INIT: Once = Once::new();
        FRAME_VALUE_COUNT_INIT.call_once(|| {
            majit_ir::resumedata::set_frame_value_count_fn(frame_value_count_at);
        });
    }
    use crate::assembler::ASSEMBLER_STATE;
    let snapshot = ASSEMBLER_STATE.with(|a| {
        let asm = a.borrow();
        let republishes = METAINTERP_SD.with(|r| {
            r.borrow()
                .finish_setup_would_republish(asm.insns.len(), asm.all_liveness.len())
        });
        republishes.then(|| (asm.insns.clone(), asm.all_liveness.clone()))
    });
    let Some((insns, all_liveness)) = snapshot else {
        FINISH_SETUP_CURRENT.with(|c| c.set(true));
        return;
    };
    crate::jitcode_runtime::rehydrate_build_descr_raw_sets();
    METAINTERP_SD.with(|r| {
        r.borrow_mut().finish_setup_if_needed(&insns, all_liveness);
    });
    FINISH_SETUP_CURRENT.with(|c| c.set(true));
}

#[cfg(test)]
pub(crate) fn test_refresh_finish_setup() {
    METAINTERP_SD.with(|slot| slot.borrow_mut().finish_setup_done = false);
    ensure_finish_setup();
}

/// pyjitpl.py setup: frame.jitcode — resolve the JitCode for the frame's
/// `PyCode` wrapper through the writer-side CallControl.get_jitcode path.
/// `code` is the wrapper, never a raw `CodeObject*`.
pub(crate) fn jitcode_for(code: *const ()) -> *const JitCode {
    ensure_finish_setup();
    if code.is_null() {
        if let Some(existing) = METAINTERP_SD.with(|r| r.borrow().compiled_jitcode_lookup(code)) {
            return existing;
        }
        return METAINTERP_SD.with(|r| r.borrow_mut().jitcode_for(code, None));
    }
    // Nursery `PyCode` (`pycode.py` `class PyCode(W_Root)` /
    // `malloc_fixedsize`): `ensure_majit_jitcode` compiles and can collect.
    // Pin the wrapper and re-read it (`gctransform/shadowstack.py`
    // `push_roots`). `compiled_jitcode_lookup` unwraps via
    // `w_code_get_ptr`; a from-space copy is a use-after-free.
    let pin = GreenRefPin::pin_one(code as usize);
    let code = pin.get() as *const ();
    if let Some(existing) = METAINTERP_SD.with(|r| r.borrow().compiled_jitcode_lookup(code)) {
        return existing;
    }
    let raw_code = unsafe { pyre_interpreter::w_code_get_ptr(code as pyre_object::PyObjectRef) };
    if !raw_code.is_null() {
        let callbacks = crate::callbacks::try_get().unwrap_or_else(|| {
            panic!(
                "CallJitCallbacks not initialized while resolving JitCode for PyCode {:p}",
                code
            )
        });
        if !(callbacks.ensure_majit_jitcode)(raw_code, pin.get() as *const ()) {
            return std::ptr::null();
        }
        if let Some(existing) =
            METAINTERP_SD.with(|r| r.borrow().compiled_jitcode_lookup(pin.get() as *const ()))
        {
            return existing;
        }
        return std::ptr::null();
    }
    METAINTERP_SD.with(|r| r.borrow_mut().jitcode_for(pin.get() as *const (), None))
}

/// Install one CodeWriter-owned PyJitCode payload into trace-side
/// MetaInterpStaticData. Used by the lazy CallControl.get_jitcode drain path
/// to publish the same Arc that CallControl.jitcodes stores.
pub fn install_jitcode_for(
    code: *const (),
    payload: std::sync::Arc<crate::PyJitCode>,
) -> *const () {
    ensure_finish_setup();
    // Production callers pass the owner `PyCode` wrapper. Stamp it
    // unconditionally; a debug assertion checks the type instead of a
    // production `ob_type` branch that guesses what `code` is.
    if !code.is_null() {
        #[cfg(debug_assertions)]
        debug_assert!(
            unsafe { pyre_interpreter::pycode::is_code(code as pyre_object::PyObjectRef) },
            "install_jitcode_for `code` must be a PyCode wrapper"
        );
        payload.stamp_w_code(code);
    }
    #[cfg(debug_assertions)]
    if !payload.is_skeleton() {
        debug_assert_python_jitcode_carries_wrapper(&payload);
    }
    METAINTERP_SD.with(|r| r.borrow_mut().jitcode_for(code, Some(payload)) as *const ())
}

/// Install a build-time (code_ptr-less) portal jitcode into the process-global
/// `MetaInterpStaticData.jitcodes` at a FIXED absolute `index`, growing the
/// store with skeleton placeholders as needed and overwriting any occupant of
/// `index`.
///
/// Unlike [`install_jitcode_for`] (which appends at `len()` and stamps a fresh
/// slot), this honours the jitcode's baked absolute `JitCode::index` — a
/// build-time interpreter portal (jd1's `unpackiterable_portal`,
/// index 0) carries that index in its serialized `OnceLock`, and a resume frame
/// records it verbatim (`dispatch.rs` `frame.jitcode.try_index()`).  For the
/// resume decoders to resolve `sd.jitcodes[index]` to the portal, it must sit
/// at exactly that slot.
///
/// The two index spaces no longer overlap: the leading
/// `jitcode_count()` slots are reserved for build-time indices
/// (`MetaInterpStaticData::reserve_build_time_index_space`) and runtime
/// PyCode entries append above them, so the write below can only replace a
/// reserved skeleton or an earlier install of the same portal.
///
/// Dropping the install is NOT an available shortcut, measured: without it the
/// jd1 live-enter blackhole resume resolves slot 0 to the user jitcode that
/// happens to own it and decodes garbage —
/// `synth/slots_class_var_conflict` SIGSEGVs in
/// `blackhole_resume_via_rd_numb` on dynasm and cranelift, and passes again
/// under `PYRE_NO_JD1=1` / `PYRE_JD1_NO_ENTER=1`.  The resume path does not
/// reach the build-time store on its own; only the index-space unification
/// removes the collision.
pub fn install_build_time_jitcode_at(index: usize, payload: std::sync::Arc<crate::PyJitCode>) {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let mut sd = r.borrow_mut();
        sd.reserve_build_time_index_space();
        // Idempotent same-value stamp: the portal core already carries `index`.
        payload.jitcode.set_index(index);
        let slot = Box::new(JitCode {
            index: index as i32,
            payload,
        });
        if index < sd.jitcodes.len() {
            debug_assert!(
                sd.jitcodes[index].payload.is_skeleton()
                    || unsafe { sd.jitcodes[index].raw_code() }.is_null(),
                "build-time slot {index} is occupied by a runtime PyCode entry",
            );
            sd.jitcodes[index] = slot;
        } else {
            sd.jitcodes.push(slot);
        }
        sd.remember_jitcode_constants_write(index);
    });
}

/// Publish one frozen source-translation JitCode into the unified runtime
/// registry on demand. RPython's `warmspot.py` installs the complete
/// `CodeWriter.make_jitcodes()` list, so an `MIFrame` created for a translated
/// helper resolves through the same absolute index as a portal frame. Pyre
/// keeps the frozen table lazy; materialize the selected entry without
/// changing that ownership or numbering shape.
pub fn ensure_build_time_jitcode_at(index: usize) -> Option<std::sync::Arc<crate::PyJitCode>> {
    ensure_finish_setup();
    if let Some(payload) = METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.jitcodes
            .get(index)
            .filter(|entry| !entry.payload.is_skeleton())
            .map(|entry| std::sync::Arc::clone(&entry.payload))
    }) {
        return Some(payload);
    }

    let runtime = crate::jitcode_runtime::get_runtime_jitcode_by_index(index)?;
    // Assembler `has_abort_flag` is not serialized on frozen helper
    // JitCode. Scan the body so the published flag matches `abort/`
    // in the bytecode (`ssa_emitter.rs` `has_abort_flag`). Capture
    // still numbers per-pc (`helper_resume_can_reach_abort`);
    // `call_jit.rs` `resolve_jitcode` keeps the transparent-helper
    // exemption that flag would otherwise impose.
    let has_abort =
        crate::jitcode_runtime::decoded_ops(runtime.code.as_slice()).any(|op| op.opname == "abort");
    let payload = std::sync::Arc::new(crate::PyJitCode::from_core_degenerate(
        runtime,
        std::ptr::null(),
        has_abort,
    ));
    install_build_time_jitcode_at(index, std::sync::Arc::clone(&payload));
    Some(payload)
}

/// Append a jitcode that has no Python `CodeObject` and hand back its index.
///
/// `warmspot.py:282` installs `CodeWriter.make_jitcodes()` wholesale, so every
/// graph upstream traces — including the interpreter's own, such as
/// `typeobject.py descr_call` — already has a slot and an absolute index. Pyre
/// builds its table from Python `CodeObject`s plus whatever the build-time BFS
/// from the portal reaches, and that BFS stops short of the type-call spine
/// (`call_function_impl_raw` is reached, `call_function_impl_result` is not),
/// so a graph pyre needs as a resume level has to be added here instead.
///
/// The slot appends past [`reserve_build_time_index_space`], the same place a
/// runtime `PyCode` entry lands, so no baked build-time index is displaced.
/// The payload carries a null `code_ptr`: `raw_code_for_jitcode_index` already
/// reports that as "no raw code" for the jd1 drain portal, and the consumers
/// that key a level by its Python code object read it through that accessor.
pub fn install_codeless_jitcode(payload: std::sync::Arc<crate::PyJitCode>) -> i32 {
    debug_assert!(
        payload.code_ptr.is_null(),
        "install_codeless_jitcode is for a jitcode with no Python CodeObject",
    );
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let mut sd = r.borrow_mut();
        sd.reserve_build_time_index_space();
        let index = sd.jitcodes.len() as i32;
        MetaInterpStaticData::stamp_payload_index(index, &payload);
        sd.jitcodes.push(Box::new(JitCode { index, payload }));
        sd.remember_jitcode_constants_write(index as usize);
        index
    })
}

/// `framework.py root_walker.walk_roots` parity for the persistent
/// `MetaInterpStaticData.jitcodes` list (warmspot.py
/// `self.metainterp_sd.jitcodes = jitcodes`).  Each entry's PyCode
/// wrapper is the payload `w_code` slot.
///
/// Also forwards `payload.w_code` of every jitcode still owned by the
/// running `CallControl.jitcodes` (via `walk_writer_jitcode_code_roots`).
/// `get_jitcode` stamps the wrapper on a skeleton there; `install_jitcodes`
/// rejects skeletons, so that dict is the owner until the drain installs
/// a populated payload.
///
/// PyCode wrappers are ordinary movable GC objects. The visitor therefore
/// forwards each slot in place on minor collections (`PyCode` is a nursery
/// `W_Root`, `malloc_fixedsize`) as well as marking it on majors. The
/// process-global walker shares the `MetaInterpStaticData.jitcodes` owner
/// with the jitcode constants.
pub fn walk_jitcode_code_roots(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    METAINTERP_SD.with(|state| {
        walk_jitcode_code_roots_in(&state.borrow(), visitor);
    });
}

/// Forward `payload.w_code` in place. Shared by the SD walk and by
/// `CallControl.jitcodes` while a skeleton is queued.
pub fn walk_payload_w_code(
    payload: &crate::PyJitCode,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let cell = &payload.w_code;
    let mut gcref = majit_ir::GcRef(cell.get() as usize);
    if gcref.0 == 0 {
        return;
    }
    let before = gcref.0;
    visitor(&mut gcref);
    if gcref.0 != before {
        cell.set(gcref.0 as i64);
    }
}

fn walk_jitcode_code_roots_in(
    sd: &MetaInterpStaticData,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    for jc in sd.jitcodes.iter() {
        walk_payload_w_code(&jc.payload, visitor);
    }
    if let Some(cb) = crate::callbacks::try_get() {
        (cb.walk_writer_jitcode_code_roots)(visitor);
    }
}

/// # Safety
/// `data` must come from [`capture_jitcode_constants_root_area`], and the GIL
/// must be held or all mutators quiesced.
pub unsafe fn walk_jitcode_code_roots_area(
    data: *const (),
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let state = unsafe { &*(data as *const RefCell<MetaInterpStaticData>) };
    // A collection may be re-entrant while the owner has a shared borrow. The
    // GIL or collector quiescence suspends that owner for the walk;
    // reading through RefCell::as_ptr avoids dropping all jitcode roots merely
    // because that suspended read borrow is live.
    let sd = unsafe { &*state.as_ptr() };
    walk_jitcode_code_roots_in(sd, visitor);
}

/// Install the complete `CodeWriter.make_jitcodes()` result into
/// `MetaInterpStaticData.jitcodes`. Setup-time bulk publish only.
///
/// RPython warmspot.py:281-282 stores the list returned by
/// `codewriter.make_jitcodes()` directly on `metainterp_sd.jitcodes`.
/// This function is the pyre-side analog and is invoked exclusively
/// from `register_portal_jitdriver` after the JitDriver-rooted
/// `make_jitcodes()` drain. Pyre may call that boundary more than once
/// while it still has lazy portal-entry setup, so the implementation
/// merges payloads without moving existing SD entries.
pub fn install_jitcodes(jitcodes: Vec<std::sync::Arc<crate::PyJitCode>>) {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        r.borrow_mut().set_jitcodes_from_make_result(jitcodes);
    });
}

/// A jitcode whose `code_ptr` names a Python `CodeObject` must carry
/// that object's `PyCode` wrapper, and the wrapper's `code_ptr` field
/// must be the same graph identity.
#[cfg(debug_assertions)]
fn debug_assert_python_jitcode_carries_wrapper(payload: &crate::PyJitCode) {
    if payload.code_ptr.is_null() {
        return;
    }
    let w = payload.w_code.get();
    debug_assert!(
        w != 0,
        "Python-code jitcode (code_ptr={:p}) must carry a non-null payload.w_code",
        payload.code_ptr,
    );
    let wrapped = unsafe { pyre_interpreter::w_code_get_ptr(w as pyre_object::PyObjectRef) };
    debug_assert_eq!(
        wrapped, payload.code_ptr,
        "payload.w_code's code_ptr must equal payload.code_ptr"
    );
}

/// Return the SD-local `jitcode.index` for this `PyCode`, ensuring
/// the entry through the same `jitcode_for()` / CallControl path used by
/// trace frame setup.
pub fn ensure_jitcode_index(code: *const ()) -> Option<i32> {
    if code.is_null() {
        return None;
    }
    let jitcode = jitcode_for(code);
    if jitcode.is_null() {
        return None;
    }
    Some(unsafe { (*jitcode).index })
}

/// Return the `JitCode*` for this `PyCode` as an opaque pointer,
/// ensuring the entry through the same path as `ensure_jitcode_index`.
#[doc(hidden)]
pub fn ensure_jitcode_ptr(code: *const ()) -> Option<*const ()> {
    if code.is_null() {
        return None;
    }
    let jitcode = jitcode_for(code);
    (!jitcode.is_null()).then_some(jitcode as *const ())
}

#[doc(hidden)]
pub fn frame_locals_cells_stack_array_ref(ctx: &mut TraceCtx, frame: OpRef) -> OpRef {
    frame_locals_cells_stack_array(ctx, frame)
}

/// One index space. `CodeWriter.make_jitcodes` numbers each body, `warmspot`
/// stores that list on `pyjitpl.py` `MetaInterpStaticData.jitcodes`, and
/// `resume.py` `rebuild_from_resumedata` / `blackhole.py` `resume_in_blackhole`
/// index only that list.
///
/// A build-time index (`index < jitcode_runtime::jitcode_count()`) is a vacant
/// skeleton until this materializes the frozen body into `sd.jitcodes[index]`
/// via [`ensure_build_time_jitcode_at`]. That helper borrows `METAINTERP_SD`
/// itself, so the check drops its borrow before the call. Runtime indices stay
/// `>= jitcode_count()` and take the straight `sd.jitcodes` read; the default
/// non-interpret path only carries those.
///
/// Returns the payload only when the slot is occupied by a real body. A shared
/// null skeleton is a vacant marker and is never stamped.
/// Borrow a materialized `PyJitCode` without cloning its `Arc` on the fast path.
/// Callers must not re-enter `METAINTERP_SD` inside `f`.
pub(crate) fn with_jitcode_payload_at<R>(
    jitcode_index: i32,
    f: impl FnOnce(&crate::PyJitCode) -> R,
) -> Option<R> {
    if jitcode_index < 0 {
        return None;
    }
    let index = jitcode_index as usize;
    let mut f = Some(f);
    if let Some(res) = METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.jitcodes
            .get(index)
            .filter(|entry| !entry.payload.is_skeleton())
            .map(|entry| f.take().unwrap()(entry.payload.as_ref()))
    }) {
        return Some(res);
    }
    jitcode_payload_at(jitcode_index).map(|pjc| f.take().unwrap()(pjc.as_ref()))
}

pub fn jitcode_payload_at(jitcode_index: i32) -> Option<std::sync::Arc<crate::PyJitCode>> {
    if jitcode_index < 0 {
        return None;
    }
    let index = jitcode_index as usize;
    let hit = METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        if !sd.finish_setup_done {
            return None;
        }
        sd.jitcodes.get(index).and_then(|entry| {
            if entry.payload.is_skeleton() {
                None
            } else {
                Some(std::sync::Arc::clone(&entry.payload))
            }
        })
    });
    if hit.is_some() {
        return hit;
    }
    ensure_finish_setup();
    let build_time_len = crate::jitcode_runtime::jitcode_count();
    let needs_reserve = METAINTERP_SD.with(|r| r.borrow().jitcodes.len() < build_time_len);
    if needs_reserve {
        METAINTERP_SD.with(|r| r.borrow_mut().reserve_build_time_index_space());
    }
    if index < build_time_len {
        let vacant = METAINTERP_SD.with(|r| {
            let sd = r.borrow();
            sd.jitcodes
                .get(index)
                .map(|entry| entry.payload.is_skeleton())
                .unwrap_or(true)
        });
        if vacant {
            ensure_build_time_jitcode_at(index);
        }
    }
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.jitcodes.get(index).and_then(|entry| {
            if entry.payload.is_skeleton() {
                None
            } else {
                Some(std::sync::Arc::clone(&entry.payload))
            }
        })
    })
}

/// `MetaInterpStaticData.jitcodes[jitcode_index]`: the owner `PyCode`
/// wrapper stamped on that payload (`payload.w_code`). Codeless portals
/// keep the slot null.
pub fn code_for_jitcode_index(jitcode_index: i32) -> Option<*const ()> {
    let payload = jitcode_payload_at(jitcode_index)?;
    let w = payload.w_code.get();
    (w != 0).then_some(w as *const ())
}

/// `MetaInterpStaticData.jitcodes[jitcode_index]` helper: resolve the indexed
/// entry to its canonical raw `CodeObject*`.
///
/// Unlike [`code_for_jitcode_index`], this strips the wrapper round-trip
/// up front for callers that only need the graph identity to re-enter
/// `CallControl.jitcodes`.
pub fn raw_code_for_jitcode_index(jitcode_index: i32) -> Option<*const CodeObject> {
    let payload = jitcode_payload_at(jitcode_index)?;
    // A novable drain portal (the jd1 unpackiterable driver) is a native
    // function with no Python `CodeObject`; its degenerate PyJitCode carries
    // a null `code_ptr`. Report that as "no raw code" so the instruction-
    // decoding consumers (bare-reraise probe, traceback lineno) skip it
    // instead of dereferencing null.
    let raw = payload.code_ptr;
    (!raw.is_null()).then_some(raw)
}

/// Resolve `MetaInterpStaticData.jitcodes[jitcode_index]` to the same
/// PyJitCode payload the trace-side frame used. This keeps blackhole /
/// resume consumers on the single-store path (`resume.py`
/// `rebuild_from_resumedata`) instead of re-looking-up through a second table.
pub fn pyjitcode_for_jitcode_index(jitcode_index: i32) -> Option<std::sync::Arc<crate::PyJitCode>> {
    jitcode_payload_at(jitcode_index)
}

/// A descended helper body (`list.pop`, `w_list_append`, …) with no Python
/// `CodeObject`. Operator / ctor continuations are also `code_ptr` null but
/// already resume as a Python-pc bridge (`is_installed_level`); those stay
/// off this predicate so `handle_guard_failure` can still compile them.
pub fn jitcode_is_transparent_helper(jitcode_index: i32) -> bool {
    if jitcode_index < 0 {
        return false;
    }
    let is_null_code = METAINTERP_SD
        .with(|r| {
            let sd = r.borrow();
            sd.jitcodes.get(jitcode_index as usize).and_then(|entry| {
                (!entry.payload.is_skeleton()).then(|| entry.payload.code_ptr.is_null())
            })
        })
        .unwrap_or_else(|| {
            pyjitcode_for_jitcode_index(jitcode_index).is_some_and(|pjc| pjc.code_ptr.is_null())
        });
    is_null_code
        && !crate::operator_continuation::is_installed_level(jitcode_index)
        && !crate::ctor_continuation::is_installed_level(jitcode_index)
        && !crate::jitcode_dispatch::send_ex_continuation_is_installed_level(jitcode_index)
}

/// A jitcode compiled from a Python code object: `PyJitCode.code_ptr` is non-null.
pub fn jitcode_is_python_code(jitcode_index: i32) -> bool {
    pyjitcode_for_jitcode_index(jitcode_index).is_some_and(|pjc| !pjc.code_ptr.is_null())
}

/// `PyFrame.frame_finished_execution = True` for a blackhole level that has
/// left its caller by no-handler exception propagation.
///
/// A zero pointer is the inlined level whose frame was never materialized, the
/// state upstream reaches by keeping the MIFrame virtual; there is no object to
/// mark and no observer that could ask.
///
/// Only `handle_operation_error` no-handler propagation stores the bit here;
/// a return already executed the RETURN_VALUE flags store.
pub fn finish_blackhole_level_frame(frame_ptr: i64, got_exception: bool) {
    if frame_ptr == 0 || !got_exception {
        return;
    }
    // SAFETY: the caller resolved this from the blackhole level's own
    // `virtualizable_ptr`, which `convert_and_run_from_pyjitpl` fills from the
    // per-level concrete frame list, and the level is being torn down here so
    // no other borrow of it is live.
    unsafe {
        (*(frame_ptr as *mut pyre_interpreter::PyFrame)).set_frame_finished_execution(true);
    }
}

/// Write opcode-entry stack into a blackhole frame that resumes at an
/// opcode-entry / `jit_merge_point` `-live-`.
///
/// `resume.py` `rebuild_from_resumedata` / `blackhole.py`
/// `setup_resume_at_op` resume each frame at its jitcode pc. A parent
/// paused under a nested helper is at the CALL's `-live-`; its popped
/// operands live in the register section. `depth_for_jitcode_pc_pred`
/// at that pc is the containing opcode's Python-entry depth, and
/// applying it would put the already-cleared NULL slots back on the
/// stack. Mid-opcode frames keep the image
/// `write_from_resume_data_partial` restored.
pub fn restore_inner_blackhole_opcode_entry_stack(
    bh: &mut majit_metainterp::blackhole::BlackholeInterpreter,
    pending_exception: bool,
) {
    // GNF leftover-fill restores CALL args so the blackhole re-pops them
    // (`pickle_async`). An exception resume has already consumed the
    // raising opcode's stack; `handle_exception_in_frame` then lands in
    // the handler. Filling Call leftover at that coordinate inflates
    // vsd into `seen.append(e)` (`list.append() 2 given`).
    if pending_exception {
        return;
    }
    // Innermost is the guard's own frame (`setup_resume_at_op` at the
    // fail-args pc). Callers on `nextblackholeinterp` are parents.
    let mut parent = false;
    let mut node = Some(bh);
    while let Some(interp) = node {
        restore_one_inner_blackhole_stack(interp, parent);
        parent = true;
        node = interp.nextblackholeinterp.as_mut().map(|b| &mut **b);
    }
}

fn containing_python_instruction(
    pjc: &crate::pyjitcode::PyJitCode,
    position: usize,
) -> Option<(Instruction, OpArg)> {
    // Exact-then-containing, trivia-skipped (`opcode_owner_py_pc`).
    // `forward_py_pc_for_jitcode_pc` can name the next opcode (BUILD_TUPLE
    // after `a + b`); block-head `containing_py_pc_for_jitcode_pc` names
    // CACHE at a CALL opcode-entry `-live-` and would skip leftover.
    if pjc.code_ptr.is_null() {
        return None;
    }
    let py = crate::py_coord::opcode_owner_py_pc_for_payload(pjc, position);
    // SAFETY: `code_ptr` is the CodeObject this jitcode was compiled from
    // and lives as long as the payload.
    let code = unsafe { &*pjc.code_ptr };
    pyre_interpreter::pyopcode::decode_instruction_at(code, py)
}

/// True when this resume's operand stack has already been popped.
///
/// `emit_popvalue_ref!` SET-None those slots before the residual CALL.
/// Leftover-fill then restores the CALL args (`pickle_async`). A handler
/// CALL (`seen.append(e)`) still holds live operands, so filling would
/// inflate vsd.
fn blackhole_python_stack_base(
    interp: &majit_metainterp::blackhole::BlackholeInterpreter,
) -> usize {
    if interp.virtualizable_stack_base != 0 {
        interp.virtualizable_stack_base
    } else {
        concrete_nlocals(interp.virtualizable_ptr as usize).unwrap_or(0)
    }
}

fn opcode_entry_operand_stack_already_popped(
    interp: &majit_metainterp::blackhole::BlackholeInterpreter,
    jitcode_index: i32,
) -> bool {
    let maps = bridge_semantic_maps_from_jitcode_pc(jitcode_index, interp.position as i32);
    let depth = maps.stack_depth_at_pc;
    if depth == 0 {
        return false;
    }
    let stack_base = blackhole_python_stack_base(interp);
    let frame_ptr = interp.virtualizable_ptr as usize;
    (0..depth)
        .all(|d| concrete_stack_value(frame_ptr, stack_base + d).is_some_and(|obj| obj.is_null()))
}

/// Compact-slot → GET dest colors `emit_popvalue_ref` recorded for the
/// opcode that owns `jit_pc` (`jtransform.py handle_regular_call`).
///
/// After-pops `-live-` is re-keyed to fallthrough, so the exact-py lookup
/// at that marker misses `pop_slot_color_by_py_pc[CALL]`. The residual
/// keeps the CALL exact py.
fn leftover_pop_slot_colors(jitcode_index: i32, jit_pc: usize) -> Vec<(u16, u16)> {
    match pyjitcode_for_jitcode_index(jitcode_index) {
        Some(pjc) => leftover_pop_slot_colors_from(&pjc, jitcode_index, jit_pc).into_owned(),
        None => Vec::new(),
    }
}

fn leftover_pop_slot_colors_from<'a>(
    pjc: &'a crate::PyJitCode,
    jitcode_index: i32,
    jit_pc: usize,
) -> std::borrow::Cow<'a, [(u16, u16)]> {
    if let Some(slot) = pjc.op_marker_facts_at(jit_pc) {
        let slice = slot.leftover_pop_slot_colors.get_or_init(|| {
            leftover_pop_slot_colors_uncached(jitcode_index, jit_pc).into_boxed_slice()
        });
        return std::borrow::Cow::Borrowed(slice);
    }
    std::borrow::Cow::Owned(leftover_pop_slot_colors_uncached_from(
        pjc,
        jitcode_index,
        jit_pc,
    ))
}

fn leftover_pop_slot_colors_uncached(jitcode_index: i32, jit_pc: usize) -> Vec<(u16, u16)> {
    let Some(pjc) = pyjitcode_for_jitcode_index(jitcode_index) else {
        return Vec::new();
    };
    leftover_pop_slot_colors_uncached_from(&pjc, jitcode_index, jit_pc)
}

fn leftover_pop_slot_colors_uncached_from(
    pjc: &crate::PyJitCode,
    jitcode_index: i32,
    jit_pc: usize,
) -> Vec<(u16, u16)> {
    // After-pops `-live-` may be re-keyed to fallthrough in
    // `py_exact_by_jit_pc`. Exact-py dests then belong to the next
    // opcode (`STORE_FAST` after `IMPORT_NAME`). GET pops immediately
    // before `jit_pc` still name the popping opcode
    // (`dest_slot_colors_at_jit_pc`).
    let colors = crate::jitcode_dispatch::dest_slot_colors_at_jit_pc(pjc, jit_pc);
    if !colors.is_empty() {
        return colors.to_vec();
    }
    // Orgpc of the call / ovf: adjacent after-pops `-live-` owns the GET
    // dests (`get_list_of_active_boxes` at `pc - SIZE_LIVE_OP`).
    if pjc.jitcode.can_decode_live_vars(jit_pc, op_live())
        && let Some(adj) = crate::jitcode_dispatch::preceding_live_marker(pjc, jit_pc)
        && resume_pc_is_after_pops_from(pjc, jitcode_index, adj as i32)
    {
        return leftover_pop_slot_colors_from(pjc, jitcode_index, adj).into_owned();
    }
    // After-pops `-live-` is re-keyed to fallthrough, so the exact-py lookup
    // at that marker misses `pop_slot_color_by_py_pc[CALL]`. The residual
    // keeps the CALL exact py. Trailing after-call live is a different
    // marker: dests are dead there, and a residual fallback would name
    // CALL dests as the next opcode's locals.
    if resume_pc_is_after_pops_from(pjc, jitcode_index, jit_pc as i32) {
        if let Some(op) = crate::jitcode_dispatch::residual_call_in_opcode(pjc, jit_pc) {
            let colors = pjc.pop_slot_colors_for_jitcode_pc(op.pc);
            if !colors.is_empty() {
                return colors.to_vec();
            }
        }
        return pjc
            .resume_marker_for_jitcode_pc(jit_pc)
            .map(|start| pjc.pop_slot_colors_for_jitcode_pc(start).to_vec())
            .unwrap_or_default();
    }
    Vec::new()
}

/// Ref-bank colors `do_residual_call` (`pyjitpl.py`) reads from the
/// MIFrame. The CALL body's `residual_call_*` ListR is the popped
/// `[callable, null_or_self, arg0, …]` block leftover-fill restores.
fn leftover_residual_call_list_r(jitcode_index: i32, opcode_entry: usize) -> Vec<usize> {
    let Some(pjc) = pyjitcode_for_jitcode_index(jitcode_index) else {
        return Vec::new();
    };
    let Some(op) = crate::jitcode_dispatch::residual_call_in_opcode(&pjc, opcode_entry) else {
        return Vec::new();
    };
    let code = pjc.jitcode.code.as_slice();
    let mut offset = 0usize;
    for c in op.argcodes.chars() {
        match c {
            'i' | 'c' | 'r' | 'f' => offset += 1,
            'I' | 'F' => {
                let Some(&len) = code.get(op.pc + 1 + offset) else {
                    return Vec::new();
                };
                offset += 1 + len as usize;
            }
            'R' => {
                let len_pc = op.pc + 1 + offset;
                let Some(&len) = code.get(len_pc) else {
                    return Vec::new();
                };
                let len = len as usize;
                if len_pc + 1 + len > code.len() {
                    return Vec::new();
                }
                return (0..len).map(|i| code[len_pc + 1 + i] as usize).collect();
            }
            'd' | 'j' => offset += 2,
            'L' => offset += majit_jitcode::jitcode::LABEL_OPERAND_SIZE,
            '>' => break,
            _ => return Vec::new(),
        }
    }
    Vec::new()
}

/// Write one leftover operand from a live Ref color.
///
/// `assemble_call_stack_overrides` binds GET dests and residual ListR
/// the same way. `ConstPtr(0)` holes stay empty until the const_ref
/// pass writes them.
fn leftover_store_operand_from_color(
    interp: &majit_metainterp::blackhole::BlackholeInterpreter,
    frame_ptr: usize,
    stack_base: usize,
    depth: usize,
    const_ref_slots: &[(u16, i64)],
    slot: usize,
    color: usize,
) {
    if slot < stack_base || slot >= stack_base + depth {
        return;
    }
    if const_ref_slots
        .iter()
        .any(|&(s, raw)| s as usize == slot && raw == 0)
    {
        return;
    }
    if concrete_stack_value(frame_ptr, slot).is_some_and(|obj| !obj.is_null()) {
        return;
    }
    let value = interp.registers_r.get(color).copied().unwrap_or(0);
    if value == 0 {
        return;
    }
    store_live_frame_array_slot(frame_ptr, slot, Value::Ref(majit_ir::GcRef(value as usize)));
}

fn restore_one_inner_blackhole_stack(
    interp: &mut majit_metainterp::blackhole::BlackholeInterpreter,
    _parent: bool,
) {
    let Some(jitcode_index) = interp.jitcode.try_index() else {
        return;
    };
    let frame_ptr = interp.virtualizable_ptr;
    if frame_ptr == 0 {
        return;
    }
    // SAFETY: `virtualizable_ptr` was bound from this level's frame red
    // (`portal_red_regs_at`); a helper leftover is not a `PyFrame`.
    if !unsafe { py_type_check(frame_ptr as PyObjectRef, &FRAME_TYPE) } {
        return;
    }
    // Leftover-fill restores opcode-entry operands so the blackhole
    // re-pops them (`leftover_store_operand_from_color` /
    // `write_from_resume_data_partial`). A call-site / mid-opcode /
    // helper pc has dest filled by `_setup_return_value_*`
    // (`blackhole.py`) or keeps the vable image. Filling there re-runs
    // FOR_ITER after a GuardClass whose orgpc was not itself a `-live-`.
    let Some(pjc) = pyjitcode_for_jitcode_index(jitcode_index as i32) else {
        return;
    };
    let opcode_entry = pjc.resume_marker_for_jitcode_pc(interp.position);
    let at_opcode_entry = opcode_entry == Some(interp.position)
        && pjc.jitcode.can_decode_live_vars(interp.position, op_live());
    // Opcode-entry leftover-fill re-pops the operands that marker still
    // names (`consume_boxes` / `leftover_store_operand_from_color`).
    // After-pops / trailing after-call `-live-` already hold those
    // values in GET dest registers (`handle_regular_call`); filling the
    // NULL dest slots grows vsd over the values still below the call
    // (`seen.add(own_lineno(i))` calling an int). An exception resume
    // already returned above (`seen.append(e)`). `already_popped` keeps
    // a handler whose stack still holds live operands.
    if resume_pc_hides_pop_dests(jitcode_index as i32, interp.position as i32) {
        return;
    }
    if !at_opcode_entry {
        return;
    }
    let Some((_instruction, _)) = containing_python_instruction(&pjc, interp.position) else {
        return;
    };
    let already_popped = opcode_entry_operand_stack_already_popped(interp, jitcode_index as i32);
    let fill_pc = interp.position;
    let maps = bridge_semantic_maps_from_jitcode_pc(jitcode_index as i32, fill_pc as i32);
    let stack_base = blackhole_python_stack_base(interp);
    let depth = maps.stack_depth_at_pc;
    // Invert live colors onto operand-stack slots (`reconstruct_inline_recipe`).
    // A COPY/short-circuit color can own more than one stack slot. Locals
    // already landed through `write_from_resume_data_partial`
    // (`virtualizable.py`); `semantic_ref_slots_for_reg_color` also returns
    // them, and a coalesced TOS/local color would write the COMPARE bool
    // into `acc` on the loop-exit `ContinueRunningNormally`.
    let mut const_ref_slots = const_ref_slots_from_pc_pred(jitcode_index as i32, fill_pc as i32);
    // Opcode-entry snapshot of this frame (`const_ref_slots_by_jit_pc` at
    // the containing Python opcode). Predecessor lookup at an interior
    // CALL offset can miss that table; the floor start is the CALL /
    // FOR_ITER entry. `pcdep_slot_var_resume` records Variables only, so
    // `LOAD_GLOBAL` / `PUSH_NULL` live here (`history.py`).
    if let Some(pjc) = pyjitcode_for_jitcode_index(jitcode_index as i32) {
        let py = crate::py_coord::opcode_owner_py_pc_for_payload(&pjc, fill_pc);
        if let Some((_, slots)) = pjc
            .metadata
            .const_ref_slots_by_jit_pc
            .iter()
            .find(|(off, _)| crate::py_coord::opcode_owner_py_pc_for_payload(&pjc, *off) == py)
        {
            for (slot, raw) in crate::PyJitCodeMetadata::snapshot_const_ref_slots(slots) {
                if !const_ref_slots.iter().any(|(s, _)| *s == slot) {
                    const_ref_slots.push((slot, raw));
                }
            }
        }
    }
    let pop_slot_colors = leftover_pop_slot_colors(jitcode_index as i32, fill_pc);
    let residual_list_r = leftover_residual_call_list_r(jitcode_index as i32, fill_pc);
    // Mid-opcode pop leaves CONST_NULL holes the color map still names
    // (`pickle_async` GNF re-pops CALL args). Opcode-entry still holds the
    // snapshot boxes `write_from_resume_data_partial` rebuilt
    // (`resume.py` `rebuild_from_resumedata`). Fill only a NULL hole
    // left by a mid-opcode pop in this frame's array.
    if already_popped {
        for (color, &value) in interp.registers_r.iter().enumerate() {
            if value == 0 {
                continue;
            }
            for slot in
                semantic_ref_slots_for_reg_color(stack_base, depth, &maps.pcdep_entries, color)
            {
                leftover_store_operand_from_color(
                    interp,
                    frame_ptr as usize,
                    stack_base,
                    depth,
                    &const_ref_slots,
                    slot,
                    color,
                );
            }
        }
        // GET dest colors `emit_popvalue_ref` recorded. Opcode-entry pcdep
        // names the pre-pop Variables; after the pops those values live in
        // the GET dests (`handle_regular_call`).
        for &(slot, color) in &pop_slot_colors {
            leftover_store_operand_from_color(
                interp,
                frame_ptr as usize,
                stack_base,
                depth,
                &const_ref_slots,
                slot as usize,
                color as usize,
            );
        }
        // `do_residual_call` ListR is the same `[callable, null_or_self,
        // arg0, …]` block the blackhole re-pops from the operand region.
        // IMPORT_NAME's residual ListR is `[frame, name, fromlist, level]`
        // — not the dest slots. Fill only when ListR is the operand-stack
        // block (`handle_regular_call` CALL / FOR_ITER peek).
        if residual_list_r.len() == depth || residual_list_r.len() == pop_slot_colors.len() {
            for (i, &color) in residual_list_r.iter().enumerate() {
                leftover_store_operand_from_color(
                    interp,
                    frame_ptr as usize,
                    stack_base,
                    depth,
                    &const_ref_slots,
                    stack_base + i,
                    color,
                );
            }
        }
    }
    // Registerless operand-stack constants (`const_ref_slots_at_pc`).
    // COMPARE `== 0` keeps the right operand only in this table; the
    // color map omits it, so a color-only restore left that slot NULL
    // and the opcode-start re-pop raised `comparison on null operand`.
    // raw==0 is this frame's PUSH_NULL; write it so a leftover color
    // cannot occupy the slot.
    for &(slot, raw) in &const_ref_slots {
        let slot = slot as usize;
        if slot < stack_base || slot >= stack_base + depth {
            continue;
        }
        // A live non-null word is the opcode-entry operand
        // `write_from_resume_data_partial` already rebuilt. raw==0 is
        // PUSH_NULL for this snapshot slot; writing it over a live
        // callable is `call on null callable` at the blackhole re-pop.
        // Color-fill above already refuses these raw==0 slots, so a
        // leftover color cannot occupy them — fill only a NULL hole.
        if concrete_stack_value(frame_ptr as usize, slot).is_some_and(|obj| !obj.is_null()) {
            continue;
        }
        store_live_frame_array_slot(
            frame_ptr as usize,
            slot,
            Value::Ref(majit_ir::GcRef(raw as usize)),
        );
    }
    // Pops dropped vsd; restore it so GNF / CALL-entry collapse re-pops
    // CALL args. A handler CALL already has a live vsd (`e` on stack);
    // rewriting it to the opcode-entry depth is `seen.append(e)` arity.
    // Mixed images (live slots below NULL dests, `already_popped` false)
    // keep the restored vsd: growing over dest holes is
    // `call on null callable` at the blackhole re-pop.
    let want_vsd = stack_base + depth;
    if already_popped {
        store_live_frame_static_int(frame_ptr as usize, 2, want_vsd as i64);
    }
}

/// The runner is `warmspot.py ll_portal_runner`'s `portal_ptr`
/// (`PyFrame.dispatch` inside the open enter/leave). pyre-jit owns it
/// because it runs the eval loop.
static PYTHON_PORTAL_BH_RUNNER: std::sync::OnceLock<extern "C" fn(i64, i64, i64, i64, i64) -> i64> =
    std::sync::OnceLock::new();

/// Install the Python-portal blackhole runner. Set once; a second call
/// with the same function is a no-op.
pub fn register_python_portal_bh_runner(f: extern "C" fn(i64, i64, i64, i64, i64) -> i64) {
    if let Some(&existing) = PYTHON_PORTAL_BH_RUNNER.get() {
        if std::ptr::fn_addr_eq(existing, f) {
            return;
        }
    }
    let _ = PYTHON_PORTAL_BH_RUNNER.set(f);
}

/// `get_portal_runner` table for a Python-portal blackhole.
///
/// `bhimpl_jit_merge_point`'s recursive-portal arm calls
/// `portal_runner_adr`. The static table copies `ll_portal_runner_shim`,
/// which is `execute_frame` for a fresh activation (`compile_tmp_callback`).
/// Convert, resume, and walker-abort cash walk an already-entered chain, so
/// the runner is the registered Python-portal blackhole runner (`portal_ptr` =
/// `PyFrame.dispatch` inside the open enter/leave), the same jd0
/// `resume_in_blackhole` installs.
pub fn python_portal_bh_jitdrivers_sd(
    sd: &majit_metainterp::MetaInterpStaticData,
) -> std::sync::Arc<[majit_metainterp::blackhole::BhJitDriverSd]> {
    // `blackhole.py get_portal_runner`:
    //   jitdriver_sd = self.builder.metainterp_sd.jitdrivers_sd[jdindex]
    //   fnptr        = adr2int(jitdriver_sd.portal_runner_adr)
    //   calldescr    = jitdriver_sd.mainjitcode.calldescr
    //
    // The table keeps every driver at its own `jdindex`: a resumed jd1 or jd2
    // jitcode still carries that index, so a one-slot table would leave its
    // `handle_jitexc_from_bh` unreachable. Only jd0's slot is replaced.
    sd.entered_portal_bh_jitdrivers_sd(|table| {
        let mut table = table.to_vec();
        let extra_info = table
            .first()
            .map(|jd| jd.mainjitcode_calldescr.extra_info.clone())
            .unwrap_or_default();
        let orig_vinfo = table
            .first()
            .map(|jd| jd.virtualizable_info)
            .unwrap_or(std::ptr::null());
        let jd0 = majit_metainterp::blackhole::BhJitDriverSd {
            result_type: majit_metainterp::blackhole::BhReturnType::Ref,
            portal_runner_ptr: Some(*PYTHON_PORTAL_BH_RUNNER.get().expect(
                "register_python_portal_bh_runner must run before a Python-portal blackhole",
            )),
            handle_jitexc_from_bh: sd
                .with_jitdriver_sd(0, |jd| jd.handle_jitexc_from_bh)
                .flatten(),
            virtualizable_info: orig_vinfo,
            mainjitcode_calldescr: {
                // `get_portal_runner` returns this descr paired with the
                // Python-portal blackhole runner, and the blackhole
                // recursive-portal resume (`bhimpl_recursive_call_r` ->
                // `bh_call_r`) verifies the merged green+red argument banks
                // against it — so it must describe the portal runner, not the
                // traced function. The runner consumes the warmspot
                // `portalfunc_ARGS` (`warmspot.py ll_portal_runner`): greens
                // `[next_instr:i, is_being_profiled:i, pycode:r]` + reds
                // `[frame:r, ec:r]` (`interp_jit.py`) = 2 int + 3 ref.
                // Fresh descr so `descr.py CallDescr.create_call_stub` sees
                // `"iirrr"` / `'r'`. Cloning a traced-function calldescr and
                // rewriting those two fields would keep a stub selected for
                // the traced function (`BhCallDescr::clone` copies a resolved
                // `call_stub`). `from_arg_classes` leaves the stub unresolved
                // and keeps extra_info from table[0].
                majit_metainterp::blackhole::BhCallDescr::from_arg_classes(
                    "iirrr".to_string(),
                    'r',
                    extra_info,
                )
            },
        };
        match table.first_mut() {
            Some(slot) => *slot = jd0,
            None => table.push(jd0),
        }
        std::sync::Arc::from(table)
    })
}

/// Inner `finally` then outer `finally` of `pyframe.py execute_frame`:
/// `executioncontext.py return_trace`, then `ExecutionContext.leave`.
///
/// `blackhole.py bhimpl_ref_return` is `LeaveFrame` only; upstream's
/// `execute_frame` jitcode above that level runs these hooks. Per-code
/// jitcode has no such wrapper, so the leave callback does it here.
/// `Some(exc)` replaces the pending outcome (`execute_frame`).
pub fn per_code_return_trace_then_leave(
    frame: *mut pyre_interpreter::PyFrame,
    mut w_exitvalue: pyre_object::PyObjectRef,
    mut got_exception: bool,
) -> Option<i64> {
    let ec =
        pyre_interpreter::call::getexecutioncontext() as *mut pyre_interpreter::PyExecutionContext;
    if ec.is_null() || frame.is_null() {
        return None;
    }
    let anchor = unsafe { pyre_interpreter::eval::FrameAnchor::from_raw(frame) };
    let roots = pyre_object::gc_roots::push_roots();
    let exit_slot = roots.base();
    let exit = roots.pin_root(w_exitvalue);
    let trace = unsafe { (*ec).return_trace(anchor.live(), exit) };
    let leave_result = match trace {
        Err(err) => {
            got_exception = true;
            w_exitvalue = roots.get(exit_slot);
            let mut pending: pyre_interpreter::PyResult = Err(err);
            let pinned = pyre_interpreter::executioncontext::PinnedResult::pin(&mut pending);
            let leave_result = unsafe { (*ec).leave(anchor.live(), w_exitvalue, got_exception) };
            pinned.reload(&mut pending);
            match leave_result {
                Err(leave_err) => Err(leave_err),
                Ok(_) => pending,
            }
        }
        Ok(live) => {
            w_exitvalue = live;
            unsafe { (*ec).leave(anchor.live(), w_exitvalue, got_exception) }
        }
    };
    match leave_result {
        // pyframe.py execute_frame: return_trace/leave replace the pending
        // outcome. Do not park it on residual-call cells.
        // `blackhole.py _exit_frame_with_exception` / `error.py
        // OperationError.get_w_value`: memoise the W on the carrier, then
        // return the carrier word itself.
        Err(mut err) => {
            let roots = pyre_object::gc_roots::push_roots();
            let slot = err.pin(&roots);
            let _ = err.to_exc_object();
            err.reload(&roots, slot);
            debug_assert!(!unsafe { (*err.as_raw()).exc_object }.is_null());
            Some(err.as_raw() as i64)
        }
        Ok(_) => None,
    }
}

/// Per-code blackhole `on_leave_level`: finished bit, then `execute_frame`'s
/// finally. Every such level already ran `ExecutionContext.enter`
/// (`walker_ec_enter` while inlining / CA-cut, republished as `topframeref`
/// by convert's `on_enter_level`). `leave` has no identity check.
pub fn finish_per_code_blackhole_level(
    frame_ptr: i64,
    w_exitvalue: pyre_object::PyObjectRef,
    got_exception: bool,
) -> Option<i64> {
    finish_blackhole_level_frame(frame_ptr, got_exception);
    if frame_ptr == 0 {
        return None;
    }
    per_code_return_trace_then_leave(
        frame_ptr as *mut pyre_interpreter::PyFrame,
        w_exitvalue,
        got_exception,
    )
}

/// `on_leave_level` for convert-and-run. Per-code levels take
/// `finish_per_code_blackhole_level`. The portal level is
/// `continue_entered_frame` → `portal_return_trace_then_leave`
/// (`bhimpl_jit_merge_point` recursive arm / bottommost CRN).
pub fn finish_blackhole_level(
    frame_ptr: i64,
    portal_frame: i64,
    ec: *mut pyre_interpreter::PyExecutionContext,
    exit: majit_metainterp::blackhole::LevelExit,
) -> Option<i64> {
    if frame_ptr != 0 && frame_ptr != portal_frame {
        let (w_exitvalue, got_exception) = match &exit {
            majit_metainterp::blackhole::LevelExit::Return(word) => {
                (*word as pyre_object::PyObjectRef, false)
            }
            majit_metainterp::blackhole::LevelExit::Exception => (pyre_object::w_none(), true),
        };
        return finish_per_code_blackhole_level(frame_ptr, w_exitvalue, got_exception);
    }
    // Only no-handler exception leave stores the bit (`handle_operation_error`); a return executed its own flags store.
    finish_blackhole_level_frame(
        frame_ptr,
        matches!(exit, majit_metainterp::blackhole::LevelExit::Exception),
    );
    if !ec.is_null() && frame_ptr != 0 {
        unsafe {
            (*ec).set_topframeref((*(frame_ptr as *mut pyre_interpreter::PyFrame)).f_backref);
        }
    }
    None
}

/// `walk_bh_regs` calls this before visiting a blackhole register bank.
///
/// `bhimpl_live` only records the marker pc. Precise liveness is a
/// collection-time `gcmap` (`jitframe` + `gcmap`), not a per-instruction
/// clear. `cleanup_registers` (`blackhole.py`) still runs at
/// `release_interp`. Applying the last `-live-` Ref set here would zero a
/// register written since that marker: `getarrayitem_vable_r` into `r2`
/// then `raise/r` of `r2` has a `-live-` only after the load, and a minor
/// in that window (`clear_vable_token` / `force_now`) left `r2` as 0 so
/// `bhimpl_raise` aborted. Root the whole bank; a missing `gcmap` is not
/// a last-marker clear.
///
/// # Safety
/// `ctx` is a live `BlackholeInterpreter` registered with the bank.
/// `regs` is that interpreter's `registers_r` for `len` slots.
pub unsafe fn retain_live_ref_registers(_ctx: *const (), _regs: *mut i64, _len: usize) {}

/// Whether an exception exit emitted for the Python instruction at `py_pc`
/// re-raises a value that already carries this frame's traceback node, so
/// `record_application_traceback` must be skipped.
///
/// `RAISE_VARARGS 0` and `RERAISE` both use RaiseWithExplicitTraceback.
/// FOR_ITER's exception-match mismatch arm re-raises the value its own
/// `catch_exception` caught — `pyopcode.py` re-raises `e` untouched. It
/// keeps this frame's existing node only when the `space.next` residual
/// attached that node; an inlined `__next__` instead leaves the callee's node
/// at the chain head.
pub fn raise_at_py_pc_keeps_existing_traceback(raw_code: &CodeObject, py_pc: usize) -> bool {
    match pyre_interpreter::decode_instruction_at(raw_code, py_pc) {
        Some((Instruction::RaiseVarargs { .. }, op_arg)) => u32::from(op_arg) == 0,
        Some((Instruction::Reraise { .. }, _)) | Some((Instruction::ForIter { .. }, _)) => true,
        _ => false,
    }
}

/// [`raise_at_py_pc_keeps_existing_traceback`] resolved from a jitcode
/// coordinate.
pub fn jitcode_pc_raise_keeps_existing_traceback(jitcode_index: i32, offset: i32) -> bool {
    let Some(raw_code) = raw_code_for_jitcode_index(jitcode_index) else {
        return false;
    };
    let Some(py_pc) = crate::py_coord::exact_py_pc_for_jitcode_pc_public(jitcode_index, offset)
        .or_else(|| crate::py_coord::containing_py_pc_for_jitcode_pc_public(jitcode_index, offset))
    else {
        return false;
    };
    raise_at_py_pc_keeps_existing_traceback(unsafe { &*raw_code }, py_pc as usize)
}

/// `framework.py` `root_walker.walk_roots` hook for the boxed `Ref`
/// constants embedded in live jitcodes' `constants_r` pools.
///
/// RPython keeps these alive implicitly: a `JitCode` is a GC object and
/// its `constants_ptr` array is traced through the object graph, so a
/// boxed constant reachable only from a jitcode survives collection.
/// pyre's jitcodes live in Rust `Arc` memory (the append-only
/// `MetaInterpStaticData.jitcodes` store, warmspot.py:282), so the
/// boxed-ref constant slots need an explicit walker — the same shape
/// `MetaInterp::walk_rd_consts_refs` uses for resume-data consts.
/// Operand-stack Ref constants in `const_ref_slots_by_jit_pc` are the
/// same GCREFs, stored for registerless rematerialize, and are forwarded
/// here with `constants_r`.
///
/// `blackhole_from_resumedata` seeds the blackhole register file directly
/// from `jitcode.constants_r` (`init_register_files_from_runtime_jitcode`),
/// so a constant boxed object reachable only from a jitcode and swept by a
/// major collection between trace executions leaves the next guard-failure
/// resume reading a freed pointer.
///
/// The pool's VALUES are immutable after build; their ADDRESSES are not.  A
/// `residual_call` whose ref argument is a constant bakes whatever object the
/// tracer read, and that object is non-moving only when it happens to be an
/// old-generation number or a `malloc_typed`-immortal build-time constant, so
/// this walk writes the visitor's answer back into the slot instead of marking
/// a copy of it. Major collections walk every pool; minor collections consume
/// only [`MetaInterpStaticData::jitcodes_with_young_constants`], the off-GC
/// counterpart of incminimark's `old_objects_pointing_to_young`.
pub fn walk_jitcode_constants_refs(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    METAINTERP_SD.with(|state| {
        walk_jitcode_constants_refs_in(&state.borrow(), visitor);
    });
}

pub fn capture_jitcode_constants_root_area() -> *const () {
    METAINTERP_SD.with(|state| &**state as *const RefCell<MetaInterpStaticData> as *const ())
}

/// # Safety
/// `data` must come from [`capture_jitcode_constants_root_area`], and the GIL
/// must be held or all mutators quiesced.
pub unsafe fn walk_jitcode_constants_refs_area(
    data: *const (),
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let state = unsafe { &*(data as *const RefCell<MetaInterpStaticData>) };
    // See `walk_jitcode_code_roots_area`: the owner is suspended even when the
    // interrupted operation retains a RefCell borrow.
    let sd = unsafe { &*state.as_ptr() };
    walk_jitcode_constants_refs_in(sd, visitor);
}

fn walk_jitcode_constant_pool(
    sd: &MetaInterpStaticData,
    jitcode_index: usize,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let Some(jc) = sd.jitcodes.get(jitcode_index) else {
        return;
    };
    let pool_len = jc.payload.jitcode.constants_r.len();
    // The pool cell, not a copy of it. Upstream reaches a run-time write into
    // a prebuilt structure through the write barrier —
    // `_remember_young_pointer_inlined` puts the written-to object on
    // `old_objects_pointing_to_young`, and the remembered set is scanned at
    // the next minor, so the entry is kept and forwarded.
    //
    // The store goes through `ConstSlotR::set`, whose receiver is `&self`.
    // By the time the walk runs the body is published behind an `Arc` and
    // there is no `&mut` route to it, so a `*mut` cast out of
    // `Vec::as_ptr()` would be a write through shared-reference provenance —
    // undefined, and free to be compiled as if the slot still held the
    // pre-write value, which is the stale GC reference this walker exists to
    // prevent. Interior mutability makes the store well-defined instead of
    // relying on it happening to survive optimisation.
    //
    // `METAINTERP_SD` is thread-local while `Arc<RuntimeJitCode>` is not, so
    // two threads' areas can present the same slot; the second visit reads an
    // address that is no longer a nursery start and is a no-op. That is also
    // why the slot is an `AtomicI64` and not a `Cell`.
    //
    // The pool also carries words that are not gcrefs at all — patched
    // host-static addresses and pre-patch STR sentinels. `drag_out_root` and
    // `seed_major_root` reject them before any deref, which is what makes
    // handing them the whole pool safe; a fast path that pre-filtered the
    // slots would have to reproduce those gates.
    let pool = jc.payload.jitcode.constants_r.as_slice();
    for pool_slot in 0..pool_len {
        let cell = &pool[pool_slot];
        let mut gcref = majit_ir::GcRef(cell.get() as usize);
        let before = gcref.0;
        visitor(&mut gcref);
        if gcref.0 != before {
            cell.set(gcref.0 as i64);
        }
    }
    // Operand-stack Ref constants captured at codewrite
    // (`const_ref_slots_at_pc`). They are the same GCREFs `constants_r`
    // holds, stored again for registerless rematerialize. A raw `i64`
    // copy is not a MiniMark field: after a minor the nursery address
    // is stale and `refill_reconstructed_const_ref_slots` intern()s it.
    // `JitCode.constants_ptr` traces every ConstPtr; these cells are
    // that field for the rematerialize table.
    walk_const_ref_slot_tables(&jc.payload.metadata, visitor);
}

fn walk_const_ref_slot_tables(
    metadata: &crate::PyJitCodeMetadata,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    walk_const_ref_slot_table(&metadata.const_ref_slots_by_jit_pc, visitor);
    walk_const_ref_slot_table(&metadata.const_ref_trivia_marker_by_jit_pc, visitor);
    walk_const_ref_slot_table(&metadata.const_ref_trivia_pred_by_jit_pc, visitor);
}

fn walk_const_ref_slot_table(
    table: &[(
        usize,
        Vec<(u16, majit_jitcode::codewriter::jitcode::ConstSlotR)>,
    )],
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    for (_off, slots) in table {
        for (_slot, cell) in slots {
            let mut gcref = majit_ir::GcRef(cell.get() as usize);
            let before = gcref.0;
            visitor(&mut gcref);
            if gcref.0 != before {
                cell.set(gcref.0 as i64);
            }
        }
    }
}

fn walk_jitcode_constants_refs_in(
    sd: &MetaInterpStaticData,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let is_minor = majit_gc::shadow_stack::extra_root_walk_kind()
        == majit_gc::shadow_stack::ExtraRootWalkKind::Minor;
    if is_minor {
        // `incminimark.py _minor_collection` consumes
        // `old_objects_pointing_to_young`: every nursery referent exposed by
        // these pools is promoted by the visitor below, and no later mutator
        // store can create another young edge because a published JitCode body
        // is immutable. A later body publication re-adds its slot through
        // `remember_jitcode_constants_write`.
        let pending = std::mem::take(&mut *sd.jitcodes_with_young_constants.borrow_mut());
        for jitcode_index in pending {
            walk_jitcode_constant_pool(sd, jitcode_index, visitor);
        }
    } else {
        // `incminimark.py collect_nonstack_roots` / `visit_all_objects`:
        // major marking follows every live JitCode field, irrespective of its
        // remembered-set state.
        for jitcode_index in 0..sd.jitcodes.len() {
            walk_jitcode_constant_pool(sd, jitcode_index, visitor);
        }
    }
}

/// Resolve by `PyCode` wrapper through the trace-side
/// MetaInterpStaticData store. Used by blackhole paths that must see
/// CodeWriter-drained entries. A raw `CodeObject*` is not a key;
/// resume reconstruct uses `pyjitcode_for_jitcode_index`.
pub fn pyjitcode_for_code(code: *const ()) -> Option<std::sync::Arc<crate::PyJitCode>> {
    let hit = METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        if !sd.finish_setup_done {
            return None;
        }
        let ptr = sd.compiled_jitcode_lookup(code)?;
        Some(std::sync::Arc::clone(unsafe { &(*ptr).payload }))
    });
    if hit.is_some() {
        return hit;
    }
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        let ptr = sd.compiled_jitcode_lookup(code)?;
        Some(std::sync::Arc::clone(unsafe { &(*ptr).payload }))
    })
}

/// Build a `SubJitCodeBody` view over the callee per-fn JitCode for a
/// PyCode, building+installing it on demand (`jitcode_for`) when the
/// lazy per-fn build has not run yet.  Used by full-body-walk call inlining
/// to obtain a sub-walk body for a runtime callable's code.
///
/// The `Arc<PyJitCode>` is held for the program lifetime in the append-only
/// `MetaInterpStaticData.jitcodes` store (warmspot.py:282) and its bytecode /
/// constant pools are immutable after build, so extending those slices to
/// `'static` is sound — the same justification as the per-fn arm-entry borrow
/// extension at `trace.rs`'s `dispatch_perfn_frame` / `trace_opcode.rs`.
/// Returns `None` when the code is null or the on-demand build did not
/// install a payload.
pub(crate) fn sub_jitcode_body_for_code(
    code: *const (),
) -> Option<crate::jitcode_dispatch::SubJitCodeBody> {
    if code.is_null() {
        return None;
    }
    // `jitcode_for` compiles (`call.py` `get_jitcode`). Pin across that
    // call and re-read before `pyjitcode_for_code` (`canonical_code_key_opt`
    // → `w_code_get_ptr`; `gctransform/shadowstack.py` `push_roots`).
    let pin = GreenRefPin::pin_one(code as usize);
    if jitcode_for(pin.get() as *const ()).is_null() {
        return None;
    }
    let pjc = pyjitcode_for_code(pin.get() as *const ())?;
    sub_jitcode_body_from_payload(&pjc)
}

pub(crate) fn sub_jitcode_body_from_payload(
    pjc: &crate::PyJitCode,
) -> Option<crate::jitcode_dispatch::SubJitCodeBody> {
    let jc = &pjc.jitcode;
    // SAFETY: the payload lives for the program in the append-only jitcodes
    // store (a second Arc keeps the allocation alive after this local clone
    // drops); the pools are immutable post-build.
    Some(unsafe {
        crate::jitcode_dispatch::SubJitCodeBody {
            code: &*(jc.code.as_slice() as *const [u8]),
            num_regs_r: jc.num_regs_r() as usize,
            num_regs_i: jc.num_regs_i() as usize,
            num_regs_f: jc.num_regs_f() as usize,
            constants_i: &*(jc.constants_i.as_slice() as *const [i64]),
            constants_r: &*(jc.constants_r.as_slice()
                as *const [majit_jitcode::codewriter::jitcode::ConstSlotR]),
            constants_f: &*(jc.constants_f.as_slice() as *const [i64]),
            jitcode_index: jc.try_index(),
        }
    })
}

/// Per-PC `(color, slot)` entries the resume map records at the callee entry
/// PC (`metadata.pcdep_color_slots[0]`).  Used by full-body-walk call inlining
/// to seed positional args at the registers the callee body actually reads its
/// params from — the canonical splice regalloc does not pin local-i inputargs
/// to identity colors, so `r0..nparams` seeding reads the wrong bank slots.
/// At entry the operand stack is empty, so every entry names a local slot;
/// a param dead at entry has no entry (the body never reads it).  `None` when
/// no payload is installed or the jitcode was never colored (empty
/// `pcdep_color_slots`, a portal/skeleton install whose colors are
/// slot-identity).
pub(crate) fn sub_jitcode_entry_param_colors(code: *const ()) -> Option<Vec<(u8, u16, u16)>> {
    if code.is_null() {
        return None;
    }
    let pjc = pyjitcode_for_code(code)?;
    pjc.pcdep_for_jitcode_pc(0)
        .map(std::borrow::Cow::into_owned)
}

pub(crate) type SubDescrPool = (
    &'static [DescrRef],
    &'static [majit_metainterp::jitcode::RuntimeBhDescr],
    &'static crate::jitcode_dispatch::SubJitCodeLookup,
);

/// Build (memoized on the payload itself) the per-fn descr pool a callee body
/// needs when inlined by full-body-walk call inlining: its OWN adapted
/// `descr_refs` + raw `RuntimeBhDescr` slice (for `RawDescrPool::PerFn`) +
/// `sub_jitcode_lookup`. A callee body's `d`/`j` descr operands index its
/// OWN `exec.descrs`, not the caller's pool.
///
/// The pool lives on `PyJitCodePayload.sub_descr_pool`, not in a side table
/// keyed by object identity: RPython has no such table — the active MIFrame's
/// JitCode carries its descriptors directly — and an identity-keyed cache
/// would survive `PyJitCode::replace_with`, which refills the body in place
/// under the same outer allocation (an in-place refill overwrites the inner
/// `exec.descrs` the pool borrows). Carried on the payload, the pool is
/// dropped by the same `replace_with` that invalidates its borrows.
///
/// The returned slices are `'static` because the payload lives for the
/// program in the append-only `MetaInterpStaticData.jitcodes` store
/// (warmspot.py:282) — the same justification as `sub_jitcode_body_for_code`
/// below; the adapted `descr_refs` Vec and the lookup closure are leaked once
/// per distinct callee body (bounded by the program's callable count ×
/// refinements, not per trace attempt). `'static` coerces to the walker's
/// `'static_a`.
pub(crate) fn sub_jitcode_descr_pool_for_code(code: *const ()) -> Option<SubDescrPool> {
    if code.is_null() {
        return None;
    }
    // `jitcode_for` compiles. Pin and re-read before the payload lookup
    // (`gctransform/shadowstack.py` `push_roots`).
    let pin = GreenRefPin::pin_one(code as usize);
    if jitcode_for(pin.get() as *const ()).is_null() {
        return None;
    }
    let pjc = pyjitcode_for_code(pin.get() as *const ())?;
    Some(sub_descr_pool_for_payload(&pjc))
}

/// Single per-fn descr-pool construction, used by the top-level walk
/// (`dispatch_perfn_frame`) and by full-body-walk call inlining.
pub(crate) fn sub_descr_pool_for_payload(pjc: &crate::PyJitCode) -> SubDescrPool {
    use majit_metainterp::jitcode::RuntimeBhDescr;
    *pjc.sub_descr_pool.get_or_init(|| {
        // SAFETY: the borrow is valid for `'static` because the payload is
        // retained for the program lifetime by the append-only
        // `MetaInterpStaticData.jitcodes` store, and `exec.descrs` is
        // immutable post-build. The one mutation path, `replace_with`,
        // replaces this `OnceCell` together with the body, so the pool can
        // never be returned for a body other than the one it was built from.
        let perfn_descrs: &'static [RuntimeBhDescr] =
            unsafe { &*(pjc.jitcode.exec.descrs.as_slice() as *const [RuntimeBhDescr]) };
        let descr_refs: Vec<DescrRef> = perfn_descrs
            .iter()
            .enumerate()
            .map(|(i, d)| match d {
                RuntimeBhDescr::Descr(bh) => crate::descr::make_descr_from_bh(bh),
                RuntimeBhDescr::ResolvedDescr { .. } => d
                    .as_optimizer_descr()
                    .expect("resolved field descriptor")
                    .clone(),
                RuntimeBhDescr::JitCode(_)
                | RuntimeBhDescr::JitCodeBackEdge(_)
                | RuntimeBhDescr::Call(_)
                | RuntimeBhDescr::AssemblerToken(_) => crate::descr::make_jitcode_descr(i),
            })
            .collect();
        let descr_refs: &'static [DescrRef] = Box::leak(descr_refs.into_boxed_slice());
        let lookup: Box<crate::jitcode_dispatch::SubJitCodeLookup> = Box::new(move |idx: usize| {
            perfn_descrs
                .get(idx)
                .and_then(|d| d.as_jitcode())
                .map(|jc| crate::jitcode_dispatch::SubJitCodeBody {
                    code: jc.code.as_slice(),
                    num_regs_r: jc.num_regs_r() as usize,
                    num_regs_i: jc.num_regs_i() as usize,
                    num_regs_f: jc.num_regs_f() as usize,
                    constants_i: jc.constants_i.as_slice(),
                    constants_r: jc.constants_r.as_slice(),
                    constants_f: jc.constants_f.as_slice(),
                    jitcode_index: jc.try_index(),
                })
        });
        let lookup: &'static crate::jitcode_dispatch::SubJitCodeLookup = Box::leak(lookup);
        (descr_refs, perfn_descrs, lookup)
    })
}

/// `resume.py` `consume_one_section` → `enumerate_vars` parity:
/// return the number of tagged values encoded for a frame at
/// (jitcode_index, pc).
///
/// Decode the `-live-` offset from the one `MetaInterpStaticData.jitcodes`
/// entry at `jitcode.get_live_vars_info(pc, op_live)`, then read the
/// three-byte `[len_i][len_r][len_f]` header in `liveness_info`. Total live
/// value count = `len_i + len_r + len_f`. [`jitcode_payload_at`] materializes
/// a build-time index into that list before the decode.
/// Same decode as [`frame_value_count_at`], returning `None` when the
/// coordinate is not a published `-live-`. Capture uses this so a guard
/// whose pc is not yet a resume coordinate declines instead of panicking
/// the rebuild callback.
pub fn try_frame_value_count_at(jitcode_index: i32, pc: i32) -> Option<usize> {
    let payload = jitcode_payload_at(jitcode_index)?;
    let (op_live, liveness) = METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        (sd.op_live, sd.liveness_info.snapshot_arc())
    });
    decode_live_var_count(&payload.jitcode, pc, op_live, &liveness)
}

pub fn frame_value_count_at(jitcode_index: i32, pc: i32) -> usize {
    // Materialize before borrowing `op_live` / `liveness_info`. A published
    // coordinate the single list cannot name is a capture bug.
    if let Some(count) = try_frame_value_count_at(jitcode_index, pc) {
        return count;
    }
    let Some(payload) = jitcode_payload_at(jitcode_index) else {
        panic!(
            "frame_value_count_at: no jitcode at jitcode_index={jitcode_index} pc={pc} \
             — `MetaInterpStaticData.jitcodes` (`resume.py` `rebuild_from_resumedata`) \
             has no body for a published resume coordinate"
        )
    };
    let liveness_len = METAINTERP_SD.with(|r| r.borrow().liveness_info.snapshot_arc().len());
    panic!(
        "frame_value_count_at: no decodable `-live-` for jitcode_index={jitcode_index} pc={pc} \
         (n_py_instrs={}, all_liveness.len={}). A published resume coordinate must decode \
         from `MetaInterpStaticData.jitcodes`.",
        payload.metadata.n_py_instrs, liveness_len,
    );
}

fn decode_live_var_count(
    jitcode: &majit_jitcode::jitcode::JitCode,
    pc: i32,
    op_live: u8,
    all_liveness: &[u8],
) -> Option<usize> {
    if pc < 0 || !jitcode.can_decode_live_vars(pc as usize, op_live) {
        return None;
    }
    let off = jitcode.get_live_vars_info(pc as usize, op_live);
    if off + 2 >= all_liveness.len() {
        return None;
    }
    let length_i = all_liveness[off] as usize;
    let length_r = all_liveness[off + 1] as usize;
    let length_f = all_liveness[off + 2] as usize;
    Some(length_i + length_r + length_f)
}

/// Same decode as [`frame_value_count_at`]. jd1's
/// `JitDriverStaticData::frame_value_count_fn` still names this function.
/// Build-time and runtime indices share `MetaInterpStaticData.jitcodes`
/// (`CodeWriter.make_jitcodes` / `warmspot`); the `-live-` bytes are the
/// prefix of that staticdata's `liveness_info`
/// (`Assembler::resuming_build_time_liveness`).
pub fn build_time_frame_value_count_at(jitcode_index: i32, pc: i32) -> usize {
    frame_value_count_at(jitcode_index, pc)
}

/// Resolve the JitCode byte offset the full-body walk should RESUME at for a
/// bridge whose guard carried `carried_jitcode_pc`. Agrees with where the
/// blackhole resumes (`call_jit.rs` `resolve_jitcode`): a kept-stack branch
/// guard resumes at its OWN mid-opcode jitcode offset (the `goto_if_not`), not
/// the opcode-entry marker — re-executing the whole opcode from entry would
/// read abstract-register colors dead at the guard. The carried direct
/// coordinate IS that offset, so no Python pc is consulted here. Returns `None`
/// when the carried word does not name a decodable startpoint, which declines
/// the bridge at the caller.
pub fn resolve_bridge_walk_entry_at(jitcode_index: i32, carried_jitcode_pc: i32) -> Option<usize> {
    let payload = jitcode_payload_at(jitcode_index)?;
    let op_live = METAINTERP_SD.with(|r| r.borrow().op_live);
    payload.resolve_bridge_walk_entry_pc(carried_jitcode_pc, op_live)
}

/// virtualizable.py `read_boxes` parity: assemble the
/// `virtualizable_boxes` layout the tracing-time vable mirror expects
/// and hand it to `TraceCtx::init_virtualizable_boxes`. Used by both
/// the root portal seed (`initialize_sym`) and the bridge entry rebuild
/// (`setup_bridge_sym`). Matches RPython `virtualizable.py
/// load_list_of_boxes`, producing `[static_fields..., array_items...,
/// vable_box]` (the trailing `vable_box` is appended by
/// `init_virtualizable_boxes`).
///
/// * `scalar_oprefs` — the NUM_VABLE_SCALARS static field OpRefs in
///   declaration order (last_instr, pycode, valuestackdepth, debugdata,
///   w_globals). Excludes both the frame-identity slot and
///   any non-vable extra reds (e.g. `ec`); virtualizable_boxes only
///   carries the vable static fields plus array items.
/// * `array_items` — pre-resolved OpRefs for the heap-side
///   `locals_cells_stack_w` array. Production `init_symbolic` supplies
///   one InputArg per `len(lst)` slot (`virtualizable.py read_boxes`).
///   A short list is padded with const-NULL so the length still matches
///   `array_len` (`assert len(boxes) == i + 1`).
/// * `array_len` — the runtime PyFrame's
///   `locals_cells_stack_w.len()`; `init_virtualizable_boxes` stores this
///   as the sole entry in `virtualizable_array_lengths`.
pub(crate) fn seed_virtualizable_boxes(
    ctx: &mut TraceCtx,
    vable_ref: OpRef,
    vable_ref_value: majit_ir::Value,
    scalar_oprefs: &[OpRef],
    array_items: &[OpRef],
    array_len: usize,
    input_values: &[majit_ir::Value],
    heap_ptr: *const u8,
) {
    let info = crate::frame_layout::build_pyframe_virtualizable_info();
    ctx.install_virtualizable_info(info.clone());
    let expected_scalars = crate::virtualizable_gen::NUM_VABLE_SCALARS;
    assert_eq!(
        scalar_oprefs.len(),
        expected_scalars,
        "seed_virtualizable_boxes: scalar_oprefs.len() must equal NUM_VABLE_SCALARS",
    );
    let mut input_oprefs: Vec<OpRef> = Vec::with_capacity(expected_scalars + array_len);
    input_oprefs.extend_from_slice(scalar_oprefs);
    let taken = array_items.len().min(array_len);
    input_oprefs.extend_from_slice(&array_items[..taken]);
    if taken < array_len {
        let null_ref = ctx.const_ref(pyre_object::PY_NULL as i64);
        for _ in taken..array_len {
            input_oprefs.push(null_ref);
        }
    }
    let array_lengths = [array_len];
    // `virtualizable.py load_list_of_boxes`: each box carries its concrete
    // (heap read for portal entry / resume-data stream for bridge entry).
    // Callers pass an empty slice to leave InputArg/`*FrontendOp` boxes
    // unstamped (unit-test / init-before-run path).
    ctx.init_virtualizable_boxes(
        &info,
        vable_ref,
        vable_ref_value,
        &input_oprefs,
        input_values,
        &array_lengths,
    );
    // pyjitpl.py synchronize_virtualizable parity: cache the live heap
    // pointer on TraceCtx so subsequent vable setfield / setarrayitem calls
    // can mirror their shadow updates into the live virtualizable.  Pass
    // a null pointer to disable (unit-test / init-before-run path).
    ctx.set_virtualizable_heap_ptr(heap_ptr);
    // Reserved tail / overlay holes are a shared Const NULL OpRef, not extra
    // InputArgs (`load_list_of_boxes` length is the heap array). A Const
    // box's concrete is NULL (`try_set_opref_concrete` does not stamp a
    // Const), so `write_box_at` of that slot is NULL. `synchronize_virtualizable_at`
    // is that write; without it the live array keeps a leftover word.
    if !heap_ptr.is_null() {
        for j in 0..array_len {
            let index = expected_scalars + j;
            let Some(opref) = ctx.virtualizable_box_at(index) else {
                continue;
            };
            if !opref.is_constant() {
                continue;
            }
            if matches!(
                ctx.virtualizable_entry_at(index),
                Some((_, majit_ir::Value::Ref(r))) if r.is_null()
            ) {
                ctx.synchronize_virtualizable_at(index);
            }
        }
    }
}

/// `pyjitpl.py rebuild_state_after_failure` trailing
/// `self.synchronize_virtualizable()`: write STANDARD static fields from
/// the seeded boxes onto the live virtualizable.
///
/// Array items are already stored field-aware by `store_live_frame_array_slot`
/// (`value_to_vable_array_item_bits`). The generic `value_to_raw_bits` writer
/// must not re-box those Ref slots
/// (`JitState::SYNCHRONIZES_VIRTUALIZABLE_AFTER_GUARD_FAILURE`). Statics
/// (`last_instr` / `pycode` / `valuestackdepth` / `debugdata`) need no boxing.
pub(crate) fn write_seeded_vable_statics(ctx: &TraceCtx) {
    let Some(n) = ctx
        .virtualizable_info()
        .map(|info| info.num_static_extra_boxes)
    else {
        return;
    };
    for i in 0..n {
        ctx.synchronize_virtualizable_at(i);
    }
}

/// Shared bridge-setup tail: seed `virtualizable_boxes` from resume
/// consume, republish the consume identity, then write STANDARD statics
/// onto the live frame (`pyjitpl.py` `rebuild_state_after_failure`
/// trailing `synchronize_virtualizable`).
fn seed_and_synchronize_bridge_vable(
    ctx: &mut TraceCtx,
    sym: &mut PyreSym,
    boxes: &majit_metainterp::VrefVableBoxes,
    scalar_oprefs: &[OpRef],
    array_items: &[OpRef],
    array_len: usize,
    seed_values: &[majit_ir::Value],
) {
    // virtualizable.py `load_list_of_boxes` appends the vable box
    // last; pyjitpl.py `synchronize_virtualizable` then writes
    // through `virtualizable_boxes[-1]`. Heap pointer is the
    // consume identity (`resume.py consume_vable_info` `next_ref()`),
    // re-read here. After this seed, readers use
    // `TraceCtx::standard_virtualizable_ptr()`.
    let vable_ref_value = boxes.live_vable(
        0,
        boxes
            .virtualizable_boxes
            .first()
            .map(|&(_, v)| v)
            .unwrap_or(majit_ir::Value::Void),
    );
    seed_virtualizable_boxes(
        ctx,
        sym.frame,
        vable_ref_value,
        scalar_oprefs,
        array_items,
        array_len,
        seed_values,
        resume_decoded_vable_addr(boxes) as *const u8,
    );
    // Seed may allocate; re-read the consume identity onto the
    // host root and TraceCtx heap pointer. Readers after this
    // use `virtualizable_boxes[-1]`
    // (`TraceCtx::standard_virtualizable_ptr`).
    let resume_vable = resume_decoded_vable_addr(boxes);
    if resume_vable != 0 {
        sym.publish_live_vable_frame(resume_vable);
        sym.bind_concrete_vable_ptr(resume_vable as *mut u8);
        ctx.set_virtualizable_heap_ptr(resume_vable as *const u8);
    }
    // `rebuild_state_after_failure` installs the boxes then
    // `synchronize_virtualizable` writes them *to* the heap.
    // Array items were stored field-aware above; statics
    // (`valuestackdepth` included) were left as the compiled-loop
    // leftover. Write them now so heap == boxes at walk start.
    write_seeded_vable_statics(ctx);
}

/// Decode a raw `vinfo.read_boxes` entry into the typed Value a
/// virtualizable shadow slot expects.  Local helper that mirrors
/// `majit-metainterp::pyjitpl::heap_value_for` so both seed sites (root
/// portal in `initialize_virtualizable` and bridge entry here) use the
/// same raw-bit → typed-Value rule.
fn value_for_slot(ty: Type, bits: i64) -> majit_ir::Value {
    match ty {
        Type::Int => majit_ir::Value::Int(bits),
        Type::Float => majit_ir::Value::Float(f64::from_bits(bits as u64)),
        Type::Ref => majit_ir::Value::Ref(majit_ir::GcRef(bits as usize)),
        Type::Void => majit_ir::Value::Void,
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameLivenessRegIndices {
    pub int: Vec<u32>,
    pub ref_: Vec<u32>,
    pub float: Vec<u32>,
}

impl FrameLivenessRegIndices {
    pub fn total_len(&self) -> usize {
        self.int.len() + self.ref_.len() + self.float.len()
    }

    pub fn flattened(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.total_len());
        out.extend_from_slice(&self.int);
        out.extend_from_slice(&self.ref_);
        out.extend_from_slice(&self.float);
        out
    }
}

/// Test/diagnostic-only direct JitCode `-live-` query: return live register
/// indices split by the three liveness banks.
/// RPython writes decoded values through `_callback_i/_callback_r/_callback_f`
/// into `registers_i/r/f[index]`; keeping the banks separate prevents Ref-only
/// semantic-slot remapping from swallowing Int/Float slots.
pub fn frame_liveness_reg_indices_by_bank_at(
    jitcode_index: i32,
    pc: i32,
) -> FrameLivenessRegIndices {
    frame_liveness_reg_indices_by_bank_from_pc(jitcode_index, pc)
}

/// `#124` Approach B encoder/decoder liveness query: identical to
/// [`frame_liveness_reg_indices_by_bank_at`] but resolves the JitCode
/// coordinate through [`PyJitCode::resolve_resume_pc_with_jitcode_pc`]. The
/// snapshot encoder (`collect_outer_active_boxes`) and the bridge/inline
/// decoders (`setup_bridge_sym`, `rebuild_inline_callee`) call this with
/// the SAME carried word so their register color sets agree.
pub fn frame_liveness_reg_indices_by_bank_at_with_jitcode_pc(
    jitcode_index: i32,
    carried_jitcode_pc: i32,
) -> FrameLivenessRegIndices {
    try_frame_liveness_reg_indices_by_bank_at_with_jitcode_pc(jitcode_index, carried_jitcode_pc)
        .unwrap_or_default()
}

/// The decline-reporting form of
/// [`frame_liveness_reg_indices_by_bank_at_with_jitcode_pc`].
///
/// The three ways the decode can fail — unknown jitcode index, a coordinate
/// that is not a `-live-` anchored startpoint, and a liveness offset past the
/// end of the table — are indistinguishable from a genuinely empty live set in
/// the `FrameLivenessRegIndices` return. A caller that materializes registers
/// from the result (rather than merely reading them) needs to tell the two
/// apart, or it builds a frame whose every register is unset and hands it on as
/// if it were complete.
/// Cached form of [`try_frame_liveness_reg_indices_by_bank_at_with_jitcode_pc`]
/// backed by `PyJitCodePayload::op_marker_facts_at` so hot guard-capture and
/// helper-pause paths avoid re-decoding `LivenessIterator` and allocating three
/// `Vec<u32>`s on every call.
pub(crate) fn try_frame_liveness_reg_indices_cached(
    jitcode_index: i32,
    carried_jitcode_pc: i32,
) -> Option<std::sync::Arc<FrameLivenessRegIndices>> {
    if jitcode_index >= 0 && carried_jitcode_pc >= 0 {
        let fast = METAINTERP_SD.with(|r| {
            let sd = r.borrow();
            sd.jitcodes
                .get(jitcode_index as usize)
                .filter(|entry| !entry.payload.is_skeleton())
                .and_then(|entry| {
                    entry
                        .payload
                        .op_marker_facts_at(carried_jitcode_pc as usize)
                })
                .and_then(|slot| slot.liveness_reg_indices.get())
                .map(std::sync::Arc::clone)
        });
        if let Some(cached) = fast {
            return Some(cached);
        }
    }
    let payload = jitcode_payload_at(jitcode_index)?;
    let slot = (carried_jitcode_pc >= 0)
        .then(|| payload.op_marker_facts_at(carried_jitcode_pc as usize))
        .flatten();
    if let Some(slot) = slot
        && let Some(cached) = slot.liveness_reg_indices.get()
    {
        return Some(std::sync::Arc::clone(cached));
    }
    let decoded = try_frame_liveness_reg_indices_uncached(&payload, carried_jitcode_pc)?;
    let arc = std::sync::Arc::new(decoded);
    if let Some(slot) = slot {
        let _ = slot.liveness_reg_indices.set(std::sync::Arc::clone(&arc));
    }
    Some(arc)
}

/// Zero-`Arc`-clone reader for [`try_frame_liveness_reg_indices_cached`]:
/// borrows the cached [`FrameLivenessRegIndices`] directly under `METAINTERP_SD`
/// on hits, falling back to the uncached decode path on cold misses.
#[inline]
pub(crate) fn with_frame_liveness_reg_indices_cached<R>(
    jitcode_index: i32,
    carried_jitcode_pc: i32,
    f: impl FnOnce(Option<&FrameLivenessRegIndices>) -> R,
) -> R {
    let mut f = Some(f);
    if jitcode_index >= 0 && carried_jitcode_pc >= 0 {
        let fast = METAINTERP_SD.with(|r| {
            let sd = r.borrow();
            let cached = sd
                .jitcodes
                .get(jitcode_index as usize)
                .filter(|entry| !entry.payload.is_skeleton())
                .and_then(|entry| {
                    entry
                        .payload
                        .op_marker_facts_at(carried_jitcode_pc as usize)
                })
                .and_then(|slot| slot.liveness_reg_indices.get())?;
            Some((f.take().expect("closure taken once"))(Some(
                cached.as_ref(),
            )))
        });
        if let Some(res) = fast {
            return res;
        }
    }
    let owned = try_frame_liveness_reg_indices_cached(jitcode_index, carried_jitcode_pc);
    (f.take().expect("closure not yet taken"))(owned.as_deref())
}

/// True when `jitcode_index` resolves to a published `PyJitCode` whose
/// `code_ptr` is null, without cloning the `Arc<PyJitCode>`.
#[inline]
pub(crate) fn jitcode_has_null_code_ptr(jitcode_index: i32) -> bool {
    if jitcode_index < 0 {
        return false;
    }
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.jitcodes
            .get(jitcode_index as usize)
            .is_some_and(|entry| entry.payload.code_ptr.is_null())
    })
}

/// True when `jitcode_index` resolves to a published `PyJitCode` whose
/// `code_ptr` is non-null, without cloning the `Arc<PyJitCode>`.
#[inline]
pub(crate) fn jitcode_has_nonnull_code_ptr(jitcode_index: i32) -> bool {
    if jitcode_index < 0 {
        return false;
    }
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.jitcodes
            .get(jitcode_index as usize)
            .is_some_and(|entry| !entry.payload.code_ptr.is_null())
    })
}

/// Cached zero-clone form of [`frame_liveness_reg_indices_by_bank_at_with_jitcode_pc`],
/// returning a shared empty `Arc` when the coordinate is unresolvable.
pub(crate) fn frame_liveness_reg_indices_cached(
    jitcode_index: i32,
    carried_jitcode_pc: i32,
) -> std::sync::Arc<FrameLivenessRegIndices> {
    static EMPTY: std::sync::OnceLock<std::sync::Arc<FrameLivenessRegIndices>> =
        std::sync::OnceLock::new();
    try_frame_liveness_reg_indices_cached(jitcode_index, carried_jitcode_pc).unwrap_or_else(|| {
        std::sync::Arc::clone(
            EMPTY.get_or_init(|| std::sync::Arc::new(FrameLivenessRegIndices::default())),
        )
    })
}

pub fn try_frame_liveness_reg_indices_by_bank_at_with_jitcode_pc(
    jitcode_index: i32,
    carried_jitcode_pc: i32,
) -> Option<FrameLivenessRegIndices> {
    try_frame_liveness_reg_indices_cached(jitcode_index, carried_jitcode_pc)
        .map(|arc| (*arc).clone())
}

fn try_frame_liveness_reg_indices_uncached(
    payload: &crate::pyjitcode::PyJitCodePayload,
    carried_jitcode_pc: i32,
) -> Option<FrameLivenessRegIndices> {
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        // No Python-pc reconstruction is available here: an absent carried
        // coordinate declines.
        let jit_pc: usize =
            payload.resolve_resume_pc_with_jitcode_pc(carried_jitcode_pc, sd.op_live)?;
        let off = payload.jitcode.get_live_vars_info(jit_pc, sd.op_live);
        let liveness_bytes = sd.liveness_info.snapshot_arc();
        let all_liveness = liveness_bytes.as_ref();
        if off + 2 >= all_liveness.len() {
            return None;
        }
        let length_i = all_liveness[off] as u32;
        let length_r = all_liveness[off + 1] as u32;
        let length_f = all_liveness[off + 2] as u32;
        // Diagnostic removed — use post-decode logging instead.
        let mut cursor = off + 3;
        use majit_jitcode::liveness::LivenessIterator;

        fn read_bank(cursor: &mut usize, length: u32, all_liveness: &[u8]) -> Vec<u32> {
            if length == 0 {
                return Vec::new();
            }
            // SAFETY: `all_liveness` bank at `cursor` is a complete
            // `encode_liveness` record (`liveness.py` `LivenessIterator.__init__`).
            let mut it = unsafe { LivenessIterator::new(*cursor, length, all_liveness) };
            let mut out = Vec::with_capacity(length as usize);
            while let Some(reg_idx) = it.next() {
                out.push(reg_idx);
            }
            *cursor = it.offset();
            out
        }

        let int = read_bank(&mut cursor, length_i, all_liveness);
        let ref_ = read_bank(&mut cursor, length_r, all_liveness);
        let float = read_bank(&mut cursor, length_f, all_liveness);
        Some(FrameLivenessRegIndices { int, ref_, float })
    })
}

/// Ref-bank live colors at a resolved resume pc, written into `out`.
///
/// Same walk as [`try_frame_liveness_reg_indices_by_bank_at_with_jitcode_pc`]
/// `read_bank` for the R bank; Int/Float banks are skipped. Capture only
/// overlays Ref colors (`publish_frame_array_slots_for_snapshot`).
pub(crate) fn fill_live_ref_bank_at(
    payload: &crate::PyJitCode,
    jit_pc: usize,
    op_live: u8,
    all_liveness: &[u8],
    out: &mut Vec<u32>,
) {
    out.clear();
    let off = payload.jitcode.get_live_vars_info(jit_pc, op_live);
    if off + 2 >= all_liveness.len() {
        return;
    }
    let length_i = all_liveness[off] as u32;
    let length_r = all_liveness[off + 1] as u32;
    let mut cursor = off + 3;
    use majit_jitcode::liveness::LivenessIterator;
    if length_i != 0 {
        let mut it = unsafe { LivenessIterator::new(cursor, length_i, all_liveness) };
        while it.next().is_some() {}
        cursor = it.offset();
    }
    if length_r != 0 {
        let mut it = unsafe { LivenessIterator::new(cursor, length_r, all_liveness) };
        out.reserve(length_r as usize);
        while let Some(idx) = it.next() {
            out.push(idx);
        }
    }
}

/// Post-flip decode entry: `pc` is already the JitCode byte offset (the flip
/// stores the resolved offset in the frame pc word), so resolve the liveness
/// coordinate from `pc` itself — no carried twin needed. Byte-identical to the
/// `_with_jitcode_pc` form for every frame whose stored `pc` equals the twin
/// offset (all corpus frames).
pub(crate) fn frame_liveness_reg_indices_by_bank_from_pc(
    jitcode_index: i32,
    pc: i32,
) -> FrameLivenessRegIndices {
    frame_liveness_reg_indices_by_bank_at_with_jitcode_pc(jitcode_index, pc)
}

/// Whether the resume frame's pc word names a resolved JitCode `-live-` offset
/// (the flip stores a decodable offset when the guard's resume marker resolves,
/// else the raw Python pc). Post-flip this reproduces the retired
/// `frame.jitcode_pc != NO_JITCODE_PC` twin test: the twin is non-sentinel iff a
/// marker resolved iff `frame.pc` is a decodable offset.
pub(crate) fn frame_pc_is_resolved_offset_at(jitcode_index: i32, pc: i32) -> bool {
    let Some(payload) = jitcode_payload_at(jitcode_index) else {
        return false;
    };
    let op_live = METAINTERP_SD.with(|r| r.borrow().op_live);
    pc >= 0 && payload.jitcode.can_decode_live_vars(pc as usize, op_live)
}

pub fn frame_liveness_reg_indices_at(jitcode_index: i32, pc: i32) -> Vec<u32> {
    frame_liveness_reg_indices_by_bank_at(jitcode_index, pc).flattened()
}

/// Test-only fixture seeder for `_with_compiled_trace_jitcode` unit tests.
/// Gated behind `#[cfg(any(test, feature = "test-support"))]` so production
/// builds cannot reach the synthetic register-bank fill — RPython has no
/// counterpart and live holes get filled with `0xfeed` / `0` dummy consts
/// that would corrupt a real trace if invoked outside fixtures.
///
/// `pyjitpl.py get_list_of_active_boxes` reads each live register
/// directly from its kind-specific bank (`registers_i[reg]` /
/// `registers_r[reg]` / `registers_f[reg]`). There is deliberately no
/// `registers_r_semantic` fallback. Production tracers fill the kind banks via
/// `bcd_op` dispatch as the trace is recorded, but unit-test fixtures
/// build a `PyreSym` directly through `from_test_state` and never run the
/// dispatch loop — without seeding, `current_fail_args` returns a vector
/// full of `OpRef::NONE` holes.
///
/// This helper mirrors what production code does:
///   1. `setup_kind_register_banks` to size the three banks +
///      copy-constants per `pyjitpl.py`.
///   2. Place each `(stack_depth, opref)` at the semantic frame-mirror
///      slot `registers_r[nlocals + depth]`. Production guard capture
///      then materializes the color-indexed Ref bank from the same
///      semantic/vable source before reading liveness.
///   3. Fill any still-`OpRef::NONE` Int/Float bank slot listed in
///      `live_pc`'s bank-split liveness with a typed dummy constant.
///      Ref slots are provided by the caller-provided stack slot map above.
#[cfg(any(test, feature = "test-support"))]
pub fn seed_compiled_trace_jitcode_test_state(
    sym: &mut PyreSym,
    ctx: &mut TraceCtx,
    jitcode_index: i32,
    live_jit_pc: i32,
    stack_slots: &[(usize, OpRef)],
) {
    if !sym.jitcode.is_null() {
        sym.setup_kind_register_banks(ctx);
    }

    for &(depth, opref) in stack_slots {
        // Match production stack writes: keep `registers_r` as a
        // semantic frame mirror. The encoder builds the color-indexed
        // bank from this mirror/vable view at snapshot time.
        let reg_idx = crate::trace_opcode::stack_slot_reg_idx(sym, depth);
        if reg_idx >= sym.registers_r.len() {
            sym.registers_r.resize(reg_idx + 1, OpRef::NONE);
        }
        sym.registers_r.set(reg_idx, opref);
    }

    let banks = frame_liveness_reg_indices_by_bank_from_pc(jitcode_index, live_jit_pc);
    for &reg in &banks.int {
        let r = reg as usize;
        if r >= sym.registers_i.len() {
            sym.registers_i.resize(r + 1, OpRef::NONE);
        }
        if sym.registers_i[r].is_none() {
            sym.registers_i[r] = ctx.const_int(0xfeed);
        }
    }
    for &reg in &banks.float {
        let r = reg as usize;
        if r >= sym.registers_f.len() {
            sym.registers_f.resize(r + 1, OpRef::NONE);
        }
        if sym.registers_f[r].is_none() {
            sym.registers_f[r] = ctx.const_float(0);
        }
    }
}

/// Place OpRefs at post-regalloc live colors so `get_list_of_active_boxes`
/// (`pyjitpl.py`) reads them off the kind-specific banks.
///
/// F4 removed the `register_color = nlocals + depth` identity.
/// `seed_compiled_trace_jitcode_test_state` still writes the semantic
/// frame mirror; snapshot capture walks live colors, so tests that assert
/// on `active_boxes` must also seed those colors.
///
/// Capture rebuilds the color bank from `registers_r[semantic_idx]`. An
/// unseeded local is `NONE` and the lazy-fill writes `registers_r[color]`,
/// which aliases a sibling semantic index and clobbers a seeded stack
/// slot. Fill those locals first so that path does not run.
#[cfg(any(test, feature = "test-support"))]
pub fn seed_live_register_colors(
    sym: &mut PyreSym,
    ref_colors: &[(u32, OpRef)],
    int_colors: &[(u32, OpRef)],
) {
    let local_fill = OpRef::input_arg_ref(4);
    let nlocals = sym.nlocals;
    if nlocals > sym.registers_r.len() {
        sym.registers_r.resize(nlocals, OpRef::NONE);
    }
    for i in 0..nlocals {
        if sym.registers_r.get(i).unwrap_or(OpRef::NONE).is_none() {
            sym.registers_r.set(i, local_fill);
        }
    }
    for &(color, opref) in ref_colors {
        let r = color as usize;
        if r >= sym.registers_r.len() {
            sym.registers_r.resize(r + 1, OpRef::NONE);
        }
        sym.registers_r.set(r, opref);
    }
    for &(color, opref) in int_colors {
        let r = color as usize;
        if r >= sym.registers_i.len() {
            sym.registers_i.resize(r + 1, OpRef::NONE);
        }
        sym.registers_i[r] = opref;
    }
}

/// Trivia-aware per-PC `(color, semantic_slot)` resume entries keyed directly
/// by a JitCode byte offset. `None` when the index, offset, or trivia twin is
/// unavailable; callers that preserve the legacy empty-result behavior may use
/// `unwrap_or_default()`.
pub fn pcdep_trivia_at(jitcode_index: i32, jit_pc: i32) -> Option<Vec<(u8, u16, u16)>> {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.jitcodes
            .get(jitcode_index as usize)?
            .payload
            .pcdep_trivia_for_jitcode_pc(usize::try_from(jit_pc).ok()?)
            .map(std::borrow::Cow::into_owned)
    })
}

/// Exact marker or exact op-start pcdep at `jit_pc`. Leftover interior
/// bytes have none (`PyJitCode::pcdep_trivia_exact_for_jitcode_pc`).
pub fn pcdep_trivia_exact_at(jitcode_index: i32, jit_pc: i32) -> Option<Vec<(u8, u16, u16)>> {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.jitcodes
            .get(jitcode_index as usize)?
            .payload
            .pcdep_trivia_exact_for_jitcode_pc(usize::try_from(jit_pc).ok()?)
            .map(ToOwned::to_owned)
    })
}

/// Pcdep overlay may invert. Leftover interior of `int_sub_jump_if_ovf`
/// has no exact key; predecessor opcode-entry would write a leftover
/// temp onto TOS (`consume_boxes` keeps that temp in `registers_r[index]`,
/// `write_from_resume_data_partial` fills the vable).
///
/// An opcode-entry `-live-` (`resume_marker_for_jitcode_pc` equals `jit_pc`
/// and `can_decode_live_vars`) is a decode coordinate even when it is
/// missing from the trivia exact tables. Predecessor at that marker is
/// the opcode-start map `consume_boxes` uses.
pub(crate) fn overlay_pcdep_at(jitcode_index: i32, jit_pc: i32) -> Vec<(u8, u16, u16)> {
    if let Some(exact) = pcdep_trivia_exact_at(jitcode_index, jit_pc) {
        return exact;
    }
    let Some(pjc) = pyjitcode_for_jitcode_index(jitcode_index) else {
        return Vec::new();
    };
    let Ok(pc) = usize::try_from(jit_pc) else {
        return Vec::new();
    };
    if pjc.resume_marker_for_jitcode_pc(pc) == Some(pc)
        && pjc.jitcode.can_decode_live_vars(pc, op_live())
    {
        return pcdep_trivia_at(jitcode_index, jit_pc).unwrap_or_default();
    }
    Vec::new()
}

/// Depth-based `valuestackdepth` for `w_code` at `py_pc`:
/// `nlocals + ncells + depth_at_py_pc[py_pc]`.  Mirrors the encoder's
/// published vsd (the `jitcode_dispatch` valuestackdepth publish).  The
/// stack base is `varnames + ncells` (`pyframe.py:111 valuestackdepth =
/// co_nlocals + ncellvars + nfreevars`), not `varnames` alone, so a code
/// object with cells/freevars (a closure/nested function) is not
/// under-counted — see `concrete_nlocals`.
///
/// A multi-frame (inlined-callee) guard restores the whole virtualizable
/// positionally via `write_from_resume_data_partial`, which writes the
/// CHAIN frame's `valuestackdepth` — the OUTER section's depth.  When the
/// resume pc is then overridden to the innermost section's `py_pc`, the
/// physical frame's vsd must be corrected to that section's depth, else
/// the interpreter resumes at the inner pc carrying the outer depth (an
/// over-count that materializes a stray operand slot).  Returns `None`
/// when the code or the liveness entry for `py_pc` is missing, or when the
/// forward analysis never reached `py_pc`.
pub fn depth_based_vsd_for_wcode(w_code: usize, py_pc: usize) -> Option<usize> {
    let raw_code = w_code_as_raw_code_object(w_code)?;
    let code = unsafe { &*raw_code };
    let stack_base = code.varnames.len() + pyre_interpreter::pyframe::ncells(code);
    // `depth_at_py_pc` collapses the forward pass's `usize::MAX` unreachable
    // sentinel to `0`, which answers `stack_base` — a confidently empty operand
    // stack — for a pc the analysis never reached.  `stack_depth_at` keeps the
    // sentinel distinguishable; decline there instead, which every caller reads
    // as "leave the frame's own `valuestackdepth` alone".  That table is one
    // longer than the per-PC one, so keep the instruction-count bound.
    if py_pc >= code.instructions.len() {
        return None;
    }
    let depth = crate::liveness::liveness_for(raw_code).stack_depth_at(py_pc)?;
    Some(stack_base + depth)
}

/// A production wrapper is a managed-heap `CODE_TYPE` and
/// `try_gc_owns_object` is the range check that does not deref. A
/// synthetic test green
/// (`const_ref(0x1_0000)`) is neither: decline so `w_code_get_ptr` does
/// not load `code_ptr` from PAGEZERO. A real-frame wrapper — GC-owned, or
/// a unit-test leaked `Box` whose owns-object hook is not installed —
/// still unwraps through `w_code_get_ptr` (`PyFrame.pycode`,
/// `live_root_code_key`).
fn w_code_as_raw_code_object(w_code: usize) -> Option<*const pyre_interpreter::CodeObject> {
    if w_code == 0 {
        return None;
    }
    if w_code <= 0x1_0000 {
        return None;
    }
    let obj = w_code as PyObjectRef;
    if pyre_object::gc_hook::try_gc_owns_object(obj as pyre_object::gc_hook::GCREF)
        && !unsafe { py_type_check(obj, &pyre_interpreter::pycode::CODE_TYPE) }
    {
        return None;
    }
    let raw = unsafe { pyre_interpreter::w_code_get_ptr(obj) };
    if raw.is_null() { None } else { Some(raw) }
}

/// Inputs `setup_bridge_sym` needs to rebuild the slot-indexed semantic
/// register file from the color-indexed resume decode of the parent
/// jitcode at the guard-failure PC. Mirrors the input block
/// `collect_outer_active_boxes` (jitcode_dispatch.rs) builds for the
/// encode side, but keyed by `jitcode_index` rather than a live
/// `sym.jitcode`, so the bridge decoder can invert each live Ref color to
/// its `locals_cells_stack_w` slot via `semantic_ref_slot_for_reg_color`.
///
/// `has_color_map` is `false`
/// for a jitcode the codewriter never colored (empty `pcdep_color_slots`) —
/// byte-identical over the corpus to the retired flat-map identity test
/// (`local_color_map.is_empty() && stack_color_map.is_empty()`), which a
/// zero-local frame owning a freely-colored operand stack correctly failed
/// (its `stack_color_map` was non-empty → its `pcdep_color_slots` is too).
pub(crate) struct BridgeSemanticMaps {
    /// `true` when the codewriter colored this jitcode (non-empty
    /// `pcdep_color_slots`); drives the per-slot pcdep inversion. `false` for
    /// skeletons whose color bank is the slot mirror.
    pub has_color_map: bool,
    pub stack_depth_at_pc: usize,
    /// #348 Part (2): per-PC `(color, slot)` entries at the resume PC.
    /// Non-empty only for gated jitcodes; when present it is the
    /// authoritative color→slot inversion (the same per-program-point color
    /// space the `-live-` markers and encode side use), superseding the flat
    /// `local_color_map` / `stack_color_map` for this bridge.
    /// Tuples: `(bank, color, slot)` where bank = Kind::index()
    /// (0=Int, 1=Ref, 2=Float).
    pub pcdep_entries: Vec<(u8, u16, u16)>,
}

/// When a kept-stack branch guard carries the guard's own jitcode
/// coordinate (`jitcode_pc != NO_JITCODE_PC`), the pcdep/depth tables
/// must be keyed at the GUARD's Python PC — the encode side
/// (`collect_outer_active_boxes`) already keys its pcdep by
/// `liveness_py_pc = guard_py_pc`, and the liveness decode
/// (`frame_liveness_reg_indices_by_bank_at_with_jitcode_pc`) resolves
/// through the carried `jitcode_pc`. Without this the decode-side
/// color→slot inversion reads the merge-target PC's pcdep (where the
/// computed kept temp is dead), leaving the temp as `OpRef::NONE`.
/// `py_pc` is the caller's OWN Python coordinate, or `None` when it holds
/// only a JitCode coordinate. It is not interchangeable with `jitcode_pc`:
/// it indexes the Python-PC-keyed static liveness, and `py_coord.rs`'s
/// module invariant is that "runtime consumers never project a JitCode PC
/// through a Python-keyed map". `None` is what makes that statable —
/// passing the JitCode word here reads a foreign instruction's depth
/// whenever the offset happens to fall inside the table.
pub(crate) fn bridge_semantic_maps_at_with_jitcode_pc(
    jitcode_index: i32,
    py_pc: Option<i32>,
    jitcode_pc: i32,
) -> BridgeSemanticMaps {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        let Some(jc) = sd.jitcodes.get(jitcode_index as usize) else {
            return BridgeSemanticMaps {
                has_color_map: false,
                stack_depth_at_pc: 0,
                pcdep_entries: Vec::new(),
            };
        };
        let payload = &jc.payload;
        // Branch guards carry the jump's `-live-` BEFORE as a non-negative
        // offset (`generate_guard(resumepc=orgpc)`). `NO_JITCODE_PC` is the
        // only negative sentinel.
        // A `Some` py_pc is already the published resume coordinate, so the
        // py_pc-keyed liveness/depth table fallback reads it directly.
        //
        // When the carried `jitcode_pc` is set, resolve the guard's Python PC
        // from the jitcode coordinate and use it for the pcdep/depth lookup,
        // matching the encode side's `liveness_py_pc = guard_py_pc` keying.
        // A branch guard carries the jump's own `-live-`
        // (`generate_guard(resumepc=orgpc)`), so that coordinate is where
        // `get_list_of_active_boxes` reads.
        //
        // A caller holding no Python coordinate reads the floor-only static
        // depth twin.  Frame width is a containing-operation property and does
        // not require decoding the register-value stream at `jitcode_pc`.
        //
        // Jitcode-keyed spellings of this same static table exist:
        // `depth_containing_for_jitcode_pc` is built (`finalize_jitcode`, the
        // `depth_containing_by_jit_pc` block) to reproduce
        // `depth_at_py_pc[containing_py]` for every offset, and
        // `depth_trivia_for_jitcode_pc` reads it at the trivia-skipped py.
        // `collect_outer_active_boxes`, the encode half this mirrors, already
        // sources its own `stack_depth_at_pc` from the JitCode-keyed depth twin
        // with no Python PC in hand.
        //
        // What this leg must not do, and did before the `Option`, is index the
        // Python-keyed table with the JitCode word.
        let via_py_pc = |rp: Option<i32>| -> usize {
            // The JitCode-keyed static twin is the production fallback when no
            // sanctioned Python coordinate is carried.  It is built from the
            // same `depth_at_py_pc` table as the raw read below and therefore
            // preserves frame width without projecting a JitCode byte offset
            // through a Python-keyed map.
            let twin = (jitcode_pc >= 0)
                .then(|| payload.depth_containing_for_jitcode_pc(jitcode_pc as usize))
                .flatten();
            let Some(rp) = rp.and_then(|p| usize::try_from(p).ok()) else {
                return twin.unwrap_or(0) as usize;
            };
            if payload.code_ptr.is_null() {
                return 0;
            }
            let table = crate::liveness::liveness_for(payload.code_ptr).depth_at_py_pc();
            table.get(rp).copied().unwrap_or(0) as usize
        };
        let (stack_depth_at_pc, pcdep_entries) = if jitcode_pc >= 0
            && payload
                .jitcode
                .can_decode_live_vars(jitcode_pc as usize, sd.op_live)
        {
            let jp = jitcode_pc as usize;
            // Decode-identity: source depth/pcdep from the carried genuine
            // `jitcode_pc` via the predecessor-keyed twins.  Once liveness is
            // decodable, the two sidecars are independently optional: a miss
            // in one must not discard the other.
            let pcdep = payload.pcdep_for_jitcode_pc(jp).unwrap_or_default();
            let depth = payload
                .depth_for_jitcode_pc_pred(jp)
                .map(usize::from)
                .unwrap_or_else(|| via_py_pc(py_pc));
            (
                stack_depth_at_resume_live(jitcode_index, jitcode_pc, depth),
                pcdep,
            )
        } else {
            // RPython resume.py rebuild_from_resumedata does
            // setup_resume_at_op(pc) and then passes that frame's
            // get_current_position_info() to consume_boxes.  The latter calls
            // get_live_vars_info(pc), so a position without a live-anchored
            // register stream cannot supply a color-to-slot pcdep map.  Keep
            // the independently useful static frame width, but do not combine
            // it with pcdep from a coordinate whose values cannot be decoded.
            (via_py_pc(py_pc), std::borrow::Cow::Borrowed(&[][..]))
        };
        BridgeSemanticMaps {
            // #73: the codewriter colored this jitcode iff `pcdep_color_slots`
            // is non-empty — the field-free replacement for the retired flat
            // `local_color_map.is_empty() && stack_color_map.is_empty()` test.
            has_color_map: payload.metadata.has_color_map,
            stack_depth_at_pc,
            pcdep_entries: pcdep_entries.into_owned(),
        }
    })
}

/// For a caller that passes a JitCode coordinate and no Python one. Named for
/// that coordinate so the word cannot be re-routed into the Python-PC slot.
///
/// Three callers genuinely hold nothing else (`bridge_subwalk.rs`
/// `recipe.jitcode_pc`, `residual_call.rs` `op_pc`, `resume_snapshot.rs`
/// `callee_jitcode_pc`). The two `RebuiltFrame` callers (`state.rs`
/// `reconstruct_inline_recipe` and `setup_bridge_sym`) hold `jitcode_index`
/// and `pc`; `resume_py_pc_for_jitcode_word` recovers the Python coordinate.
/// This function uses the JitCode-keyed containing depth twin and does not
/// route the JitCode word through a Python-keyed map.
pub(crate) fn bridge_semantic_maps_from_jitcode_pc(
    jitcode_index: i32,
    jitcode_pc: i32,
) -> BridgeSemanticMaps {
    bridge_semantic_maps_at_with_jitcode_pc(jitcode_index, None, jitcode_pc)
}

/// Operand-stack Ref constants (`(semantic_slot, raw_ref)`) at the resume PC of
/// a jitcode. The pcdep color map records live Variables only;
/// `sync_inlined_section_heap_frame` uses this to refill the registerless
/// constant slots an inlined-callee overlay leaves empty after the color→slot
/// inversion. Sources the slots from the predecessor-keyed
/// `const_ref_slots_by_jit_pc` twin so the constant lookup uses the same
/// coordinate as `pcdep_entries` and the liveness decode.
pub(crate) fn const_ref_slots_at_pc_at(jitcode_index: i32, jitcode_pc: i32) -> Vec<(u16, i64)> {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        let Some(jc) = sd.jitcodes.get(jitcode_index as usize) else {
            return Vec::new();
        };
        if jitcode_pc != majit_ir::resumedata::NO_JITCODE_PC && jitcode_pc >= 0 {
            let jp = jitcode_pc as usize;
            if jc.payload.jitcode.can_decode_live_vars(jp, sd.op_live) {
                // Source the const slots directly from the carried
                // genuine `jitcode_pc` via the predecessor-keyed twin — the same
                // decode-identity shape the pcdep/depth twins use at
                // `bridge_semantic_maps_at_with_jitcode_pc`. A colored jitcode
                // returns `Some` (an empty slot list is a legitimate hit).
                if let Some(slots) = jc.payload.const_ref_slots_for_jitcode_pc(jp) {
                    return slots.to_vec();
                }
            }
        }
        Vec::new()
    })
}

pub(crate) fn const_ref_slots_from_pc(jitcode_index: i32, pc: i32) -> Vec<(u16, i64)> {
    const_ref_slots_at_pc_at(jitcode_index, pc)
}

/// Predecessor-twin lookup without the `can_decode_live_vars` resume gate.
///
/// `popvalue`'s `GETARRAYITEM` sits inside the opcode lowering, so a hole
/// recovery that rematerializes the opcode-entry `LOAD_CONST` None uses the
/// predecessor table directly (`const_ref_slots_for_jitcode_pc`).
pub(crate) fn const_ref_slots_from_pc_pred(jitcode_index: i32, pc: i32) -> Vec<(u16, i64)> {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        let Some(jc) = sd.jitcodes.get(jitcode_index as usize) else {
            return Vec::new();
        };
        if pc == majit_ir::resumedata::NO_JITCODE_PC || pc < 0 {
            return Vec::new();
        }
        jc.payload
            .const_ref_slots_for_jitcode_pc(pc as usize)
            .unwrap_or_default()
    })
}

/// Exact-match `const_ref_slots` at `pc`. Predecessor fill of interned
/// `ConstPtr(0)` would replace CALL's `PUSH_NULL` with a prior
/// `LOAD_CONST` None.
pub(crate) fn const_ref_slots_from_pc_exact(jitcode_index: i32, pc: i32) -> Vec<(u16, i64)> {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        let Some(jc) = sd.jitcodes.get(jitcode_index as usize) else {
            return Vec::new();
        };
        if pc == majit_ir::resumedata::NO_JITCODE_PC || pc < 0 {
            return Vec::new();
        }
        jc.payload
            .const_ref_slots_exact_for_jitcode_pc(pc as usize)
            .unwrap_or_default()
    })
}

/// Recover the portal `ec` red for a bridge.
///
/// The translated portal jitcode is installed with degenerate
/// `portal_ec_reg = u16::MAX` (`from_core_degenerate`), so the color
/// lookup below is usually empty. The peel still carries `ec` as a
/// loop-carried red; when the failing guard snapshotted that box it
/// sits in `fail_values` and must be rebound as the matching bridge
/// inputarg. Without one the bridge reads its own thread's context; a
/// missing box would become `OpRef::NONE` and `close_bridge` panics in
/// `arg_to_box`.
fn recover_bridge_execution_context(
    ctx: &mut majit_metainterp::TraceCtx,
    portal_ec_reg: u16,
    bridge_registers_r: &[OpRef],
    fail_values: &[i64],
    fail_types: &[Type],
) -> OpRef {
    if portal_ec_reg != u16::MAX
        && let Some(&op) = bridge_registers_r.get(portal_ec_reg as usize)
        && !op.is_none()
    {
        return op;
    }
    let ec_ptr = pyre_interpreter::call::getexecutioncontext() as i64;
    if ec_ptr == 0 {
        return OpRef::NONE;
    }
    for (i, (&val, &ty)) in fail_values.iter().zip(fail_types.iter()).enumerate() {
        if ty == Type::Ref && val == ec_ptr {
            return OpRef::input_arg_typed(i as u32, Type::Ref);
        }
    }
    for &op in bridge_registers_r {
        if op.is_none() {
            continue;
        }
        if let Some(majit_ir::Value::Ref(r)) = ctx.concrete_of_opref(op)
            && r.0 as i64 == ec_ptr
        {
            return op;
        }
    }
    // `reds = ['frame', 'ec']`: the bridge runs on whichever thread fails the
    // guard, so an `ec` the resume data does not carry is read when the bridge
    // runs, not folded to the recording thread's.
    let ec = crate::helpers::emit_current_execution_context(ctx, "ExecutionContext::Bridge");
    ctx.try_set_opref_concrete(ec, majit_ir::Value::Ref(majit_ir::GcRef(ec_ptr as usize)));
    ec
}

/// Return the post-regalloc Ref-bank colors of the portal red args
/// (`pypy/module/pypyjit/interp_jit.py reds = ['frame', 'ec']`) for
/// the registered jitcode at `jitcode_index`. Both are `u16::MAX` for skeletons.
///
/// Used by per-code dispatch and reconstructed inline callees to seed the
/// frame/ec colors from the current MIFrame's own red inputs. Root bridge
/// setup keeps `ec` in its second root inputarg, outside the resumed
/// MIFrame's semantic register bank.
pub fn portal_red_regs_at(jitcode_index: i32) -> (u16, u16) {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.jitcodes
            .get(jitcode_index as usize)
            .map(|jc| {
                (
                    jc.payload.metadata.portal_frame_reg,
                    jc.payload.metadata.portal_ec_reg,
                )
            })
            .unwrap_or((u16::MAX, u16::MAX))
    })
}

/// True when this jitcode names a Python `CodeObject`.
///
/// Helpers and constructor tails do not. `convert_and_run_from_pyjitpl`
/// copies those MIFrames without a per-level virtualizable, so
/// [`per_frame_vables_from_framestack`] yields `(0, 0)` for them even when
/// `portal_red_regs_at` reports a red frame color inherited from the portal.
pub fn jitcode_names_python_code(jitcode_index: i32) -> bool {
    pyjitcode_for_jitcode_index(jitcode_index)
        .is_some_and(|pjc| pjc.is_populated() && !pjc.code_ptr.is_null())
}

/// One `(frame_ptr, stack_base)` per `framestack` level, outermost first.
///
/// `blackhole.py convert_and_run_from_pyjitpl` copies each MIFrame
/// independently; pyre's extra `virtualizable_ptr` field has to be
/// rebound to that level's own red frame so traceback recording and
/// `executioncontext.py enter`/`leave` do not share the portal frame.
/// A helper jitcode — no Python `CodeObject`, no portal frame red, or an
/// unstamped register — yields `(0, 0)` for that level.
pub fn per_frame_vables_from_framestack(
    framestack: &majit_metainterp::MIFrameStack,
) -> Vec<(i64, usize)> {
    framestack
        .frames
        .iter()
        .map(|frame| {
            let Ok(jitcode_index) = i32::try_from(frame.jitcode.index()) else {
                return (0, 0);
            };
            let frame_reg = portal_red_regs_at(jitcode_index).0;
            if frame_reg == u16::MAX || !jitcode_names_python_code(jitcode_index) {
                return (0, 0);
            }
            let Some(frame_ptr) = frame.ref_value_for_blackhole(frame_reg as usize) else {
                return (0, 0);
            };
            if frame_ptr == 0 {
                return (0, 0);
            }
            let stack_base = concrete_nlocals(frame_ptr as usize).unwrap_or(0);
            (frame_ptr, stack_base)
        })
        .collect()
}

/// One `(frame_ptr, stack_base)` per level from the abort image's register
/// words (`blackhole.py _copy_data_from_miframe` reads `box.getref_base()`),
/// as `portal_cash_stack_base_and_levels` does.
pub fn per_frame_vables_from_abort_banks(
    framestack: &majit_metainterp::MIFrameStack,
    banks: &[majit_metainterp::BlackholeAbortBanks],
) -> Vec<(i64, usize)> {
    let mut per_frame = Vec::with_capacity(framestack.frames.len());
    for (index, frame) in framestack.frames.iter().enumerate() {
        let jitcode_index = i32::try_from(frame.jitcode.index()).unwrap_or_else(|_| {
            panic!(
                "portal abort convert: frame {index} jitcode index {} out of range",
                frame.jitcode.index()
            )
        });
        let frame_reg = portal_red_regs_at(jitcode_index).0;
        if frame_reg == u16::MAX || !jitcode_names_python_code(jitcode_index) {
            per_frame.push((0, 0));
            continue;
        }
        let Some(frame_ptr) = banks
            .get(index)
            .and_then(|b| b.ref_word(frame_reg as usize))
        else {
            panic!("portal abort convert: frame {index} reg {frame_reg} unstamped");
        };
        if frame_ptr == 0 {
            panic!("portal abort convert: frame {index} reg {frame_reg} is null");
        }
        let Some(stack_base) = concrete_nlocals(frame_ptr as usize) else {
            panic!("portal abort convert: frame {index} {frame_ptr:#x} has no concrete nlocals");
        };
        per_frame.push((frame_ptr, stack_base));
    }
    per_frame
}

pub fn built_as_portal_at(jitcode_index: i32) -> bool {
    ensure_finish_setup();
    METAINTERP_SD.with(|r| {
        let sd = r.borrow();
        sd.jitcodes
            .get(jitcode_index as usize)
            .map(|jc| jc.payload.metadata.built_as_portal)
            .unwrap_or(false)
    })
}

/// Map a post-regalloc Ref-bank color back to the semantic
/// `locals_cells_stack_w` slot it denotes at the current PC.
///
/// **Decoder-only**: the encoder
/// (`get_list_of_active_boxes`) reads `registers_r[color]`
/// directly and derives `semantic_idx` inline.  This function is
/// still used by `restore_guard_failure_values` (the decoder) which
/// needs the semantic slot index to call `set_local_at` /
/// `set_stack_at` on the concrete PyFrame.
///
/// After stack-slot pinning removal, stack slots are no longer forced to
/// occupy colors `nlocals + d`; the reverse lookup consults the per-PC
/// `pcdep_color_slots` entries, bounded to the LIVE stack prefix at the
/// current PC. Only if no live stack slot owns the color can the color
/// resolve to a local slot.
pub(crate) fn semantic_ref_slot_for_reg_color(
    nlocals: usize,
    stack_only: usize,
    pcdep_entries: &[(u8, u16, u16)],
    reg: usize,
) -> Option<usize> {
    semantic_slot_for_reg_color(nlocals, stack_only, pcdep_entries, 1, reg)
}

/// Exclusive operand-stack depth covering every Ref-bank stack slot the
/// `pcdep` row names. `0` when the row names no stack slot.
pub(crate) fn pcdep_ref_stack_span(nlocals: usize, pcdep_entries: &[(u8, u16, u16)]) -> usize {
    pcdep_entries
        .iter()
        .filter(|&&(bank, _, slot)| bank == 1 && (slot as usize) >= nlocals)
        .map(|&(_, _, slot)| slot as usize - nlocals + 1)
        .max()
        .unwrap_or(0)
}

/// Every live semantic Ref slot owned by one post-regalloc color at this PC.
/// A COPY/short-circuit shape may deliberately map the same MIFrame register
/// to more than one semantic stack slot; rebuilding pyre's slot-indexed frame
/// mirror must fan that single register value out to all of them.
pub(crate) fn semantic_ref_slots_for_reg_color(
    nlocals: usize,
    stack_only: usize,
    pcdep_entries: &[(u8, u16, u16)],
    reg: usize,
) -> Vec<usize> {
    let mut slots = Vec::new();
    for &(bank, color, slot) in pcdep_entries {
        if bank != 1 || color as usize != reg {
            continue;
        }
        let slot = slot as usize;
        let live = slot < nlocals || slot - nlocals < stack_only;
        if live && slots.last().copied() != Some(slot) {
            slots.push(slot);
        }
    }
    slots
}

/// Heap-frame overlay slots for one live Ref color.
///
/// Opcode-entry pcdep names the pre-pop locals those colors used to own.
/// `emit_popvalue_ref` then reuses the same colors as GET dests
/// (`build_pop_slot_colors` / `jtransform.py handle_regular_call`). After
/// the pops a predecessor / fallthrough pcdep lookup still returns that
/// map, so a dest (including `PUSH_NULL`) would overwrite a local
/// (`siftup.pos`) or a live operand still below the call. Dest colors are
/// registers (`resume.py consume_boxes`); they never overlay
/// `locals_cells_stack_w`. Opcode-entry dests are still unbound
/// (`CONST_NULL`) and must not wipe the pre-pop operands.
///
/// Locals stay with the vable (`write_from_resume_data_partial`). A
/// leftover body temporary (LOAD_GLOBAL fallback pycode, FOR_ITER
/// iterator) can sit in a color predecessor pcdep still maps to a local;
/// `consume_boxes` keeps that box in `registers_r[index]`. Overlay
/// therefore never writes a local. Operand-stack copies of the same
/// color still overlay at an opcode-entry resume coordinate
/// (`overlay_pcdep_at` / `leftover_store_operand_from_color` skips
/// `slot < stack_base` the same way): LOAD_FAST copies the compiled loop
/// elided must land on the stack so the opcode re-pops them.
/// Leftover interior of `int_sub_jump_if_ovf` has no exact key;
/// predecessor opcode-entry is not an overlay map.
///
/// Dest-hide applies after `emit_popvalue_ref` (`handle_regular_call`).
/// Opcode-entry dest colors still hold the pre-pop operands; hiding
/// them would leave the merge-point empty stack (`consume_boxes`).
pub(crate) fn overlay_heap_slots_for_reg_color(
    nlocals: usize,
    stack_only: usize,
    pcdep_entries: &[(u8, u16, u16)],
    pop_dest_colors: &[u16],
    after_pops: bool,
    reg: usize,
) -> Vec<usize> {
    if after_pops && pop_dest_colors.iter().any(|&color| color as usize == reg) {
        return Vec::new();
    }
    semantic_ref_slots_for_reg_color(nlocals, stack_only, pcdep_entries, reg)
        .into_iter()
        .filter(|&slot| slot >= nlocals)
        .collect()
}

/// Overlay of a live Ref color onto a local is register write-back.
/// `GcRef(0)` is a leftover dest or an unboxed hole (`resume.py`
/// `consume_boxes` CONST_NULL), not the local. Locals come from the
/// vable / reconstructed array (`write_from_resume_data_partial`).
pub(crate) fn overlay_ref_may_write_local(r: majit_ir::GcRef) -> bool {
    !r.is_null() && r != majit_ir::GcRef::NO_CONCRETE
}

/// Interior leftover dests (`resume_pc_hides_pop_dests` false, dests
/// nonempty) are a GET inside the opcode body. A *non-dest* color can
/// still be a temporary of that body (LOAD_GLOBAL fallback holding
/// pycode in a color predecessor pcdep maps to local `cls`).
/// `pop_slot_color_by_py_pc` records GET dests of `emit_popvalue_ref`,
/// not every register the body reuses, so dest-hide of those dests
/// alone still writes the temporary onto a reconstructed non-NULL
/// local. NULL holes still fill. After-pops / trailing live write back.
pub(crate) fn overlay_interior_leftover_skips_nonnull_local(
    hide_dest_window: bool,
    leftover_dests: bool,
) -> bool {
    leftover_dests && !hide_dest_window
}

fn overlay_value_may_write_local(v: Option<&majit_ir::Value>) -> bool {
    matches!(v, Some(majit_ir::Value::Ref(r)) if overlay_ref_may_write_local(*r))
}

/// Inverse of [`overlay_heap_slots_for_reg_color`].
///
/// `setup_reconstructed_callee_frame` inverts semantic slots onto colors.
/// Opcode-entry / fallthrough pcdep still names local `pos` or a live
/// operand below the call as a dest color at the after-pops `-live-`, so
/// that inversion would replace the dest (`PUSH_NULL`, `resume.py
/// consume_boxes` `CONST_NULL`, or the GET dest) with that slot. Dest
/// colors keep the color bank; they never take a frame-array slot.
pub(crate) fn reconstructed_local_may_seed_color(
    slot: usize,
    nlocals: usize,
    color: usize,
    pop_dest_colors: &[u16],
) -> bool {
    let _ = (slot, nlocals);
    pop_dest_colors.iter().all(|&c| c as usize != color)
}

/// Ref colors `emit_popvalue_ref` bound to operand-stack slots of the
/// opcode that owns `jit_pc`.
pub(crate) fn pop_dest_ref_colors(jitcode_index: i32, jit_pc: i32) -> Vec<u16> {
    if jit_pc < 0 {
        return Vec::new();
    }
    leftover_pop_slot_colors(jitcode_index, jit_pc as usize)
        .into_iter()
        .map(|(_, color)| color)
        .collect()
}

pub(crate) fn pop_dest_ref_colors_from(
    pjc: &crate::PyJitCode,
    jitcode_index: i32,
    jit_pc: i32,
) -> Vec<u16> {
    if jit_pc < 0 {
        return Vec::new();
    }
    leftover_pop_slot_colors_from(pjc, jitcode_index, jit_pc as usize)
        .iter()
        .map(|&(_, color)| color)
        .collect()
}

/// True when `jit_pc` is the after-pops `-live-` immediately before a call
/// (`jtransform.py` `handle_regular_call`). Trailing after-call `-live-`
/// and the opcode-start twin are not this: dest colors are dead there, and
/// predecessor pcdep still names the locals those colors own.
fn resume_pc_is_after_pops_from(pjc: &crate::PyJitCode, jitcode_index: i32, jit_pc: i32) -> bool {
    if jit_pc < 0 {
        return false;
    }
    let pc = jit_pc as usize;
    if let Some(slot) = pjc.op_marker_facts_at(pc) {
        return *slot
            .resume_pc_is_after_pops
            .get_or_init(|| resume_pc_is_after_pops_uncached(jitcode_index, jit_pc));
    }
    resume_pc_is_after_pops_uncached_from(pjc, jitcode_index, jit_pc)
}

fn resume_pc_is_after_pops_uncached(jitcode_index: i32, jit_pc: i32) -> bool {
    let Some(pjc) = pyjitcode_for_jitcode_index(jitcode_index) else {
        return false;
    };
    resume_pc_is_after_pops_uncached_from(&pjc, jitcode_index, jit_pc)
}

fn resume_pc_is_after_pops_uncached_from(
    pjc: &crate::PyJitCode,
    _jitcode_index: i32,
    jit_pc: i32,
) -> bool {
    let pc = jit_pc as usize;
    if !pjc.jitcode.can_decode_live_vars(pc, op_live()) {
        return false;
    }
    // Opcode-start of a peek residual (`IMPORT_FROM`) is also
    // live-then-residual. Only the marker `handle_regular_call` plants
    // after `emit_popvalue_ref` is after-pops.
    crate::jitcode_dispatch::after_pops_live_marker_in_opcode(pjc, pc) == Some(pc)
}

/// True when leftover GET dest colors must not invert through predecessor
/// / fallthrough pcdep as locals (`collect_outer_active_boxes`).
///
/// After `emit_popvalue_ref` the dest register holds the popped operand
/// (`get_list_of_active_boxes` `registers_r[index]`). Opcode-entry still
/// holds the pre-pop Variable in that color. After-pops, the orgpc of the
/// call / ovf immediately after that live (`flatten.py` live one before
/// the op, `generate_guard(resumepc=orgpc)`), and the trailing after-call
/// `-live-` (`handle_residual_call`) have already written dests;
/// fallthrough pcdep still names the local those colors reuse (`self`),
/// and the vable-shadow arm would number that local as the dest
/// (`len(self._entries)` seeing `_Dir`). Hide only when leftover dests
/// are that residual's GET dests, so the next opcode's own dests at its
/// entry marker stay inverted as operands.
pub(crate) fn resume_pc_hides_pop_dests(jitcode_index: i32, jit_pc: i32) -> bool {
    if jit_pc < 0 {
        return false;
    }
    match pyjitcode_for_jitcode_index(jitcode_index) {
        Some(pjc) => resume_pc_hides_pop_dests_from(&pjc, jitcode_index, jit_pc),
        None => false,
    }
}

pub(crate) fn resume_pc_hides_pop_dests_from(
    pjc: &crate::PyJitCode,
    jitcode_index: i32,
    jit_pc: i32,
) -> bool {
    if jit_pc < 0 {
        return false;
    }
    let pc = jit_pc as usize;
    if let Some(slot) = pjc.op_marker_facts_at(pc) {
        return *slot
            .resume_pc_hides_pop_dests
            .get_or_init(|| resume_pc_hides_pop_dests_uncached(jitcode_index, jit_pc));
    }
    resume_pc_hides_pop_dests_uncached_from(pjc, jitcode_index, jit_pc)
}

fn resume_pc_hides_pop_dests_uncached(jitcode_index: i32, jit_pc: i32) -> bool {
    let Some(pjc) = pyjitcode_for_jitcode_index(jitcode_index) else {
        return false;
    };
    resume_pc_hides_pop_dests_uncached_from(&pjc, jitcode_index, jit_pc)
}

fn resume_pc_hides_pop_dests_uncached_from(
    pjc: &crate::PyJitCode,
    jitcode_index: i32,
    jit_pc: i32,
) -> bool {
    if resume_pc_is_after_pops_from(pjc, jitcode_index, jit_pc) {
        return true;
    }
    let pc = jit_pc as usize;
    // `generate_guard(resumepc=orgpc)` (`pyjitpl.py`): the call / ovf is
    // one `SIZE_LIVE_OP` after the after-pops `-live-` (`flatten.py`
    // "`-live-` should be one before it"). `get_list_of_active_boxes`
    // still reads that live; dest colors hold the GET dests, not the
    // locals predecessor pcdep names (`registers_r[index]`).
    if pjc.jitcode.can_decode_live_vars(pc, op_live())
        && let Some(adj) = crate::jitcode_dispatch::preceding_live_marker(pjc, pc)
        && resume_pc_is_after_pops_from(pjc, jitcode_index, adj as i32)
    {
        return true;
    }
    // `generate_guard(resumepc=orgpc)` at the call / ovf itself, or at
    // `catch_exception` / `setarrayitem_vable` that still sit in the
    // after-pops body (`jtransform.py` `handle_regular_call`). Gated by
    // the jitcode opname, not the Python opcode name. A later startpoint
    // in the same opcode (the trailing after-call `-live-` is the 4th
    // arm) must not hide dests.
    if pjc.jitcode.can_decode_live_vars(pc, op_live())
        && let Some(after_pops) = crate::jitcode_dispatch::after_pops_live_marker_in_opcode(pjc, pc)
        && after_pops < pc
        && crate::jitcode_runtime::decode_op_at(pjc.jitcode.code.as_slice(), pc)
            .is_some_and(|op| crate::jitcode_dispatch::after_pops_body_opname(op.opname))
    {
        return true;
    }
    let dests = leftover_pop_slot_colors_from(pjc, jitcode_index, pc);
    if dests.is_empty() {
        return false;
    }
    let Some(after_pops) = crate::jitcode_dispatch::after_pops_of_trailing_live(pjc, pc) else {
        return false;
    };
    leftover_pop_slot_colors_from(pjc, jitcode_index, after_pops) == dests
}

/// Operand-stack depth `get_list_of_active_boxes` sees at `jit_pc`.
///
/// After-pops `-live-` is not its own pcdep/depth key, so the predecessor
/// twin still reports the opcode-entry (pre-pop) depth. Dest colors live
/// in registers (`consume_boxes`); the vable window is the slots still
/// below the call (`len(self._entries)` keeping `_i`).
pub(crate) fn stack_depth_at_resume_live(
    jitcode_index: i32,
    jit_pc: i32,
    published_depth: usize,
) -> usize {
    match pyjitcode_for_jitcode_index(jitcode_index) {
        Some(pjc) => stack_depth_at_resume_live_from(&pjc, jitcode_index, jit_pc, published_depth),
        None => published_depth,
    }
}

pub(crate) fn stack_depth_at_resume_live_from(
    pjc: &crate::PyJitCode,
    jitcode_index: i32,
    jit_pc: i32,
    published_depth: usize,
) -> usize {
    if !resume_pc_hides_pop_dests_from(pjc, jitcode_index, jit_pc) {
        return published_depth;
    }
    stack_depth_at_resume_live_hiding(pjc, jitcode_index, jit_pc, published_depth)
}

/// [`stack_depth_at_resume_live_from`] after
/// [`resume_pc_hides_pop_dests_from`] has already answered true for `jit_pc`.
pub(crate) fn stack_depth_at_resume_live_hiding(
    pjc: &crate::PyJitCode,
    jitcode_index: i32,
    jit_pc: i32,
    published_depth: usize,
) -> usize {
    // After-pops and the trailing after-call `-live-` of the same residual
    // (`handle_residual_call`) keep dests in registers, so the vable window
    // is the slots still below those dests (`get_list_of_active_boxes`). At
    // after-pops the predecessor pcdep reports the opcode-entry (pre-pop)
    // depth. The trailing after-call `-live-` is keyed to the opcode's
    // fallthrough, whose depth already counts the pushed result, but the
    // result is still a register there (`pyopcode.py` `call_function`
    // pushes after `call_args` returns): read the opcode-entry depth at the
    // residual's after-pops marker instead.
    let entry_depth = if resume_pc_is_after_pops_from(pjc, jitcode_index, jit_pc) {
        published_depth
    } else {
        crate::jitcode_dispatch::after_pops_of_trailing_live(pjc, jit_pc as usize)
            .and_then(|marker| pjc.depth_for_jitcode_pc_pred(marker).map(usize::from))
            .unwrap_or(published_depth)
    };
    let n_pops = leftover_pop_slot_colors_from(pjc, jitcode_index, jit_pc as usize).len();
    entry_depth.saturating_sub(n_pops)
}

/// Encode-side color→slot map. After pops a dest color must not name the
/// opcode-entry local or a live operand-stack slot predecessor /
/// fallthrough pcdep still reports: that slot's box is often a loop
/// inputarg or the value below the call, and `collect_outer_active_boxes`
/// would then prefer the shadow (`pos`, `self._i`) over the dest register
/// (`get_list_of_active_boxes` `registers_r[index]`).
pub(crate) fn snapshot_ref_slot_for_reg_color(
    nlocals: usize,
    stack_only: usize,
    pcdep_entries: &[(u8, u16, u16)],
    pop_dest_colors: &[u16],
    hide_dest_locals: bool,
    color: usize,
) -> Option<usize> {
    let slot = semantic_ref_slot_for_reg_color(nlocals, stack_only, pcdep_entries, color)?;
    if hide_dest_locals && pop_dest_colors.iter().any(|&c| c as usize == color) {
        None
    } else {
        Some(slot)
    }
}

/// One pcdep row inverted to color → slot for this capture.
///
/// `semantic_slot_for_reg_color` walks the row per live color; capture
/// does that twice per Ref color (`get_list_of_active_boxes`). Colors
/// are jitcode registers (`c_num_regs_r` fits in a byte). `u16::MAX` is
/// absent. Stack slots overwrite an earlier local, matching
/// `stack_match.or(local_match)`.
pub(crate) fn fill_pcdep_ref_color_slots(
    nlocals: usize,
    stack_only: usize,
    pcdep_entries: &[(u8, u16, u16)],
    out: &mut [u16; 256],
) {
    out.fill(u16::MAX);
    for &(bank, color, slot) in pcdep_entries {
        if bank != 1 {
            continue;
        }
        let c = color as usize;
        if c >= 256 {
            continue;
        }
        let s = slot as usize;
        if s >= nlocals {
            if s - nlocals < stack_only {
                let cur = out[c];
                // First in-range stack; later stacks keep the first
                // (`semantic_slot_for_reg_color` `stack_match.is_none()`).
                if cur == u16::MAX || (cur as usize) < nlocals {
                    out[c] = slot;
                }
            }
        } else if out[c] == u16::MAX {
            out[c] = slot;
        }
    }
}

pub(crate) fn snapshot_ref_slot_from_color_table(
    table: &[u16; 256],
    hide_dest: &[bool; 256],
    hide_dest_locals: bool,
    color: usize,
) -> Option<usize> {
    if color >= 256 {
        return None;
    }
    let slot = table[color];
    if slot == u16::MAX {
        return None;
    }
    if hide_dest_locals && hide_dest[color] {
        None
    } else {
        Some(slot as usize)
    }
}

/// Per-PC `(bank, color, slot)` map inversion: given a register bank and
/// color, return the semantic `locals_cells_stack_w` slot it maps to at the
/// current PC. Prefer stack slots over locals (stack_match.or(local_match)).
pub(crate) fn semantic_slot_for_reg_color(
    nlocals: usize,
    stack_only: usize,
    pcdep_entries: &[(u8, u16, u16)],
    bank: u8,
    reg: usize,
) -> Option<usize> {
    // The per-PC `(bank, color, slot)` map is the authoritative color→slot
    // inversion at this resume PC — each slot's TRUE per-program-point
    // color rather than a flat one-color-per-slot label. Prefer the
    // smallest operand-stack slot carrying this color, else the smallest
    // local slot (entries are sorted by `(bank, color, slot)`, so locals
    // precede stack within a color). A stack slot counts only while it is
    // below the live stack depth (`stack_only`) at THIS resume — the
    // per-PC entries are gated by the compile-time depth, which can
    // exceed the runtime `stack_only` at a residual-call fallthrough.
    //
    // An empty map yields None (no live color owns this slot at this pc).
    let mut local_match: Option<usize> = None;
    let mut stack_match: Option<usize> = None;
    for &(b, color, slot) in pcdep_entries {
        if b != bank || color as usize != reg {
            continue;
        }
        let s = slot as usize;
        if s >= nlocals {
            if s - nlocals < stack_only && stack_match.is_none() {
                stack_match = Some(s);
            }
        } else if local_match.is_none() {
            local_match = Some(s);
        }
    }
    stack_match.or(local_match)
}

/// Inverse of [`semantic_slot_for_reg_color`] for the Ref bank: given a
/// semantic `locals_cells_stack_w` slot, return the Ref-bank color that owns
/// it at this PC per the `(bank, color, slot)` map. Used by the deep-kept
/// operand-stack recovery in `walker_capture_snapshot_for_last_guard_impl` to
/// name the guard-PC register (`registers_r[color]`) holding a kept operand-
/// stack slot. Returns the smallest matching color; `None` when no live Ref
/// color owns the slot at this PC.
pub(crate) fn semantic_slot_color_for_ref_slot(
    pcdep_entries: &[(u8, u16, u16)],
    slot: usize,
) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &(b, color, s) in pcdep_entries {
        if b != 1 || s as usize != slot {
            continue;
        }
        let c = color as usize;
        best = Some(best.map_or(c, |cur: usize| cur.min(c)));
    }
    best
}

/// Resolve a resumed semantic Ref slot to its live register color.  Empty
/// metadata is retained for skeleton/fixture compatibility; a partially
/// populated per-PC map is authoritative, so an absent slot has no register.
pub(crate) fn reconstructed_ref_slot_color(
    pcdep_entries: &[(u8, u16, u16)],
    slot: usize,
) -> Option<usize> {
    semantic_slot_color_for_ref_slot(pcdep_entries, slot)
        .or_else(|| pcdep_entries.is_empty().then_some(slot))
}

/// Write each live semantic Ref slot into the post-regalloc color that owns
/// it at this PC (`pcdep_color_slots`, the inversion `setup_bridge_sym`
/// uses). A slot with no live color is skipped. Empty `pcdep` is identity
/// coloring (`reconstructed_ref_slot_color`).
pub(crate) fn seed_ref_slots_at_pcdep_colors(
    pcdep: &[(u8, u16, u16)],
    slots: impl IntoIterator<Item = (usize, OpRef)>,
    mut seed: impl FnMut(usize, OpRef),
) {
    for (slot, value) in slots {
        if value.is_none() {
            continue;
        }
        if let Some(color) = reconstructed_ref_slot_color(pcdep, slot) {
            seed(color, value);
        }
    }
}

// Sentinel null JitCode for uninitialized PyreSym.
//
// `Arc::new` is not const, so initialize the process-global sentinel lazily.
static NULL_JITCODE_CELL: majit_gc::rgil::GilCell<std::cell::OnceCell<JitCode>> =
    majit_gc::rgil::GilCell::new(std::cell::OnceCell::new());

fn null_jitcode() -> &'static JitCode {
    NULL_JITCODE_CELL.with(|cell| {
        let value = cell.get_or_init(|| JitCode {
            index: -1,
            payload: std::sync::Arc::new(crate::PyJitCode::skeleton(std::ptr::null())),
        });
        // SAFETY: the process-global cell is initialized once and never reset.
        unsafe { &*(value as *const JitCode) }
    })
}

/// Traced value — RPython `FrontendOp(position, _resint/_resref/_resfloat)` parity.
///
/// Carries both the symbolic IR reference (OpRef) and the concrete
/// execution value (ConcreteValue). Created by opcode handlers that
/// compute concrete results alongside IR recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontendOp {
    pub opref: OpRef,
    pub concrete: ConcreteValue,
}

impl FrontendOp {
    pub fn new(opref: OpRef, concrete: ConcreteValue) -> Self {
        Self { opref, concrete }
    }

    /// `history.py` `FrontendOp(pos)` parity — the `type='v'`
    /// (void) variant carries only a recorder position with no value
    /// attribute. Pyre folds RPython's class hierarchy
    /// (`IntFrontendOp`/`RefFrontendOp`/`FloatFrontendOp`/bare
    /// `FrontendOp`) into `ConcreteValue` variants, so the void case is
    /// `concrete: Null`.
    pub fn void(opref: OpRef) -> Self {
        Self {
            opref,
            concrete: ConcreteValue::Null,
        }
    }
}

/// Typed concrete value — RPython `FrontendOp._resint/_resref/_resfloat` parity.
///
/// Python bytecode uses untyped locals, so we use a tagged enum instead of
/// RPython's separate `registers_i/r/f` arrays. Each variant corresponds to
/// one of RPython's Box types: `BoxInt`, `BoxPtr`, `BoxFloat`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConcreteValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Ref(PyObjectRef),
    Null,
}

/// Convert a frame slot value to ConcreteValue, preserving null pointers
/// as Ref(PY_NULL) instead of ConcreteValue::Null. Frame slots always
/// contain known values — null means "uninitialized local", not "untracked".
pub(crate) fn concrete_value_from_slot(obj: PyObjectRef) -> ConcreteValue {
    if obj.is_null() {
        return ConcreteValue::Ref(pyre_object::PY_NULL);
    }
    ConcreteValue::from_pyobj(obj)
}

fn concrete_value_from_ir_value(value: majit_ir::Value) -> ConcreteValue {
    match value {
        Value::Ref(gc_ref) => concrete_value_from_slot(gc_ref.0 as PyObjectRef),
        Value::Int(n) => ConcreteValue::Int(n),
        Value::Float(n) => ConcreteValue::Float(n),
        Value::Void => ConcreteValue::Null,
    }
}

impl ConcreteValue {
    /// Convert from PyObjectRef (unbox if possible).
    /// Null pointers become ConcreteValue::Null ("untracked").
    pub fn from_pyobj(obj: PyObjectRef) -> Self {
        if obj.is_null() {
            return ConcreteValue::Null;
        }
        unsafe {
            if is_bool(obj) {
                ConcreteValue::Bool(w_bool_get_value(obj))
            } else if is_trace_plain_int(obj) {
                ConcreteValue::Int(w_int_get_value(obj))
            } else if is_trace_plain_float(obj) {
                ConcreteValue::Float(w_float_get_value(obj))
            } else {
                ConcreteValue::Ref(obj)
            }
        }
    }

    /// Convert to PyObjectRef (box if needed).
    pub fn to_pyobj(self) -> PyObjectRef {
        match self {
            ConcreteValue::Int(v) => w_int_new(v),
            ConcreteValue::Float(v) => pyre_object::w_float_new(v),
            ConcreteValue::Bool(v) => pyre_object::w_bool_from(v),
            ConcreteValue::Ref(obj) => obj,
            ConcreteValue::Null => PY_NULL,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, ConcreteValue::Null)
    }

    /// RPython box.getint() parity.
    pub fn getint(&self) -> Option<i64> {
        match self {
            ConcreteValue::Int(v) => Some(*v),
            ConcreteValue::Bool(v) => Some(*v as i64),
            _ => None,
        }
    }

    /// RPython box.getfloatstorage() parity.
    pub fn getfloat(&self) -> Option<f64> {
        match self {
            ConcreteValue::Float(v) => Some(*v),
            ConcreteValue::Int(v) => Some(*v as f64),
            ConcreteValue::Bool(v) => Some(*v as i64 as f64),
            _ => None,
        }
    }

    /// RPython box.getref_base() parity.
    pub fn getref(&self) -> PyObjectRef {
        self.to_pyobj()
    }

    /// Convert to majit IR Type.
    pub fn ir_type(&self) -> Type {
        match self {
            ConcreteValue::Int(_) | ConcreteValue::Bool(_) => Type::Int,
            ConcreteValue::Float(_) => Type::Float,
            ConcreteValue::Ref(_) => Type::Ref,
            ConcreteValue::Null => Type::Ref,
        }
    }

    /// Convert to majit IR `Value` for a Ref-typed virtualizable slot, or
    /// `None` when there is no valid heap pointer to record.
    ///
    /// `locals_cells_stack_w` is declared as a W_Root array
    /// (virtualizable.py read_boxes), so slots mirror RPython `Box(W_Root)` —
    /// `read_boxes` / `write_boxes` always see real boxed W_Root values.
    /// Pyre's lazy boxing means `wrapint` / `wrapfloat` emit a
    /// `NewWithVtable` OpRef without eagerly allocating a `W_IntObject` /
    /// `W_FloatObject`, so there is no heap pointer to flush back through
    /// `synchronize_virtualizable`. Returning `None` lets callers skip the
    /// concrete half of the shadow and update only the OpRef via
    /// `set_virtualizable_box_at`, preserving whatever valid W_Root the
    /// slot previously held instead of corrupting the PyFrame with an
    /// invalid pointer.
    pub fn to_ir_ref_value(&self) -> Option<majit_ir::Value> {
        match self {
            ConcreteValue::Ref(obj) => Some(majit_ir::Value::Ref(majit_ir::GcRef(*obj as usize))),
            ConcreteValue::Null => Some(majit_ir::Value::Ref(majit_ir::GcRef(0))),
            ConcreteValue::Int(_) | ConcreteValue::Float(_) | ConcreteValue::Bool(_) => None,
        }
    }
}

#[inline]
unsafe fn is_trace_plain_int(obj: PyObjectRef) -> bool {
    // A tagged immediate is always an exact `int` (never a subclass), so it
    // is a plain int without the `w_class` deref below. Gated on
    // `CAN_BE_TAGGED` (default false).
    if pyre_object::tagged_int::CAN_BE_TAGGED && pyre_object::tagged_int::is_tagged_int(obj) {
        return true;
    }
    // An int subclass instance carries `INT_USER_TYPE`, so the `INT_TYPE`
    // typeptr alone is `type(obj) is int`.
    unsafe { py_type_check(obj, &INT_TYPE) }
}

#[inline]
unsafe fn is_trace_plain_float(obj: PyObjectRef) -> bool {
    // Exactness is the RPython class (`typedef.py _getusercls`):
    // `FLOAT_TYPE` typeptr, not header `w_class`.
    unsafe { py_type_check(obj, &FLOAT_TYPE) }
}

use crate::descr::{
    PY_OBJECT_ARRAY_GC_TYPE_ID, float_floatval_descr, int_intval_descr, make_array_descr_with_type,
    w_float_size_descr, w_int_size_descr,
};
use crate::frame_layout::{
    PYFRAME_DEBUGDATA_OFFSET, PYFRAME_LOCALS_CELLS_STACK_OFFSET, PYFRAME_PYCODE_OFFSET,
    PYFRAME_VALUESTACKDEPTH_OFFSET,
};
use crate::helpers::emit_box_float_inline;

// Re-export liveness items so downstream `pyre_jit_trace::state::*` keeps working.
pub use crate::liveness::{LiveVars, liveness_for};

/// Interpreter state exposed to the JIT framework.
///
/// Built from `PyFrame` before calling `back_edge`, and synced back
/// after compiled code runs.
/// Heap is the single source of truth (RPython parity).
/// next_instr / valuestackdepth live on the PyFrame heap object
/// and are accessed via read_frame_usize / write_frame_usize.
#[derive(majit_macros::VirtualizableState)]
pub struct PyreJitState {
    #[vable(frame)]
    pub(crate) frame: usize,
    /// PyPy portal's second red (`interp_jit.py` `reds = ['frame', 'ec']`).
    /// This belongs to the execution-context activation, not to `PyFrame`.
    pub execution_context: usize,
    /// Forwards [`Self::frame`] across a minor. The raw word is the address
    /// at construction; a nursery frame moves, and once the old copy is
    /// recycled `gc_current_object_address` cannot recover it.
    /// Readers use [`Self::live_frame`].
    frame_root: OwnerRoot,
}

/// Meta information for a trace — describes the shape of the code being traced.
#[derive(Clone, majit_macros::VirtualizableMeta)]
pub struct PyreMeta {
    #[vable(num_locals)]
    pub num_locals: usize,
    pub ns_len: usize,
    pub namespace_dependent: bool,
    #[vable(valuestackdepth)]
    pub valuestackdepth: usize,
    /// Full `locals_cells_stack_w` length on the heap object
    /// (`co_nlocals + ncellvars + nfreevars + co_stacksize`).
    /// This stays separate from `valuestackdepth`, which is the live depth
    /// (`pyframe.py:111`) in the RPython model.
    pub array_capacity: usize,
    /// Extra portal reds between the frame red and the virtualizable
    /// payload. The Python portal carries `ec` here (`interp_jit.py`
    /// `reds = ['frame', 'ec']`). Guard-resume rebuilds the same
    /// contract in `rebuild_from_resumedata`.
    pub trace_extra_reds: usize,
    pub has_virtualizable: bool,
    #[vable(slot_types)]
    pub slot_types: Vec<Type>,
}

/// Owner root for one GC object the tracer holds by raw word.
///
/// `PyreSym` is `Clone`. Cloning this root takes a second slot at the
/// address the source names now, so both copies stay forwarded and
/// neither releases the other's slot.
#[derive(Default)]
struct OwnerRoot {
    inner: Option<majit_gc::shadow_stack::OwnerRootGuard>,
}

impl Clone for OwnerRoot {
    fn clone(&self) -> Self {
        let Some(root) = self.inner.as_ref() else {
            return Self { inner: None };
        };
        let now = root.get().0;
        if now == 0 || !majit_gc::shadow_stack::mutator_is_registered() {
            return Self { inner: None };
        }
        Self {
            inner: Some(majit_gc::shadow_stack::OwnerRootGuard::new(
                majit_ir::GcRef(now),
            )),
        }
    }
}

impl OwnerRoot {
    fn current(&self, raw: usize) -> usize {
        if let Some(root) = self.inner.as_ref() {
            let now = root.get().0;
            if now != 0 {
                return now;
            }
        }
        raw
    }

    fn publish(&mut self, value: usize) -> usize {
        // `TraceCtx::set_virtualizable_heap_ptr` follows forwarding before
        // `gc_owns_object`: a nursery corpse fails owns after poisoning, and
        // dropping the planted root leaves `store_live_frame_array_slot` on
        // a raw cell whose `locals_cells_stack_w` reads as null
        // (`virtualizable.py write_boxes` writes every slot).
        let value = if value == 0 {
            0
        } else {
            majit_gc::gc_current_object_address(value)
        };
        if value == 0 {
            self.inner = None;
            return 0;
        }
        if !majit_gc::gc_owns_object(value) {
            self.inner = None;
            return value;
        }
        // Extra-area walks hold `lock_mutator_registry`; planting here
        // would call `mutator_is_registered` and deadlock. Keep a planted
        // root and only refresh it (`TraceCtx::store_forwarded_virtualizable_heap_ptr`).
        if !majit_gc::shadow_stack::mutator_is_registered() {
            if let Some(root) = self.inner.as_ref() {
                root.set(majit_ir::GcRef(value));
            }
            return value;
        }
        if let Some(root) = self.inner.as_ref() {
            root.set(majit_ir::GcRef(value));
        } else {
            self.inner = Some(majit_gc::shadow_stack::OwnerRootGuard::new(
                majit_ir::GcRef(value),
            ));
        }
        value
    }
}

/// Symbolic state during tracing.
///
/// `frame` maps to a live IR `OpRef`. Symbolic frame field tracking
/// (locals, stack, valuestackdepth, next_instr) persists across instructions.
/// Locals and stack are virtualized (carried through JUMP args);
/// only next_instr and valuestackdepth are synced before guards / loop close.
#[derive(Clone, majit_macros::VirtualizableSym)]
pub struct PyreSym {
    /// OpRef for the owning PyFrame pointer.
    #[vable(frame)]
    pub frame: OpRef,
    /// PyPy portal second red: `ec` from `interp_jit.py:67`.
    ///
    /// This is not part of the virtualizable payload; it lives between the
    /// frame red and the virtualizable expansion when running under the
    /// canonical PyPy driver descriptor.
    pub(crate) execution_context: OpRef,
    // ── Persistent symbolic frame field tracking ──
    // The Python stack (`locals_cells_stack_w[nlocals..]`)
    // lives in the tail of `registers_r`. The macro's `collect_stack`
    // emits `registers_r[nlocals..nlocals + stack_only_depth]` so JUMP /
    // GUARD args carry locals followed by stack in one contiguous window.
    // This matches RPython's MIFrame register file (`pyjitpl.py`),
    // which treats locals and the stack as a single abstract register
    // vector.
    #[vable(local_types)]
    pub(crate) symbolic_local_types: Vec<Type>,
    #[vable(stack_types)]
    pub symbolic_stack_types: Vec<Type>,
    pub pending_next_instr: Option<usize>,
    pub(crate) locals_cells_stack_array_ref: OpRef,
    #[vable(valuestackdepth)]
    pub(crate) valuestackdepth: usize,
    #[vable(nlocals)]
    pub(crate) nlocals: usize,
    /// Bridge-specific override for the locals slice of registers_r.
    /// resume.py rebuild_from_resumedata parity: when set, init_symbolic uses these OpRefs
    /// (mapped from RebuiltValue::Box(n) in rebuild_from_resumedata) instead
    /// of the vable_array_base-based layout. This ensures bridge traces see
    /// frame locals as symbolic InputArgs, not concrete values.
    pub(crate) bridge_local_oprefs: crate::jitcode_dispatch::RegisterList,
    /// Bridge-specific override for the kept operand-stack slice of
    /// registers_r ([nlocals..nlocals+stack_only], semantic-slot == color
    /// in that prefix). resume.py rebuild_from_resumedata parity: setup_bridge_sym resolves
    /// the live operand-stack temps from the guard's resume data; this
    /// preserves them so init_symbolic (which runs AFTER setup_bridge_sym
    /// in pyre's bridge launcher) does not clobber the rebuilt stack tail
    /// back to NONE, and so the full-body-walk argbox seed can recover the
    /// kept conditional-expression / short-circuit value (#124).
    pub(crate) bridge_stack_oprefs: crate::jitcode_dispatch::RegisterList,
    /// Guard-resume walk entry: the encoded rd_numb top-frame jitcode pc
    /// (`resume.py` `rebuild_from_resumedata` / `blackhole.py` `setposition`).
    /// A copied guard's storage is the donor's (`get_resumestorage`); the
    /// walker re-records donor→sharer from that offset, including a trailing
    /// `-live-` that is not an opcode-entry startpoint. `None` only when the
    /// resume section stored no non-negative pc.
    pub(crate) bridge_walk_entry_pc: Option<usize>,
    /// JitCode body that owns `bridge_walk_entry_pc`. `resume.py:1049-1056`
    /// constructs the resumed frame and applies its PC from the same resume
    /// section; retain that body identity so the walker never interprets the
    /// offset in another installed body for this code object.
    pub(crate) bridge_walk_entry_jitcode_index: i32,
    /// The color-indexed Ref register bank as `consume_boxes`
    /// (resume.py) fills `f.registers_r` — one box per abstract
    /// register color the guard's resume numbering named. This is the
    /// authoritative `_get_list_of_active_boxes` (pyjitpl.py:216-233)
    /// source: it reads `registers_r[color]` by color at snapshot time.
    ///
    /// `sym.registers_r` diverges from this on the Ref bank: for the
    /// tracer's own LOAD_FAST/STORE_FAST reads pyre needs a SEMANTIC
    /// slot-indexed mirror (`[locals.., stack_tail..]`) because the
    /// per-CodeObject regalloc colors a slot at a color other than its
    /// slot index. `setup_bridge_sym` therefore overwrites
    /// `sym.registers_r` with that mirror and `init_symbolic` rebuilds it
    /// again from `bridge_local_oprefs`/`bridge_stack_oprefs`, so the
    /// color-indexed decode is lost from `sym.registers_r`. The int/float
    /// banks keep their color decode (init_symbolic rebuilds only the Ref
    /// bank), so only Ref needs this side field. A cross-frame bridge
    /// resume snapshot (`compute_bridge_root_parent_frame`) reads this to
    /// recover an operand live across a resumed call (e.g. `t1` in
    /// `return fib(n-1)+fib(n-2)`) that the semantic mirror does not carry
    /// by color.
    pub(crate) bridge_registers_r: crate::jitcode_dispatch::RegisterList,
    /// Bridge-specific override for symbolic_local_types.
    /// virtualizable.py:44 + interp_jit.py:25-30: locals_cells_stack_w[*]
    /// is a W_Root array → all items are Type::Ref. setup_bridge_sym
    /// populates this with all-Ref; downstream unboxing happens in
    /// opcode handlers via guard_class + getfield_gc_pure_i/_f, not at
    /// the virtualizable slot level.
    pub(crate) bridge_local_types: Option<Vec<Type>>,
    // virtualizable.py read_boxes: ALL static fields in declared order.
    // RPython's unroll_static_fields includes every field from
    // _virtualizable_; ALL must be inputarg (not info_only). The `type`
    // tag below mirrors pyframe.py's static-field declared types so the
    // macro mints `OpRef::input_arg_int/ref` matching the RPython
    // `InputArgInt`/`InputArgRef` class for that slot
    // (resoperation.py/739).
    #[vable(inputarg, type = int)]
    pub(crate) vable_last_instr: OpRef,
    #[vable(inputarg, type = ref)]
    pub(crate) vable_pycode: OpRef,
    #[vable(inputarg, type = int)]
    pub(crate) vable_valuestackdepth: OpRef,
    #[vable(inputarg, type = ref)]
    pub(crate) vable_debugdata: OpRef,
    /// Semantic namespace for this MIFrame. PyPy derives it from the frame's
    /// own pycode/debugdata; it is deliberately not a virtualizable scalar.
    pub(crate) frame_w_globals: OpRef,
    #[vable(array_base)]
    pub(crate) vable_array_base: Option<u32>,
    /// True when this frame's `locals_cells_stack_w` array IS the active
    /// virtualizable shadow for the current trace — i.e. when reads /
    /// writes against this frame's locals must consult / mutate
    /// `TraceCtx::virtualizable_boxes` (RPython `metainterp
    /// .virtualizable_boxes`, pyjitpl.py:1230) instead of going through
    /// regular MIFrame `registers_X`.
    ///
    /// Invariant: `is_active_vable_owner == vable_array_base.is_some()`.
    /// The boolean predicate (this field) and the u32 OpRef-offset (the
    /// `Option<u32>` value of `vable_array_base`) are split because their
    /// semantic roles differ: the predicate decides "consult vable
    /// shadow vs. registers", while the offset is only used as a
    /// fallback OpRef synthesizer at `trace_opcode.rs` when the
    /// metainterp-scope shadow is not yet populated. RPython has neither
    /// per-frame state — the codewriter emits `getarrayitem_vable`
    /// opcodes only on the toplevel frame's bytecode. Pyre dispatches
    /// the same `load_local_value` for all frames, so we encode the
    /// "active vable owner" identity per-frame.
    ///
    /// Helpers `become_active_vable_owner` / `clear_active_vable`
    /// maintain the invariant; do not write `vable_array_base` directly
    /// outside of those (or the macro-generated `init_vable_indices`
    /// invoked through `become_active_vable_owner`).
    pub(crate) is_active_vable_owner: bool,
    // ── MIFrame concrete Box tracking (RPython registers_i/r/f parity) ──
    // Concrete Python object values for locals and stack, tracked in
    // parallel with `registers_r`. Each opcode handler updates these
    // alongside the symbolic OpRefs so that guard decisions, branch
    // directions, and call results use internally tracked values
    // instead of reading from an external PyFrame snapshot.
    pub(crate) concrete_locals: Vec<ConcreteValue>,
    pub concrete_stack: Vec<ConcreteValue>,
    /// pyjitpl.py setup: frame.jitcode — JitCode reference.
    /// Provides both .code (CodeObject*) and .index (snapshot encoding).
    pub(crate) jitcode: *const JitCode,
    /// Execution context pointer (for creating callee frames).
    pub(crate) concrete_execution_context: *const pyre_interpreter::PyExecutionContext,
    /// Virtualizable object pointer (PyFrame).
    /// RPython MetaInterp stores the virtualizable separately from MIFrame.
    /// The raw word as bound; readers use [`Self::concrete_vable_ptr`].
    concrete_vable_raw: *mut u8,
    /// Forwards [`Self::concrete_vable_raw`] across a minor.
    ///
    /// The tracing virtualizable can be a GC-owned nursery frame, and the
    /// walk runs residual calls concretely, so a minor moves it while this
    /// field still names the old copy.  Once the nursery is reused, a read
    /// through the raw word lands on a new occupant.
    concrete_vable_root: OwnerRoot,
    /// Live interpreter-owned virtualizable `PyFrame`, or 0 when tracing
    /// runs without one (tests). `pyjitpl.py` `initialize_virtualizable` /
    /// `virtualizable.py` `read_boxes` read this same object.
    pub(crate) live_vable_frame_addr: usize,
    /// Forwards [`Self::live_vable_frame_addr`] across a minor.
    ///
    /// The raw word is the address at trace entry. A nursery frame moves,
    /// and once the old copy is poisoned `gc_current_object_address` cannot
    /// recover it. Readers use [`Self::current_live_vable_frame`].
    live_vable_frame_root: OwnerRoot,
    /// Function-entry traces use typed locals (RPython MIFrame parity).
    pub(crate) is_function_entry_trace: bool,
    /// RPython MetaInterp.last_exc_value (pyjitpl.py): concrete
    /// exception object pending during tracing. Set by execute_ll_raised
    /// (raise_varargs), consumed by handle_possible_exception.
    pub(crate) last_exc_value: std::rc::Rc<std::cell::Cell<pyre_object::PyObjectRef>>,
    /// RPython MetaInterp.class_of_last_exc_is_const (pyjitpl.py):
    /// True after GUARD_EXCEPTION or GUARD_CLASS on the exception.
    pub(crate) class_of_last_exc_is_const: bool,
    /// RPython MetaInterp.last_exc_box (pyjitpl.py, 3386): symbolic
    /// OpRef for the exception value. Set directly by `opimpl_raise`, or
    /// by handle_possible_exception after GUARD_EXCEPTION, then consumed
    /// by finishframe_exception for stack push.
    pub(crate) last_exc_box: OpRef,
    /// Symbolic mirror of executioncontext.current_exception/sys_exc_info.
    /// Used by PUSH_EXC_INFO / POP_EXCEPT to preserve nested handler state.
    pub(crate) current_exc_value: std::rc::Rc<std::cell::Cell<pyre_object::PyObjectRef>>,
    pub(crate) current_exc_box: OpRef,
    /// `pyjitpl.py MetaInterp.last_exc_value` is a GC field of MetaInterp
    /// from `__init__`. These extra areas are that field: armed in
    /// `create_sym` so `setup_bridge_sym` can collect before `TraceRoots`.
    pub(crate) exception_roots: crate::trace::ArmedExceptionRoots,
    // ── RPython MIFrame.registers_{i,r,f} port (pyjitpl.py) ──
    //
    // RPython reference (target shape):
    //   self.registers_i = [history.CONST_NULL] * jitcode.num_regs_and_consts_i()
    //   self.registers_r = [history.CONST_NULL] * jitcode.num_regs_and_consts_r()
    //   self.registers_f = [history.CONST_NULL] * jitcode.num_regs_and_consts_f()
    //
    // Each bank is sized to `num_regs_X + len(constants_X)` and indexed
    // by post-regalloc-color: `[0, num_regs_X)` are register slots
    // initialised to `CONST_NULL`, `[num_regs_X, ...)` are the constant
    // pool entries copied from `jitcode.constants_X`.
    //
    // SSA-authoritative live_r layout:
    //   - `setup_kind_register_banks` sizes all three banks to
    //     `num_regs_and_consts_X` when the owning JitCode is bound.
    //   - `registers_i` / `registers_f` are indexed by post-regalloc
    //     color. The encoder (`get_list_of_active_boxes`) reads them
    //     directly via the bank clone.
    //   - `registers_r` remains pyre's semantic frame mirror for
    //     `locals_cells_stack_w` because stack colors may coalesce with
    //     local colors. The encoder materializes a temporary
    //     color-indexed Ref-bank snapshot before reading liveness.
    pub(crate) registers_i: Vec<OpRef>,
    #[vable(locals)]
    pub(crate) registers_r: crate::jitcode_dispatch::RegisterList,
    pub(crate) registers_f: Vec<OpRef>,
}

pub trait WalkSym {
    fn frame(&self) -> OpRef;
    fn execution_context(&self) -> OpRef;
    fn set_execution_context(&mut self, value: OpRef);
    fn set_frame(&mut self, value: OpRef);
    fn registers_i(&self) -> &[OpRef];
    fn registers_i_mut(&mut self) -> &mut Vec<OpRef>;
    fn registers_r(&self) -> &crate::jitcode_dispatch::RegisterList;
    fn registers_r_mut(&mut self) -> &crate::jitcode_dispatch::RegisterList;
    fn registers_f(&self) -> &[OpRef];
    fn registers_f_mut(&mut self) -> &mut Vec<OpRef>;
    fn nlocals(&self) -> usize;
    fn valuestackdepth(&self) -> usize;
    fn set_valuestackdepth(&mut self, value: usize);
    fn jitcode(&self) -> *const JitCode;
    fn concrete_execution_context(&self) -> *const pyre_interpreter::PyExecutionContext;
    /// Concrete virtualizable the walker steps (`pyjitpl.py`
    /// `initialize_virtualizable` / `virtualizable.py` `read_boxes`).
    fn tracing_vable_frame_addr(&self) -> usize;
    fn live_vable_frame_addr(&self) -> usize;
    fn set_live_vable_frame_addr(&mut self, value: usize);
    fn bridge_walk_entry_pc(&self) -> Option<usize>;
    fn bridge_walk_entry_jitcode_index(&self) -> i32;
    fn set_bridge_walk_entry(&mut self, pc: usize, jitcode_index: i32) {
        let _ = (pc, jitcode_index);
    }
    fn bridge_registers_r(&self) -> Option<&crate::jitcode_dispatch::RegisterList>;
    fn bridge_registers_r_mut(&mut self) -> &crate::jitcode_dispatch::RegisterList;
    fn bridge_stack_oprefs(&self) -> Option<&crate::jitcode_dispatch::RegisterList>;
    fn bridge_stack_oprefs_mut(&mut self) -> &crate::jitcode_dispatch::RegisterList;
    fn bridge_local_oprefs_mut(&mut self) -> &crate::jitcode_dispatch::RegisterList;
    fn vable_array_base(&self) -> Option<u32>;
    fn vable_last_instr(&self) -> OpRef;
    fn vable_valuestackdepth(&self) -> OpRef;
    fn frame_w_globals(&self) -> OpRef;
    fn last_exc_value(&self) -> pyre_object::PyObjectRef;
    fn set_last_exc_value(&mut self, value: pyre_object::PyObjectRef);
    fn last_exc_box(&self) -> OpRef;
    fn set_last_exc_box(&mut self, value: OpRef);
    fn class_of_last_exc_is_const(&self) -> bool;
    fn set_class_of_last_exc_is_const(&mut self, value: bool);
    fn set_current_exc_value(&mut self, value: pyre_object::PyObjectRef);
    fn set_current_exc_box(&mut self, value: OpRef);
    fn owns_virtualizable_shadow(&self) -> bool;
    /// Publish independently owned tracing roots for the duration of this
    /// attempt, as translated roots keep the MIFrame and its lists alive.
    /// `resref` is copied into each extra area so a foreign collector can
    /// forward `RefFrontendOp._resref` without TLS.
    fn enter_trace_roots(
        &self,
        _resref: majit_metainterp::FrontendResrefOwner,
    ) -> Option<crate::trace::TraceRoots> {
        None
    }
    fn init_symbolic(&mut self, ctx: &mut TraceCtx, concrete_frame: usize);
    fn close_loop_args_at(
        &mut self,
        ctx: &mut TraceCtx,
        concrete_frame: usize,
        orgpc: usize,
        target_pc: Option<usize>,
        header_marker_jit_pc: Option<usize>,
        merge_point_registers_r: &[OpRef],
        emit_future_condition: bool,
    ) -> Vec<OpRef>;
}

impl WalkSym for PyreSym {
    #[inline]
    fn frame(&self) -> OpRef {
        self.frame
    }

    #[inline]
    fn execution_context(&self) -> OpRef {
        self.execution_context
    }

    #[inline]
    fn set_execution_context(&mut self, value: OpRef) {
        self.execution_context = value;
    }

    #[inline]
    fn set_frame(&mut self, value: OpRef) {
        self.frame = value;
    }

    #[inline]
    fn registers_i(&self) -> &[OpRef] {
        &self.registers_i
    }

    #[inline]
    fn registers_i_mut(&mut self) -> &mut Vec<OpRef> {
        &mut self.registers_i
    }

    #[inline]
    fn registers_r(&self) -> &crate::jitcode_dispatch::RegisterList {
        &self.registers_r
    }

    #[inline]
    fn registers_r_mut(&mut self) -> &crate::jitcode_dispatch::RegisterList {
        &self.registers_r
    }

    #[inline]
    fn registers_f(&self) -> &[OpRef] {
        &self.registers_f
    }

    #[inline]
    fn registers_f_mut(&mut self) -> &mut Vec<OpRef> {
        &mut self.registers_f
    }

    #[inline]
    fn nlocals(&self) -> usize {
        self.nlocals
    }

    #[inline]
    fn valuestackdepth(&self) -> usize {
        self.valuestackdepth
    }

    #[inline]
    fn set_valuestackdepth(&mut self, value: usize) {
        self.valuestackdepth = value;
    }

    #[inline]
    fn jitcode(&self) -> *const JitCode {
        self.jitcode
    }

    #[inline]
    fn concrete_execution_context(&self) -> *const pyre_interpreter::PyExecutionContext {
        self.concrete_execution_context
    }

    #[inline]
    fn tracing_vable_frame_addr(&self) -> usize {
        self.concrete_vable_ptr() as usize
    }

    #[inline]
    fn live_vable_frame_addr(&self) -> usize {
        self.current_live_vable_frame()
    }

    #[inline]
    fn set_live_vable_frame_addr(&mut self, value: usize) {
        self.publish_live_vable_frame(value);
    }

    #[inline]
    fn bridge_walk_entry_pc(&self) -> Option<usize> {
        self.bridge_walk_entry_pc
    }

    #[inline]
    fn bridge_walk_entry_jitcode_index(&self) -> i32 {
        self.bridge_walk_entry_jitcode_index
    }

    #[inline]
    fn set_bridge_walk_entry(&mut self, pc: usize, jitcode_index: i32) {
        self.bridge_walk_entry_pc = Some(pc);
        self.bridge_walk_entry_jitcode_index = jitcode_index;
    }

    #[inline]
    fn bridge_registers_r(&self) -> Option<&crate::jitcode_dispatch::RegisterList> {
        self.bridge_registers_r.as_ref()
    }

    #[inline]
    fn bridge_registers_r_mut(&mut self) -> &crate::jitcode_dispatch::RegisterList {
        &mut self.bridge_registers_r
    }

    #[inline]
    fn bridge_stack_oprefs(&self) -> Option<&crate::jitcode_dispatch::RegisterList> {
        self.bridge_stack_oprefs.as_ref()
    }

    #[inline]
    fn bridge_stack_oprefs_mut(&mut self) -> &crate::jitcode_dispatch::RegisterList {
        &mut self.bridge_stack_oprefs
    }

    #[inline]
    fn bridge_local_oprefs_mut(&mut self) -> &crate::jitcode_dispatch::RegisterList {
        &mut self.bridge_local_oprefs
    }

    #[inline]
    fn vable_array_base(&self) -> Option<u32> {
        self.vable_array_base
    }

    #[inline]
    fn vable_last_instr(&self) -> OpRef {
        self.vable_last_instr
    }

    #[inline]
    fn vable_valuestackdepth(&self) -> OpRef {
        self.vable_valuestackdepth
    }

    #[inline]
    fn frame_w_globals(&self) -> OpRef {
        self.frame_w_globals
    }

    #[inline]
    fn last_exc_value(&self) -> pyre_object::PyObjectRef {
        self.last_exc_value.get()
    }

    #[inline]
    fn set_last_exc_value(&mut self, value: pyre_object::PyObjectRef) {
        self.last_exc_value.set(value);
    }

    #[inline]
    fn last_exc_box(&self) -> OpRef {
        self.last_exc_box
    }

    #[inline]
    fn set_last_exc_box(&mut self, value: OpRef) {
        self.last_exc_box = value;
    }

    #[inline]
    fn class_of_last_exc_is_const(&self) -> bool {
        self.class_of_last_exc_is_const
    }

    #[inline]
    fn set_class_of_last_exc_is_const(&mut self, value: bool) {
        self.class_of_last_exc_is_const = value;
    }

    #[inline]
    fn set_current_exc_value(&mut self, value: pyre_object::PyObjectRef) {
        self.current_exc_value.set(value);
    }

    #[inline]
    fn set_current_exc_box(&mut self, value: OpRef) {
        self.current_exc_box = value;
    }

    #[inline]
    fn owns_virtualizable_shadow(&self) -> bool {
        PyreSym::owns_virtualizable_shadow(self)
    }

    #[inline]
    fn enter_trace_roots(
        &self,
        resref: majit_metainterp::FrontendResrefOwner,
    ) -> Option<crate::trace::TraceRoots> {
        Some(crate::trace::TraceRoots::enter_with(self, resref))
    }

    #[inline]
    fn init_symbolic(&mut self, ctx: &mut TraceCtx, concrete_frame: usize) {
        PyreSym::init_symbolic(self, ctx, concrete_frame);
    }

    #[inline]
    fn close_loop_args_at(
        &mut self,
        ctx: &mut TraceCtx,
        concrete_frame: usize,
        orgpc: usize,
        target_pc: Option<usize>,
        header_marker_jit_pc: Option<usize>,
        merge_point_registers_r: &[OpRef],
        emit_future_condition: bool,
    ) -> Vec<OpRef> {
        let mut frame = MIFrame::from_sym(ctx, self, concrete_frame, orgpc, orgpc);
        frame.close_loop_args_at(
            ctx,
            target_pc,
            header_marker_jit_pc,
            merge_point_registers_r,
            emit_future_condition,
        )
    }
}

#[doc(hidden)]
pub struct TestSymState {
    pub frame: OpRef,
    pub jitcode: *const (),
    pub nlocals: usize,
    pub valuestackdepth: usize,
    pub locals_cells_stack_array_ref: OpRef,
    pub symbolic_local_types: Vec<Type>,
    pub symbolic_stack_types: Vec<Type>,
    pub registers_r: Vec<OpRef>,
    pub concrete_stack: Vec<ConcreteValue>,
    pub vable_last_instr: OpRef,
    pub vable_pycode: OpRef,
    pub vable_valuestackdepth: OpRef,
    pub vable_debugdata: OpRef,
    pub frame_w_globals: OpRef,
}

/// Trace-time view over the virtualizable `PyFrame`.
///
/// Per-instruction wrapper that borrows persistent symbolic state from
/// `PyreSym` via raw pointer. The symbolic tracking (locals, stack,
/// valuestackdepth, next_instr) lives in PyreSym and survives across
/// instructions; this struct provides the per-instruction context
/// (ctx, fallthrough_pc).
pub struct MIFrame {
    pub(crate) ctx: *mut TraceCtx,
    pub(crate) sym: *mut PyreSym,
    pub(crate) fallthrough_pc: usize,
    /// Concrete PyFrame address for exception table lookup.
    pub(crate) concrete_frame_addr: usize,
    /// RPython pyjitpl.py orgpc parity: the PC at the START of the current
    /// opcode. All guards within one opcode capture this as their resume PC
    /// so that guard failure re-executes the opcode from the beginning.
    pub(crate) orgpc: usize,
    /// RPython `capture_resumedata(resumepc=orgpc)`
    /// Opcode-start snapshot of the unified `registers_r` file used by
    /// guard/resumedata capture for this one opcode. When `None`, guard
    /// capture reads the live register file directly. Shadow-owner snapshots
    /// are semantic frame prefixes sourced from `virtualizable_boxes`;
    /// non-owner snapshots clone the semantic `registers_r` mirror.
    pub(crate) pre_opcode_registers_r: Option<Vec<OpRef>>,
    /// Semantic frame prefix length at opcode start. This is distinct from
    /// `pre_opcode_registers_r.len()` for non-owner traces because the Ref
    /// bank may include post-regalloc color slots above the semantic
    /// locals+stack prefix.
    pub(crate) pre_opcode_semantic_depth: Option<usize>,
    /// `pyjitpl.py:181-193` `_result_argcode` analogue for non-top-frame
    /// snapshotting. When present, `get_list_of_active_boxes(in_a_call=True)`
    /// overwrites this caller stack slot with a zero/null placeholder before
    /// liveness encoding.
    pub pending_result_stack_idx: Option<usize>,
    pub pending_result_type: Option<Type>,
    pub pending_inline_frame: Option<PendingInlineFrame>,
    /// For an `in_a_call` parent frame snapshotted by
    /// `get_list_of_active_boxes`, the Python pc of the CALL whose
    /// post-residual-call `-live-`/`catch_exception` this frame must read
    /// liveness at (so encode and the marker-routed blackhole resume share
    /// the one `-live-` the way `pyjitpl.py pc=self.pc` does).
    /// `None` keeps the legacy `fallthrough_pc` liveness.
    pub residual_call_pc: Option<usize>,
    /// Resume-marker twin for the loop-close guards' snapshot word.
    /// `close_loop_args_at` sets and clears it around the back-edge
    /// eval-breaker poll and `GuardFutureCondition` emits; it is `None`
    /// outside that window.
    pub(crate) loop_close_marker_jit_pc: Option<usize>,
    /// The walked frame's Ref registers at the merge point
    /// (`MIFrame.registers_r`), set and cleared with
    /// `loop_close_marker_jit_pc`. Empty outside that window and on paths
    /// that do not walk the merge point.
    pub(crate) loop_close_registers_r: Vec<OpRef>,
    /// Operand-stack depth of the merge point the closing JUMP targets,
    /// when it exceeds the depth the concrete `PyFrame` still advertises.
    /// `close_loop_args_at` sets and clears it around the JUMP-arg
    /// derivation; `concrete_valuestackdepth` returns it while set, so the
    /// flush and the arg derivation share one depth. `None` outside that
    /// window and whenever the concrete frame already covers the merge
    /// point — see `close_loop_args_at` for why a walk-driven close can
    /// read a depth belonging to a different bytecode offset.
    pub(crate) close_merge_point_vsd: Option<usize>,
}

pub(crate) fn instruction_consumes_comparison_truth(instruction: Instruction) -> bool {
    matches!(
        instruction,
        Instruction::PopJumpIfFalse { .. } | Instruction::PopJumpIfTrue { .. }
    )
}

pub(crate) fn instruction_is_trivia_between_compare_and_branch(instruction: Instruction) -> bool {
    matches!(
        instruction,
        Instruction::ExtendedArg
            | Instruction::Resume { .. }
            | Instruction::Nop
            | Instruction::Cache
            | Instruction::NotTaken
            | Instruction::ToBool
    )
}

#[cfg(test)]
pub(crate) fn instruction_needs_pre_opcode_snapshot(instruction: Instruction) -> bool {
    // Only keep the opcode-start snapshot for bytecodes that can emit a
    // guard after mutating the logical stack/register state. A larger
    // "may raise" set still needs GUARD_{NO_,}EXCEPTION handling, but
    // opcodes like GET_ITER / FOR_ITER / GET_LEN / IMPORT_FROM inspect
    // the current stack via peek-at-TOS and do not need a pre-pop
    // resumestate. Unsupported tracer opcodes also stay out of this set
    // until they gain a real guard-producing lowering.
    matches!(
        instruction,
        Instruction::Call { .. }
            | Instruction::CallKw { .. }
            | Instruction::StoreSubscr
            | Instruction::BinaryOp { .. }
            | Instruction::CompareOp { .. }
            | Instruction::UnaryNegative
            | Instruction::UnaryNot
            | Instruction::UnaryInvert
            | Instruction::RaiseVarargs { .. }
            // Both pop the operand stack (BUILD_TUPLE pop_n, UNPACK_SEQUENCE
            // pop_value) before emitting a guard: the specialised tuple path
            // emits w_class guards on the popped items, and the unpack path
            // emits sequence class / length guards on the popped sequence.
            // Without the opcode-start snapshot the guard's
            // resume state reflects the post-pop stack, so resuming at the
            // opcode start restores the consumed operands as null / mismatched.
            | Instruction::BuildTuple { .. }
            | Instruction::UnpackSequence { .. }
            // LOAD_ATTR can run load_method, which pop_value's the receiver
            // first, then emits a non-residual
            // receiver class guard (guard_class) plus a version_tag guard_value
            // — resume_pc=orgpc, so the consumed receiver must be in the
            // opcode-start snapshot.
            | Instruction::LoadAttr { .. }
            // The `list_append` hook pop_value's
            // the appended value, then records the generic `jit_list_append`
            // residual over the peeked list and popped value at
            // resume_pc=orgpc, so both consumed operands must be in the
            // opcode-start snapshot. The sibling comprehension helpers
            // (SET_ADD / MAP_ADD / LIST_EXTEND / …) have no tracer override
            // and abort before popping, so only LIST_APPEND qualifies.
            | Instruction::ListAppend { .. }
    )
}

/// RPython exc=True parity: instructions that correspond to JitCode ops
/// with exc=True. Only external calls and operations that invoke arbitrary
/// Python code need GUARD_NO_EXCEPTION. Arithmetic, comparisons, and
/// local variable access are lowered to primitive IR ops (exc=False) in
/// RPython and protected by type-specific guards instead.
#[cfg(test)]
pub(crate) fn instruction_may_raise(instruction: Instruction) -> bool {
    matches!(
        instruction,
        // RPython exc=True: external calls and attribute access that
        // may invoke arbitrary Python code (__getattr__, descriptors).
        // Unsupported tracer opcodes stay out of this set until they gain a
        // real lowering; otherwise the default "not implemented" error is
        // mis-recorded as a traced GUARD_EXCEPTION.
        Instruction::Call { .. }
            | Instruction::CallKw { .. }
            | Instruction::StoreAttr { .. }
            | Instruction::StoreSubscr
            | Instruction::ImportFrom { .. } // RPython raise/reraise are dedicated opimpls, not generic
                                             // exc=True execute_varargs sites. They unwind directly instead
                                             // of going through handle_possible_exception().
    )
}

/// Environment context — currently unused.
pub struct PyreEnv;

/// Descriptor for RPython `Ptr(GcArray(PyObjectRef))` containers —
/// `[len][items...]` layout where the pointer addresses the length
/// header. Used by virtual array materialization (`NewArray` +
/// `SetarrayitemGc` in `decode_virtual_info`, resume.py:653-670) and
/// by the virtualizable-frame array field (`locals_cells_stack_w` via
/// the autogenerated `frame_locals_cells_stack_descr()` in
/// `virtualizable_gen.rs`). `base_size` is the block's items offset, so it
/// skips the length prefix and `GETARRAYITEM_GC_R(array_ptr, i)` lands on
/// items[i] directly.
pub fn pyobject_gcarray_descr() -> DescrRef {
    // type_id = PY_OBJECT_ARRAY_GC_TYPE_ID so the GC tracer walks each
    // item slot as a Ref. Without this, gen_initialize_tid stamps
    // OBJECT_GC_TYPE_ID into the GC header, the tracer treats the
    // allocation as a 16-byte PyObject, and the variable-part items
    // (the inline-emitted PyFrame.locals_cells_stack_w) survive the
    // first young collection without forwarding — manifesting as
    // wrong fib values on dynasm and SIGSEGV on cranelift once the
    // recursion depth fills the nursery (rgc parity:
    // gctypelayout.py T_IS_VARSIZE / T_IS_GCARRAY_OF_GCPTR).
    // Length-prefixed shape (descr.py:362): the array_ptr addresses the
    // length header, items start at the block's items offset. Both the
    // `ItemsBlock` list/tuple blocks and the `FixedObjectArray` frame-locals /
    // mro blocks carry this tid, and a `const` assertion in `object_array.rs`
    // holds their two tokens equal.
    let token = &pyre_object::ITEMS_BLOCK_TOKEN;
    let descr = make_array_descr_with_type(
        token.base_size,
        token.item_size,
        PY_OBJECT_ARRAY_GC_TYPE_ID,
        Some(token.len_offset),
        Type::Ref,
        false,
        true,
    );
    // Keep the mint above as `make_array_descr_with_type` (cache_key =
    // tid 9).  Frame locals and list items share this singleton; routing
    // the mint through `make_array_descr_with_full_id` let an analyzer
    // type_id=0 Arc win the slot and `fib_recursive` SIGSEGV'd.
    // Also publish the same Arc under the codewriter ARRAY identity so
    // `resolve_array_tid(path_hash(OBJECT_REF_GCARRAY_TYPE_ID))` finds
    // tid 9 (`cpu.arraydescrof(ARRAY)` / `descr.py get_array_descr`).
    // Force-insert: `register_keyed_array` is first-wins, and an earlier
    // analyzer mint under this key would otherwise keep a different tid.
    majit_ir::descr_registry::force_register_keyed_array(
        majit_ir::descr::LLType::Array(majit_ir::descr::path_hash(
            majit_jitcode::codewriter::jtransform::OBJECT_REF_GCARRAY_TYPE_ID,
        )),
        descr.clone(),
    );
    descr
}

/// The runtime's own descr for a list backing block or a `DICTENTRYARRAY`
/// named by its ARRAY identity.  The build-time descr pool consults this
/// before minting, so the GC tid stamped here reaches the shared
/// `_cache_array` slot first.
///
/// `packed_cache_key` is `BhDescr::Array.type_id` (`descr.py get_array_descr`
/// `cache[ARRAY]`). The LIST_* singleton is that ARRAY only when the packed
/// key is 0 (legacy dump) or `interned_array_gccache_key` of that LIST_*
/// name; any other packed id is a different ARRAY even if the dump spelling
/// canonicalizes to a LIST_* name (`interned_array_gccache_key_of`). A
/// `DICTENTRYARRAY` uses the packed interned key so the runtime slot is the
/// one the codewriter stamped.
pub(crate) fn runtime_gcarray_descr(
    array_type_id: &str,
    packed_cache_key: u64,
) -> Option<DescrRef> {
    use majit_jitcode::codewriter::jtransform as jt;
    let canonical = jt::canonical_array_type_id(array_type_id);
    match canonical.as_ref() {
        jt::LIST_INT_ITEMS_ARRAY | jt::LIST_FLOAT_ITEMS_ARRAY | jt::LIST_OBJ_ITEMS_ARRAY
            if packed_cache_key != 0
                && packed_cache_key
                    != majit_ir::descr::interned_array_gccache_key(canonical.as_ref()) =>
        {
            None
        }
        jt::LIST_INT_ITEMS_ARRAY => Some(int_gcarray_descr()),
        jt::LIST_FLOAT_ITEMS_ARRAY => Some(float_gcarray_descr()),
        jt::LIST_OBJ_ITEMS_ARRAY => Some(pyobject_gcarray_descr()),
        other => entries_gcarray_descr_for_type_id(other, packed_cache_key),
    }
}

fn entries_array_leaf(array_type_id: &str) -> &str {
    let inner = array_type_id
        .strip_prefix("GcArray<")
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or(array_type_id);
    inner.rsplit("::").next().unwrap_or(inner)
}

fn is_entry_kv(array_type_id: &str, key: &str, value_is_pyobject: bool) -> bool {
    let leaf = entries_array_leaf(array_type_id);
    if !leaf.starts_with("Entry<") {
        return false;
    }
    let has_key = leaf.contains(key);
    let has_pyobject = leaf.contains("PyObject") || leaf.contains("pyobject");
    has_key && has_pyobject == value_is_pyobject
}

/// `cpu.arraydescrof(ENTRIES)` for every `entries_gc_type_id!` pair.
fn entries_gcarray_descr_for_type_id(
    array_type_id: &str,
    packed_cache_key: u64,
) -> Option<DescrRef> {
    type V = pyre_object::PyObjectRef;
    if is_entry_kv(array_type_id, "i64", true) {
        return Some(entries_gcarray_descr::<i64, V>(
            array_type_id,
            packed_cache_key,
        ));
    }
    if is_entry_kv(array_type_id, "ObjectKey", true) {
        return Some(entries_gcarray_descr::<
            pyre_object::dictmultiobject::ObjectKey,
            V,
        >(array_type_id, packed_cache_key));
    }
    if is_entry_kv(array_type_id, "BytesKey", true) {
        return Some(entries_gcarray_descr::<
            pyre_object::dictmultiobject::BytesKey,
            V,
        >(array_type_id, packed_cache_key));
    }
    if is_entry_kv(array_type_id, "IdentityKey", true) {
        return Some(entries_gcarray_descr::<
            pyre_object::identitydict::IdentityKey,
            V,
        >(array_type_id, packed_cache_key));
    }
    if is_entry_kv(array_type_id, "StrKey", true) {
        return Some(entries_gcarray_descr::<pyre_object::celldict::StrKey, V>(
            array_type_id,
            packed_cache_key,
        ));
    }
    if is_entry_kv(array_type_id, "ObjectKey", false) {
        return Some(entries_gcarray_descr::<
            pyre_object::dictmultiobject::ObjectKey,
            (),
        >(array_type_id, packed_cache_key));
    }
    None
}

/// `cpu.arraydescrof(ENTRIES)` for one `GcEntries<K, V>` ARRAY identity.
fn entries_gcarray_descr<K, V>(array_type_id: &str, packed_cache_key: u64) -> DescrRef
where
    (K, V): pyre_object::rordereddict::GcEntriesType,
{
    use majit_ir::descr::{ArrayFlag, LLType};
    let base_size = std::mem::offset_of!(pyre_object::rordereddict::GcEntries<K, V>, items);
    let item_size = std::mem::size_of::<pyre_object::rordereddict::Entry<K, V>>();
    let len_offset = std::mem::offset_of!(pyre_object::rordereddict::GcEntries<K, V>, length);
    let tid = <(K, V) as pyre_object::rordereddict::GcEntriesType>::entries_gc_type_id();
    // `descr.py get_array_descr` `cache[ARRAY]`: packed `BhDescr::Array.type_id`
    // wins when nonzero; dump-spelling hash only when 0.
    let key = LLType::Array(majit_ir::descr::array_cache_key(
        packed_cache_key,
        Some(array_type_id),
        0,
    ));
    let descr = {
        let mut cache = majit_ir::descr::gc_cache().lock();
        cache.get_array_descr(
            key,
            base_size,
            item_size,
            ArrayFlag::Struct,
            Type::Ref,
            false,
            len_offset,
            false,
            '\x00',
            true,
        )
    };
    if !majit_ir::descr::array_tid_is_unresolved(tid) {
        if let Some(ad) = descr.as_array_descr() {
            if majit_ir::descr::array_tid_is_unresolved(ad.type_id()) || ad.type_id() != tid {
                ad.set_type_id(tid);
            }
        }
    }
    descr
}

/// `Ptr(GcArray(Signed))` — the `IntegerListStrategy` backing block
/// (`erase([int])`). Length-prefixed `[capacity][i64...]`: `base_size` skips
/// the capacity header so `GetarrayitemGcI(block, i)` lands on items[i], and
/// the op routes through the `(array, descr, index)` heap cache (CSE), unlike
/// the raw `int_array_descr`.
pub(crate) fn int_gcarray_descr() -> DescrRef {
    let token = &pyre_object::TYPED_ITEMS_BLOCK_INT_TOKEN;
    let live = pyre_object::gc_int_array_gc_type_id();
    let descr = crate::descr::make_array_descr_with_full_id(
        token.base_size,
        token.item_size,
        live,
        Some(token.len_offset),
        Type::Int,
        true,
        Some(majit_jitcode::codewriter::jtransform::LIST_INT_ITEMS_ARRAY.to_string()),
        false,
        true,
    );
    // Same publication as `pyobject_gcarray_descr`: `register_keyed_array`
    // is first-wins, and `opimpl_new_array` / `bh_new_array` allocate from
    // `BhDescr::resolve_gc_tid` *before* `dispatch_array_descr_ref` would
    // mint this descr. A cache miss truncates `path_hash(LIST_INT_ITEMS_ARRAY)`
    // into a fake tid (`resolved_gc_tid_checked`). Force-insert the live
    // collector tid under the codewriter ARRAY identity
    // (`GcLLDescr_framework.init_array_descr` / `cpu.arraydescrof`).
    if live != majit_rlib::lltypesystem::rlist::UNSET_GC_TYPE_ID
        && let Some(ad) = descr.as_array_descr()
        && ad.type_id() != live
    {
        ad.set_type_id(live);
    }
    majit_ir::descr_registry::force_register_keyed_array(
        majit_ir::descr::LLType::Array(majit_ir::descr::path_hash(
            majit_jitcode::codewriter::jtransform::LIST_INT_ITEMS_ARRAY,
        )),
        descr.clone(),
    );
    descr
}

/// `Ptr(GcArray(OBJECTPTR))` — `W_ObjectObject.storage`, the mapdict
/// attribute-value block (`mapdict.py _mapdict_init_empty` `self.storage`).
///
/// Structurally the same `ItemsBlock` as [`pyobject_gcarray_descr`], with its
/// own `W_MAPDICT_STORAGE_GC_TYPE_ID` and one property the allocation shape
/// turns on: `non_moving`. Raw `*mut ItemsBlock` copies outlive allocation
/// points in Rust locals and in `MapdictCarrier`, and the collector cannot
/// rewrite those, so the block must never move.
///
/// Every slot is a reference — a boxed attribute value, an unboxed attribute's
/// longlong GcArray, or NULL — so the tid is an ordinary array of pointers and
/// the barrier the GC rewrite emits for a `SetarrayitemGc` on this descr
/// records a real edge. That matches `alloc_mapdict_storage_block`
/// (`object_array.rs`), the allocator the interpreter itself uses.
pub(crate) fn mapdict_storage_gcarray_descr() -> DescrRef {
    let token = &pyre_object::ITEMS_BLOCK_TOKEN;
    let descr = crate::descr::make_array_descr_with_type(
        token.base_size,
        token.item_size,
        pyre_object::object_array::W_MAPDICT_STORAGE_GC_TYPE_ID,
        Some(token.len_offset),
        Type::Ref,
        false,
        true,
    );
    if let Some(simple) = descr
        .as_any()
        .and_then(|any| any.downcast_ref::<majit_ir::descr::SimpleArrayDescr>())
    {
        simple.set_non_moving(true);
    }
    descr
}

/// `Ptr(GcArray(Float))` — the `FloatListStrategy` backing block
/// (`erase([float])`). See [`int_gcarray_descr`].
pub(crate) fn float_gcarray_descr() -> DescrRef {
    let token = &pyre_object::TYPED_ITEMS_BLOCK_FLOAT_TOKEN;
    let live = pyre_object::gc_float_array_gc_type_id();
    let descr = crate::descr::make_array_descr_with_full_id(
        token.base_size,
        token.item_size,
        live,
        Some(token.len_offset),
        Type::Float,
        false,
        Some(majit_jitcode::codewriter::jtransform::LIST_FLOAT_ITEMS_ARRAY.to_string()),
        false,
        true,
    );
    if live != majit_rlib::lltypesystem::rlist::UNSET_GC_TYPE_ID
        && let Some(ad) = descr.as_array_descr()
        && ad.type_id() != live
    {
        ad.set_type_id(live);
    }
    majit_ir::descr_registry::force_register_keyed_array(
        majit_ir::descr::LLType::Array(majit_ir::descr::path_hash(
            majit_jitcode::codewriter::jtransform::LIST_FLOAT_ITEMS_ARRAY,
        )),
        descr.clone(),
    );
    descr
}

/// `GcLLDescr_framework.init_array_descr`: after the host has declared the
/// collector tids for `GcArray(Signed)` / `GcArray(Float)`, publish the
/// runtime ArrayDescrs under `LIST_INT_ITEMS_ARRAY` /
/// `LIST_FLOAT_ITEMS_ARRAY`. A `GcArray` of gc pointers, including
/// `GcArray(GCREF)`, is [`pyobject_gcarray_descr`]
/// (`LIST_OBJ_ITEMS_ARRAY`).
pub fn publish_typed_items_gcarray_descrs() {
    let _ = int_gcarray_descr();
    let _ = float_gcarray_descr();
}

/// `descr.py SizeDescr` for the host `PyFrame` virtualizable struct.
///
/// All `PyFrame` field descriptors point at this SizeDescr via
/// `FieldDescr.parent_descr` so the optimizer's `ensure_ptr_info_arg0`
/// (`optimizer.py`) can dispatch the GETFIELD/SETFIELD branch
/// to `InstancePtrInfo` / `StructPtrInfo`. Also handed to
/// `VirtualizableInfo::set_parent_descr` so virtualizable field
/// descriptors share the same parent.
pub fn pyframe_size_descr() -> DescrRef {
    crate::descr::pyframe_size_descr()
}

pub(crate) fn frame_locals_cells_stack_descr() -> DescrRef {
    crate::descr::pyframe_locals_cells_stack_descr()
}

pub(crate) fn wrapint(ctx: &mut TraceCtx, value: OpRef) -> OpRef {
    let boxed =
        crate::helpers::emit_box_int_inline(ctx, value, w_int_size_descr(), int_intval_descr());
    boxed
}

/// `blackhole_if_trace_too_long`'s warm-state bookkeeping (pyjitpl.py),
/// callable from the walker, which passes the `TraceCtx` it holds as
/// `self.history`.
///
/// The two arms upstream keeps apart:
///
/// * `find_biggest_function()` named an inlined callee — the trace is long
///   because of THAT function, so it alone is disabled and the root is merely
///   asked to retrace (pyjitpl.py).  The root is NOT force-finished
///   and NOT marked dont-trace-here, and no bridge segmenting is enabled: the
///   next attempt is expected to fit once the callee stops being inlined.
/// * no callee named — `prepare_trace_segmenting` (pyjitpl.py): the
///   root itself is too big, so it gets all three warm-state marks and, for a
///   bridge, the source token gets `FORCE_BRIDGE_SEGMENTING`.
///
/// Both arguments are read straight off the walk's `TraceCtx`:
///
/// * `merge_key` — `if self.current_merge_points:` (pyjitpl.py, 2839). A
///   loop's outermost green key; `None` while tracing a bridge, which has no
///   merge point to boost.
/// * `source_token` — `if not isinstance(self.resumekey, ResumeFromInterpDescr):`
///   (pyjitpl.py). A bridge has no room in its `ResumeGuardDescr` for the
///   segmenting bit, so upstream sets it on the source `JitCellToken` instead,
///   where it applies to every bridge off that token. Marking the root green key
///   for a bridge would leave the real culprit untouched and let the same
///   oversized bridge re-record on each failure of that guard.
pub(crate) fn note_root_trace_too_long(
    merge_key: Option<majit_metainterp::PortalGreenKey>,
    source_token: Option<std::sync::Arc<majit_backend::JitCellToken>>,
    trace_ctx: &TraceCtx,
    metainterp: Option<MetaInterpRef<'_, crate::state::PyreMeta>>,
) {
    // A skeleton walk drives `jitcode_dispatch` with no eval behind it, so
    // there is no `MetaInterp` to read `find_biggest_function` off or to mark.
    // It then names no huge callee — the same answer the empty
    // `portal_trace_positions` log gives — and the token half below is reached,
    // which is all a driverless walk could ever do here.
    let huge_fn = metainterp.and_then(|meta| {
        // pyjitpl.py `raise SwitchToBlackhole(ABORT_TOO_LONG)`: the caller's
        // DispatchError::TraceTooLong becomes TraceAction::SwitchToBlackhole.
        // The reason travels with the unwind, never in MetaInterp staging.
        // pyjitpl.py `jd_sd, greenkey_of_huge_function = self.find_biggest_function()`.
        let huge_fn = meta.find_biggest_function(Some(trace_ctx));
        if let Some((jd_no, huge_key)) = huge_fn.clone() {
            // Pin the walked `portal_trace_positions` copy before
            // `retire_portal_trace_positions` drops that root
            // (`gctransform/shadowstack.py`).
            let pin = majit_metainterp::GreenRefPin::pin(&huge_key.1);
            let mut live = pin.live_clone(&huge_key.1);
            // pyjitpl.py `self.portal_trace_positions = None` — the log's `_pos`
            // cursors index the recorder this abort is discarding.
            meta.retire_portal_trace_positions();
            // pyjitpl.py `blackhole_if_trace_too_long`:
            // `jd_sd.warmstate.disable_noninlinable_function(
            // greenkey_of_huge_function)` disables through the warmstate of
            // the driver that owns the oversized frame (`huge_fn`'s `jd_no`).
            // Upstream's `dont_trace_here` (warmstate.py) is handed the greens
            // and reaches its cell through `ensure_jit_cell_at_key`.
            meta.warm_state_for_driver(jd_no)
                .disable_noninlinable_function_for_key(&pin, &mut live);
            // pyjitpl.py, read by `aborted_tracing`'s `on_trace_abort`.
            meta.aborted_tracing_jitdriver.set(Some(jd_no));
            // pyjitpl.py `self.aborted_tracing_greenkey = greenkey_of_huge_function`
            // holds the greenkey boxes the GC traces. Store the pin-reloaded
            // key; `disable_noninlinable_function_for_key` may have moved it.
            *meta.aborted_tracing_greenkey.borrow_mut() = Some((huge_key.0, live));
            // pyjitpl.py `blackhole_if_trace_too_long`:
            // `warmrunnerstate = self.jitdriver_sd.warmstate` then
            // `JitCell.trace_next_iteration` on the outermost merge key.
            // Compiling `jitdriver_sd` is `active_jitdriver_sd.unwrap_or(0)`.
            // `trace_next_iteration` moves a counter and creates no cell
            // (warmstate.py `def trace_next_iteration_hash(hash)`), so
            // the hash is the whole identity it needs.
            if let Some((merge_key, _)) = merge_key.as_ref() {
                let compiling_jd = meta.active_jitdriver_sd.unwrap_or(0);
                meta.warm_state_for_driver(compiling_jd)
                    .trace_next_iteration(*merge_key);
            }
        } else {
            meta.retire_portal_trace_positions();
            // Re-read the merge point from walked TraceCtx. The argument
            // copy can predate `latch_abort_blackhole`
            // (`gctransform/shadowstack.py`).
            let pair = trace_ctx
                .current_merge_points_first_green_key_pair()
                .or_else(|| merge_key.clone());
            if let Some((mk, mk_typed)) = pair {
                // pyjitpl.py `prepare_trace_segmenting`:
                // `warmrunnerstate = self.jitdriver_sd.warmstate` then
                // `JitCell.trace_next_iteration` / `mark_force_finish_tracing` /
                // `dont_trace_here` on the compiling `active_jitdriver_sd`.
                let compiling_jd = meta.active_jitdriver_sd.unwrap_or(0);
                let pin = majit_metainterp::GreenRefPin::pin(&mk_typed);
                let mut live = pin.live_clone(&mk_typed);
                let mut warm_state = meta.warm_state_for_driver(compiling_jd);
                // pyjitpl.py `warmrunnerstate.JitCell.trace_next_iteration(
                // greenkey)`, again counter-only.
                warm_state.trace_next_iteration(mk);
                // pyjitpl.py `jd_sd.warmstate.mark_force_finish_tracing(greenkey)`
                // and `dont_trace_here(greenkey)` reach the cell through
                // `ensure_jit_cell_at_key` on this merge point's greens.
                pin.reload(&mut live);
                warm_state.mark_force_finish_tracing_for_key(&pin, &mut live);
                pin.reload(&mut live);
                warm_state.disable_noninlinable_function_for_key(&pin, &mut live);
            }
        }
        huge_fn
    });
    if huge_fn.is_none()
        && let Some(source_jct) = source_token.as_ref()
    {
        // pyjitpl.py:2857 `loop_token.retraced_count |= FORCE_BRIDGE_SEGMENTING`.
        let cur = source_jct.retraced_count.get();
        source_jct
            .retraced_count
            .set(cur | majit_backend::JitCellToken::FORCE_BRIDGE_SEGMENTING);
    }
    if majit_metainterp::majit_log_enabled() {
        eprintln!(
            "[jit][trace-too-long] merge_key={merge_key:?} huge_fn={huge_fn:?} \
             bridge_segmenting={}",
            source_token.is_some() && huge_fn.is_none()
        );
    }
}

/// pyjitpl.py `_opimpl_recursive_call`: the decoder consumes the whole
/// call (result byte included) and stores `frame.pc = code_cursor` before
/// `perform_call` → `newframe` + `setup_call`. FBW walks the body instead,
/// so the MetaInterp caller still has pc 0 (or a guard-rebuild coordinate)
/// until this publishes the post-call position.
///
/// `caller_resume_pc` is the walk's `op.next_pc`. It is a coordinate in
/// the caller only when `caller.jitcode` is the walk jitcode.
fn publish_caller_pc_past_inlined_call(
    caller: &mut majit_metainterp::MIFrame,
    walk_jitcode_index: Option<usize>,
    caller_resume_pc: usize,
) {
    let code_len = caller.jitcode.code.len();
    if caller.jitcode.try_index() == walk_jitcode_index
        && caller_resume_pc > 0
        && caller_resume_pc <= code_len
    {
        caller.pc = caller_resume_pc;
    }
}

/// pyjitpl.py `_opimpl_recursive_call` → `perform_call` for a callee the
/// FBW walker is about to inline.
///
/// Upstream fills `portal_trace_positions` from `newframe`, reached through
/// `_opimpl_recursive_call`'s greenkey-bearing `perform_call`. The walker
/// inlines a Python callee by walking its body directly, so that
/// `perform_call` never ran and `find_biggest_function` read an empty log.
/// This is the same `perform_call`; `newframe` appends
/// `(jitcode.jitdriver_sd, greenkey, self.history.get_trace_position())`
/// from `trace_ctx`, so the walker does not stamp or append anything of its own.
/// `setup_call` runs before any abort can observe the framestack
/// (`perform_call`: `newframe` then `setup_call`, nothing in between).
///
/// Returns the owning driver for any portal jitcode: `newframe` pushes the
/// frame and bumps `portal_call_depth` for every `jitdriver_sd`;
/// `is_main_jitcode` only gates the `portal_trace_positions` row inside
/// `newframe`.
/// A normal exit pairs with [`note_inline_subwalk_end`]. `TraceTooLong` does
/// not: `popframe` would record `LEAVE_PORTAL_FRAME` after
/// `SwitchToBlackhole`, and the next trace's `initialize_state_from_start`
/// clears the framestack.
pub(crate) fn note_inline_subwalk_start(
    green_key: majit_metainterp::PortalGreenKey,
    portal_index: Option<usize>,
    argboxes: &[(majit_metainterp::JitArgKind, OpRef, i64)],
    walk_jitcode_index: Option<usize>,
    caller_resume_pc: usize,
    trace_ctx: &mut TraceCtx,
    metainterp: Option<MetaInterpRef<'_, crate::state::PyreMeta>>,
) -> Option<usize> {
    let meta = metainterp?;
    // `None` is the Python portal (driver 0). A recursive call passes the
    // target driver's main jitcode so `newframe` does not stamp driver 0.
    let index = match portal_index {
        Some(index) => index,
        None => crate::jitcode_runtime::portal_jitcode()?.index(),
    };
    let canonical = crate::jitcode_runtime::get_jitcode_by_index(index)?;
    let jd_no = canonical.jitdriver_sd()?;
    let jitcode = crate::jitcode_runtime::get_runtime_jitcode_by_index(index)?;
    // pyjitpl.py `_opimpl_recursive_call`: `frame.pc = code_cursor` after
    // the decoder consumes the call, then `perform_call`. Callers below
    // the top already published it when pushing their callees
    // (`run_blackhole_interp_to_cancel_tracing`).
    if let Some(caller) = meta.framestack.borrow_mut().frames.last_mut() {
        publish_caller_pc_past_inlined_call(caller, walk_jitcode_index, caller_resume_pc);
    }
    // pyjitpl.py `perform_call`: `newframe` then `setup_call`. FBW walks
    // the body instead of raising `ChangeFrame`.
    let _ = meta.perform_call(Some(trace_ctx), jitcode, argboxes, Some(green_key));
    majit_metainterp::mc_diag_bump(58);
    Some(jd_no)
}

/// pyjitpl.py `popframe(leave_portal_frame=True)` — close the frame
/// [`note_inline_subwalk_start`] opened. `popframe` appends the closing
/// `(jitdriver_sd, None, get_trace_position())` row itself.
pub(crate) fn note_inline_subwalk_end(
    trace_ctx: &mut TraceCtx,
    metainterp: Option<MetaInterpRef<'_, crate::state::PyreMeta>>,
) {
    let Some(metainterp) = metainterp else {
        return;
    };
    majit_metainterp::mc_diag_bump(59);
    metainterp.popframe(Some(trace_ctx), true);
}

/// resume.py `rebuild_from_resumedata`: `f = metainterp.newframe(jitcode)`
/// with `greenkey=None` for each encoded section.
///
/// Per-CodeObject callee jitcodes have no `jitdriver_sd` (`codewriter.rs`:
/// an ordinary callee keeps `None`), so rebuild's `newframe` of those
/// bodies does not bump `portal_call_depth`. Open the portal jitcode until
/// the innermost inlined depth (`n_recipes`) is reached. No
/// `ENTER_PORTAL_FRAME` (greenkey is None). Pair a returning callee with
/// [`note_carrier_finishframe`].
pub(crate) fn note_resume_inline_frames_to_depth(
    target_depth: i32,
    trace_ctx: &mut TraceCtx,
    metainterp: Option<MetaInterpRef<'_, crate::state::PyreMeta>>,
) -> usize {
    let Some(meta) = metainterp else {
        return 0;
    };
    let Some(canonical) = crate::jitcode_runtime::portal_jitcode() else {
        return 0;
    };
    let index = canonical.index();
    if !meta.is_main_jitcode(&canonical) {
        return 0;
    }
    let Some(jitcode) = crate::jitcode_runtime::get_runtime_jitcode_by_index(index) else {
        return 0;
    };
    if meta.call_ids.borrow().is_empty() {
        // `begin_attempt` / a rebuild of no-sd bodies left a depth number
        // that did not come from a portal `newframe`. Restart from
        // `initialize_state_from_guard_failure`'s -1 so the first newframe
        // is the root (depth 0) and the next is the inlined callee.
        meta.portal_call_depth.set(-1);
    }
    let mut opened = 0usize;
    while meta.portal_call_depth.get() < target_depth {
        let before = meta.portal_call_depth.get();
        meta.newframe(Some(trace_ctx), jitcode.clone(), None);
        opened += 1;
        if meta.portal_call_depth.get() == before {
            break;
        }
    }
    opened
}

/// `finishframe` → `popframe` for a carrier callee that has returned.
/// `already_left` is true when `consume_reconstructed_loop_header` already
/// recorded `LEAVE_PORTAL_FRAME` after `do_recursive_call`; then this pops
/// without recording a second one (`leave_portal_frame=False`).
pub(crate) fn note_carrier_finishframe(
    already_left: bool,
    trace_ctx: &mut TraceCtx,
    metainterp: Option<MetaInterpRef<'_, crate::state::PyreMeta>>,
) {
    let Some(metainterp) = metainterp else {
        return;
    };
    majit_metainterp::mc_diag_bump(59);
    metainterp.popframe(Some(trace_ctx), !already_left);
}

/// Stage `reason` as the abort the walker is returning, so the single
/// `aborted_tracing` that follows counts it under that counter instead of the
/// `Generic` catch-all.
///
/// Naming the reason is pure accounting: the abort itself travels in the
/// `DispatchError` the caller returns and does not consult this slot. A
/// skeleton walk has no driver to stage onto, so it skips the note instead of
/// panicking in `callbacks::get`.
fn stage_walker_abort_reason(reason: i32) {
    let Some((driver, _)) = crate::driver::try_driver_pair() else {
        return;
    };
    driver.stage_abort_reason(reason);
}

/// Name `Counters.ABORT_FORCE_QUASIIMMUT` as the reason for the abort the
/// walker is returning (`pyjitpl.py`), so the single `aborted_tracing`
/// that follows counts it under `profiler.abort_force_quasiimmut` instead of
/// the `Generic` catch-all.
pub(crate) fn note_force_quasi_immut_abort() {
    stage_walker_abort_reason(majit_metainterp::counters::ABORT_FORCE_QUASIIMMUT);
}

/// Name `Counters.ABORT_ESCAPE` as the reason for the abort the walker returns
/// when `tracing_after_residual_call` reports the virtualizable was forced
/// (`pyjitpl.py:3389-3390` raises `SwitchToBlackhole(Counters.ABORT_ESCAPE)`
/// there).  Without this the reason ladder falls through to
/// `AbortReason::Generic`, whose `as_int()` is `ABORT_BRIDGE` — so the escape
/// lands in the bucket `jitprof.rs ABORT_COUNTER_KINDS` labels
/// `bridge_or_generic`, and the tally reads as bridge activity that never
/// happened.
///
/// `raising_exception` does not travel this channel: pyre computes it from the
/// residual's own `exec_result` (`residual_call.rs`), where the escape's `Err`
/// arm already sets it, so upstream's hardcoded `True` needs no counterpart
/// here.
pub(crate) fn note_vable_escape_abort() {
    stage_walker_abort_reason(majit_metainterp::counters::ABORT_ESCAPE);
}

pub(crate) fn wrapfloat(ctx: &mut TraceCtx, value: OpRef) -> OpRef {
    emit_box_float_inline(ctx, value, w_float_size_descr(), float_floatval_descr())
}

// RPython parity note: pyjitpl.py (tracer) records GETFIELD_GC ops WITHOUT
// any constant folding. Folding happens exclusively in the optimizer's
// `optimize_GETFIELD_GC_I` (heap.py), which delegates to
// `optimizer.constant_fold(op)` → `_execute_arglist` → `do_getfield_gc_*`.
// pyre's `OptContext::constant_fold` in optimizeopt/mod.rs is the exact
// port of that path — it handles Int/Float/Ref via `execute_nonspec_const`
// dispatched on `field_type()` and `field_size()`.
//
// The previous tracer-level `try_trace_const_pure_int_field` helper was a
// pyre-specific pre-optimization that duplicated (and mistyped) the
// optimizer logic. It has been removed for structural parity with RPython.

/// pyjitpl.py `opimpl_arraylen_gc`. Emits the actual
/// `ArraylenGc` op against the GcArray header (rlist.py:251
/// `len(l.items)` reads the array's length-prefix). Caller is the
/// items_block Ref (output of `opimpl_getfield_gc_r` on
/// `tuple_wrappeditems_descr` / `list_items_descr`); `descr` is the
/// matching array descr (e.g. `pyobject_gcarray_descr`).
///
/// Distinct from `trace_arraylen_gc` above — that helper reads
/// pyre-specific length FIELDS off the host wrapper struct via
/// getfield (TODO: bring to parity) and is reserved for callers
/// that still go through that path (`str_len`, `dict_len`,
/// `list_length`, typed list `int_items.len`).
pub(crate) fn opimpl_arraylen_gc(ctx: &mut TraceCtx, array: OpRef, descr: DescrRef) -> OpRef {
    if let Some(cached) = ctx.heapcache_arraylen(array) {
        // pyjitpl.py opimpl_getinteriorfield_gc_i `_opimpl_arraylen_gc` cache hit:
        //     if length is not None:
        //         self.metainterp.staticdata.profiler.count_ops(rop.ARRAYLEN_GC, Counters.HEAPCACHED_OPS)
        //         return lengthbox
        ctx.profiler().count_ops(
            OpCode::ArraylenGc,
            majit_metainterp::counters::HEAPCACHED_OPS,
        );
        return cached;
    }
    // The cache miss routes through `execute_and_record`, which counts
    // the base OPS bucket at entry — before the `_all_constants` fold
    // check — so the fold and record paths below both count OPS.
    ctx.profiler()
        .count_ops(OpCode::ArraylenGc, majit_metainterp::counters::OPS);
    // ARRAYLEN_GC is ALWAYS_PURE, so `execute_and_record` folds a `Const`
    // array operand to the loaded length without recording
    // (`_all_constants` — a GcArray block's length is fixed at
    // allocation).  The folded box still feeds `arraylen_now_known`,
    // matching `opimpl_arraylen_gc`'s unconditional cache write.
    //
    if array.is_constant() {
        if let Some(majit_ir::Value::Ref(struct_ref)) = ctx.box_value(array) {
            let struct_ptr = struct_ref.0 as i64;
            if struct_ptr != 0 && struct_ptr != usize::MAX as i64 {
                if let Some(majit_ir::Value::Int(len)) =
                    ctx.arraylen_sanity_load(struct_ptr, &descr)
                {
                    let folded = ctx.const_int(len);
                    ctx.heap_cache_mut().arraylen_now_known(array, folded);
                    return folded;
                }
            }
        }
    }
    // `_record_helper` adds RECORDED_OPS exactly when the op is recorded.
    ctx.profiler()
        .count_ops(OpCode::ArraylenGc, majit_metainterp::counters::RECORDED_OPS);
    let result = ctx.record_op_with_descr(OpCode::ArraylenGc, &[array], descr.clone());
    // Box(value) parity: executor.py:188 do_arraylen_gc returns
    // BoxInt(cpu.bh_arraylen_gc(array, arraydescr)). Stamp the result
    // OpRef with the live length so downstream box_value(result) sees
    // the same value (matches RPython BoxInt(length) carrier).
    if let Some(majit_ir::Value::Ref(struct_ref)) = ctx.box_value(array) {
        let struct_ptr = struct_ref.0 as i64;
        if struct_ptr != usize::MAX as i64 && struct_ptr != 0 {
            if let Some(live) = ctx.arraylen_sanity_load(struct_ptr, &descr) {
                ctx.set_opref_concrete(result, live);
            }
        }
    }
    ctx.heap_cache_mut().arraylen_now_known(array, result);
    result
}

pub(crate) fn opimpl_getfield_gc_i(ctx: &mut TraceCtx, obj: OpRef, descr: DescrRef) -> OpRef {
    // `_opimpl_getfield_gc_any_pureornot`: a `ConstPtr` receiver through an
    // always-pure descr bypasses the heapcache completely — execute the
    // load now and substitute the value as a `Const`, recording no op (the
    // jitcode-dispatch twin `getfield_gc_via_heapcache` carries the same
    // fast path).  For a non-pure descr the tracer only records; folding a
    // constant object's mutable field read is the optimizer's job
    // (heap.py:optimize_GETFIELD_GC_I → optimizer.constant_fold, ported in
    // OptContext::execute_nonspec_const).
    if obj.is_constant() && descr.is_always_pure() {
        if let Some(majit_ir::Value::Ref(struct_ref)) = ctx.box_value(obj) {
            let struct_ptr = struct_ref.0 as i64;
            if struct_ptr != 0 && struct_ptr != usize::MAX as i64 {
                if let Some(majit_ir::Value::Int(n)) =
                    ctx.field_sanity_load(struct_ptr, &descr, majit_ir::Type::Int)
                {
                    return ctx.const_int(n);
                }
            }
        }
    }
    // heapcache.py: check if this field was already read/written in this trace
    let field_index = descr.index();
    let field_name = descr_field_name(&descr);
    if let Some(cached) = ctx.heapcache_getfield_cached(obj, field_index) {
        // pyjitpl.py:934-945 cache-hit sanity check (int arm). The
        // line-by-line port runs `executor.execute(cpu, mi, opnum,
        // fielddescr, box)` and asserts `resvalue ==
        // upd.currfieldbox.getint()`.  The cached Box's intrinsic
        // value is fetched via `box_value(cached)` — covering const
        // pool, standard-virtualizable shadow, and the frontend
        // object's `value` field (RPython `currfieldbox.getint()`
        // dispatch parity).
        let expected_int = match ctx.box_value(cached) {
            Some(majit_ir::Value::Int(n)) => Some(n),
            _ => None,
        };
        if let Some(cached_int) = expected_int {
            if let Some(struct_ptr) = concrete_gc_ptr(ctx, obj) {
                if let Some(majit_ir::Value::Int(loaded)) =
                    ctx.field_sanity_load(struct_ptr, &descr, majit_ir::Type::Int)
                {
                    if loaded != cached_int && crate::probe_subscr_enabled() {
                        eprintln!(
                            "[MAJIT_PROBE_SUBSCR] sanity-int-mismatch obj={:?} field_index={} struct_ptr={:#x} descr_pure={} cached={} loaded={}",
                            obj,
                            field_index,
                            struct_ptr,
                            descr.is_always_pure(),
                            cached_int,
                            loaded
                        );
                    }
                    assert_eq!(
                        loaded, cached_int,
                        "_opimpl_getfield_gc_any_pureornot sanity \
                             check (int): loaded {loaded} != cached \
                             {cached_int} (field_index={field_index}, \
                             field={field_name}, struct_ptr={struct_ptr:#x})"
                    );
                }
            }
        }
        // pyjitpl.py:946 cache-hit accounting:
        //   self.metainterp.staticdata.profiler.count_ops(rop.GETFIELD_GC_I, Counters.HEAPCACHED_OPS)
        //   return upd.currfieldbox
        ctx.profiler().count_ops(
            OpCode::GetfieldGcI,
            majit_metainterp::counters::HEAPCACHED_OPS,
        );
        return cached;
    }
    // pyjitpl.py opimpl_record_quasiimmut_field: quasi-immutable field handling.
    // Record the field as quasi-immut known so subsequent reads skip
    // the QUASIIMMUT_FIELD op. Emit GUARD_NOT_INVALIDATED if needed.
    // NOTE: GuardNotInvalidated is NOT emitted here — it requires
    // PyreSym.generate_guard for proper snapshot/fail_args (pyjitpl.py
    // generate_guard parity). Instead, set a flag on ctx so the caller
    // (PyreSym with_ctx block) can emit it with full resume data.
    maybe_record_quasiimmut_on_getfield(ctx, obj, &descr);
    // `opimpl_getfield_gc_i` records the plain GETFIELD_GC_I opnum
    // regardless of `descr.is_always_pure()`; purity is re-derived from
    // the descr by OptHeap (const fold + invalidation-exempt field
    // cache). There is no pure getfield opnum.
    ctx.profiler()
        .count_ops(OpCode::GetfieldGcI, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::GetfieldGcI,
        majit_metainterp::counters::RECORDED_OPS,
    );
    let result = ctx.record_op_with_descr(OpCode::GetfieldGcI, &[obj], descr.clone());
    // pyjitpl.py `resbox = execute_with_descr(...); upd.getfield_now_known(resbox)`.
    // `resbox` carries the loaded value; pair the recorded opref with
    // the live int from `field_sanity_load` so subsequent
    // `box_value(result)` mirrors RPython's executor-returned Box.
    let live_value = concrete_gc_ptr(ctx, obj)
        .and_then(|struct_ptr| ctx.field_sanity_load(struct_ptr, &descr, majit_ir::Type::Int));
    if let Some(live_value) = live_value {
        ctx.set_opref_concrete(result, live_value);
    }
    ctx.heapcache_getfield_now_known(obj, field_index, result);
    result
}

/// pyjitpl.py `opimpl_getfield_gc_r`. Same shape as `_i`
/// modulo the rop variant: the `ConstPtr` + always-pure bypass folds to
/// a `Const` without recording, and for non-pure descrs folding lives in
/// the optimizer (`optimize_GETFIELD_GC_R = optimize_GETFIELD_GC_I` per
/// RPython's alias).
pub(crate) fn opimpl_getfield_gc_r(ctx: &mut TraceCtx, obj: OpRef, descr: DescrRef) -> OpRef {
    if obj.is_constant() && descr.is_always_pure() {
        if let Some(majit_ir::Value::Ref(struct_ref)) = ctx.box_value(obj) {
            let struct_ptr = struct_ref.0 as i64;
            if struct_ptr != 0 && struct_ptr != usize::MAX as i64 {
                if let Some(majit_ir::Value::Ref(loaded)) =
                    ctx.field_sanity_load(struct_ptr, &descr, majit_ir::Type::Ref)
                {
                    // `history.py` `ConstPtr.value` is a GCREF local.
                    // `const_ref` intern's and a later Trace-pool append
                    // can minor-collect before the returned box is stored.
                    let pin = (loaded.0 != 0 && majit_gc::gc_owns_object(loaded.0))
                        .then(|| majit_gc::shadow_stack::OwnerRootGuard::new(loaded));
                    let loaded = pin.as_ref().map(|p| p.get()).unwrap_or(loaded);
                    return ctx.const_ref(loaded.0 as i64);
                }
            }
        }
    }
    let field_index = descr.index();
    let field_name = descr_field_name(&descr);
    if let Some(cached) = ctx.heapcache_getfield_cached(obj, field_index) {
        // `_opimpl_getfield_gc_any_pureornot` cache-hit sanity check (ref arm).
        // `box_value(cached)` resolves the upstream
        // `currfieldbox.getref_base()` payload through the full chain
        // (const pool, standard-virtualizable shadow, the frontend
        // object's `value` field).
        let expected_ref = match ctx.box_value(cached) {
            Some(majit_ir::Value::Ref(r)) => Some(r),
            _ => None,
        };
        if let Some(cached_ref) = expected_ref {
            if cached_ref != majit_ir::GcRef::NO_CONCRETE {
                if let Some(struct_ptr) = concrete_gc_ptr(ctx, obj) {
                    let struct_ptr =
                        majit_gc::gc_current_object_address(struct_ptr as usize) as i64;
                    if let Some(majit_ir::Value::Ref(loaded)) =
                        ctx.field_sanity_load(struct_ptr, &descr, majit_ir::Type::Ref)
                    {
                        // `getref_base()` is a GC pointer; a nursery
                        // collection forwards it. The heapcache word is
                        // a raw copy and is not rewritten, so compare
                        // after `gc_current_object_address`.
                        let loaded_now =
                            majit_ir::GcRef(majit_gc::gc_current_object_address(loaded.0));
                        let cached_now =
                            majit_ir::GcRef(majit_gc::gc_current_object_address(cached_ref.0));
                        assert_eq!(
                            loaded_now, cached_now,
                            "_opimpl_getfield_gc_any_pureornot sanity \
                             check (ref): loaded {:#x} != cached {:#x} \
                             (field_index={field_index}, field={field_name}, struct_ptr=\
                             {struct_ptr:#x})",
                            loaded_now.0, cached_now.0,
                        );
                    }
                }
            }
        }
        // `_opimpl_getfield_gc_any_pureornot` hardcodes `GETFIELD_GC_I` regardless
        // of the rop variant (`_i` / `_r` / `_f`); pyre matches.
        ctx.profiler().count_ops(
            OpCode::GetfieldGcI,
            majit_metainterp::counters::HEAPCACHED_OPS,
        );
        return cached;
    }
    maybe_record_quasiimmut_on_getfield(ctx, obj, &descr);
    // `opimpl_getfield_gc_r` records the plain GETFIELD_GC_R opnum
    // regardless of `descr.is_always_pure()`; purity is re-derived from
    // the descr by OptHeap. There is no pure getfield opnum.
    ctx.profiler()
        .count_ops(OpCode::GetfieldGcR, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::GetfieldGcR,
        majit_metainterp::counters::RECORDED_OPS,
    );
    let result = ctx.record_op_with_descr(OpCode::GetfieldGcR, &[obj], descr.clone());
    // pyjitpl.py `resbox = execute_with_descr(...); upd.getfield_now_known(resbox)`.
    // Pair the recorded opref with the live ref so subsequent
    // `box_value(result)` mirrors RPython's executor-returned Box.
    let live_value = concrete_gc_ptr(ctx, obj)
        .and_then(|struct_ptr| ctx.field_sanity_load(struct_ptr, &descr, majit_ir::Type::Ref));
    if let Some(live_value) = live_value {
        let pin = match live_value {
            majit_ir::Value::Ref(r) if r.0 != 0 && majit_gc::gc_owns_object(r.0) => {
                Some(majit_gc::shadow_stack::OwnerRootGuard::new(r))
            }
            _ => None,
        };
        let live_value = match &pin {
            Some(p) => majit_ir::Value::Ref(p.get()),
            None => live_value,
        };
        ctx.set_opref_concrete(result, live_value);
    }
    ctx.heapcache_getfield_now_known(obj, field_index, result);
    result
}

/// `pyjitpl.py` `MIFrame.execute_with_descr(rop.GETFIELD_GC_{R,I}, descr, box)`.
///
/// Records and executes the load without consulting or populating the
/// heapcache. `opimpl_getfield_gc_r` / `_opimpl_getfield_gc_any_pureornot`
/// both read and write the cache; `opimpl_jit_force_quasi_immutable`
/// must not, because a null cached here can be served stale after
/// `record_quasiimmut_field` installs a watcher.
///
/// `tp` selects the recorded opnum: `Type::Ref` → `GETFIELD_GC_R`,
/// `Type::Int` → `GETFIELD_GC_I`. The float arm of
/// `opimpl_jit_force_quasi_immutable` also records `GETFIELD_GC_R`.
pub(crate) fn execute_getfield_gc_uncached(
    ctx: &mut TraceCtx,
    obj: OpRef,
    descr: DescrRef,
    tp: Type,
) -> OpRef {
    let opcode = match tp {
        Type::Int => OpCode::GetfieldGcI,
        Type::Ref => OpCode::GetfieldGcR,
        Type::Float | Type::Void => {
            panic!("execute_getfield_gc_uncached: expected Type::Int or Type::Ref, got {tp:?}")
        }
    };
    ctx.profiler()
        .count_ops(opcode, majit_metainterp::counters::OPS);
    ctx.profiler()
        .count_ops(opcode, majit_metainterp::counters::RECORDED_OPS);
    let mutatebox = ctx.record_op_with_descr(opcode, &[obj], descr.clone());
    let live_value = concrete_gc_ptr(ctx, obj)
        .and_then(|struct_ptr| ctx.field_sanity_load(struct_ptr, &descr, tp));
    if let Some(live_value) = live_value {
        ctx.set_opref_concrete(mutatebox, live_value);
    }
    mutatebox
}

/// `pyjitpl.py` `MIFrame.execute_with_descr(rop.GETFIELD_RAW_{R,I}, descr, box)`
/// for a raw owner of `jit_force_quasi_immutable`.
///
/// Same heapcache-free record-and-execute as
/// [`execute_getfield_gc_uncached`]; the load goes through
/// `raw_field_sanity_load` (`executor.py do_getfield_raw_*`), which is
/// the executor the walker uses for `getfield_raw_*`.
pub(crate) fn execute_getfield_raw_uncached(
    ctx: &mut TraceCtx,
    obj: OpRef,
    descr: DescrRef,
    tp: Type,
) -> OpRef {
    let opcode = match tp {
        Type::Int => OpCode::GetfieldRawI,
        Type::Ref => OpCode::GetfieldRawR,
        Type::Float | Type::Void => {
            panic!("execute_getfield_raw_uncached: expected Type::Int or Type::Ref, got {tp:?}")
        }
    };
    ctx.profiler()
        .count_ops(opcode, majit_metainterp::counters::OPS);
    ctx.profiler()
        .count_ops(opcode, majit_metainterp::counters::RECORDED_OPS);
    let mutatebox = ctx.record_op_with_descr(opcode, &[obj], descr.clone());
    let live_value = concrete_raw_ptr(ctx, obj)
        .and_then(|struct_ptr| ctx.raw_field_sanity_load(struct_ptr, &descr, tp));
    if let Some(live_value) = live_value {
        ctx.set_opref_concrete(mutatebox, live_value);
    }
    mutatebox
}

fn descr_field_name(descr: &DescrRef) -> &str {
    descr
        .as_field_descr()
        .map(|field| field.field_name())
        .filter(|name| !name.is_empty())
        .unwrap_or("<unnamed>")
}

fn live_struct_ptr(value: majit_ir::Value) -> Option<i64> {
    match value {
        majit_ir::Value::Ref(struct_ref) => {
            if struct_ref == majit_ir::GcRef::NO_CONCRETE
                || struct_ref.as_usize() == 0
                || struct_ref.as_usize() == usize::MAX
            {
                return None;
            }
            Some(struct_ref.0 as i64)
        }
        // Headerless /idd: the assembler banks a raw address as Int
        // (`lookup_reg_with_kind_var`). `quasiimmut.py
        // get_current_qmut_instance` adds the mutate offset to that
        // address; it is not a GCREF (`history.py ConstInt`).
        majit_ir::Value::Int(ptr) if ptr != 0 => Some(ptr),
        _ => None,
    }
}

fn concrete_gc_ptr(ctx: &TraceCtx, obj: OpRef) -> Option<i64> {
    // `pyjitpl.py opimpl_record_quasiimmut_field` reads `box.getref_base()`.
    // Constants and stamped FrontendOps carry that word on the box
    // (`TraceCtx::box_value`). A walker pin that records `GetfieldGcR`
    // without `execute_with_descr` leaves `_resref` empty; recover the
    // live field the executor would have written
    // (`TraceCtx::recover_ref_value`).
    if let Some(value) = ctx.box_value(obj) {
        return live_struct_ptr(value);
    }
    ctx.recover_ref_value(obj, 8).and_then(live_struct_ptr)
}

fn concrete_raw_ptr(ctx: &TraceCtx, obj: OpRef) -> Option<i64> {
    match ctx.box_value(obj) {
        Some(majit_ir::Value::Int(ptr)) if ptr != 0 => Some(ptr),
        _ => None,
    }
}

// Note: pyre does not currently route GetfieldGcF through
// state.rs. Float field unboxing goes via the codewriter-generated
// `getfield_gc_f_pureornot` (majit-translate/src/codegen.rs),
// which — matching RPython's pyjitpl.py opimpl_getfield_gc_f — records
// the GC op without folding. The optimizer's `optimize_GETFIELD_GC_F`
// (= `optimize_GETFIELD_GC_I` via RPython's alias) handles folding.

/// Unbox int with proper GuardClass resume data via the frame impl's
/// `generate_guard`. Generic over `WalkerFrameOps` so both `MIFrame` and
/// `WalkContext` can invoke the same lowering.
#[cfg(test)]
pub(crate) fn trace_unbox_int_with_resume<F: crate::walker_frame_ops::WalkerFrameOps>(
    frame: &mut F,
    obj: OpRef,
    int_type_addr: i64,
) -> OpRef {
    trace_unbox_int_with_resume_descr(frame, obj, int_type_addr, crate::descr::int_intval_descr())
}

/// `(guard_class type addr, intval descr)` for unboxing a concrete int- or
/// bool-valued operand. `W_BoolObject` is a `W_IntObject` subclass sharing
/// the `intval` field, so a bool unboxes through the same `getfield` but
/// guards its own `&BOOL_TYPE` vtable and keys the heapcache by the bool
/// field descr.
pub(crate) fn int_or_bool_unbox_type_descr(
    concrete: pyre_object::PyObjectRef,
) -> (i64, majit_ir::DescrRef) {
    if pyre_object::tagged_int::CAN_BE_TAGGED
        && !concrete.is_null()
        && pyre_object::tagged_int::is_tagged_int(concrete)
    {
        return (
            &pyre_object::pyobject::INT_TYPE as *const _ as i64,
            crate::descr::int_intval_descr(),
        );
    }
    if !concrete.is_null() && unsafe { pyre_object::is_bool(concrete) } {
        (
            &pyre_object::pyobject::BOOL_TYPE as *const _ as i64,
            crate::descr::bool_intval_descr(),
        )
    } else {
        (
            &pyre_object::pyobject::INT_TYPE as *const _ as i64,
            crate::descr::int_intval_descr(),
        )
    }
}

#[cfg(test)]
pub(crate) fn trace_unbox_int_with_resume_descr<F: crate::walker_frame_ops::WalkerFrameOps>(
    frame: &mut F,
    obj: OpRef,
    type_addr: i64,
    intval_descr: majit_ir::DescrRef,
) -> OpRef {
    if pyre_object::tagged_int::CAN_BE_TAGGED {
        if let Some(majit_ir::Value::Ref(r)) = frame.ctx().concrete_of_opref(obj) {
            if r != majit_ir::GcRef::NO_CONCRETE {
                let o = r.as_usize() as pyre_object::PyObjectRef;
                if !o.is_null() {
                    let tagged = pyre_object::tagged_int::is_tagged_int(o);
                    // rtagged.py ll_unboxed_getclass tag discrimination:
                    // IntAnd(CastPtrToInt(obj), 1), guarded GUARD_TRUE (tagged
                    // leg) / GUARD_FALSE (boxed leg). Both the lowbit test and
                    // its guard derive purely from `obj`; when `obj` is a Const
                    // the metainterp folds the arithmetic to a ConstInt and the
                    // guard is elided (pyjitpl.py generate_guard "if
                    // isinstance(box, Const): return"). Emit the runtime tag
                    // discrimination only for a non-constant operand — a
                    // constant tag is statically known.
                    if !obj.is_constant() {
                        let lowbit =
                            crate::helpers::emit_tag_lowbit_test(frame.ctx_mut(), obj, tagged);
                        let guard = if tagged {
                            OpCode::GuardTrue
                        } else {
                            OpCode::GuardFalse
                        };
                        frame.generate_guard(guard, &[lowbit]);
                    }
                    if tagged {
                        // rtagged.py ll_unboxed_to_int: arithmetic
                        // IntRshift(CastPtrToInt(obj), 1), no guard.
                        return crate::helpers::emit_untag_int(
                            frame.ctx_mut(),
                            obj,
                            pyre_object::tagged_int::untag_int(o),
                        );
                    }
                }
            }
        }
    }
    // pyjitpl.py GUARD_CLASS(box, cls): guard takes object box directly,
    // backend loads typeptr at offset 0.
    if !frame.ctx().heap_cache().is_class_known(obj) {
        let type_const = frame.ctx_mut().const_int(type_addr);
        frame.generate_guard(OpCode::GuardClass, &[obj, type_const]);
        frame.ctx_mut().heap_cache_mut().class_now_known(obj);
    }
    crate::trace_unbox_int(frame.ctx_mut(), obj, type_addr, intval_descr)
}

/// virtualizable.py `read_boxes`: `lst = getattr(virtualizable, fieldname)`
/// for `locals_cells_stack_w[*]`. That getattr is `opimpl_getfield_gc_r`
/// (`GETFIELD_GC_R`); `compile.py` emits the same `GETFIELD_GC_R` in the
/// array-field preamble. The result is a GCREF, so a minor collection
/// forwards it (`rewrite.py` GETFIELD_GC_R, `_trace_drag_out`).
pub(crate) fn frame_locals_cells_stack_array(ctx: &mut TraceCtx, frame: OpRef) -> OpRef {
    opimpl_getfield_gc_r(ctx, frame, frame_locals_cells_stack_descr())
}

/// Read from frame's `locals_cells_stack_w` array. Caller passes the
/// `*mut FixedObjectArray` block-base pointer (output of
/// `frame_locals_cells_stack_array`); [`pyobject_gcarray_descr`] sets
/// `base_size` to the block's items offset so the descriptor skips the
/// length prefix and `GETARRAYITEM_GC_R(array, i)` lands on `items[i]`.
///
/// Uses GcR (Ref-typed) to match RPython's GETARRAYITEM_GC_R, ensuring
/// the optimizer knows these are boxed pointers.
pub(crate) fn trace_array_getitem_value(ctx: &mut TraceCtx, array: OpRef, index: OpRef) -> OpRef {
    let descr = pyobject_gcarray_descr();
    let descr_idx = descr.index();
    if let Some(cached) = ctx.heapcache_getarrayitem(array, index, descr_idx) {
        // pyjitpl.py `_do_getarrayitem_gc_any` cache hit.
        ctx.profiler().count_ops(
            OpCode::GetarrayitemGcR,
            majit_metainterp::counters::HEAPCACHED_OPS,
        );
        return cached;
    }
    ctx.profiler()
        .count_ops(OpCode::GetarrayitemGcR, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::GetarrayitemGcR,
        majit_metainterp::counters::RECORDED_OPS,
    );
    let result = ctx.record_op_with_descr(OpCode::GetarrayitemGcR, &[array, index], descr.clone());
    if let Some(live_value) = array_load_for_cache(ctx, array, index, &descr, majit_ir::Type::Ref) {
        ctx.set_opref_concrete(result, live_value);
    }
    ctx.heapcache_getarrayitem_now_known(array, index, descr_idx, result);
    result
}

/// Helper: project (array, index) operands and dispatch
/// `array_sanity_load` to recover the executor-returned payload for
/// the fresh GetarrayitemGc<I|R|F> result.  Mirrors
/// `rpython/jit/metainterp/executor.py do_getarrayitem_gc_i` `do_getarrayitem_gc_*`
/// which reads `arraybox.getref_base()` / `indexbox.getint()` from
/// the Box directly — pyre's `box_value` exposes the same chain (Const
/// pool / standard-virtualizable shadow / `opref_concrete` stamp) so
/// any operand whose Box.value is known unblocks the sanity load
/// (not gated on the Const-only fast path).
fn array_load_for_cache(
    ctx: &majit_metainterp::TraceCtx,
    array: OpRef,
    index: OpRef,
    descr: &DescrRef,
    kind: majit_ir::Type,
) -> Option<majit_ir::Value> {
    let Some(majit_ir::Value::Ref(array_ref)) = ctx.box_value(array) else {
        return None;
    };
    let array_ptr = array_ref.0 as i64;
    if array_ref == majit_ir::GcRef::NO_CONCRETE || array_ptr == usize::MAX as i64 || array_ptr == 0
    {
        return None;
    }
    let Some(majit_ir::Value::Int(index_value)) = ctx.box_value(index) else {
        return None;
    };
    ctx.array_sanity_load(array_ptr, index_value, descr, kind)
}

/// `pyjitpl.py` `arraybox = opimpl_getfield_gc_r(listbox, itemsdescr)`
/// followed by `getarrayitem_gc(arraybox, idx, arraydescr)`.
///
/// Caller passes the `items_block` Ref (output of
/// `opimpl_getfield_gc_r` against the `items` /  `wrappeditems` field)
/// directly. The `pyobject_gcarray_descr` here is
/// `Ptr(GcArray(OBJECTPTR))` with `base_size = ITEMS_BLOCK_ITEMS_OFFSET`
/// (= length-prefix size), `item_size = sizeof(Ptr)` (word-sized: 4 on
/// wasm32, 8 on 64-bit), `item_type = Ref`, matching
/// `rpython/rtyper/lltypesystem/rlist.py:84` `GcArray(OBJECTPTR)`.
///
/// Replaces the prior two-step `IntAdd(items_block, OFFSET) +
/// raw-array op` deviation with the upstream single-op shape.
pub(crate) fn trace_items_block_getitem_value(
    ctx: &mut TraceCtx,
    block: OpRef,
    index: OpRef,
) -> OpRef {
    let descr = pyobject_gcarray_descr();
    let descr_idx = descr.index();
    if let Some(cached) = ctx.heapcache_getarrayitem(block, index, descr_idx) {
        return cached;
    }
    ctx.profiler()
        .count_ops(OpCode::GetarrayitemGcR, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::GetarrayitemGcR,
        majit_metainterp::counters::RECORDED_OPS,
    );
    let result = ctx.record_op_with_descr(OpCode::GetarrayitemGcR, &[block, index], descr.clone());
    if let Some(live_value) = array_load_for_cache(ctx, block, index, &descr, majit_ir::Type::Ref) {
        ctx.set_opref_concrete(result, live_value);
    }
    ctx.heapcache_getarrayitem_now_known(block, index, descr_idx, result);
    result
}

/// Pure variant of [`trace_items_block_getitem_value`] — emits
/// `getarrayitem_gc_pure_r(block, index)` against the SAME
/// `pyobject_gcarray_descr` (`Ptr(GcArray(OBJECTPTR))`) for an
/// IMMUTABLE backing array (`W_TupleObject.wrappeditems`,
/// `tupleobject.py` `_immutable_fields_ = ['wrappeditems[*]']`).
///
/// Purity is carried ONLY by selecting `GetarrayitemGcPureR`; the descr
/// is the unchanged shared singleton (the items/gcarray descr must NOT
/// be marked pure — that would make every container of this strategy
/// non-invalidatable). `OptPure` CSEs / const-folds the pure op and
/// never invalidates it on an intervening write, which is sound here
/// because the tuple body is immutable.
///
/// Recording the pure op directly is the walker-native analogue of the
/// codewriter, which reaches `getarrayitem_gc_*_pure` through the
/// oopspec lowering of an immutable/foldable read (`jtransform.py:1891`);
/// the opcode-level effect is identical.
pub(crate) fn trace_items_block_getitem_value_pure(
    ctx: &mut TraceCtx,
    block: OpRef,
    index: OpRef,
) -> OpRef {
    let descr = pyobject_gcarray_descr();
    // Pure jitcode spellings alias the plain opimpl for profiling.
    ctx.profiler()
        .count_ops(OpCode::GetarrayitemGcR, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::GetarrayitemGcR,
        majit_metainterp::counters::RECORDED_OPS,
    );
    let result =
        ctx.record_op_with_descr(OpCode::GetarrayitemGcPureR, &[block, index], descr.clone());
    if let Some(live_value) = array_load_for_cache(ctx, block, index, &descr, majit_ir::Type::Ref) {
        ctx.set_opref_concrete(result, live_value);
    }
    result
}

/// Companion of [`trace_items_block_getitem_value`] — emits
/// `setarrayitem_gc(block, index, value)` against `pyobject_gcarray_descr`.
pub(crate) fn trace_items_block_setitem_value(
    ctx: &mut TraceCtx,
    block: OpRef,
    index: OpRef,
    value: OpRef,
) {
    let descr = pyobject_gcarray_descr();
    let descr_idx = descr.index();
    ctx.profiler()
        .count_ops(OpCode::SetarrayitemGc, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::SetarrayitemGc,
        majit_metainterp::counters::RECORDED_OPS,
    );
    ctx.record_op_with_descr(OpCode::SetarrayitemGc, &[block, index, value], descr);
    // pyjitpl.py:980 `upd.setarrayitem(valuebox)` — cache stores the
    // Box identity (`value` OpRef); cache-hit readers resolve the
    // intrinsic value via `box_value(cached)` at hit time.
    ctx.heapcache_setarrayitem(block, index, descr_idx, value);
}

/// `mapdict.py _mapdict_read_storage` — the mapdict-storage twin of
/// [`trace_items_block_getitem_value`], against
/// [`mapdict_storage_gcarray_descr`].  Only ever issued for a slot the guarded
/// map proves is boxed.
pub(crate) fn trace_mapdict_storage_getitem(
    ctx: &mut TraceCtx,
    block: OpRef,
    index: OpRef,
) -> OpRef {
    let descr = mapdict_storage_gcarray_descr();
    let descr_idx = descr.index();
    if let Some(cached) = ctx.heapcache_getarrayitem(block, index, descr_idx) {
        return cached;
    }
    ctx.profiler()
        .count_ops(OpCode::GetarrayitemGcR, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::GetarrayitemGcR,
        majit_metainterp::counters::RECORDED_OPS,
    );
    let result = ctx.record_op_with_descr(OpCode::GetarrayitemGcR, &[block, index], descr.clone());
    if let Some(live_value) = array_load_for_cache(ctx, block, index, &descr, majit_ir::Type::Ref) {
        ctx.set_opref_concrete(result, live_value);
    }
    ctx.heapcache_getarrayitem_now_known(block, index, descr_idx, result);
    result
}

/// `mapdict.py _mapdict_write_storage` — companion of
/// [`trace_mapdict_storage_getitem`].
pub(crate) fn trace_mapdict_storage_setitem(
    ctx: &mut TraceCtx,
    block: OpRef,
    index: OpRef,
    value: OpRef,
) {
    let descr = mapdict_storage_gcarray_descr();
    let descr_idx = descr.index();
    ctx.profiler()
        .count_ops(OpCode::SetarrayitemGc, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::SetarrayitemGc,
        majit_metainterp::counters::RECORDED_OPS,
    );
    ctx.record_op_with_descr(OpCode::SetarrayitemGc, &[block, index, value], descr);
    ctx.heapcache_setarrayitem(block, index, descr_idx, value);
}

/// `GetarrayitemGcI(block, index)` against `int_gcarray_descr` — the
/// `IntegerListStrategy` GC-array read. Mirrors
/// [`trace_items_block_getitem_value`] (the Object-strategy GcArray(OBJECTPTR)
/// read) but with an `Int` item type, so the read routes through the heap cache.
pub(crate) fn trace_int_block_getitem_value(
    ctx: &mut TraceCtx,
    block: OpRef,
    index: OpRef,
) -> OpRef {
    let descr = int_gcarray_descr();
    let descr_idx = descr.index();
    if let Some(cached) = ctx.heapcache_getarrayitem(block, index, descr_idx) {
        return cached;
    }
    ctx.profiler()
        .count_ops(OpCode::GetarrayitemGcI, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::GetarrayitemGcI,
        majit_metainterp::counters::RECORDED_OPS,
    );
    let result = ctx.record_op_with_descr(OpCode::GetarrayitemGcI, &[block, index], descr.clone());
    if let Some(live_value) = array_load_for_cache(ctx, block, index, &descr, majit_ir::Type::Int) {
        ctx.set_opref_concrete(result, live_value);
    }
    ctx.heapcache_getarrayitem_now_known(block, index, descr_idx, result);
    result
}

/// Companion of [`trace_int_block_getitem_value`] — `SetarrayitemGc(block,
/// index, value)` against `int_gcarray_descr` (int items carry no pointer, so
/// no write barrier is emitted).
pub(crate) fn trace_int_block_setitem_value(
    ctx: &mut TraceCtx,
    block: OpRef,
    index: OpRef,
    value: OpRef,
) {
    let descr = int_gcarray_descr();
    let descr_idx = descr.index();
    ctx.profiler()
        .count_ops(OpCode::SetarrayitemGc, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::SetarrayitemGc,
        majit_metainterp::counters::RECORDED_OPS,
    );
    ctx.record_op_with_descr(OpCode::SetarrayitemGc, &[block, index, value], descr);
    ctx.heapcache_setarrayitem(block, index, descr_idx, value);
}

/// `GetarrayitemGcF(block, index)` against `float_gcarray_descr` — the
/// `FloatListStrategy` GC-array read (heap-cached). See
/// [`trace_int_block_getitem_value`].
pub(crate) fn trace_float_block_getitem_value(
    ctx: &mut TraceCtx,
    block: OpRef,
    index: OpRef,
) -> OpRef {
    let descr = float_gcarray_descr();
    let descr_idx = descr.index();
    if let Some(cached) = ctx.heapcache_getarrayitem(block, index, descr_idx) {
        return cached;
    }
    ctx.profiler()
        .count_ops(OpCode::GetarrayitemGcF, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::GetarrayitemGcF,
        majit_metainterp::counters::RECORDED_OPS,
    );
    let result = ctx.record_op_with_descr(OpCode::GetarrayitemGcF, &[block, index], descr.clone());
    if let Some(live_value) = array_load_for_cache(ctx, block, index, &descr, majit_ir::Type::Float)
    {
        ctx.set_opref_concrete(result, live_value);
    }
    ctx.heapcache_getarrayitem_now_known(block, index, descr_idx, result);
    result
}

/// Companion of [`trace_float_block_getitem_value`] — `SetarrayitemGc(block,
/// index, value)` against `float_gcarray_descr`.
pub(crate) fn trace_float_block_setitem_value(
    ctx: &mut TraceCtx,
    block: OpRef,
    index: OpRef,
    value: OpRef,
) {
    let descr = float_gcarray_descr();
    let descr_idx = descr.index();
    ctx.profiler()
        .count_ops(OpCode::SetarrayitemGc, majit_metainterp::counters::OPS);
    ctx.profiler().count_ops(
        OpCode::SetarrayitemGc,
        majit_metainterp::counters::RECORDED_OPS,
    );
    ctx.record_op_with_descr(OpCode::SetarrayitemGc, &[block, index, value], descr);
    ctx.heapcache_setarrayitem(block, index, descr_idx, value);
}

/// `PyFrame.get_w_globals`: `debugdata.w_globals` when the frame carries a
/// payload, else `jit.promote(self.pycode).w_globals`.
///
/// `opimpl_getfield_gc_r` is the walker getfield helper: a heapcache hit
/// (the constructor store on a virtual inline frame — `ConstPtr(0)` or a
/// `New` `FrameDebugData`) returns that box with no op; a miss records
/// `GetfieldGcR` and stamps the live word via `field_sanity_load`. The
/// walker caller runs `_establish_nullity` (`establish_nullity_of_box`) on
/// that box before this function picks the arm, so a recording-time pointer
/// is a `GUARD_NONNULL` / `GUARD_ISNULL` plus `heapcache.nullity_now_known`
/// rather than a fact. The only product caller is the inline arm of
/// `replace_movable_load_global_namespace_with_frame_globals`; the portal
/// arm reads `virtualizable_boxes` itself and does not call here, so the
/// debugdata null-check is not recorded twice.
///
/// `jtransform.py rewrite_op_getfield` records `record_quasiimmut_field`
/// with `mutate_w_globals` before the load (`pycode.py` `"w_globals?"`).
/// The published-pycode arm is `jit.promote(self.pycode).w_globals`
/// (`pyframe.py PyFrame.get_w_globals`): `implement_guard_value` skips a
/// box that is already a `Const`.
pub(crate) fn frame_get_globals_obj<Sym: WalkSym>(
    ctx: &mut crate::jitcode_dispatch::WalkContext<'_, '_, Sym>,
    op_pc: usize,
    frame: OpRef,
) -> Result<OpRef, crate::jitcode_dispatch::DispatchError> {
    let debugdata = opimpl_getfield_gc_r(
        ctx.trace_ctx,
        frame,
        crate::descr::pyframe_debugdata_descr(),
    );
    if frame_debugdata_box_is_known_non_null(ctx.trace_ctx, debugdata) {
        return Ok(opimpl_getfield_gc_r(
            ctx.trace_ctx,
            debugdata,
            crate::descr::frame_debug_data_w_globals_descr(),
        ));
    }
    // The caller established null debugdata: published `pycode.w_globals`.
    let code_descr = crate::descr::pyframe_code_descr();
    let pycode =
        ctx.trace_ctx
            .record_op_with_descr(OpCode::GetfieldGcR, &[frame], code_descr.clone());
    // `pyjitpl.py opimpl_record_quasiimmut_field` reads `box.getref_base()`.
    // This GetfieldGcR is a walker pin, not `execute_with_descr`, so stamp
    // the live pycode the executor would have left on the box.
    if let Some(struct_ptr) = concrete_gc_ptr(ctx.trace_ctx, frame) {
        if let Some(live) = ctx
            .trace_ctx
            .field_sanity_load(struct_ptr, &code_descr, Type::Ref)
        {
            ctx.trace_ctx.set_opref_concrete(pycode, live);
        }
    }
    // `pyframe.py get_w_globals`: `jit.promote(self.pycode).w_globals`.
    // `implement_guard_value` returns a Const box unchanged.
    let pycode = if let Some(bits) = pycode_promote_bits(ctx.trace_ctx, pycode) {
        crate::jitcode_dispatch::walker_implement_guard_value(ctx, op_pc, pycode, bits)?
    } else {
        pycode
    };
    let descr = crate::descr::pycode_w_globals_descr();
    if let Some(mutate) = crate::descr::mutate_descr_for_quasi_field(&descr) {
        record_quasiimmut_field(ctx.trace_ctx, pycode, descr.clone(), Some(&mutate));
    }
    Ok(ctx
        .trace_ctx
        .record_op_with_descr(OpCode::GetfieldGcR, &[pycode], descr))
}

fn pycode_promote_bits(ctx: &TraceCtx, op: OpRef) -> Option<i64> {
    match ctx.box_value(op) {
        Some(Value::Ref(r)) if r != majit_ir::GcRef::NO_CONCRETE && r.as_usize() != 0 => {
            Some(r.as_usize() as i64)
        }
        _ => match ctx.concrete_of_opref(op) {
            Some(Value::Ref(r)) if r != majit_ir::GcRef::NO_CONCRETE && r.as_usize() != 0 => {
                Some(r.as_usize() as i64)
            }
            _ => None,
        },
    }
}

/// `box.nonnull()` from the box's own concrete (`box_value` /
/// `concrete_of_opref`). `None` when those bits are absent — never assume
/// non-null. `NO_CONCRETE` is absence, not a pointer.
pub(crate) fn box_nonnull_value(ctx: &TraceCtx, op: OpRef) -> Option<bool> {
    match ctx.box_value(op) {
        Some(Value::Ref(r)) if r != majit_ir::GcRef::NO_CONCRETE => Some(r.as_usize() != 0),
        Some(Value::Int(n)) => Some(n != 0),
        Some(_) => None,
        None => match ctx.concrete_of_opref(op) {
            Some(Value::Ref(r)) if r != majit_ir::GcRef::NO_CONCRETE => Some(r.as_usize() != 0),
            Some(Value::Int(n)) => Some(n != 0),
            _ => None,
        },
    }
}

/// Nullity already decided for a `debugdata` box: a `ConstPtr(0)`, or
/// `heapcache.py is_nullity_known` together with a null concrete. A `New`
/// is covered by the flag `heapcache.py new` stamps. A recording-time null
/// without those facts is not knowledge: `_establish_nullity` (`pyjitpl.py`)
/// records `GUARD_ISNULL` and then `heapcache.nullity_now_known`.
pub(crate) fn frame_debugdata_box_is_known_null(ctx: &TraceCtx, op: OpRef) -> bool {
    if ctx.const_value(op) == Some(0) {
        return true;
    }
    ctx.heap_cache().is_nullity_known(op) && box_nonnull_value(ctx, op) == Some(false)
}

/// Non-null already decided for a `debugdata` box: a non-zero constant, or
/// `heapcache.py is_nullity_known` together with a non-null concrete. A
/// `New` is covered by the flag `heapcache.py new` stamps. A recording-time
/// pointer without those facts is not knowledge: `_establish_nullity`
/// (`pyjitpl.py`) records `GUARD_NONNULL`.
pub(crate) fn frame_debugdata_box_is_known_non_null(ctx: &TraceCtx, op: OpRef) -> bool {
    if let Some(word) = ctx.const_value(op) {
        return word != 0;
    }
    ctx.heap_cache().is_nullity_known(op) && box_nonnull_value(ctx, op) == Some(true)
}

/// `FixedObjectArray.len` sits at payload offset 0. `set_forwarding_address`
/// overwrites that word with the survivor (`get_forwarding_address`), so a
/// size read of the nursery corpse returns the forwarding address.
/// `gc_current_object_address` follows the stub while the marker is intact;
/// the same reload applies to the frame, whose own corpse is not rewritten
/// by `walk_pyframe_roots`.
fn current_live_frame_array(frame: usize) -> Option<(usize, *mut pyre_object::FixedObjectArray)> {
    if frame == 0 {
        return None;
    }
    let frame = majit_gc::gc_current_object_address(frame);
    let arr_ptr = unsafe {
        *((frame as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    if arr_ptr.is_null() {
        return None;
    }
    let arr =
        majit_gc::gc_current_object_address(arr_ptr as usize) as *mut pyre_object::FixedObjectArray;
    Some((frame, arr))
}

/// Read a value from the unified `locals_cells_stack_w` at the given absolute index.
pub fn concrete_stack_value(frame: usize, abs_idx: usize) -> Option<PyObjectRef> {
    let (_frame, arr_ptr) = current_live_frame_array(frame)?;
    let arr = unsafe { &*arr_ptr };
    let raw = arr.as_slice().get(abs_idx).copied()?;
    if raw.is_null() {
        return Some(raw);
    }
    Some(majit_gc::gc_current_object_address(raw as usize) as PyObjectRef)
}

/// Read up to `max_len` slots of the GC-rooted live virtualizable frame's
/// `locals_cells_stack_w` as concrete `Ref` values.  The live frame
/// (`sym.concrete_vable_ptr`) sits on the CURRENT_FRAME chain, so
/// `walk_pyframe_roots` forwards its slots on every collection — reading
/// them here is GC-safe.  This is the source the bridge concrete shadow
/// must use instead of the off-heap resume-decoded array, whose `Ref`
/// entries dangle once a minor collection (residual virtual materialization
/// during bridge setup) moves the referent but cannot forward the decode
/// `Vec`.  Falls back to `fallback` (the decoded values) when no live
/// frame/array is bound (unit-test / init-before-run path, no GC hazard).
fn live_frame_array_values(
    vable_ptr: usize,
    max_len: usize,
    fallback: &[majit_ir::Value],
) -> Vec<majit_ir::Value> {
    if vable_ptr == 0 {
        return fallback.to_vec();
    }
    let Some((_frame, lp)) = current_live_frame_array(vable_ptr) else {
        return fallback.to_vec();
    };
    let arr = unsafe { &*lp };
    let base = arr.items_ptr() as *const pyre_object::PyObjectRef;
    let n = max_len.min(arr.len());
    (0..n)
        .map(|i| {
            let raw = unsafe { *base.add(i) } as usize;
            majit_ir::Value::Ref(majit_ir::GcRef(majit_gc::gc_current_object_address(raw)))
        })
        .collect()
}

/// Re-arm the write barrier on a frame + its `locals_cells_stack_w` array
/// after a JIT-side flush stored refs into them raw. The stored values may
/// be nursery-young while the frame/array are old-gen, and after the flush
/// the frame can run detached from the walked frame chain (virtualizable),
/// so no minor re-traces the items unless an owner sits in the remembered
/// set (virtualizable.py `write_boxes` stores run under the translated
/// write barrier; `remember_frame_locals_array` is the creation-time twin).
/// A GC-owned array re-traces its own items; a stationary `std::alloc`
/// array is only re-walked through its owning frame's custom trace — arm
/// whichever side the GC owns.
pub(crate) fn frame_array_write_barrier(
    frame: *mut u8,
    arr_ptr: *mut pyre_object::FixedObjectArray,
) {
    if pyre_object::gc_hook::try_gc_owns_object(arr_ptr as pyre_object::gc_hook::GCREF) {
        pyre_object::gc_hook::try_gc_write_barrier(arr_ptr as pyre_object::gc_hook::GCREF);
    }
    if pyre_object::gc_hook::try_gc_owns_object(frame as pyre_object::gc_hook::GCREF) {
        pyre_object::gc_hook::try_gc_write_barrier(frame as pyre_object::gc_hook::GCREF);
    }
}

/// Consume-stream virtualizable identity.
///
/// `resume.py consume_vable_info` does `virtualizable = self.next_ref()` and
/// `virtualizable.py write_from_resume_data_partial` / `write_boxes` write
/// into that object. The consume layout is `[vable, statics, array...]`
/// (`consume_vref_and_vable_boxes`), so identity is index 0. Re-reads the
/// `OwnerRootGuard` consume pinned; a copied `Value` is not a root.
fn resume_decoded_vable_addr(boxes: &majit_metainterp::VrefVableBoxes) -> usize {
    let fallback = boxes
        .virtualizable_boxes
        .first()
        .map(|&(_, v)| v)
        .unwrap_or(majit_ir::Value::Void);
    match boxes.live_vable(0, fallback) {
        majit_ir::Value::Ref(g) => g.as_usize(),
        _ => 0,
    }
}

/// Write one decoded value back into the live frame's locals_cells_stack_w
/// (the GC-rooted virtualizable array), re-asserting the resume-decoded
/// vable image after the guard-failure vsd correction cleared root slots
/// in callee coordinates.  The array holds GCREFs (`pyframe.py`
/// `locals_cells_stack_w`); an unboxed int/float is wrapped so the heap slot
/// and the SSA box name the same object (`virtualizable.py` `write_box_at`).
/// `virtualizable.py write_boxes` writes every slot; `write_box_at` asserts
/// `0 <= index < len(boxes)-1`.
pub(crate) fn store_live_frame_array_slot(vable_ptr: usize, slot: usize, value: majit_ir::Value) {
    let stored = match value {
        majit_ir::Value::Ref(r) => {
            majit_gc::gc_current_object_address(r.as_usize()) as pyre_object::PyObjectRef
        }
        majit_ir::Value::Int(n) => ConcreteValue::Int(n).to_pyobj(),
        majit_ir::Value::Float(n) => ConcreteValue::Float(n).to_pyobj(),
        _ => return,
    };
    let Some((_frame, lp)) = current_live_frame_array(vable_ptr) else {
        panic!(
            "store_live_frame_array_slot: null frame or array (vable_ptr={vable_ptr:#x}); \
             virtualizable.py write_boxes writes every slot"
        );
    };
    let arr = unsafe { &mut *lp };
    assert!(
        slot < arr.len(),
        "store_live_frame_array_slot: slot {slot} >= len {}; \
         virtualizable.py write_box_at asserts 0 <= index < len(boxes)-1",
        arr.len()
    );
    // `setarrayitem_gc` on the GcArray of GCREF: barrier the array
    // (`write_barrier_from_array`), not a raw slot write.
    arr.set_ref(slot, stored);
}

/// Keep the scalar half of an inlined frame's red virtualizable coherent with
/// its MIFrame walk.  Static-field indices are the `PyFrame`
/// `VirtualizableInfo` order used by the codewriter: 0 = `last_instr`, 2 =
/// `valuestackdepth`.  Other fields are immutable frame identity/state and are
/// deliberately not mirrored here.
pub(crate) fn store_live_frame_static_int(vable_ptr: usize, field_index: usize, value: i64) {
    if vable_ptr == 0 {
        return;
    }
    let vable_ptr = majit_gc::gc_current_object_address(vable_ptr);
    match field_index {
        0 => unsafe {
            *((vable_ptr + crate::frame_layout::PYFRAME_LAST_INSTR_OFFSET) as *mut isize) =
                value as isize;
        },
        2 if value >= 0 => {
            let depth = value as usize;
            if concrete_frame_array_len(vable_ptr).is_some_and(|len| depth <= len) {
                set_concrete_stack_depth(vable_ptr, depth);
            }
        }
        _ => {}
    }
}

/// Overlay a resumed inlined section's live Ref boxes onto its heap
/// `PyFrame` operand stack.
///
/// FBW keeps those slots in the MIFrame register file
/// (`pyjitpl.py get_list_of_active_boxes`). `consume_boxes` restores the
/// registers, but `bhimpl_jit_merge_point` recursive-portals
/// (`bhimpl_recursive_call_r`) and the portal reads the HEAP frame
/// (`pyframe.py popvalue`). Bridge resume already overlays stream slots
/// (`reconstruct_inline_recipe` `overlay_stream_ref_slots`); blackhole
/// `build_resumed_frames` must do the same before the portal.
///
/// The overlay window is the restored `valuestackdepth`
/// (`concrete_stack_depth` minus nlocals, capped at array length).
/// `PyFrame._virtualizable_` lists `valuestackdepth` (`interp_jit.py`);
/// `virtualizable.py write_from_resume_data_partial` restores every static
/// vable field from resume data; `resume.py rebuild_from_resumedata` only
/// sets each frame's jitcode pc and registers; blackhole changes a vable
/// field only through an encoded `setfield_vable`
/// (`blackhole.py bhimpl_setfield_vable_i`). No blackhole-entry step
/// re-derives `valuestackdepth` from a pc table. `overlay_pcdep`, pop
/// dests, and constants refill slots inside that restored window; they
/// do not resize it.
pub fn sync_inlined_section_heap_frame(
    jitcode_index: i32,
    jitcode_pc: i32,
    frame_ptr: usize,
    values: &[majit_ir::Value],
) {
    if frame_ptr == 0 {
        return;
    }
    let Some(nlocals) = concrete_nlocals(frame_ptr) else {
        return;
    };
    let py_pc = crate::py_coord::resume_py_pc_for_jitcode_word(jitcode_index, jitcode_pc);
    let maps = bridge_semantic_maps_at_with_jitcode_pc(jitcode_index, Some(py_pc), jitcode_pc);
    let banks = frame_liveness_reg_indices_by_bank_from_pc(jitcode_index, jitcode_pc);
    if banks.total_len() != values.len() {
        return;
    }
    let (frame_reg, ec_reg) = portal_red_regs_at(jitcode_index);
    // The numbered `valuestackdepth` is what resume already restored
    // (`write_from_resume_data_partial`). The overlay window is that
    // live operand count; a non-empty exact pcdep or after-pops
    // (`hide`) may select slots inside it, not replace it with
    // `maps.stack_depth_at_pc`.
    let Some(vsd) = concrete_stack_depth(frame_ptr) else {
        return;
    };
    let pop_dests = pop_dest_ref_colors(jitcode_index, jitcode_pc);
    let hide_dest_window = resume_pc_hides_pop_dests(jitcode_index, jitcode_pc);
    let overlay_pcdep = overlay_pcdep_at(jitcode_index, jitcode_pc);
    let stack_cap = concrete_frame_array_len(frame_ptr)
        .unwrap_or(nlocals)
        .saturating_sub(nlocals);
    let stack_only = vsd.saturating_sub(nlocals).min(stack_cap);
    if std::env::var("PYRE_GUARD_RESUME_PC").as_deref() == Ok("1") {
        eprintln!(
            "[guard-pc] overlay jc={jitcode_index} pc={jitcode_pc} nlocals={nlocals} \
             vsd={vsd} stack_only={stack_only} depth={} pcdep={overlay_pcdep:?} dests={pop_dests:?}",
            maps.stack_depth_at_pc
        );
    }
    let int_len = banks.int.len();
    let null_ref = majit_ir::Value::Ref(majit_ir::GcRef::NULL);
    let mut operand: Vec<Option<majit_ir::Value>> = vec![None; stack_only];
    for (ref_pos, &color) in banks.ref_.iter().enumerate() {
        if color == u32::from(frame_reg) || color == u32::from(ec_reg) {
            continue;
        }
        let Some(value @ majit_ir::Value::Ref(r)) = values.get(int_len + ref_pos).copied() else {
            continue;
        };
        // `write_from_resume_data_partial` writes every item, null
        // included. `NO_CONCRETE` is an unstamped register, not a recovered
        // null.
        if !overlay_ref_may_write_local(r) {
            continue;
        }
        for slot in overlay_heap_slots_for_reg_color(
            nlocals,
            stack_only,
            &overlay_pcdep,
            &pop_dests,
            hide_dest_window,
            color as usize,
        ) {
            if slot < nlocals {
                if overlay_ref_may_write_local(r) {
                    if overlay_interior_leftover_skips_nonnull_local(
                        hide_dest_window,
                        !pop_dests.is_empty(),
                    ) && concrete_stack_value(frame_ptr, slot).is_some_and(|cur| !cur.is_null())
                    {
                        continue;
                    }
                    store_live_frame_array_slot(frame_ptr, slot, value);
                }
            } else {
                let i = slot - nlocals;
                if i < operand.len() && operand[i].is_none() {
                    operand[i] = Some(value);
                }
            }
        }
    }
    // Refill registerless operand-stack constants the color map omits
    // (`const_ref_slots_from_pc`; pcdep records Variables only).
    let const_slots = const_ref_slots_from_pc(jitcode_index, jitcode_pc);
    for &(slot, raw) in &const_slots {
        let slot = slot as usize;
        let value = majit_ir::Value::Ref(majit_ir::GcRef(raw as usize));
        if slot < nlocals {
            if overlay_ref_may_write_local(majit_ir::GcRef(raw as usize)) {
                store_live_frame_array_slot(frame_ptr, slot, value);
            }
        } else {
            let i = slot - nlocals;
            if i < operand.len() && operand[i].is_none() {
                operand[i] = Some(value);
            }
        }
    }
    for i in 0..stack_only {
        // Write every slot (`VArrayInfoClear.setfields` / overlay
        // `4aca568bf2e`). An unrecovered live-register hole is filled from
        // the already-materialized heap frame — the virtual's array items
        // or the portal vable write — so this loop never meets a hole.
        let value = match operand[i] {
            Some(v) => v,
            None => match concrete_stack_value(frame_ptr, nlocals + i) {
                Some(p) if !p.is_null() => majit_ir::Value::Ref(majit_ir::GcRef(p as usize)),
                _ => null_ref,
            },
        };
        store_live_frame_array_slot(frame_ptr, nlocals + i, value);
    }
}

/// Blackhole analog of [`sync_inlined_section_heap_frame`]: rebuild the
/// section-value vector from the color-indexed BH register file
/// (`resume.py consume_boxes` / `get_list_of_active_boxes`) and overlay
/// it onto the HEAP frame the recursive portal will `popvalue`.
pub fn sync_inlined_bh_section_heap_frame(
    jitcode_index: i32,
    jitcode_pc: i32,
    registers_i: &[i64],
    registers_r: &[i64],
    registers_f: &[i64],
) {
    let (frame_reg, _) = portal_red_regs_at(jitcode_index);
    if frame_reg == u16::MAX {
        return;
    }
    let Some(&frame_raw) = registers_r.get(usize::from(frame_reg)) else {
        return;
    };
    if frame_raw == 0 {
        return;
    }
    let banks = frame_liveness_reg_indices_by_bank_from_pc(jitcode_index, jitcode_pc);
    if banks.total_len() == 0 {
        return;
    }
    let mut values = Vec::with_capacity(banks.total_len());
    for &c in &banks.int {
        values.push(majit_ir::Value::Int(
            registers_i.get(c as usize).copied().unwrap_or(0),
        ));
    }
    for &c in &banks.ref_ {
        let raw = registers_r.get(c as usize).copied().unwrap_or(0);
        values.push(majit_ir::Value::Ref(majit_ir::GcRef(raw as usize)));
    }
    for &c in &banks.float {
        let bits = registers_f.get(c as usize).copied().unwrap_or(0);
        values.push(majit_ir::Value::Float(f64::from_bits(bits as u64)));
    }
    sync_inlined_section_heap_frame(jitcode_index, jitcode_pc, frame_raw as usize, &values);
}

/// pyframe.py:107-110: `locals_cells_stack_w` length =
/// `co_nlocals + ncellvars + nfreevars + co_stacksize`. Returns the
/// full heap-side array length (matching `virtualizable.py read_boxes
/// read_boxes` which iterates `len(lst)` over the full array).
pub(crate) fn concrete_frame_array_len(frame: usize) -> Option<usize> {
    let (_frame, arr_ptr) = current_live_frame_array(frame)?;
    Some(unsafe { &*arr_ptr }.len())
}

/// pyframe.py:111: valuestackdepth = co_nlocals + ncellvars + nfreevars.
/// Returns the stack base index (nlocals + ncells) for the given frame.
/// This is the number of non-stack slots in the unified locals_cells_stack_w
/// array: local variables + cell/free variable slots.
fn concrete_code_object(frame: usize) -> Option<&'static pyre_interpreter::CodeObject> {
    let frame_ptr = (frame != 0).then_some(frame as *const u8)?;
    let w_code =
        unsafe { *(frame_ptr.add(crate::frame_layout::PYFRAME_PYCODE_OFFSET) as *const *const ()) };
    if w_code.is_null() {
        return None;
    }
    let raw_code = unsafe { pyre_interpreter::w_code_get_ptr(w_code as pyre_object::PyObjectRef) };
    // A non-null `w_code` does not make the inner pointer non-null; every other
    // caller of `w_code_get_ptr` in the tree checks the result before
    // dereferencing it.
    if raw_code.is_null() {
        return None;
    }
    Some(unsafe { &*raw_code })
}

pub(crate) fn concrete_raw_code(frame: usize) -> Option<*const CodeObject> {
    concrete_code_object(frame).map(|code| code as *const CodeObject)
}

pub(crate) fn concrete_nlocals(frame: usize) -> Option<usize> {
    let code = concrete_code_object(frame)?;
    let nlocals = code.varnames.len();
    let ncells = pyre_interpreter::pyframe::ncells(code);
    Some(nlocals + ncells)
}

/// Static operand-stack depth at `target_pc` when it differs from the depth
/// `frame` still advertises. A closing JUMP retargeted to a different bytecode
/// offset must publish the merge point's own live depth.
///
/// `None` means "keep reading the frame": the frame or its code object cannot
/// answer, the code has no liveness entry for `target_pc`, the depth would
/// overrun `locals_cells_stack_w`, or the frame is already at the merge
/// point's depth.
pub(crate) fn merge_point_stack_depth_to_recover(frame: usize, target_pc: usize) -> Option<usize> {
    let concrete = concrete_stack_depth(frame)?;
    let frame_ref = unsafe { &*(frame as *const PyFrame) };
    if frame_ref.pycode.is_null() {
        return None;
    }
    let w_code = unsafe {
        *((frame as *const u8).add(crate::frame_layout::PYFRAME_PYCODE_OFFSET) as *const usize)
    };
    let depth = depth_based_vsd_for_wcode(w_code, target_pc)?;
    // `store_live_frame_static_int`'s bound: a depth past the array is not a
    // depth this frame can describe.
    if concrete_frame_array_len(frame).is_none_or(|len| depth > len) {
        return None;
    }
    (depth != concrete).then_some(depth)
}

/// Return the absolute valuestackdepth.
pub(crate) fn concrete_stack_depth(frame: usize) -> Option<usize> {
    if frame == 0 {
        return None;
    }
    let frame = majit_gc::gc_current_object_address(frame);
    Some(unsafe { *((frame as *const u8).add(PYFRAME_VALUESTACKDEPTH_OFFSET) as *const usize) })
}

/// Write the absolute valuestackdepth into the concrete `PyFrame` at
/// `frame`. The walker tracks the live depth (`push_typed_value` /
/// `pop_value`). At the loop-header close the back-edge depth is the
/// loop-header invariant — the live symbolic value — so writing it here
/// lets `concrete_valuestackdepth()` (the reader `close_loop_args_at`
/// trusts, matching RPython reading the single real frame) report the
/// merge-point depth.
pub(crate) fn set_concrete_stack_depth(frame: usize, depth: usize) {
    if frame != 0 {
        let frame = majit_gc::gc_current_object_address(frame);
        unsafe {
            *((frame as *mut u8).add(PYFRAME_VALUESTACKDEPTH_OFFSET) as *mut usize) = depth;
        }
    }
}

/// Derive `(num_locals, num_locals + max_stackdepth)` from a `CodeObject`.
///
/// The `(callee_nlocals, callee_vsd)` pair CALL_ASSEMBLER emission
/// (`trace_opcode.rs`) uses for the callee frame. The second value is
/// sized to match `PyFrame::__init__` (`alloc_fixed_array_with_header(
/// num_locals + num_cells + max_stack, ...)`) — heap capacity rather
/// than live depth. Used when the callee has a JCT but no live frame
/// yet (e.g. a `compile_tmp_callback` target).
pub(crate) fn callee_layout_for_call_assembler(
    code: &pyre_interpreter::CodeObject,
) -> (usize, usize) {
    let nlocals = code.varnames.len() + pyre_interpreter::pyframe::ncells(code);
    let stack_only = code.max_stackdepth as usize;
    (nlocals, nlocals + stack_only)
}

/// `celldict.py getdictvalue_no_unwrapping` slot lookup against the
/// module dict's `ModuleDictStorage` (the cell store). `None` for non-module dicts and after
/// `switch_to_object_strategy`.  Used by the cell fast path to derive the
/// elidable lookup key.
pub(crate) fn module_dict_cell_slot_direct(obj: PyObjectRef, name: &str) -> Option<usize> {
    unsafe { pyre_object::dictmultiobject::module_dict_cell_slot_of(obj, name) }
}

/// `celldict.py _getdictvalue_no_unwrapping_pure` — the raw stored
/// value-or-cell at `slot` (not unwrapped), read at trace time to
/// classify the cell (`ObjectMutableCell` → live `GetfieldGcR`, raw value
/// → const fold, `IntMutableCell` → name-based fallback).
pub(crate) fn module_dict_cell_value_direct(obj: PyObjectRef, slot: usize) -> Option<PyObjectRef> {
    unsafe { pyre_object::dictmultiobject::module_dict_cell_at(obj, slot) }
}

/// `pyjitpl.py opimpl_getfield_gc_*` never installs a watcher. A field whose
/// STRUCT publishes `mutate_<name>` (`descr.py get_field_descr`) carries that
/// descr on [`record_quasiimmut_field`] (`jtransform.py rewrite_op_getfield` /
/// walker pins). Other STRUCTs still go through [`quasi_immut_descr`].
fn maybe_record_quasiimmut_on_getfield(ctx: &mut TraceCtx, obj: OpRef, descr: &DescrRef) {
    if !descr.is_quasi_immutable() {
        return;
    }
    let field_index = descr.index();
    if ctx.heap_cache().is_quasi_immut_known(field_index, obj) {
        ctx.profiler().count_ops(
            OpCode::QuasiimmutField,
            majit_metainterp::counters::HEAPCACHED_OPS,
        );
        return;
    }
    if crate::descr::mutate_descr_for_quasi_field(descr).is_some() {
        return;
    }
    let qmutdescr = quasi_immut_descr(ctx, obj, descr);
    ctx.heap_cache_mut().quasi_immut_now_known(field_index, obj);
    ctx.record_op_with_descr(
        OpCode::QuasiimmutField,
        &[obj],
        qmutdescr.unwrap_or_else(|| descr.clone()),
    );
    if ctx.heap_cache_mut().check_and_clear_guard_not_invalidated() {
        ctx.set_pending_guard_not_invalidated(Some(ctx.last_traced_pc));
    }
}

/// pyjitpl.py `opimpl_record_quasiimmut_field`: record the
/// dependency marker and arm the pending GUARD_NOT_INVALIDATED once per
/// heapcache epoch.
///
/// The heapcache keys on `descr.index()` and the receiver, the same way
/// [`opimpl_getfield_gc_i`] does. A cache hit counts and returns. The
/// following getfield owns the ordinary field cache
/// (`_opimpl_getfield_gc_any_pureornot`).
pub(crate) fn record_quasiimmut_field(
    ctx: &mut TraceCtx,
    obj: OpRef,
    descr: DescrRef,
    mutatefielddescr: Option<&DescrRef>,
) {
    let field_index = descr.index();
    if ctx.heap_cache().is_quasi_immut_known(field_index, obj) {
        ctx.profiler().count_ops(
            OpCode::QuasiimmutField,
            majit_metainterp::counters::HEAPCACHED_OPS,
        );
        return;
    }
    // quasiimmut.py `self.qmut = get_current_qmut_instance(cpu, struct,
    // mutatefielddescr)` — the half that makes the value captured below
    // answerable later.  The hidden `mutate_<name>` field is null until
    // something installs it, and while it is null a write to the
    // quasi-immutable field takes the no-watchers early return: the value moves
    // and nothing is forced.  Installing at the record makes every write from
    // here on run the invalidation, which is what both the tracer's own force
    // check and the optimizer's revalidation read.
    //
    // Ordered before the value read for the reason upstream orders `__init__`
    // that way: a write landing between the two must be one the watcher sees.
    // Reading first leaves a window where the field moves with no watcher
    // installed, so nothing invalidates and nothing bumps the force counter,
    // and the trace keeps a value that is already stale.  Without a GIL that
    // window is a real interleaving, not a theoretical one.
    let qmutdescr = resolve_quasi_immut_descr(ctx, obj, &descr, mutatefielddescr);
    // `quasiimmut.py QuasiImmutDescr.__init__` captures
    // `constantfieldbox` on the descr; `pyjitpl.py
    // opimpl_record_quasiimmut_field` then `record1(QUASIIMMUT_FIELD,
    // box, descr=qmutdescr)`.
    let constantfieldbox = current_quasiimmut_field_value(ctx, obj, &descr);
    ctx.heap_cache_mut().quasi_immut_now_known(field_index, obj);
    let descr = match qmutdescr.as_ref().and_then(|d| d.as_quasi_immut_descr()) {
        Some(qd) => std::sync::Arc::new(majit_ir::QuasiImmutDescr::new(
            qd.fielddescr().clone(),
            qd.struct_ptr(),
            qd.qmut().clone(),
            constantfieldbox.and_then(|r| r.inline_const_to_value()),
        )) as majit_ir::DescrRef,
        None => {
            if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
                let name = descr
                    .as_field_descr()
                    .map(|field| field.field_name())
                    .unwrap_or("");
                eprintln!(
                    "[qmut-miss] index={:#x} name={name} quasi={} offset={}",
                    descr.index(),
                    descr.is_quasi_immutable(),
                    descr
                        .as_field_descr()
                        .map(|field| field.offset())
                        .unwrap_or(0),
                );
            }
            descr
        }
    };
    ctx.record_op_with_descr(OpCode::QuasiimmutField, &[obj], descr);
    if ctx.heap_cache_mut().check_and_clear_guard_not_invalidated() {
        ctx.set_pending_guard_not_invalidated(Some(ctx.last_traced_pc));
    }
}

/// `quasiimmut.py QuasiImmut` published to the optimizer and the
/// compiler as a [`majit_ir::QuasiImmutHandle`].
///
/// The interpreter's own type cannot carry the impl: `pyre-object` does not
/// depend on `majit-ir`, and which JIT questions an instance answers is not a
/// property of the object model.
struct RecordedQuasiImmut(std::sync::Arc<pyre_object::quasiimmut::QuasiImmut>);

impl std::fmt::Debug for RecordedQuasiImmut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QuasiImmut({:p})", std::sync::Arc::as_ptr(&self.0))
    }
}

impl majit_ir::QuasiImmutHandle for RecordedQuasiImmut {
    fn is_current(&self) -> bool {
        self.0.is_current()
    }

    fn register_loop_token(&self, token: &std::sync::Arc<dyn majit_ir::QuasiImmutLoopToken>) {
        self.0.register_loop_token(token);
    }

    fn instance_identity(&self) -> usize {
        std::sync::Arc::as_ptr(&self.0) as usize
    }
}

/// `pycode.py` `"w_globals?"`. Analyzer `fielddescrof` stamps
/// `PyCode.w_globals`; that is the [`crate::descr::pycode_w_globals_descr`]
/// group row (`descr.py get_field_descr(STRUCT, fieldname)`).
/// A constant globals operand is its own namespace. A non-constant one is
/// the recorded `PyCode.w_globals` read only when that field's
/// quasi-immutable dependency is already known: the marker keeps the dict
/// equal to the value observed while recording. A mutable read, including
/// `debugdata.w_globals`, is not that field.
pub(crate) fn globals_read_keeps_recorded_namespace(ctx: &TraceCtx, globals: OpRef) -> bool {
    if globals.is_constant() {
        return true;
    }
    let Some((descr, obj)) = ctx.ref_getfield_gc_r(globals) else {
        return false;
    };
    is_pycode_w_globals_descr(&descr) && ctx.heap_cache().is_quasi_immut_known(descr.index(), obj)
}

fn is_pycode_w_globals_descr(descr: &DescrRef) -> bool {
    std::sync::Arc::ptr_eq(descr, &crate::descr::pycode_w_globals_descr())
}

/// Watcher from the mutate descr: `QuasiImmutDescr.__init__` /
/// `get_current_qmut_instance`.
pub(crate) fn quasi_immut_descr_from_mutate(
    ctx: &mut TraceCtx,
    obj: OpRef,
    field_descr: &DescrRef,
    mutate_fd: &dyn majit_ir::descr::FieldDescr,
) -> Option<DescrRef> {
    let Some(struct_ptr) = concrete_gc_ptr(ctx, obj) else {
        return None;
    };
    let bh = majit_jitcode::jitcode::BhDescr::from_field_descr(mutate_fd);
    let handle = majit_metainterp::quasiimmut::get_current_qmut_instance(struct_ptr, &bh);
    Some(std::sync::Arc::new(majit_ir::QuasiImmutDescr::new(
        field_descr.clone(),
        struct_ptr as u64,
        handle,
        None,
    )))
}

fn resolve_quasi_immut_descr(
    ctx: &mut TraceCtx,
    obj: OpRef,
    descr: &DescrRef,
    mutatefielddescr: Option<&DescrRef>,
) -> Option<DescrRef> {
    if let Some(mutate) = mutatefielddescr {
        // `quasiimmut.py QuasiImmutDescr.__init__` /
        // `get_current_qmut_instance` always read the watcher from the
        // supplied mutate descr. A mint that is not a field descr, or
        // whose field has no parent slot, is a codewriter invariant
        // violation: upstream `fielddescrof` would have failed at
        // translation.
        let Some(fd) = mutate.as_field_descr() else {
            panic!(
                "record_quasiimmut_field mutate descr is not a field descr (index={:#x})",
                mutate.index()
            );
        };
        if fd.get_parent_descr().is_none() {
            panic!(
                "record_quasiimmut_field mutate descr has no parent slot: {}",
                fd.field_name()
            );
        }
        return quasi_immut_descr_from_mutate(ctx, obj, descr, fd);
    }
    quasi_immut_descr(ctx, obj, descr)
}

/// `pyjitpl.py:1081 QuasiImmutDescr(cpu, structbox.getref_base(), fielddescr,
/// mutatefielddescr)` — the descr a recorded `QUASIIMMUT_FIELD` carries.
///
/// Building it is what resolves the instance (`quasiimmut.py
/// get_current_qmut_instance`), so it exists for the rest of the recording,
/// which is what arms `opimpl_jit_force_quasi_immutable`'s `mutatebox.nonnull()`
/// (`pyjitpl.py`) for a write reached later in that same trace. The
/// instance rides on the descr from here to `heap.py OptHeap.optimize_QUASIIMMUT_FIELD is_still_valid_for`
/// and `compile.py register_loop_token`, so neither has to walk from
/// the struct back to the hidden `mutate_*` slot a second time.
///
/// `None` where upstream cannot fail: an operand that is not a concrete
/// pointer, or a descr index no arm claims. The caller records the plain field
/// descr, and the optimizer then refuses the loop rather than standing a fold
/// with no watcher behind it — `heap.py:814`'s assert, read as a verdict.
fn quasi_immut_descr(ctx: &mut TraceCtx, obj: OpRef, descr: &DescrRef) -> Option<DescrRef> {
    let Some(struct_ptr) = concrete_gc_ptr(ctx, obj) else {
        return None;
    };
    quasi_immut_descr_for_struct(struct_ptr, descr, None)
}

/// `quasiimmut.py QuasiImmutDescr` for a concrete struct pointer.
///
/// The portal dispatcher records `record_quasiimmut_field` without a
/// `TraceCtx` box, so it calls this with the live pointer. `constantfieldbox`
/// is `None` until the caller has installed the watcher and re-read the field.
pub fn quasi_immut_descr_for_struct(
    struct_ptr: i64,
    descr: &DescrRef,
    constantfieldbox: Option<majit_ir::Value>,
) -> Option<DescrRef> {
    if struct_ptr == 0 || struct_ptr == usize::MAX as i64 {
        return None;
    }
    let index = descr.index();
    // The index decides which type `struct_ptr` is cast to, so an unrecognised
    // one must fail loudly rather than reinterpret a headerless map-node
    // allocation as a `W_TypeObject`.  Function `?` fields,
    // `ModuleDictStrategy.version`, `W_TypeObject.version_tag` / `w_name`,
    // mapdict `Terminator.allow_unboxing` / `PlainAttribute.ever_mutated`
    // / `CachedAttributeHolder.attr` / `typ`, `CellFamily.ever_mutated`,
    // `AuditHolder.hooks_armed`, `W_Property.fget` / `fset`,
    // `StaticMethod` / `ClassMethod.w_function`,
    // `ExecutionContext.w_tracefunc` / `profilefunc`,
    // `GilReadyState.gil_ready`, `PyCode.w_globals`, and `W_CType.size`
    // resolve through [`quasi_immut_descr_from_mutate`] (mutate descr
    // required). The arm below is the remaining STRUCT: `PyObject.w_class`.
    let qmut = if index == crate::descr::w_class_descr().index() {
        // `PyObject.w_class?` — one process-global watcher; the
        // struct_ptr is unused (every instance shares the invalidation).
        Some(pyre_object::w_class_current_qmut())
    } else {
        debug_assert!(
            false,
            "unrecognised quasi-immutable field descr index {index:#x}"
        );
        None
    }?;
    Some(std::sync::Arc::new(majit_ir::QuasiImmutDescr::new(
        descr.clone(),
        struct_ptr as u64,
        std::sync::Arc::new(RecordedQuasiImmut(qmut)),
        constantfieldbox,
    )))
}

/// quasiimmut.py `QuasiImmutDescr.get_current_constant_fieldvalue`.
///
/// ```text
///  def get_current_constant_fieldvalue(self):
///      struct = self.struct
///      fielddescr = self.fielddescr
///      if self.fielddescr.is_pointer_field():
///          return ConstPtr(self.cpu.bh_getfield_gc_r(struct, fielddescr))
///      elif self.fielddescr.is_float_field():
///          return ConstFloat(self.cpu.bh_getfield_gc_f(struct, fielddescr))
///      else:
///          return ConstInt(self.cpu.bh_getfield_gc_i(struct, fielddescr))
/// ```
///
/// `field_sanity_load` is the `cpu.bh_getfield_gc_*` triple behind one
/// `field_type()` dispatch.  `None` when the receiver is not a concrete
/// pointer or the descr is not a field descr — the optimizer then skips the
/// revalidation, matching heap.py:808-810, which ignores a QUASIIMMUT_FIELD
/// whose struct did not fold to a constant.
fn current_quasiimmut_field_value(
    ctx: &mut TraceCtx,
    obj: OpRef,
    descr: &DescrRef,
) -> Option<OpRef> {
    // quasiimmut.py `get_current_constant_fieldvalue` reads the
    // concrete struct through `cpu.bh_getfield_gc_*`. A heap-cache
    // hit is not that read: `concrete_gc_ptr` is the live-reference
    // predicate the getfield sanity loads already use.
    let field_type = descr.as_field_descr()?.field_type();
    let Some(struct_ptr) = concrete_gc_ptr(ctx, obj) else {
        return None;
    };
    match ctx.field_sanity_load(struct_ptr, descr, field_type)? {
        majit_ir::Value::Int(n) => Some(ctx.const_int(n)),
        majit_ir::Value::Ref(gcref) => Some(ctx.const_ref(gcref.0 as i64)),
        majit_ir::Value::Float(f) => Some(ctx.const_float(f.to_bits() as i64)),
        majit_ir::Value::Void => None,
    }
}

/// virtualizable.py `VirtualizableInfo.__init__` and
/// interp_jit.py `PyFrame._virtualizable_` —
/// `locals_cells_stack_w[*]` is declared as a W_Root array, so every
/// item's JIT type is GCREF (Type::Ref). W_IntObject/W_FloatObject are
/// stored as Ref pointers; unboxing happens inside trace opcode handlers
/// via `guard_class + getfield_gc_pure_i` / `_f`, never at the
/// virtualizable slot level.
pub(crate) fn concrete_virtualizable_slot_type(_value: PyObjectRef) -> Type {
    Type::Ref
}

/// pyjitpl.py `raise_continue_running_normally` parity for the
/// authoritative full-body walk.  The walk concretely executed the traced
/// region's residual calls, so a walk end that returns control to the
/// interpreter must hand back the END-of-walk frame state — the same
/// contract the guard-failure blackhole writeback satisfies
/// (`handle_jitexception` re-enters `eval_loop_jit` from the frame's own
/// `last_instr`).  Without this the interpreter (or a freshly entered
/// compiled loop, whose preamble reloads vable fields from the heap)
/// re-runs the walked region from its START state, re-applying every
/// concretely executed side effect.
///
/// Writes every live `locals_cells_stack_w` slot from the virtualizable
/// shadow's concrete half (`virtualizable_entry_at` — the value half of
/// the Box pair the authoritative walk maintains), `valuestackdepth` =
/// the `LiveVars` forward-stack-analysis depth at the merge point (the
/// cached `depth_at_py_pc` derivation, and `last_instr = resume_py_pc - 1` so
/// `next_instr()` re-enters at the merge point.  A bridge walk enters at
/// a guard pc whose stack depth differs from the merge point's, so the
/// depth must come from the analysis, not from the frame's entry value.
///
/// All-or-nothing: returns false (frame untouched) when any live slot
/// lacks a shadow entry or when the depth analysis has no entry for the
/// merge pc. The caller then keeps the legacy replay-from-start behavior.
pub(crate) fn flush_walk_end_state_to_frame(
    ctx: &TraceCtx,
    frame: usize,
    resume_py_pc: usize,
) -> bool {
    flush_walk_end_state_to_frame_inner(ctx, frame, resume_py_pc, None, &[], false)
}

/// Bind loop-header operand-stack holes to the live frame's array.
///
/// A walk that starts at a `JUMP_BACKWARD` merge never re-executes the
/// `BUILD_SET` / `GET_ITER` that put the loop-carried stack in place, so
/// those slots stay the seed `InputArg` whose concrete is still 0. Stamp
/// the live-frame object onto that box so the merge-point flush writes
/// the loop-carried value.
pub(crate) fn refill_vable_header_stack_from_concrete(
    ctx: &mut TraceCtx,
    frame: usize,
    resume_py_pc: usize,
) {
    if frame == 0 {
        return;
    }
    let Some(nlocals) = concrete_nlocals(frame) else {
        return;
    };
    let Some(info) = ctx.virtualizable_info() else {
        return;
    };
    let frame_ptr = frame as *const u8;
    let w_code =
        unsafe { *(frame_ptr.add(crate::frame_layout::PYFRAME_PYCODE_OFFSET) as *const *const ()) };
    if w_code.is_null() {
        return;
    }
    let raw_code = unsafe { pyre_interpreter::w_code_get_ptr(w_code as PyObjectRef) };
    let Some(depth) = crate::liveness::liveness_for(raw_code)
        .depth_at_py_pc()
        .get(resume_py_pc)
        .copied()
    else {
        return;
    };
    let vable_vsd = ctx.virtualizable_info().and_then(|info| {
        let idx = info.static_field_index_by_name("valuestackdepth")?;
        match ctx
            .virtualizable_box_at(idx)
            .and_then(|b| ctx.concrete_of_opref(b))
        {
            Some(Value::Int(n)) if n >= 0 => Some(n as usize),
            _ => None,
        }
    });
    let end_vsd = vable_vsd.unwrap_or(nlocals + depth as usize);
    let live = end_vsd.max(nlocals);
    let base = info.num_static_extra_boxes;
    let arr_ptr = unsafe {
        *(frame_ptr.add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    if arr_ptr.is_null() {
        return;
    }
    let slice = unsafe { (*arr_ptr).as_slice() };
    // `virtualizable_heap_ptr` is the snapshot the walk steps; the identity
    // box is the live interpreter frame. A JUMP_BACKWARD-started walk never
    // re-runs BUILD_SET, so the snapshot hole is filled from whichever of
    // those arrays still holds the loop-carried object.
    let ident = ctx.standard_virtualizable_ptr().unwrap_or(0);
    let live_arr = if ident == 0 || ident == frame {
        None
    } else {
        let p = unsafe {
            *((ident as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
                as *const *const pyre_object::FixedObjectArray)
        };
        if p.is_null() { None } else { Some(p) }
    };
    for abs in nlocals..live {
        let Some((opref, value)) = ctx.virtualizable_entry_at(base + abs) else {
            continue;
        };
        let is_null = matches!(value, Value::Ref(r) if r.0 == 0);
        if !is_null {
            continue;
        }
        let snapshot_slot = slice.get(abs).copied().unwrap_or(std::ptr::null_mut());
        let live_slot = live_arr
            .and_then(|p| unsafe { (*p).as_slice().get(abs).copied() })
            .unwrap_or(std::ptr::null_mut());
        let slot = if !snapshot_slot.is_null() {
            snapshot_slot
        } else {
            live_slot
        };
        if slot.is_null() {
            continue;
        }
        ctx.set_virtualizable_entry_at(
            base + abs,
            opref,
            Value::Ref(majit_ir::GcRef(slot as usize)),
        );
    }
}

/// Merge-point handoff for `raise_continue_running_normally`.
///
/// A handler loop can carry a null saved-exception sentinel as a real live
/// operand. The box's value is the slot's value, NULL included.
pub(crate) fn flush_walk_loop_end_state_to_frame(
    ctx: &TraceCtx,
    frame: usize,
    resume_py_pc: usize,
) -> bool {
    flush_walk_end_state_to_frame_inner(ctx, frame, resume_py_pc, None, &[], true)
}

fn flush_walk_end_state_to_frame_inner(
    ctx: &TraceCtx,
    frame: usize,
    resume_py_pc: usize,
    push: Option<(PyObjectRef, usize)>,
    stack_overrides: &[(usize, PyObjectRef)],
    allow_known_null_stack: bool,
) -> bool {
    let decline = |why: &str| {
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!("[fbw-flush] DECLINE at py_pc={resume_py_pc}: {why}");
        }
        false
    };
    if frame == 0 {
        return decline("frame==0");
    }
    let Some(nlocals) = concrete_nlocals(frame) else {
        return decline("no concrete_nlocals");
    };
    let Some(info) = ctx.virtualizable_info() else {
        return decline("no virtualizable_info");
    };
    // Stack depth at the merge point from the cached forward analysis:
    // absolute vsd = stack_base + depth, stack_base = nlocals + ncells
    // = `concrete_nlocals`.
    let frame_ptr = frame as *const u8;
    let w_code =
        unsafe { *(frame_ptr.add(crate::frame_layout::PYFRAME_PYCODE_OFFSET) as *const *const ()) };
    if w_code.is_null() {
        return decline("null w_code");
    }
    let raw_code = unsafe { pyre_interpreter::w_code_get_ptr(w_code as PyObjectRef) };
    let Some(depth) = crate::liveness::liveness_for(raw_code)
        .depth_at_py_pc()
        .get(resume_py_pc)
        .copied()
    else {
        return decline("no depth_at_py_pc");
    };
    // `valuestackdepth` is the virtualizable field the interpreter
    // push/pop wrote (`emit_vsd!` / `setfield_vable_i`).  A shared
    // `dispatch_bytecode` copy's liveness table is the switch-union
    // peak (`liveness.py` `SwitchDictDescr.follow_label`); writing that
    // as vsd over-counts the live frame the residual CALL then
    // interprets.  `resume.py` `ResumeDataVirtualAdder` carries the
    // vable box; flush the same number.
    let vable_vsd = ctx.virtualizable_info().and_then(|info| {
        let idx = info.static_field_index_by_name("valuestackdepth")?;
        match ctx
            .virtualizable_box_at(idx)
            .and_then(|b| ctx.concrete_of_opref(b))
        {
            Some(Value::Int(n)) if n >= 0 => Some(n as usize),
            _ => None,
        }
    });
    let end_vsd = vable_vsd.unwrap_or(nlocals + depth as usize);
    let live = end_vsd.max(nlocals);
    let base = info.num_static_extra_boxes;
    // Validation pass first: it allocates nothing, so entry presence
    // cannot change under it.  Commit only when every live slot resolves.
    let stack_override_at = |abs: usize| -> Option<PyObjectRef> {
        stack_overrides
            .iter()
            .find_map(|&(slot, value)| (slot == abs).then_some(value))
    };
    let have_overrides = !stack_overrides.is_empty();
    for abs in 0..live {
        if abs >= nlocals && have_overrides {
            // An override is taken as authoritative, including a null one —
            // a `CALL`'s `null_or_self` is a live slot whose correct value is
            // exactly null.  `collect_call_stack_overrides` resolves each
            // slot through sources that report a null as UNRESOLVED and
            // injects the one sentinel by name, so a slot it could not
            // resolve arrives absent and declines here.
            if stack_override_at(abs).is_none() {
                return decline("stack override missing for a live slot");
            }
            continue;
        }
        let Some((opref, value)) = ctx.virtualizable_entry_at(base + abs) else {
            return decline("no shadow entry for a live slot (validation)");
        };
        // An operand-STACK slot (`abs >= nlocals`) that resolves to a NULL Ref
        // is normally an UNPOPULATED shadow slot, not a live value: the
        // virtualizable shadow tracks locals/cells faithfully but its stack
        // region is only generally valid at a merge point where the walk's
        // stack effects have settled.  A merge-point handoff can also carry a
        // real null sentinel when its recorded box proves the same concrete
        // value.  At an arbitrary mid-opcode resume pc (an
        // `abort_permanent` marker reached partway through an opcode's stack
        // build — e.g. a MAKE_FUNCTION whose LOAD_CONST'd code object the walk
        // tracked symbolically, never writing it to the shadow) those slots
        // read back NULL.  Writing NULL into a live operand-stack slot and
        // resuming there faults the interpreter (it pops NULL where a real
        // object is expected).  Decline so the legacy replay reconstructs the
        // frame from its start state instead.  A local slot may legitimately
        // be NULL (an unbound local), so this only guards the stack region.
        if abs >= nlocals && matches!(value, Value::Ref(r) if r.0 == 0) {
            // A known NULL is a proven register value: the box's concrete
            // is Ref(0), or the vable slot was stored as a live NULL
            // (`PUSH_NULL` / CALL `null_or_self`). `InputArgRef` alone is
            // not proof — that box *may* be the sentinel, and treating
            // every one as a written NULL left CALL's argument slots at
            // PY_NULL so `popvalue` asserted.
            let recorded_null = matches!(
                ctx.concrete_of_opref(opref),
                Some(Value::Ref(r)) if r.0 == 0
            ) || ctx.virtualizable_slot_stored_live_null(base + abs);
            if !allow_known_null_stack || !recorded_null {
                return decline(&format!(
                    "NULL operand-stack shadow slot (mid-expression) at abs={abs} \
                     nlocals={nlocals} depth={depth} box={opref:?}"
                ));
            }
        }
    }
    let arr_ptr = unsafe {
        *(frame_ptr.add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    // A pushed in-flight item (#32 S2) needs one slot above the `live` flushed
    // slots; require the capacity up front so a decline happens BEFORE any
    // frame mutation (all-or-nothing).
    let need = if push.is_some() { live + 1 } else { live };
    if arr_ptr.is_null() || unsafe { &*arr_ptr }.as_slice().len() < need {
        return decline("frame stack array too small / null");
    }
    // Pin every Ref before the first `w_int_new`. The shadow is not a root,
    // and a stack override copied after an earlier box is the from-space
    // address. `push`'s item is pinned for the same reason: it is stored
    // after that loop.
    let item_pin = match push {
        Some((item, _)) if !item.is_null() => Some(majit_gc::shadow_stack::OwnerRootGuard::new(
            majit_ir::GcRef(item as usize),
        )),
        _ => None,
    };
    let mut slots = Vec::with_capacity(live);
    for abs in 0..live {
        if abs >= nlocals && have_overrides {
            // The override is the authoritative caller CALL stack.  Its
            // mid-opcode slots need not exist in the virtualizable shadow.
            let ptr = stack_override_at(abs).expect("validated stack override");
            slots.push((abs, Value::Ref(majit_ir::GcRef(ptr as usize))));
        } else {
            let Some((_opref, value)) = ctx.virtualizable_entry_at(base + abs) else {
                return decline("no shadow entry for a live slot (commit)");
            };
            slots.push((abs, value));
        }
    }
    let Some(frame) = store_pinned_frame_locals(frame, &slots) else {
        return decline("frame local store failed");
    };
    let arr_ptr = unsafe {
        *((frame as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    unsafe {
        let pf = &mut *(frame as *mut PyFrame);
        pf.valuestackdepth = end_vsd;
        pf.last_instr = resume_py_pc as isize - 1;
    }
    // #32: deliver the in-flight FOR_ITER item.  The flush wrote the
    // FOR_ITER-header operand stack (the iterator on TOS) into slots
    // `0..end_vsd`; the continue arm keeps the iterator and pushes the
    // consumed item above it (codewriter FOR_ITER continue arm,
    // `opcode_for_iter` never pops the iterator), so a single write at
    // `end_vsd` lands the item where the body's first opcode expects TOS.
    // `body_pc` is the FOR_ITER `orgpc + 1`; resume there so the FOR_ITER is
    // not re-executed (which would re-advance the iterator).  The slot at
    // `end_vsd` is within capacity (the early `need = live + 1` validation).
    if let Some((item, body_pc)) = push {
        let item = item_pin
            .as_ref()
            .map(|pin| pin.get().0 as PyObjectRef)
            .unwrap_or(item);
        unsafe {
            (*arr_ptr).set_ref(end_vsd, item);
            let pf = &mut *(frame as *mut PyFrame);
            pf.valuestackdepth = end_vsd + 1;
            pf.last_instr = body_pc as isize - 1;
        }
    }
    frame_array_write_barrier(frame as *mut u8, arr_ptr);
    true
}

/// Write back ONLY the locals/cells region (absolute slots `0..nlocals`) from
/// the virtualizable shadow, leaving the operand-stack region,
/// `valuestackdepth` and `last_instr` untouched.
///
/// `virtualizable.py write_boxes` writes the whole array on every
/// force, with no way to decline: a callee handed the frame reads its
/// fastlocals straight out of the array (`pyframe.py fast2locals`), and
/// an unforced array of nulls renders as an EMPTY `f_locals` mapping — a wrong
/// answer, not a stale one.  The merge-point flush cannot carry that on its
/// own because it is all-or-nothing across the operand stack too, and a
/// mid-expression stack slot reads NULL from the shadow, declining the whole
/// write.  The locals region has no such hazard: a NULL local is a legitimate
/// unbound local.
///
/// Resume-pc authority stays with the full flush — this writes state only, so
/// the caller keeps the escape-flush undo armed and a legacy replay from the
/// trace entry still re-enters the pre-flush frame.
/// Report-only: the locals slots a shadow->frame publication is about to give a
/// different value.
///
/// A residual that writes fastlocals writes the frame the interpreter holds,
/// while the walk reads its own copy of the virtualizable, so a slot listed
/// here names a write this publication DESTROYS.  Empty unless
/// `PYRE_FBW_DEBUG_ABORT` is set, so a production build pays one bool.
fn clobbered_locals_slots(
    ctx: &TraceCtx,
    arr_ptr: *const pyre_object::FixedObjectArray,
    base: usize,
    nlocals: usize,
) -> Vec<usize> {
    if !crate::jitcode_dispatch::fbw_debug_abort_enabled() {
        return Vec::new();
    }
    (0..nlocals)
        .filter(|&abs| {
            ctx.virtualizable_entry_at(base + abs)
                .is_some_and(|(_, v)| {
                    let live = unsafe { (*arr_ptr).as_slice()[abs] };
                    live != boxed_slot_value_for_type(Type::Ref, &v)
                })
        })
        .collect()
}

pub(crate) fn flush_locals_region_to_frame(ctx: &TraceCtx, frame: usize) -> bool {
    if frame == 0 {
        return false;
    }
    let Some(nlocals) = concrete_nlocals(frame) else {
        return false;
    };
    let Some(info) = ctx.virtualizable_info() else {
        return false;
    };
    let base = info.num_static_extra_boxes;
    // Validation pass first: it allocates nothing, so a missing entry leaves
    // the frame untouched (same all-or-nothing discipline as the full flush).
    // `Value::Void` is the shadow's "no concrete half" sentinel, not a NULL
    // local: writing it back would box to `PY_NULL` and DESTROY the slot the
    // walk is holding in a register.  Decline instead.
    //
    // `Ref(NO_CONCRETE)` is the same answer in the other representation — "the
    // shadow has no concrete pointer for this slot" — and it is worse to write
    // back, because `boxed_slot_value_for_type` maps `Ref(r)` straight to
    // `r.as_usize()`: the slot would receive `usize::MAX - 1` as if it were an
    // object pointer.
    for abs in 0..nlocals {
        match ctx.virtualizable_entry_at(base + abs) {
            Some((_, Value::Void)) | None => return false,
            Some((_, Value::Ref(gc))) if gc == majit_ir::GcRef::NO_CONCRETE => return false,
            Some(_) => {}
        }
    }
    let frame_ptr = frame as *const u8;
    let arr_ptr = unsafe {
        *(frame_ptr.add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    if arr_ptr.is_null() || unsafe { &*arr_ptr }.as_slice().len() < nlocals {
        return false;
    }
    let clobbered = clobbered_locals_slots(ctx, arr_ptr, base, nlocals);
    let mut slots = Vec::with_capacity(nlocals);
    for abs in 0..nlocals {
        let Some((_opref, value)) = ctx.virtualizable_entry_at(base + abs) else {
            return false;
        };
        slots.push((abs, value));
    }
    if store_pinned_frame_locals(frame, &slots).is_none() {
        return false;
    }
    if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
        eprintln!("[fbw-flush] locals-region written: nlocals={nlocals} clobbered={clobbered:?}");
    }
    true
}

/// `Value::Void` and `Ref(NO_CONCRETE)` are not values to write over a slot.
pub(crate) fn concrete_frame_local_is_writable(value: &Value) -> bool {
    if matches!(value, Value::Void) {
        return false;
    }
    !matches!(value, Value::Ref(gc) if *gc == majit_ir::GcRef::NO_CONCRETE)
}

/// One shadow slot held across a boxing loop.
///
/// `Ref` pins are owner-roots for the whole loop. `w_int_new` and
/// `w_float_new` minor-collect. The virtualizable shadow is not a root,
/// and after the nursery reset a from-space address no longer forwards, so
/// a later store must read the pin rather than the shadow word.
enum PinnedFrameLocal {
    /// `PY_NULL`, a real null `Ref`, or the `NO_CONCRETE` sentinel. The
    /// sentinel is not a root: pinning it would hand the collector a
    /// non-object.
    Word {
        abs: usize,
        word: PyObjectRef,
    },
    Ref {
        abs: usize,
        pin: majit_gc::shadow_stack::OwnerRootGuard,
    },
    Int {
        abs: usize,
        value: i64,
    },
    Float {
        abs: usize,
        value: f64,
    },
}

impl PinnedFrameLocal {
    fn abs(&self) -> usize {
        match self {
            PinnedFrameLocal::Word { abs, .. }
            | PinnedFrameLocal::Ref { abs, .. }
            | PinnedFrameLocal::Int { abs, .. }
            | PinnedFrameLocal::Float { abs, .. } => *abs,
        }
    }
}

fn pin_frame_local_slots(slots: &[(usize, Value)]) -> Vec<PinnedFrameLocal> {
    slots
        .iter()
        .copied()
        .map(|(abs, value)| match value {
            Value::Void => PinnedFrameLocal::Word { abs, word: PY_NULL },
            Value::Ref(referent) if referent == majit_ir::GcRef::NO_CONCRETE => {
                PinnedFrameLocal::Word {
                    abs,
                    word: referent.as_usize() as PyObjectRef,
                }
            }
            Value::Ref(referent) if referent.is_null() => {
                PinnedFrameLocal::Word { abs, word: PY_NULL }
            }
            Value::Ref(referent) => PinnedFrameLocal::Ref {
                abs,
                pin: majit_gc::shadow_stack::OwnerRootGuard::new(referent),
            },
            Value::Int(value) => PinnedFrameLocal::Int { abs, value },
            Value::Float(value) => PinnedFrameLocal::Float { abs, value },
        })
        .collect()
}

fn write_frame_local_word(frame_now: usize, abs: usize, word: PyObjectRef) -> bool {
    if frame_now == 0 {
        return false;
    }
    // GCREF local reloaded after a collecting call: `OwnerRootGuard` then `current_live_frame_array`.
    let Some((frame_now, arr_ptr)) = current_live_frame_array(frame_now) else {
        return false;
    };
    // A reused nursery slot's forwarding word is the debug fill. That
    // address is not a live object; writing through it faults.
    // `gc_owns_object` is also false when no collector exists, which is
    // the host-frame path `PyFrame::new` tests use; refuse only while a
    // backend is live and does not own the frame.
    if majit_gc::gc_owns_object_hook_installed() && !majit_gc::gc_owns_object(frame_now) {
        return false;
    }
    if unsafe { &*arr_ptr }.as_slice().len() <= abs {
        return false;
    }
    unsafe {
        (*arr_ptr).set_ref(abs, word);
    }
    frame_array_write_barrier(frame_now as *mut u8, arr_ptr);
    true
}

/// Store shadow locals, pinning every live `Ref` before the first box.
///
/// Returns the frame's address after those collections. `None` when `frame`
/// is null or a slot does not fit the array. Callers that skip `Void` or
/// `NO_CONCRETE` must filter `slots` first: this writes both, matching
/// [`boxed_slot_value_for_type`].
pub(crate) fn store_pinned_frame_locals(frame: usize, slots: &[(usize, Value)]) -> Option<usize> {
    if frame == 0 {
        return None;
    }
    let frame_pin = majit_gc::shadow_stack::OwnerRootGuard::new(majit_ir::GcRef(frame));
    let pinned = pin_frame_local_slots(slots);
    for local in &pinned {
        let word = match local {
            PinnedFrameLocal::Word { word, .. } => *word,
            PinnedFrameLocal::Ref { pin, .. } => pin.get().0 as PyObjectRef,
            PinnedFrameLocal::Int { value, .. } => w_int_new(*value),
            PinnedFrameLocal::Float { value, .. } => pyre_object::floatobject::w_float_new(*value),
        };
        if !write_frame_local_word(frame_pin.get().0, local.abs(), word) {
            return None;
        }
    }
    Some(frame_pin.get().0)
}

/// How many operands the CALL at `call_py_pc` sits on top of: the caller's
/// static stack height there minus the call's own `[callable, null_or_self,
/// args...]`.  Zero for a statement-position call, positive for an
/// expression-position one (`total += f(x)` keeps `total` below the call).
/// `None` when the two disagree, i.e. the residual's operand list does not
/// model this call shape.
pub(crate) fn outer_call_operands_below(
    frame: usize,
    call_py_pc: usize,
    post_call_py_pc: usize,
    call_stack_len: usize,
) -> Option<usize> {
    // `try_commit_midbody_abort_inner` calls this before its own
    // `cf_addr == 0` decline, so guard here rather than relying on callers to
    // order their checks — matching `can_flush_walk_end_state_after_outer_call`.
    if frame == 0 {
        return None;
    }
    let frame_ptr = frame as *const u8;
    let w_code =
        unsafe { *(frame_ptr.add(crate::frame_layout::PYFRAME_PYCODE_OFFSET) as *const *const ()) };
    if w_code.is_null() {
        return None;
    }
    let raw_code = unsafe { pyre_interpreter::w_code_get_ptr(w_code as PyObjectRef) };
    if raw_code.is_null() {
        return None;
    }
    let depths = crate::liveness::liveness_for(raw_code).depth_at_py_pc();
    let at_call = usize::from(depths.get(call_py_pc).copied()?);
    let after_call = usize::from(depths.get(post_call_py_pc).copied()?);
    let below = at_call.checked_sub(call_stack_len)?;
    // The call leaves exactly one value where its operands were.
    (after_call == below + 1).then_some(below)
}

/// Allocation-free preflight for the post-CALL delivery. Every gate is checked
/// before the rebuilt callee runs, so a later decline cannot replay effects the
/// plain interpreter already committed.
///
/// `below` is [`outer_call_operands_below`]'s slice of the caller's operand
/// stack — empty for a statement-position call.  Leg 4's payload records only
/// the call's own operand count, so an expression-position call declines
/// and WalkAbort continues the live framestack.
pub(crate) fn can_flush_walk_end_state_after_outer_call(
    ctx: &TraceCtx,
    frame: usize,
    call_py_pc: usize,
    post_call_py_pc: usize,
    call_stack_len: usize,
    below: &[PyObjectRef],
) -> bool {
    if frame == 0 {
        return false;
    }
    let Some(nlocals) = concrete_nlocals(frame) else {
        return false;
    };
    let Some(info) = ctx.virtualizable_info() else {
        return false;
    };
    let frame_ptr = frame as *const u8;
    let w_code =
        unsafe { *(frame_ptr.add(crate::frame_layout::PYFRAME_PYCODE_OFFSET) as *const *const ()) };
    if w_code.is_null() {
        return false;
    }
    let raw_code = unsafe { pyre_interpreter::w_code_get_ptr(w_code as PyObjectRef) };
    if raw_code.is_null() {
        return false;
    }
    let Some(want_below) =
        outer_call_operands_below(frame, call_py_pc, post_call_py_pc, call_stack_len)
    else {
        return false;
    };
    if want_below != below.len() {
        return false;
    }
    // `below` is not restricted to ordinary Python object pointers.  CPython
    // 3.14 LOAD_SPECIAL leaves `[exit_func, NULL]` below the body of a `with`
    // statement, and a nested CALL therefore legitimately carries that NULL
    // through this post-CALL handoff.  The carrier has already proved every
    // slot before it becomes a raw `PyObjectRef`: NULL is admitted only from
    // an inline `ConstPtr(NULL)` (RPython history.py `CONST_NULL`) or the
    // CALL layout's named null-or-self slot.  Rejecting it here collapses that
    // distinction again and forces the effectful callee prologue to replay.
    let base = info.num_static_extra_boxes;
    if let Some(abs) = (0..nlocals).find(|&abs| ctx.virtualizable_entry_at(base + abs).is_none()) {
        if crate::jitcode_dispatch::fbw_debug_abort_enabled() {
            eprintln!("[after-call] outer local {abs} has no shadow entry");
        }
        return false;
    }
    let arr_ptr = unsafe {
        *(frame_ptr.add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    if arr_ptr.is_null() || unsafe { &*arr_ptr }.as_slice().len() < nlocals + below.len() + 1 {
        return false;
    }
    // `flush_walk_end_state_after_outer_call` still calls
    // `write_back_outer_locals` after the callee returns. Prove that publish
    // target here so the only remaining post-run failure is
    // `store_pinned_frame_locals` after a collection moved the outer frame to
    // an address the GC no longer owns — that case commits AfterApplied
    // rather than replaying.
    can_write_back_outer_locals(ctx, frame)
}

/// Take a copy of `frame`'s locals so a caller that publishes over them can put
/// the frame back exactly as it found it.  Returned as raw words: boxing a slot
/// during the publish can collect, so the copy has to be registered as resume
/// roots (`push_resume_ref_roots`) for the duration.
///
/// Restoring the FRAME is not the same as undoing the drive.  This and
/// [`capture_frame_scalars`] together cover the whole mutable virtualizable
/// surface — the only vable fields with a production emit site are `last_instr`
/// (index 0) and `valuestackdepth` (2), plus this array; `setfield_vable_r`/`_f`
/// have dispatch arms and no emitter.  A decline taken after
/// `drive_single_frame_blackhole` still leaves every heap effect the region's
/// residual calls made, and the replay repeats them — measured on
/// `getframe_root_loop_force_blackhole_crn_nonidempotent` as one extra list
/// entry per declined drive while the locals came back correct.  So this is an
/// undo for PRE-drive failures; it does not license a post-drive one.
///
/// Upstream needs no counterpart. `resume.py`'s virtualizable write-back
/// (`VirtualizableInfo.write_from_resume_data`) runs on a per-call `MIFrame`
/// whose values RPython's GC sees through ordinary object references, so the
/// question of publishing over a live frame and taking it back never arises;
/// carrying the old slots as raw words, and rooting them by hand, is what
/// replaces that ownership.
pub(crate) fn capture_frame_locals(frame: usize) -> Option<Vec<i64>> {
    if frame == 0 {
        return None;
    }
    let nlocals = concrete_nlocals(frame)?;
    let arr_ptr = unsafe {
        *((frame as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    if arr_ptr.is_null() {
        return None;
    }
    let slots = unsafe { &*arr_ptr }.as_slice();
    if slots.len() < nlocals {
        return None;
    }
    Some(slots[..nlocals].iter().map(|&o| o as i64).collect())
}

/// Put back what [`capture_frame_locals`] took.
pub(crate) fn restore_frame_locals(frame: usize, saved: &[i64]) {
    if frame == 0 {
        return;
    }
    let arr_ptr = unsafe {
        *((frame as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    if arr_ptr.is_null() {
        return;
    }
    let len = unsafe { &*arr_ptr }.as_slice().len();
    for (abs, &value) in saved.iter().enumerate().take(len) {
        unsafe {
            (*arr_ptr).set_ref(abs, value as usize as PyObjectRef);
        }
    }
    frame_array_write_barrier(frame as *mut u8, arr_ptr);
}

/// The active operand-stack half that must be published to the live
/// virtualizable before an overlong trace is continued in the blackhole.
///
/// RPython has no separate copy step here: `convert_and_run_from_pyjitpl`
/// copies the already-advanced MIFrame, whose red virtualizable is the one
/// frame object carrying that call's locals and stack. Portal/bridge walks
/// trace that same live object (`initialize_virtualizable` / `read_boxes`).
/// The raw Ref words are exposed as a mutable slice because publishing
/// locals can allocate; callers root the slice so nursery forwarding is
/// reflected before the stack is stored.
pub(crate) struct CapturedFrameStack {
    stack_base: usize,
    scalars: FrameScalars,
    roots: Vec<i64>,
}

impl CapturedFrameStack {
    pub(crate) fn roots_mut(&mut self) -> &mut [i64] {
        self.roots.as_mut_slice()
    }

    /// Diagnostic copy of the captured slots.
    pub(crate) fn roots_snapshot(&self) -> Vec<i64> {
        self.roots.clone()
    }
}

fn frame_stack_transfer_shape(
    snapshot: usize,
    live_frame: usize,
) -> Option<(
    usize,
    usize,
    *const pyre_object::FixedObjectArray,
    *mut pyre_object::FixedObjectArray,
)> {
    if snapshot == 0 || live_frame == 0 {
        return None;
    }
    let snapshot_base = concrete_nlocals(snapshot)?;
    let live_base = concrete_nlocals(live_frame)?;
    if snapshot_base != live_base {
        return None;
    }
    let snapshot_depth = concrete_stack_depth(snapshot)?;
    if snapshot_depth < snapshot_base {
        return None;
    }
    let snapshot_arr = unsafe {
        *((snapshot as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *const pyre_object::FixedObjectArray)
    };
    let live_arr = unsafe {
        *((live_frame as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    if snapshot_arr.is_null()
        || live_arr.is_null()
        || unsafe { &*snapshot_arr }.as_slice().len() < snapshot_depth
        || unsafe { &*live_arr }.as_slice().len() < snapshot_depth
    {
        return None;
    }
    Some((snapshot_base, snapshot_depth, snapshot_arr, live_arr))
}

/// Allocation-free preflight for [`capture_frame_stack_for_publish`].
pub(crate) fn can_publish_frame_stack(snapshot: usize, live_frame: usize) -> bool {
    frame_stack_transfer_shape(snapshot, live_frame).is_some()
}

/// Copy the live virtualizable's active operand stack into a rootable carrier.
/// The destination is checked at capture time and checked again at commit, so
/// no partial stack is ever published if frame identity or layout changes.
pub(crate) fn capture_frame_stack_for_publish(
    snapshot: usize,
    live_frame: usize,
) -> Option<CapturedFrameStack> {
    let (stack_base, stack_depth, snapshot_arr, _) =
        frame_stack_transfer_shape(snapshot, live_frame)?;
    let slots = unsafe { &*snapshot_arr }.as_slice();
    Some(CapturedFrameStack {
        stack_base,
        scalars: capture_frame_scalars(snapshot)?,
        roots: slots[stack_base..stack_depth]
            .iter()
            .map(|&value| value as i64)
            .collect(),
    })
}

/// Build the same carrier from the virtualizable's live operand stack at the
/// latched jitcode pc.
///
/// The virtualizable's scalars are published as they are
/// (`synchronize_virtualizable`): no liveness or owning-instruction filter.
pub(crate) fn capture_frame_stack_from_vable(
    live_frame: usize,
    stack: &[PyObjectRef],
    valuestackdepth: usize,
    last_instr: isize,
) -> Option<CapturedFrameStack> {
    let stack_base = concrete_nlocals(live_frame)?;
    if valuestackdepth != stack_base + stack.len() {
        return None;
    }
    let live_arr = unsafe {
        *((live_frame as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *const pyre_object::FixedObjectArray)
    };
    if live_arr.is_null() || unsafe { &*live_arr }.as_slice().len() < valuestackdepth {
        return None;
    }
    Some(CapturedFrameStack {
        stack_base,
        scalars: FrameScalars {
            last_instr,
            valuestackdepth,
        },
        roots: stack.iter().map(|&value| value as i64).collect(),
    })
}

/// Commit a captured post-step operand stack and its Python-frame coordinate
/// to the live red frame.  This performs no allocation: once the caller has
/// published locals and reached this point, the blackhole handoff is
/// irrevocable.
pub(crate) fn publish_captured_frame_stack(
    live_frame: usize,
    captured: &CapturedFrameStack,
) -> bool {
    let Some(live_base) = concrete_nlocals(live_frame) else {
        return false;
    };
    if live_base != captured.stack_base
        || captured.scalars.valuestackdepth != live_base + captured.roots.len()
    {
        return false;
    }
    let live_arr = unsafe {
        *((live_frame as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    if live_arr.is_null()
        || unsafe { &*live_arr }.as_slice().len() < captured.scalars.valuestackdepth
    {
        return false;
    }
    unsafe {
        for (offset, &value) in captured.roots.iter().enumerate() {
            (*live_arr).set_ref(live_base + offset, value as usize as PyObjectRef);
        }
    }
    restore_frame_scalars(live_frame, captured.scalars);
    frame_array_write_barrier(live_frame as *mut u8, live_arr);
    true
}

/// The scalar half of the frame image [`capture_frame_locals`] covers.
#[derive(Clone, Copy)]
pub(crate) struct FrameScalars {
    last_instr: isize,
    valuestackdepth: usize,
}

/// Take the two frame words a blackhole drive moves as it replays.  It reaches
/// them through `setfield_vable_i` against the frame register, which is the
/// live frame, so a caller that may still hand that frame back to the
/// interpreter has to take these beside the slots: the interpreter derives its
/// next opcode from `last_instr + 1`, and reads the operand stack at
/// `valuestackdepth`.  Restoring only the locals leaves the two disagreeing.
pub(crate) fn capture_frame_scalars(frame: usize) -> Option<FrameScalars> {
    if frame == 0 {
        return None;
    }
    Some(FrameScalars {
        last_instr: unsafe {
            *((frame + crate::frame_layout::PYFRAME_LAST_INSTR_OFFSET) as *const isize)
        },
        valuestackdepth: concrete_stack_depth(frame)?,
    })
}

/// Put back what [`capture_frame_scalars`] took.
pub(crate) fn restore_frame_scalars(frame: usize, saved: FrameScalars) {
    if frame == 0 {
        return;
    }
    unsafe {
        *((frame + crate::frame_layout::PYFRAME_LAST_INSTR_OFFSET) as *mut isize) =
            saved.last_instr;
    }
    set_concrete_stack_depth(frame, saved.valuestackdepth);
}

/// Materialize the outer frame's locals from the virtualizable shadow.
/// Callers must run their complete preflight before executing a rebuilt
/// callee; after that point a failure would make replay unsafe.
fn outer_locals_publish_target(
    ctx: &TraceCtx,
    frame: usize,
) -> Option<(usize, *mut pyre_object::FixedObjectArray, usize)> {
    if frame == 0 {
        return None;
    }
    let Some(nlocals) = concrete_nlocals(frame) else {
        return None;
    };
    let Some(info) = ctx.virtualizable_info() else {
        return None;
    };
    let frame_ptr = frame as *mut u8;
    let arr_ptr = unsafe {
        *(frame_ptr.add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    if arr_ptr.is_null() || unsafe { &*arr_ptr }.as_slice().len() < nlocals {
        return None;
    }
    let base = info.num_static_extra_boxes;
    // Every slot has to resolve before the first store, the way the merge-point
    // flush validates ahead of its commit loop: bailing partway through leaves
    // the frame carrying a mix of walk-current and pre-walk locals, which is
    // neither of the two states a caller can recover from.
    if (0..nlocals).any(|abs| ctx.virtualizable_entry_at(base + abs).is_none()) {
        return None;
    }
    Some((nlocals, arr_ptr, base))
}

/// Read-only half of [`write_back_outer_locals`].
///
/// `ABORT_TOO_LONG` has already executed the current opcode when it decides to
/// stop tracing. It uses this census before publishing a blackhole image so a
/// later adoption cannot decline into trace-entry replay after those effects.
pub(crate) fn can_write_back_outer_locals(ctx: &TraceCtx, frame: usize) -> bool {
    outer_locals_publish_target(ctx, frame).is_some()
}

pub(crate) fn write_back_outer_locals(ctx: &TraceCtx, frame: usize) -> bool {
    let Some((nlocals, _arr_ptr, base)) = outer_locals_publish_target(ctx, frame) else {
        return false;
    };
    // One pin covers every shadow ref. A per-slot box collects in between
    // and the next ref is then a from-space address.
    let mut slots = Vec::with_capacity(nlocals);
    for abs in 0..nlocals {
        let (_opref, value) = ctx
            .virtualizable_entry_at(base + abs)
            .expect("outer-locals target was completely preflighted");
        slots.push((abs, value));
    }
    let Some(frame) = store_pinned_frame_locals(frame, &slots) else {
        return false;
    };
    let arr_ptr = unsafe {
        *((frame as *const u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    frame_array_write_barrier(frame as *mut u8, arr_ptr);
    true
}

/// `_setup_return_value_r` parity for the outer half of a two-frame abort:
/// install the rebuilt callee's return value and resume after the CALL.
pub(crate) fn flush_walk_end_state_after_outer_call(
    ctx: &TraceCtx,
    frame: usize,
    call_py_pc: usize,
    post_call_py_pc: usize,
    call_stack_len: usize,
    below: &[PyObjectRef],
    retval: PyObjectRef,
) -> bool {
    if !can_flush_walk_end_state_after_outer_call(
        ctx,
        frame,
        call_py_pc,
        post_call_py_pc,
        call_stack_len,
        below,
    ) {
        return false;
    }
    let Some(nlocals) = concrete_nlocals(frame) else {
        return false;
    };
    let frame_ptr = frame as *mut u8;
    let arr_ptr = unsafe {
        *(frame_ptr.add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    // Restore the operands the CALL sat on top of, then land the
    // nursery-resident result above them, arming the barrier before
    // `write_back_outer_locals` boxes locals (an allocation that can
    // collect the just-stored refs if the array is not remembered).
    unsafe {
        if (*arr_ptr).as_slice().len() < nlocals + below.len() + 1 {
            return false;
        }
        for (i, &value) in below.iter().enumerate() {
            (*arr_ptr).set_ref(nlocals + i, value);
        }
        (*arr_ptr).set_ref(nlocals + below.len(), retval);
    }
    frame_array_write_barrier(frame as *mut u8, arr_ptr);
    if !write_back_outer_locals(ctx, frame) {
        return false;
    }
    // The locals box can move the array. The frame field now names the
    // survivor; the pointer captured above names the corpse.
    let arr_ptr = unsafe {
        *((frame as *mut u8).add(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            as *const *mut pyre_object::FixedObjectArray)
    };
    unsafe {
        let pf = &mut *(frame as *mut PyFrame);
        pf.valuestackdepth = nlocals + below.len() + 1;
        pf.last_instr = post_call_py_pc as isize - 1;
    }
    frame_array_write_barrier(frame as *mut u8, arr_ptr);
    true
}

pub(crate) fn looks_like_heap_ref(value: PyObjectRef) -> bool {
    let addr = value as usize;
    let word_align = std::mem::align_of::<usize>() - 1;
    addr >= 0x1_0000 && addr < ((1u64 << 56) as usize) && (addr & word_align) == 0
}

pub(crate) fn extract_concrete_typed_value(slot_type: Type, value: PyObjectRef) -> Value {
    match slot_type {
        Type::Int => {
            if value.is_null() {
                Value::Int(0)
            } else if looks_like_heap_ref(value) && unsafe { is_int(value) } {
                Value::Int(unsafe { w_int_get_value(value) })
            } else {
                Value::Int(value as i64)
            }
        }
        Type::Float => {
            if value.is_null() {
                Value::Float(0.0)
            } else if looks_like_heap_ref(value) && unsafe { is_float(value) } {
                Value::Float(unsafe { pyre_object::floatobject::w_float_get_value(value) })
            } else {
                Value::Float(f64::from_bits(value as u64))
            }
        }
        Type::Ref | Type::Void => Value::Ref(majit_ir::GcRef(value as usize)),
    }
}

pub(crate) fn concrete_slot_types(
    frame: usize,
    num_locals: usize,
    valuestackdepth: usize,
) -> Vec<Type> {
    let stack_only = valuestackdepth.saturating_sub(num_locals);
    let mut types = Vec::with_capacity(num_locals + stack_only);
    for idx in 0..num_locals {
        types.push(
            concrete_stack_value(frame, idx)
                .map(concrete_virtualizable_slot_type)
                .unwrap_or(Type::Ref),
        );
    }
    for stack_idx in 0..stack_only {
        types.push(
            concrete_stack_value(frame, num_locals + stack_idx)
                .map(concrete_virtualizable_slot_type)
                .unwrap_or(Type::Ref),
        );
    }
    types
}

impl PyreMeta {
    /// Heap capacity of `locals_cells_stack_w`, distinct from the live
    /// `valuestackdepth`.
    pub fn array_stack_only_depth(&self) -> usize {
        self.array_capacity.saturating_sub(self.num_locals)
    }
}

/// virtualizable.py `lst[j] = reader.load_next_value_of_type(ARRAYITEMTYPE)`:
/// pyre's `locals_cells_stack_w` array item type is GCREF, so every write to
/// a frame slot must produce a boxed PyObjectRef regardless of the label's
/// argument type (a Body-Label Int OpRef still stores a W_IntObject in the
/// array). `slot_type` is retained for call-site symmetry but no longer
/// gates the boxing decision.
pub(crate) fn boxed_slot_value_for_type(_slot_type: Type, value: &Value) -> PyObjectRef {
    match value {
        Value::Int(v) => w_int_new(*v),
        Value::Float(v) => pyre_object::floatobject::w_float_new(*v),
        Value::Ref(r) => r.as_usize() as PyObjectRef,
        Value::Void => PY_NULL,
    }
}

pub(crate) fn fail_arg_opref_for_typed_value(ctx: &mut TraceCtx, value: Value) -> OpRef {
    match value {
        Value::Int(v) => ctx.const_int(v),
        Value::Float(v) => ctx.const_int(v.to_bits() as i64),
        Value::Ref(r) => ctx.const_ref(r.as_usize() as i64),
        Value::Void => ctx.const_ref(PY_NULL as i64),
    }
}

/// `pyjitpl.py MIFrame.copy_constants` line-by-line port.
///
/// ```python
/// def copy_constants(self, registers, constants, targetindex, ConstClass):
///     num_regs_and_consts = targetindex + len(constants)
///     if registers is None or len(registers) < num_regs_and_consts:
///         registers = [missing] * num_regs_and_consts
///     elif not we_are_translated():
///         for i in range(len(registers)):
///             registers[i] = missing
///     for i in range(len(constants)):
///         registers[targetindex] = ConstClass(constants[i])
///         targetindex += 1
///     return registers
/// ```
///
/// `ConstClass(constants[i])` is supplied as the closure `mint`. The
/// `elif not we_are_translated()` debug wipe is upstream-only
/// (translation-time fill of stale slots with `missing`); pyre always
/// runs the translated path. `MIFrame.setup` can be re-invoked on
/// `free_frames_list` reused frames (`pyjitpl.py`), and each call
/// re-mints `ConstClass(constants[i])` unconditionally — the fill loop
/// here matches that.
///
/// TODOs (pre-main divergences kept for now):
///
/// 1. Grow-in-place via `resize(num_regs_and_consts, NONE)` instead of
///    full replacement `[missing] * num_regs_and_consts` (the
///    `if registers is None or len(registers) < ...` arm at
///    `pyjitpl.py`). Convergence is blocked by Adaptation 2 below:
///    callers like `trace_opcode.rs` push callee args into
///    `sym.registers_r[0..args.len()]` BEFORE invoking this helper, and
///    a full replacement would zero those slots. Migrating to
///    full-replace requires reordering the trace_opcode callee setup
///    so the regalloc-color slot writes happen after
///    `setup_kind_register_banks`, plus matching opcode-dispatch reads
///    against the post-color slots rather than sequential
///    `[0..nlocals)`. That is a multi-file restructuring outside the
///    scope of this helper.
///
/// 2. `registers_r` carries both pyre's semantic locals/stack mirror
///    AND the post-regalloc-color Ref bank (see the wider doc on
///    `setup_kind_register_banks` below). RPython's `registers_r` is a
///    pure kind-specific Ref bank — semantic locals go through
///    opcode-dispatch reads of `registers_r[color]`. Pyre's dual-role
///    is what makes Adaptation 1 load-bearing; retiring one entails
///    retiring both.
///
/// 3. Ref constants land via `ctx.const_ref(val)` — a plain Ref
///    constant — instead of upstream's `ConstPtrJitCode` subclass
///    (`history.py`) that carries an `opencoder_index = -1`
///    cache field. Upstream uses that field to fast-path the trace
///    encoder's pointer dedup at `opencoder.py _cached_const_ptr
///    _cached_const_ptr` (over its `_refs_dict`). Pyre lacks the
///    per-instance cache: every `ctx.const_ref(val)` mints a fresh
///    inline constant OpRef (`TraceCtx::const_ref` returns an
///    `OpRef::const_ptr` — no HashMap-keyed dedup at this
///    layer). The two upstream dedup layers exist independently in
///    pyre:
///      - **Trace encoding** (port of `opencoder.py
///        _cached_const_ptr`): `opencoder.rs`'s `_encode_ptr` dedups
///        by address via `_refs_dict: HashMap<u64, u32>`, mirroring
///        upstream's `_refs_dict` lookup. The
///        `ConstPtrJitCode.opencoder_index` cache that bypasses the
///        dict has no pyre counterpart, but the underlying dedup is
///        preserved.
///      - **Resume-data numbering** (port of `resume.py:148-181
///        ResumeDataLoopMemo.large_ints / .refs`):
///        `resume.rs::ResumeDataLoopMemo`'s `large_ints` / `refs`
///        memo separately dedups constants when assigning
///        resume numbering tags.
trait ConstantRegisters {
    fn len(&self) -> usize;
    fn resize(&mut self, len: usize, value: OpRef);
    fn set(&mut self, index: usize, value: OpRef);
}

impl ConstantRegisters for Vec<OpRef> {
    fn len(&self) -> usize {
        Vec::len(self)
    }
    fn resize(&mut self, len: usize, value: OpRef) {
        Vec::resize(self, len, value);
    }
    fn set(&mut self, index: usize, value: OpRef) {
        self[index] = value;
    }
}

impl ConstantRegisters for crate::jitcode_dispatch::RegisterList {
    fn len(&self) -> usize {
        Self::len(self)
    }
    fn resize(&mut self, len: usize, value: OpRef) {
        Self::resize(self, len, value);
    }
    fn set(&mut self, index: usize, value: OpRef) {
        Self::set(self, index, value);
    }
}

fn copy_constants<T, F>(
    registers: &mut impl ConstantRegisters,
    constants: impl ExactSizeIterator<Item = T>,
    targetindex: usize,
    mut mint: F,
) where
    F: FnMut(T) -> OpRef,
{
    let num_regs_and_consts = targetindex + constants.len();
    if registers.len() < num_regs_and_consts {
        registers.resize(num_regs_and_consts, OpRef::NONE);
    }
    for (i, val) in constants.enumerate() {
        registers.set(targetindex + i, mint(val));
    }
}

impl PyreSym {
    /// Address of the tracing virtualizable after any minor that ran since
    /// [`Self::bind_concrete_vable_ptr`].
    pub(crate) fn concrete_vable_ptr(&self) -> *mut u8 {
        if let Some(root) = self.concrete_vable_root.inner.as_ref() {
            let now = root.get().0;
            if now != 0 {
                return now as *mut u8;
            }
        }
        self.concrete_vable_raw
    }

    /// Bind the tracing virtualizable to a frame the caller holds live now.
    ///
    /// A GC-owned frame is held in a root, so [`Self::concrete_vable_ptr`]
    /// follows it across later minors.
    pub(crate) fn bind_concrete_vable_ptr(&mut self, value: *mut u8) {
        self.concrete_vable_raw = value;
        let addr = value as usize;
        if addr == 0 || !majit_gc::gc_owns_object(addr) {
            self.concrete_vable_root.inner = None;
            return;
        }
        // Extra-area walks hold `lock_mutator_registry`; planting here
        // would call `mutator_is_registered` and deadlock.  Refresh a root
        // that is already planted, as `publish_live_vable_frame` does.
        if !majit_gc::shadow_stack::mutator_is_registered() {
            if let Some(root) = self.concrete_vable_root.inner.as_ref() {
                root.set(majit_ir::GcRef(addr));
            }
            return;
        }
        if let Some(root) = self.concrete_vable_root.inner.as_ref() {
            root.set(majit_ir::GcRef(addr));
        } else {
            self.concrete_vable_root.inner = Some(majit_gc::shadow_stack::OwnerRootGuard::new(
                majit_ir::GcRef(addr),
            ));
        }
    }

    /// Store an address without rooting it.  For a seed that may already
    /// name a reused nursery slot, and for frames the GC does not own.
    pub(crate) fn set_concrete_vable_ptr_unrooted(&mut self, value: *mut u8) {
        self.concrete_vable_raw = value;
        self.concrete_vable_root.inner = None;
    }

    /// Address of the live virtualizable after any minor that ran since
    /// [`Self::publish_live_vable_frame`].
    pub(crate) fn current_live_vable_frame(&self) -> usize {
        self.live_vable_frame_root
            .current(self.live_vable_frame_addr)
    }

    /// Frame whose `locals_cells_stack_w` a bridge seed writes.
    ///
    /// Prefers [`Self::current_live_vable_frame`] so a minor during
    /// resume decode cannot leave [`Self::concrete_vable_ptr`] on a
    /// reused nursery corpse.
    pub(crate) fn vable_frame_for_array(&self) -> usize {
        let live = self.current_live_vable_frame();
        if live != 0 {
            live
        } else {
            self.concrete_vable_ptr() as usize
        }
    }

    fn publish_live_vable_frame(&mut self, value: usize) {
        self.live_vable_frame_addr = self.live_vable_frame_root.publish(value);
    }

    pub(crate) fn new_uninit(frame: OpRef) -> Self {
        Self {
            frame,
            execution_context: OpRef::NONE,
            symbolic_local_types: Vec::new(),
            symbolic_stack_types: Vec::new(),
            pending_next_instr: None,
            locals_cells_stack_array_ref: OpRef::NONE,
            valuestackdepth: 0,
            nlocals: 0,
            bridge_local_oprefs: Default::default(),
            bridge_stack_oprefs: Default::default(),
            bridge_walk_entry_pc: None,
            bridge_walk_entry_jitcode_index: -1,
            bridge_registers_r: Default::default(),
            bridge_local_types: None,
            vable_last_instr: OpRef::NONE,
            vable_pycode: OpRef::NONE,
            vable_valuestackdepth: OpRef::NONE,
            vable_debugdata: OpRef::NONE,
            frame_w_globals: OpRef::NONE,
            vable_array_base: None,
            is_active_vable_owner: false,
            concrete_locals: Vec::new(),
            concrete_stack: Vec::new(),
            jitcode: null_jitcode() as *const JitCode,
            is_function_entry_trace: false,
            concrete_execution_context: std::ptr::null(),
            concrete_vable_raw: std::ptr::null_mut(),
            concrete_vable_root: OwnerRoot::default(),
            live_vable_frame_addr: 0,
            live_vable_frame_root: OwnerRoot::default(),
            last_exc_value: Default::default(),
            class_of_last_exc_is_const: false,
            last_exc_box: OpRef::NONE,
            current_exc_value: std::rc::Rc::new(std::cell::Cell::new(
                pyre_interpreter::eval::get_current_exception(),
            )),
            current_exc_box: OpRef::NONE,
            exception_roots: crate::trace::ArmedExceptionRoots::default(),
            // RPython pyjitpl.py setup init: registers_X[i] = CONST_NULL for
            // i in num_regs. Sized lazily here — `setup_kind_register_banks`
            // resizes `registers_i` / `registers_f` once the owning JitCode is
            // bound. `registers_r` continues to be driven by the existing
            // semantic-slot logic; the encoder is not yet rewired to
            // per-bank reads for `registers_r`.
            registers_i: Vec::new(),
            registers_r: Default::default(),
            registers_f: Vec::new(),
        }
    }

    /// `pyjitpl.py MIFrame.setup` parity for the per-kind register
    /// files. Sizes `registers_i` and `registers_f` to
    /// `num_regs_and_consts_X`, matching the RPython MIFrame layout where
    /// each bank holds the post-regalloc-color register slots followed by
    /// the constant pool entries. The leading `num_regs_X` slots stay
    /// `OpRef::NONE` (RPython's `CONST_NULL` placeholder); the trailing
    /// `[num_regs_X..num_regs_and_consts_X)` slots are filled with the
    /// constant-pool OpRefs in `pyjitpl.py copy_constants` order:
    ///   - `registers_i[num_regs_i + i]` ← `ctx.const_int(constants_i[i])`
    ///   - `registers_r[num_regs_r + i]` ← `ctx.const_ref(constants_r[i])`
    ///   - `registers_f[num_regs_f + i]` ← `ctx.const_float(constants_f[i])`
    /// `TraceCtx::const_int` / `const_ref` / `const_float` all mint a
    /// fresh inline constant OpRef per call (`OpRef::const_int` /
    /// `const_ptr` / `const_float`), matching RPython
    /// `ConstClass(constants[i])`'s fresh-Box allocation
    /// (`history.py:220/261/307`). Per-value dedup, where it exists
    /// upstream, lives in the resume memo
    /// (`resume.rs::ResumeDataLoopMemo`'s `large_ints` / `refs` fields,
    /// per `resume.py`), not in the constant pool. Re-entering
    /// this helper therefore overwrites the trailing slots with freshly
    /// minted OpRefs across all three banks, matching `copy_constants`
    /// overwrite semantics line-by-line. Ref constants go through
    /// `TraceCtx::const_ref_cached`, which reuses the index cached on the payload
    /// (`ConstPtrJitCode.opencoder_index`).
    ///
    /// `registers_r` carries the unified locals + stack-tail abstract
    /// register file. The SSA-authoritative live_r work extends the resize to
    /// `registers_r` so its size matches the post-regalloc-color shape
    /// `num_regs_and_consts_r` already in use for `registers_i` /
    /// `registers_f`.
    ///
    /// This helper ports the full upstream `pyjitpl.py
    /// MIFrame.setup` body (resize + `copy_constants`).  Pyre still keeps
    /// `registers_r` as the semantic frame mirror for stack/local writes;
    /// guard capture materializes the post-regalloc-color Ref bank from
    /// that mirror or the virtualizable shadow.  The trailing constant
    /// slots `[num_regs_X, num_regs_and_consts_X)` are filled by this
    /// helper; no production reader consumes them yet (pending the
    /// encoder's constant-bank read path).
    ///
    /// Safe to call when `self.jitcode` points at the process-global
    /// `null_jitcode()` placeholder — the skeleton's
    /// `num_regs_and_consts_X` values are zero and the constant pools
    /// are empty, which makes both the resize and the constant fill a
    /// no-op.
    pub(crate) fn setup_kind_register_banks(&mut self, ctx: &mut TraceCtx) {
        debug_assert!(!self.jitcode.is_null());
        let jc: &_ = unsafe { &*self.jitcode };
        let runtime_jc = &jc.payload.jitcode;
        let num_regs_i = runtime_jc.num_regs_i() as usize;
        let num_regs_r = runtime_jc.num_regs_r() as usize;
        let num_regs_f = runtime_jc.num_regs_f() as usize;
        // pyjitpl.py `MIFrame.copy_constants` line-by-line:
        //   num_regs_and_consts = targetindex + len(constants)
        //   if registers is None or len(registers) < num_regs_and_consts:
        //       registers = [missing] * num_regs_and_consts
        //   for i in range(len(constants)):
        //       registers[targetindex] = ConstClass(constants[i])
        //       targetindex += 1
        // The "translation-time-only debug wipe" arm
        // (`elif not we_are_translated()`) has no pyre analogue.
        copy_constants(
            &mut self.registers_i,
            runtime_jc.constants_i.iter().copied(),
            num_regs_i,
            |v| ctx.const_int(v),
        );
        // Each slot is read right before its `ConstPtr` is minted (`MIFrame.copy_constants`).
        let box_indexes = jc.payload.const_r_box_indexes();
        copy_constants(
            &mut self.registers_r,
            runtime_jc.constants_r.iter().zip(box_indexes.iter()),
            num_regs_r,
            |(slot, cache)| ctx.const_ref_cached(slot.get(), cache),
        );
        copy_constants(
            &mut self.registers_f,
            runtime_jc.constants_f.iter().copied(),
            num_regs_f,
            |v| ctx.const_float(v),
        );
    }

    /// True when this frame is allowed to mirror writes into the
    /// metainterp-scope `TraceCtx::virtualizable_boxes` cache (RPython
    /// `metainterp.virtualizable_boxes`, pyjitpl.py:1230). Two disjoint
    /// states satisfy the predicate:
    ///
    ///   1. **portal entry** — `is_active_vable_owner == true` after
    ///      `become_active_vable_owner` (which wraps the macro-generated
    ///      `init_vable_indices`). The frame's `locals_cells_stack_w`
    ///      array IS the active virtualizable.
    ///   2. **bridge entry** — `bridge_local_oprefs == Some(...)` after
    ///      `setup_bridge_sym` calls `seed_virtualizable_boxes` to
    ///      repopulate the shadow from resume data. `is_active_vable_owner`
    ///      is cleared (`clear_active_vable`) because the bridge's
    ///      inputarg layout lacks the `[frame, last_instr, pycode,
    ///      valuestackdepth, debugdata]` scalar
    ///      header that `init_vable_indices` assumes (see
    ///      `virtualizable_spec.rs::PYFRAME_VABLE_FIELDS` for the
    ///      four concrete scalar fields selected from
    ///      `interp_jit.py PyFrame._virtualizable_`); the
    ///      frame still owns the shadow
    ///      semantically though.
    ///
    /// Callee inline frames (the retired inline-call path allocated a fresh
    /// `PyreSym::new_uninit`) keep both fields at their defaults and
    /// must NOT mirror into the caller's shadow — their
    /// `nlocals + stack_idx` space is the callee's own, not the
    /// caller's, so writing to `NUM_VABLE_SCALARS + reg_idx` in the
    /// shared `TraceCtx` shadow would corrupt the caller's portal
    /// layout. opencoder.py `_list_of_boxes_virtualizable` treats
    /// `self.virtualizable_boxes` as the single source of truth; this
    /// predicate names the set of syms that are allowed to update it.
    pub(crate) fn owns_virtualizable_shadow(&self) -> bool {
        self.is_active_vable_owner || self.bridge_local_oprefs.is_some()
    }

    /// Promote this frame to active virtualizable owner. Wraps the
    /// macro-generated `init_vable_indices` so the per-frame
    /// `is_active_vable_owner` boolean and the u32 OpRef-offset stay in
    /// lock-step. Call this everywhere `init_vable_indices()` was
    /// previously invoked directly.
    pub(crate) fn become_active_vable_owner(&mut self) {
        self.init_vable_indices(crate::virtualizable_gen::FIRST_VABLE_SCALAR_IDX);
        self.is_active_vable_owner = true;
        debug_assert!(
            self.vable_array_base.is_some(),
            "init_vable_indices must seed vable_array_base = Some(...)"
        );
    }

    /// Demote this frame from active virtualizable owner. Used at bridge
    /// setup (`setup_bridge_sym`) where the bridge's inputarg layout
    /// does not have the `[frame, last_instr, pycode, valuestackdepth,
    /// debugdata]` scalar header that the loop-portal
    /// `init_vable_indices` assumes (canonical four-scalar
    /// layout in `virtualizable_spec.rs::PYFRAME_VABLE_FIELDS`);
    /// subsequent reads consult `bridge_local_oprefs` or fall through
    /// to the heap array via `locals_cells_stack_array_ref`.
    pub(crate) fn clear_active_vable(&mut self) {
        self.vable_array_base = None;
        self.is_active_vable_owner = false;
    }

    #[doc(hidden)]
    pub fn from_test_state(state: TestSymState) -> Self {
        let mut sym = Self::new_uninit(state.frame);
        sym.jitcode = state.jitcode as *const JitCode;
        sym.nlocals = state.nlocals;
        sym.valuestackdepth = state.valuestackdepth;
        sym.locals_cells_stack_array_ref = state.locals_cells_stack_array_ref;
        sym.symbolic_local_types = state.symbolic_local_types;
        sym.symbolic_stack_types = state.symbolic_stack_types;
        sym.registers_r.replace(state.registers_r);
        sym.concrete_stack = state.concrete_stack;
        sym.vable_last_instr = state.vable_last_instr;
        sym.vable_pycode = state.vable_pycode;
        sym.vable_valuestackdepth = state.vable_valuestackdepth;
        sym.vable_debugdata = state.vable_debugdata;
        sym.frame_w_globals = state.frame_w_globals;
        sym
    }

    #[doc(hidden)]
    pub fn set_test_execution_context(&mut self, execution_context: OpRef) {
        self.execution_context = execution_context;
    }

    /// Initialize symbolic tracking state. Called once when the owning
    /// MetaInterpFrame is pushed (trace.rs for root frame). Callee (inline)
    /// frames set symbolic state manually — in the walker through
    /// `inline_call.rs`'s `setup_call` port, in the metainterp through
    /// `pyjitpl.rs` `perform_call` — and do NOT call this.
    pub(crate) fn init_symbolic(&mut self, ctx: &mut TraceCtx, concrete_frame: usize) {
        // Portal function entry is pc 0 (`initialize_state_from_start`).
        // A generator's first resume sits at `after_return_generator_index`
        // (`PyFrame.next_instr` of an unstarted generator) and is not
        // function-entry state (`warmstate.py maybe_compile_and_run`).
        self.is_function_entry_trace = ctx.header_pc == 0;
        let nlocals = concrete_nlocals(concrete_frame).unwrap_or(0);
        if majit_metainterp::majit_log_enabled() {
            eprintln!(
                "[jit][init-sym] concrete_frame={:#x} nlocals={} vable_base={:?} header_pc={} func_entry={}",
                concrete_frame,
                nlocals,
                self.vable_array_base,
                ctx.header_pc,
                self.is_function_entry_trace
            );
        }
        let valuestackdepth = if self.bridge_stack_oprefs.is_some() {
            // Bridge resumes keep the resume-decoded root depth. Multi-frame
            // deopt later rewrites the live frame's valuestackdepth to the
            // innermost callee depth (`decode_and_restore_guard_failure` in
            // pyre-jit's `eval.rs`), while the resume payload still carries the
            // root depth; heap state is rebuilt from
            // resume boxes, never the reverse (rebuild_state_after_failure,
            // pyjitpl.py).
            self.valuestackdepth
        } else {
            concrete_stack_depth(concrete_frame).unwrap_or(nlocals)
        };
        let stack_only_depth = valuestackdepth.saturating_sub(nlocals);
        self.nlocals = nlocals;
        // Standard virtualizable: `rebuild_state_after_failure` leaves
        // `virtualizable_boxes` live (scalars + array items + vable box).
        // Array access is `_opimpl_getarrayitem_vable` on those boxes;
        // `GETFIELD_GC_R(frame, locals_cells_stack_w)` exists only as the
        // compile-time preamble
        // `patch_new_loop_to_load_virtualizable_fields`. A bridge that
        // already seeded the boxes (`setup_bridge_sym`) therefore records
        // no array GETFIELD here. Owner-true portal traces skip for the
        // same reason (`virtualizable.py` `read_boxes` is interpreter-side
        // at portal start, not a recorded op).
        self.locals_cells_stack_array_ref = if self.is_active_vable_owner
            || ctx.has_virtualizable_boxes()
            || self.bridge_local_oprefs.is_some()
        {
            OpRef::NONE
        } else {
            frame_locals_cells_stack_array(ctx, self.frame)
        };
        // RPython pyjitpl.py setup init analogue for the local-slot view
        // of registers_r. The bridge override / vable inputarg / NONE
        // shape is the per-trace seed; subsequent load_local_value /
        // store_local_value updates the per-color slot directly.
        self.registers_r.replace(
            if let Some(ref overrides) = self.bridge_local_oprefs.as_ref() {
                // resume.py `rebuild_from_resumedata`: bridge trace uses OpRefs derived from
                // rebuild_from_resumedata (Box(n) → bridge InputArg OpRef::from_raw(n)).
                let mut locals = overrides.to_vec();
                locals.resize(nlocals, OpRef::NONE);
                locals
            } else if let Some(base) = self.vable_array_base {
                (0..nlocals)
                    .map(|i| OpRef::input_arg_ref(base + i as u32))
                    .collect()
            } else {
                vec![OpRef::NONE; nlocals]
            },
        );
        // resume.py rebuild_from_resumedata / ResumeDataBoxReader.consume_boxes:
        // bridge traces enter with the failing guard's saved boxes, NOT
        // with the loop's full virtualizable inputarg layout. Each
        // `bridge_local_oprefs[i]` is the box the rebuilt frame placed in
        // local i; `load_box_from_cpu` yields a typed box, so the type is
        // on that box (`opref.ty()`, or the InputArg at that
        // `get_position()`). `inputarg_types()` is the compact live list
        // and is not indexed by position.
        //
        // Loop / function-entry traces still use vable_array_base because
        // their inputarg list is the full vable layout.
        let inputarg_slot_types = if let Some(ref overrides) = self.bridge_local_oprefs.as_ref() {
            let locals: Vec<Type> = (0..nlocals)
                .map(|i| {
                    overrides
                        .get(i)
                        .and_then(|opref| {
                            if opref.is_none() || opref.is_constant() {
                                None
                            } else {
                                opref.ty().or_else(|| ctx.inputarg_type_at(opref.raw()))
                            }
                        })
                        .unwrap_or(Type::Ref)
                })
                .collect();
            // resume.py consume_boxes + pyjitpl.py:2899 parity:
            // guard-failure resume reconstructs the CURRENT frame state,
            // including the live Python stack. `bridge_local_oprefs`
            // overrides only the locals slice; stack slots still follow
            // the virtualizable Ref contract until setup_bridge_sym
            // overwrites the rebuilt tail with the precise resume-data
            // OpRefs.
            Some((locals, vec![Type::Ref; stack_only_depth]))
        } else {
            self.vable_array_base.map(|base| {
                let locals: Vec<Type> = (0..nlocals)
                    .map(|i| ctx.inputarg_type_at(base + i as u32).unwrap_or(Type::Ref))
                    .collect();
                let stack: Vec<Type> = (0..stack_only_depth)
                    .map(|i| {
                        ctx.inputarg_type_at(base + nlocals as u32 + i as u32)
                            .unwrap_or(Type::Ref)
                    })
                    .collect();
                (locals, stack)
            })
        };
        if self.is_function_entry_trace {
            // virtualizable.py read_boxes() parity: all array items
            // are GC pointers → Ref. No pre-unboxing at function entry.
            self.symbolic_local_types = vec![Type::Ref; nlocals];
        } else if let Some(ref overrides) = self.bridge_local_types {
            // virtualizable.py:44: bridge locals keep the Ref contract of
            // the virtualizable array. `bridge_local_types` is always
            // all-Ref (populated by setup_bridge_sym); the override is
            // retained only for length parity with bridge_local_oprefs.
            let mut types = overrides.clone();
            types.resize(nlocals, Type::Ref);
            self.symbolic_local_types = types;
        } else if let Some((ref local_types, _)) = inputarg_slot_types {
            // warmstate.py wrap(): inputargs resolved from the JIT
            // contract retain whatever declared type the input signature
            // records. For virtualizable array inputargs this is Ref.
            self.symbolic_local_types = local_types.clone();
        } else if self.symbolic_local_types.len() != nlocals {
            self.symbolic_local_types = concrete_slot_types(concrete_frame, nlocals, nlocals);
        }
        // Seed the stack portion of the semantic `locals_cells_stack_w`
        // mirror. `registers_r` here is slot-indexed so `collect_stack` /
        // the `#[vable]` JUMP window can read
        // `[nlocals..nlocals + stack_only_depth]`. The convert-image
        // color file is the walker bank seeded by `argboxes_r`
        // (`seed_ref_slots_at_pcdep_colors`); `MIFrame.registers_r` is
        // that color file (`pyjitpl.py`), copied by
        // `_copy_data_from_miframe`.
        let stack_seed: Vec<OpRef> = if let Some(base) = self.vable_array_base {
            let stack_base = base + nlocals as u32;
            (0..stack_only_depth)
                .map(|i| OpRef::input_arg_ref(stack_base + i as u32))
                .collect()
        } else if let Some(ref bridge_stack) = self.bridge_stack_oprefs.as_ref() {
            // #124: a bridge resumes from a guard whose live operand stack
            // setup_bridge_sym already resolved into these OpRefs. The local
            // override (above) plus the comment at the bridge_local_oprefs
            // branch assume setup_bridge_sym overwrites the rebuilt tail,
            // but pyre's launcher runs setup_bridge_sym BEFORE this; so
            // preserve the kept temps here rather than reset them to NONE.
            let mut seed = bridge_stack.to_vec();
            seed.resize(stack_only_depth, OpRef::NONE);
            seed
        } else {
            vec![OpRef::NONE; stack_only_depth]
        };
        self.registers_r.extend(stack_seed.iter().copied());
        if let Some((_, ref stack_types)) = inputarg_slot_types {
            self.symbolic_stack_types = stack_types.clone();
        } else if self.symbolic_stack_types.len() != stack_only_depth {
            self.symbolic_stack_types =
                concrete_slot_types(concrete_frame, nlocals, valuestackdepth)
                    .into_iter()
                    .skip(nlocals)
                    .collect();
        }
        self.pending_next_instr = None;
        self.valuestackdepth = valuestackdepth;
        // MIFrame concrete Box tracking: populate concrete value arrays
        // from the concrete frame snapshot (RPython MIFrame.setup_call parity).
        // Use concrete_value_from_slot to distinguish "real null pointer"
        // (Ref(PY_NULL)) from "untracked" (ConcreteValue::Null).
        self.concrete_locals = (0..nlocals)
            .map(|i| {
                let obj = concrete_stack_value(concrete_frame, i).unwrap_or(PY_NULL);
                concrete_value_from_slot(obj)
            })
            .collect();
        self.concrete_stack = (0..stack_only_depth)
            .map(|i| {
                let obj = concrete_stack_value(concrete_frame, nlocals + i).unwrap_or(PY_NULL);
                concrete_value_from_slot(obj)
            })
            .collect();
        // Extract frame metadata pointers for use without concrete_frame
        if concrete_frame != 0 {
            let frame = unsafe { &*(concrete_frame as *const pyre_interpreter::pyframe::PyFrame) };
            self.jitcode = jitcode_for(frame.pycode);
            self.frame_w_globals = ctx.const_ref(frame.get_w_globals() as usize as i64);
            if self.concrete_execution_context.is_null() {
                self.concrete_execution_context =
                    pyre_interpreter::call::getexecutioncontext() as *const _;
            }
            // `PyPyJitDriver.reds = ['frame', 'ec']`: an MIFrame register
            // contains a Box together with its recording-time value.  The
            // virtualizable seeding below supplies that value for `frame` and
            // every vable field, but `ec` is the one extra red outside the
            // virtualizable layout.  Stamp it explicitly so blackhole.py's
            // `_copy_data_from_miframe` analogue can copy the symbolic red
            // without turning it back into a thread-specific ConstPtr.
            if !self.execution_context.is_none() && !self.concrete_execution_context.is_null() {
                ctx.try_set_opref_concrete(
                    self.execution_context,
                    majit_ir::Value::Ref(majit_ir::GcRef(self.concrete_execution_context as usize)),
                );
            }
            self.bind_concrete_vable_ptr(concrete_frame as *mut u8);
            // pyjitpl.py MIFrame.setup parity for the per-kind banks
            // (including pyjitpl.py copy_constants).
            self.setup_kind_register_banks(ctx);
        }
        // pyjitpl.py:3458-3462 / virtualizable.py read_boxes parity:
        // seed the tracing-time `virtualizable_boxes` cache with the
        // InputArg OpRefs that correspond to the portal's virtualizable
        // layout (scalar fields followed by array items, with the
        // virtualizable identity appended at `boxes[-1]`). Without this
        // seeding, `vable_setarrayitem_indexed` / `vable_getarrayitem_*`
        // fall through to raw SetarrayitemGc / GetarrayitemGc ops, and
        // `close_loop_args_at`'s `set_virtualizable_box_at` mirror
        // becomes a no-op — the very reason the retired MIFrame local-store
        // hook could not route through the standard vable path.
        if let Some(base) = self.vable_array_base {
            // virtualizable.py read_boxes iterates `len(lst)` — the
            // heap-side `locals_cells_stack_w` length, which is
            // `num_locals + num_cells + max_stack` (pyframe.py). Every
            // slot is a box, including leftover refs above
            // `valuestackdepth` after a POP.
            let num_vable_scalars = crate::virtualizable_gen::NUM_VABLE_SCALARS;
            let live_prefix = nlocals + stack_only_depth;
            // virtualizable.py read_boxes iterates `len(lst)` — the heap
            // array, not the live valuestackdepth window. Prefer the live
            // interpreter frame (the compiled loop's object), then the
            // walk's concrete virtualizable, then jitcode metadata. Never shrink below
            // an already-seeded `initialize_virtualizable` layout: that
            // length is the LABEL `inputarg_types`, and a shorter re-seed
            // made the walker JUMP one box short of it.
            let mut array_len = concrete_frame_array_len(self.current_live_vable_frame())
                .or_else(|| concrete_frame_array_len(concrete_frame))
                .or_else(|| {
                    (!self.jitcode.is_null()).then(|| {
                        let jc = unsafe { &*self.jitcode };
                        jc.payload.metadata.stack_base + jc.payload.metadata.max_stackdepth
                    })
                })
                .unwrap_or(live_prefix);
            if let Some(existing) = ctx.virtualizable_array_lengths() {
                let existing_array: usize = existing.iter().copied().sum();
                if existing_array > array_len {
                    array_len = existing_array;
                }
            }
            let live_frame_addr = self.current_live_vable_frame();
            let first = crate::virtualizable_gen::FIRST_VABLE_SCALAR_IDX;
            let vable_ref = OpRef::input_arg_ref(crate::virtualizable_gen::SYM_FRAME_IDX);
            let already_seeded_by_portal = concrete_frame != 0
                && live_frame_addr != 0
                && base == first + num_vable_scalars as u32
                && ctx.virtualizable_array_lengths() == Some(&[array_len][..])
                && ctx.virtualizable_heap_ptr() == Some(live_frame_addr as *const u8)
                && ctx.virtualizable_box_at(num_vable_scalars + array_len) == Some(vable_ref)
                && ctx.virtualizable_box_at(0)
                    == Some(OpRef::input_arg_typed(
                        first,
                        crate::frame_layout::build_pyframe_virtualizable_info().static_fields[0]
                            .field_type,
                    ))
                && (!pyre_object::tagged_int::CAN_BE_TAGGED || nlocals == 0);
            if already_seeded_by_portal {
                // `initialize_virtualizable_write_ctx` already ran `info.read_boxes`
                // on `live_frame_addr` and seeded the exact same InputArg boxes and
                // concrete values; only switch the heap mirror pointer to the walk's
                // `concrete_frame` copy.
                ctx.set_virtualizable_heap_ptr(concrete_frame as *const u8);
            } else {
                // pyjitpl.py initialize_virtualizable parity: the concrete
                // half of virtualizable_boxes at portal entry comes from a live
                // heap read (vinfo.read_boxes(cpu, virtualizable, 0)). There is
                // no resume-data stream at root-trace start.
                let info = crate::frame_layout::build_pyframe_virtualizable_info();
                // Static fields inputargs at FIRST_VABLE_SCALAR_IDX..+NUM_VABLE_SCALARS.
                // virtualizable_boxes carries vable static fields only — non-vable
                // extra reds (e.g. `ec`) sit between frame and vable scalars in the
                // inputarg space (`pyjitpl.py reached_loop_header`: `redboxes`
                // then `+ virtualizable_boxes`) and never enter the shadow. Per-slot
                // type follows `info.static_fields[i].field_type` so the OpRef
                // variant matches RPython's BoxInt/BoxRef inputarg classes.
                let scalar_oprefs: Vec<OpRef> = (0..num_vable_scalars)
                    .map(|i| {
                        let pos = first + i as u32;
                        let tp = info.static_fields[i].field_type;
                        OpRef::input_arg_typed(pos, tp)
                    })
                    .collect();
                // Array items inputargs at base..base + array_len. Items are
                // W_Root (Ref) per `array_item_type = Ref` in virtualizable_gen.
                // `read_boxes` walks `len(lst)`, not the live valuestackdepth
                // window, so the InputArg stream covers the full heap array.
                let array_items: Vec<OpRef> = (0..array_len)
                    .map(|i| OpRef::input_arg_ref(base + i as u32))
                    .collect();
                let array_lengths = [array_len];
                let (input_values, vable_ref_value) = if concrete_frame != 0 {
                    // virtualizable.py `read_boxes` reads the live virtualizable.
                    // The walker's `concrete_frame` is the `snapshot_for_tracing`
                    // copy. Tracing aliases that copy's `debugdata` to this
                    // frame's payload (`pyframe.py` one object); array slots
                    // are still a distinct copy. Seeding statics from the live
                    // object keeps `_establish_nullity` (`pyjitpl.py`) from
                    // `replace_box`ing the debugdata InputArg with ConstPtr(0)
                    // when the copy has not published one. Identity was already
                    // the live frame (`vable_ref_value` below). `flush_to_frame`
                    // already rereads pointer statics from
                    // `current_live_vable_frame`.
                    let read_ptr = if live_frame_addr != 0 {
                        live_frame_addr
                    } else {
                        concrete_frame
                    };
                    let boxes = unsafe { info.read_boxes(read_ptr as *const u8, &array_lengths) };
                    let (static_boxes, mut items_left) = boxes.split_at(info.static_fields.len());
                    let mut values = Vec::with_capacity(num_vable_scalars + array_len);
                    for (field, bits) in info.static_fields.iter().zip(static_boxes) {
                        values.push(value_for_slot(field.field_type, *bits));
                    }
                    for (array, &length) in info.array_fields.iter().zip(&array_lengths) {
                        let (items, rest) = items_left.split_at(length);
                        items_left = rest;
                        let item_ty = array.item_type;
                        for (item_idx, bits) in items.iter().enumerate() {
                            // Seed a tagged-immediate local as the heap `W_IntObject`
                            // it stands for, so the recorded body reads it through the
                            // flag-false `GuardClass`+immutable `GetfieldGc` arm rather than
                            // the tagged `CastPtrToInt`+`IntAnd` arm. The runtime
                            // (`execute_assembler`) converts the live frame's local
                            // slots to heap boxes before the compiled loop reads them;
                            // the tracer reads the same live slots, which can still
                            // hold tagged immediates, so the same conversion must run
                            // here at record time. Only the locals region is converted
                            // (cells/free vars and stack temps stay untouched).
                            if pyre_object::tagged_int::CAN_BE_TAGGED
                                && item_ty == Type::Ref
                                && item_idx < nlocals
                            {
                                let obj = *bits as pyre_object::PyObjectRef;
                                if !obj.is_null() && pyre_object::tagged_int::is_tagged_int(obj) {
                                    let value = pyre_object::tagged_int::untag_int(obj);
                                    let heap = pyre_object::intobject::w_int_new_unique(value);
                                    values
                                        .push(majit_ir::Value::Ref(majit_ir::GcRef(heap as usize)));
                                    continue;
                                }
                            }
                            values.push(value_for_slot(item_ty, *bits));
                        }
                    }
                    while values.len() < num_vable_scalars + array_len {
                        values.push(majit_ir::Value::Ref(majit_ir::GcRef::NULL));
                    }
                    // Bake the virtualizable identity against the
                    // LIVE interpreter frame (the frame the compiled loop runs on).
                    // `read_boxes` above already ran on that object
                    // (`pyjitpl.py` `initialize_virtualizable`). Falls back to
                    // `concrete_frame` when no live frame was threaded
                    // (unit-test / init-before-run path).
                    let vable_identity_addr = if live_frame_addr != 0 {
                        live_frame_addr
                    } else {
                        concrete_frame
                    };
                    (
                        values,
                        majit_ir::Value::Ref(majit_ir::GcRef(vable_identity_addr)),
                    )
                } else {
                    (Vec::new(), majit_ir::Value::Void)
                };
                crate::state::seed_virtualizable_boxes(
                    ctx,
                    vable_ref,
                    vable_ref_value,
                    &scalar_oprefs,
                    &array_items,
                    array_len,
                    &input_values,
                    concrete_frame as *const u8,
                );
                // history.py `*FrontendOp._resref` parity: give every ref
                // input arg its runtime value on the recorder value channel (shared
                // across the outer walk and every inlined sub-walk), not only in the
                // per-frame register shadow / vable cache.  An inlined callee that
                // reads a loop-invariant OUTER inputarg — e.g. `getfield_gc_r` off a
                // portal-frame input reached through `sys._getframe` — records the
                // load with `box_value(inputarg)` resolvable, so the load result is
                // stamped and a blackhole-resume image can recover it.  Ref-only:
                // int/float locals reconstruct through their own concrete shadows,
                // and input args are never `is_constant()`, so folding gates are
                // untouched.
                for (i, opref) in scalar_oprefs.iter().enumerate() {
                    if let Some(majit_ir::Value::Ref(_)) = input_values.get(i).copied() {
                        ctx.try_set_opref_concrete(*opref, input_values[i]);
                    }
                }
                for (j, opref) in array_items.iter().enumerate() {
                    if let Some(v @ majit_ir::Value::Ref(r)) =
                        input_values.get(num_vable_scalars + j).copied()
                    {
                        // Same hole as the Void seed above: a live-prefix
                        // stack InputArg whose snapshot word is 0 is not a
                        // PUSH_NULL. Stamping it would clobber the heap set.
                        if r.is_null() && j >= nlocals {
                            continue;
                        }
                        ctx.try_set_opref_concrete(*opref, v);
                    }
                }
                if let majit_ir::Value::Ref(_) = vable_ref_value {
                    ctx.try_set_opref_concrete(vable_ref, vable_ref_value);
                }
            }
        }
    }

    /// Read a concrete value from the Box arrays using an absolute
    /// unified-array index (0..nlocals = locals, nlocals.. = stack).
    pub(crate) fn concrete_value_at_opt(&self, abs_idx: usize) -> Option<ConcreteValue> {
        if abs_idx < self.nlocals {
            self.concrete_locals.get(abs_idx).copied()
        } else {
            let stack_idx = abs_idx - self.nlocals;
            self.concrete_stack.get(stack_idx).copied()
        }
    }

    /// Read a concrete value from the Box arrays using an absolute
    /// unified-array index (0..nlocals = locals, nlocals.. = stack).
    pub(crate) fn concrete_value_at(&self, abs_idx: usize) -> ConcreteValue {
        self.concrete_value_at_opt(abs_idx)
            .unwrap_or(ConcreteValue::Null)
    }

    /// #143 frame-advance: number of local slots whose post-trace concrete
    /// state is tracked (`min(concrete_locals.len(), nlocals)`).
    pub fn tracked_local_count(&self) -> usize {
        self.concrete_locals.len().min(self.nlocals)
    }

    /// #143 frame-advance: materialize local slot `i`'s post-trace concrete
    /// value as a boxed `PyObjectRef` (lazy `Int`/`Float` allocated via
    /// `w_int_new`/`w_float_new`; `Ref` returned as-is). `None` for a `Null`
    /// (dead/uninitialized) slot. The caller must root the returned box
    /// before the next allocation.
    pub fn materialize_local(&self, i: usize) -> Option<PyObjectRef> {
        let cv = *self.concrete_locals.get(i)?;
        if cv.is_null() {
            None
        } else {
            Some(cv.to_pyobj())
        }
    }
}

impl PyreJitState {
    /// Slot of the `pypyjit` portal driver in `jitdrivers_sd`; the first
    /// driver `warmspot.py` registers.
    pub const PYPYJIT_JD_INDEX: usize = 0;

    /// Root `frame` the way a translated GCREF local is rooted: every later
    /// `live_frame` read follows the shadow-stack slot.
    pub fn new(frame: usize, execution_context: usize) -> Self {
        let mut state = Self {
            frame: 0,
            execution_context,
            frame_root: OwnerRoot::default(),
        };
        state.publish_frame(frame);
        state
    }

    /// Build a transient `PyreJitState` for a compiled-code entry whose caller
    /// already roots `frame` (e.g., via `FrameRoot`) and does not read the
    /// wrapper after compiled code returns.
    ///
    /// Avoids `gc_current_object_address`, `gc_owns_object` (GC heap lock), and
    /// a duplicate `OwnerRootGuard` on every compiled entry
    /// (`warmstate.py execute_assembler` passes the live frame directly as an
    /// argument without allocating an extra root wrapper).
    pub fn new_borrowed(frame: usize, execution_context: usize) -> Self {
        Self {
            frame,
            execution_context,
            frame_root: OwnerRoot::default(),
        }
    }

    /// Address of the live virtualizable after any minor that ran since
    /// [`Self::publish_frame`].
    pub fn live_frame(&self) -> usize {
        if let Some(root) = self.frame_root.inner.as_ref() {
            let now = root.get().0;
            if now != 0 {
                return now;
            }
        }
        if self.frame == 0 {
            0
        } else {
            majit_gc::gc_current_object_address(self.frame)
        }
    }

    fn publish_frame(&mut self, value: usize) {
        let value = if value == 0 {
            0
        } else {
            majit_gc::gc_current_object_address(value)
        };
        self.frame = value;
        if value == 0 || !majit_gc::gc_owns_object(value) {
            self.frame_root.inner = None;
            return;
        }
        if !majit_gc::shadow_stack::mutator_is_registered() {
            self.frame_root.inner = None;
            return;
        }
        if let Some(root) = self.frame_root.inner.as_ref() {
            root.set(majit_ir::GcRef(value));
        } else {
            self.frame_root.inner = Some(majit_gc::shadow_stack::OwnerRootGuard::new(
                majit_ir::GcRef(value),
            ));
        }
    }

    /// Select the virtualizable identity before any heap write.
    ///
    /// `virtualizable.py write_from_resume_data_partial` casts to one object
    /// then setattr/array-writes that object. `publish_frame` is the only
    /// writer of [`Self::frame`]; this is the public entry that keeps
    /// `frame_root` in lockstep so [`Self::live_frame`] and the heap
    /// setters (`set_valuestackdepth`, `set_last_instr`, …) name it.
    pub fn set_frame(&mut self, value: usize) {
        self.publish_frame(value);
    }

    /// Canonical PyPy portal driver layout from `interp_jit.py:67-74`.
    ///
    /// Single source of truth for the portal greens/reds/virtualizable shape:
    /// used both trace-locally (`driver_descriptor` for merge-point payload
    /// validation) and by the production driver registration in
    /// `build_jit_driver_pair`, so the `portal_calldescr` ABI stays consistent
    /// with the descriptor the walker validates against.
    pub fn pypyjit_driver_descriptor() -> JitDriverStaticData {
        let mut descriptor = JitDriverStaticData::with_virtualizable(
            pypyjit_driver_layout::PYPYJIT_GREEN_VARS.to_vec(),
            pypyjit_driver_layout::PYPYJIT_RED_VARS.to_vec(),
            Some(pypyjit_driver_layout::PYPYJIT_VIRTUALIZABLE),
        );
        // interp_jit.py pypyjitdriver = PyPyJitDriver(name='pypyjit', ...)
        descriptor.name = "pypyjit".into();
        descriptor.is_recursive = true;
        // The portal's frames are numbered in the CodeObject-keyed runtime
        // store this crate grows, so name that decoder on the driver rather
        // than leaning on the process-global slot. The global has one writer
        // per store and no arbitration between them
        // (`ensure_finish_setup` here, `install_state_field_fvc` in
        // majit-metainterp), so a driver that leaves this `None` decodes
        // against whichever store registered last — and the wrong store
        // returns a mistyped count instead of failing (see the field's doc).
        // jd1 names its build-time store the same way
        // (`unpackiterable_driver_descriptor`).
        descriptor.frame_value_count_fn = Some(frame_value_count_at);
        descriptor
    }

    /// `generator.py` `generatorentry_driver`: greens `pycode`, reds `gen`
    /// and `w_arg`, no virtualizable. No `can_enter_jit` in the source, so
    /// `no_loop_header` stays set and the enter lives at the portal entry.
    pub fn generatorentry_driver_descriptor() -> JitDriverStaticData {
        let mut descriptor = JitDriverStaticData::new(
            vec![("pycode", Type::Ref)],
            vec![("gen", Type::Ref), ("w_arg", Type::Ref)],
        );
        descriptor.name = "generatorentry".into();
        descriptor.no_loop_header = true;
        descriptor.frame_value_count_fn = Some(build_time_frame_value_count_at);
        descriptor
    }

    fn execution_context_as_usize(&self) -> usize {
        self.execution_context
    }

    fn expanded_virtualizable_live_values_with_extra_reds(
        &self,
        meta: &PyreMeta,
        extra_reds: &[Value],
    ) -> Vec<Value> {
        let base = crate::virtualizable_gen::virt_extract_live_values(
            self.live_frame(),
            self.execution_context_as_usize(),
            self.last_instr_as_usize(),
            self.pycode_as_usize(),
            self.valuestackdepth(),
            self.debugdata_as_usize(),
            meta.num_locals,
            meta.valuestackdepth,
            |i| self.local_at(i).unwrap_or(PY_NULL) as usize,
            |i| self.stack_at(i).unwrap_or(PY_NULL) as usize,
        );
        let Some((&frame, tail)) = base.split_first() else {
            return extra_reds.to_vec();
        };
        let mut values = Vec::with_capacity(base.len() + extra_reds.len());
        values.push(frame);
        values.extend_from_slice(extra_reds);
        values.extend_from_slice(tail);
        values
    }

    fn expanded_virtualizable_live_value_types_with_extra_reds(
        meta: &PyreMeta,
        extra_red_types: &[Type],
    ) -> Vec<Type> {
        let base = crate::virtualizable_gen::virt_live_value_types(meta.slot_types.len());
        let Some((&frame_tp, tail)) = base.split_first() else {
            return extra_red_types.to_vec();
        };
        let mut types = Vec::with_capacity(base.len() + extra_red_types.len());
        types.push(frame_tp);
        types.extend_from_slice(extra_red_types);
        types.extend_from_slice(tail);
        types
    }

    fn pypyjit_live_values_with_ec(&self, meta: &PyreMeta) -> Vec<Value> {
        let _ = meta;
        vec![
            Value::Ref(majit_ir::GcRef(self.live_frame())),
            Value::Ref(majit_ir::GcRef(self.execution_context_as_usize())),
        ]
    }

    fn pypyjit_live_value_types_with_ec(meta: &PyreMeta) -> Vec<Type> {
        let _ = meta;
        vec![Type::Ref, Type::Ref]
    }

    fn pypyjit_collect_jump_args(sym: &PyreSym) -> Vec<OpRef> {
        let base = sym.vable_collect_jump_args();
        let Some((&frame, tail)) = base.split_first() else {
            unreachable!(
                "vable_collect_jump_args returned empty — virtualizable macro \
                 did not emit frame_field push (see majit-macros/.../derive.rs:381)"
            );
        };
        let mut args = Vec::with_capacity(base.len() + 1);
        args.push(frame);
        args.push(sym.execution_context);
        args.extend_from_slice(tail);
        args
    }

    fn pypyjit_collect_typed_jump_args(sym: &PyreSym) -> Vec<(OpRef, Type)> {
        let base = sym.vable_collect_typed_jump_args();
        let Some(&(frame, frame_tp)) = base.first() else {
            unreachable!(
                "vable_collect_typed_jump_args returned empty — virtualizable \
                 macro did not emit frame_field push \
                 (see majit-macros/.../derive.rs:389)"
            );
        };
        let mut args = Vec::with_capacity(base.len() + 1);
        args.push((frame, frame_tp));
        args.push((sym.execution_context, Type::Ref));
        args.extend_from_slice(&base[1..]);
        args
    }

    fn pypyjit_create_sym(meta: &PyreMeta, _header_pc: usize) -> PyreSym {
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_typed(0, Type::Ref));
        crate::trace::arm_pyresym_exception_roots(&mut sym);
        sym.execution_context = OpRef::input_arg_typed(1, Type::Ref);
        // `become_active_vable_owner` calls `init_vable_indices(FIRST_VABLE_SCALAR_IDX)`
        // where `FIRST_VABLE_SCALAR_IDX = 1 + NUM_EXTRA_REDS` already accounts for
        // the `ec` extra red. Do not re-shift the slot indices here — doing so
        // would double-count, leaving e.g. `vable_pycode` at the valuestackdepth
        // slot (Type::Int) instead of the pycode slot (Type::Ref) and tripping
        // the resume-time type assertion in `value_to_static_vable_bits`.
        sym.become_active_vable_owner();
        sym.nlocals = meta.num_locals;
        sym.valuestackdepth = meta.valuestackdepth;
        sym.symbolic_local_types = vec![Type::Ref; meta.num_locals];
        sym.symbolic_stack_types = vec![Type::Ref; meta.vable_stack_only_depth()];
        let stack_only = meta.vable_stack_only_depth();
        sym.concrete_stack = vec![ConcreteValue::Null; stack_only];
        sym
    }

    fn restore_expanded_virtualizable_with_extra_reds(
        &mut self,
        meta: &PyreMeta,
        values: &[Value],
        extra_reds: usize,
    ) {
        let Some(frame) = values.first() else {
            return;
        };
        self.publish_frame(value_to_usize(frame));
        if values.len() <= 1 + extra_reds {
            return;
        }

        let nlocals = self.local_count();
        if meta.has_virtualizable {
            // next_instr is already synced to the PyFrame heap by the
            // compiled code's virtualizable sync before JUMP.
            self.set_valuestackdepth(meta.valuestackdepth);
            let stack_only = meta.valuestackdepth.saturating_sub(nlocals);
            let _ = extra_reds; // already folded into NUM_SCALAR_INPUTARGS
            let mut idx = crate::virtualizable_gen::NUM_SCALAR_INPUTARGS;
            let mut slots = Vec::with_capacity(nlocals + stack_only);
            for local_idx in 0..nlocals {
                if let Some(value) = values.get(idx) {
                    slots.push((local_idx, *value));
                }
                idx += 1;
            }
            for i in 0..stack_only {
                if let Some(value) = values.get(idx) {
                    slots.push((nlocals + i, *value));
                }
                idx += 1;
            }
            // Box every Int/Float only after the Ref slots are pinned.
            // `set_local_at` re-reads the array but does not follow a ref
            // copied out of `values` before an earlier box.
            if let Some(frame_now) = store_pinned_frame_locals(self.live_frame(), &slots) {
                self.publish_frame(frame_now);
            }
        } else {
            let stack_only_depth = meta.valuestackdepth.saturating_sub(nlocals);
            let mut idx = 1 + extra_reds;
            let mut slots = Vec::with_capacity(nlocals + stack_only_depth);
            for local_idx in 0..nlocals {
                slots.push((local_idx, values[idx]));
                idx += 1;
            }
            for i in 0..stack_only_depth {
                slots.push((nlocals + i, values[idx]));
                idx += 1;
            }
            if let Some(frame_now) = store_pinned_frame_locals(self.live_frame(), &slots) {
                self.publish_frame(frame_now);
            }
            self.set_valuestackdepth(meta.valuestackdepth);
        }
    }

    /// virtualizable.py write_from_resume_data_partial parity.
    ///
    /// Restore virtualizable frame state from raw output buffer values.
    /// interp_jit.py:25: locals_cells_stack_w ARRAYITEMTYPE = GCREF.
    /// All raw values are PyObjectRef pointers — write directly.
    pub fn restore_virtualizable_from_raw(&mut self, raw_values: &[i64]) -> bool {
        if raw_values.is_empty() {
            return false;
        }
        let mut idx = crate::virtualizable_gen::virt_restore_scalars_raw(self, raw_values);
        self.publish_frame(self.frame);

        let nlocals = self.local_count();
        let stack_only = self.valuestackdepth().saturating_sub(nlocals);
        for local_idx in 0..nlocals {
            if idx < raw_values.len() {
                let _ = self.set_local_at(local_idx, raw_values[idx] as PyObjectRef);
            }
            idx += 1;
        }
        for stack_idx in 0..stack_only {
            if idx < raw_values.len() {
                let _ = self.set_stack_at(stack_idx, raw_values[idx] as PyObjectRef);
            }
            idx += 1;
        }
        true
    }

    /// Returns true if the optimizer virtualizable mechanism is active.
    fn has_virtualizable_info(&self) -> bool {
        // pyre always uses virtualizable (JitDriverStaticData::with_virtualizable)
        true
    }

    fn frame_ptr(&self) -> Option<*mut u8> {
        let frame = self.live_frame();
        // An abort writeback can leave a leftover integer in `frame`
        // (0, or a small/unaligned word). Those are not PyFrame
        // pointers; refuse them so last_instr restore cannot fault.
        if frame < 0x1000 || frame % std::mem::align_of::<PyFrame>() != 0 {
            return None;
        }
        Some(frame as *mut u8)
    }

    fn frame_array(&self, offset: usize) -> Option<&pyre_object::FixedObjectArray> {
        let frame_ptr = self.frame_ptr()?;
        let arr_ptr =
            unsafe { *(frame_ptr.add(offset) as *const *const pyre_object::FixedObjectArray) };
        Some(unsafe { &*arr_ptr })
    }

    fn frame_array_mut(&mut self, offset: usize) -> Option<&mut pyre_object::FixedObjectArray> {
        let frame_ptr = self.frame_ptr()?;
        let arr_ptr =
            unsafe { *(frame_ptr.add(offset) as *const *mut pyre_object::FixedObjectArray) };
        Some(unsafe { &mut *arr_ptr })
    }

    fn read_frame_usize(&self, offset: usize) -> Option<usize> {
        let frame_ptr = self.frame_ptr()?;
        Some(unsafe { *(frame_ptr.add(offset) as *const usize) })
    }

    fn write_frame_usize(&mut self, offset: usize, value: usize) -> bool {
        let Some(frame_ptr) = self.frame_ptr() else {
            return false;
        };
        unsafe {
            *(frame_ptr.add(offset) as *mut usize) = value;
        }
        true
    }

    fn locals_cells_stack_array(&self) -> Option<&pyre_object::FixedObjectArray> {
        self.frame_array(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
    }

    fn locals_cells_stack_array_mut(&mut self) -> Option<&mut pyre_object::FixedObjectArray> {
        self.frame_array_mut(PYFRAME_LOCALS_CELLS_STACK_OFFSET)
    }

    /// Return the namespace length for module dictionaries and exact plain
    /// dictionaries. Other mappings use a different object layout, so their
    /// length is unknown rather than zero: namespace-dependent traces must not
    /// treat two unsafe-to-inspect mappings as compatible.
    fn namespace_len(&self) -> Option<usize> {
        let Some(frame_ptr) = self.frame_ptr() else {
            return None;
        };
        let w_globals =
            unsafe { (&*(frame_ptr as *const pyre_interpreter::pyframe::PyFrame)).get_w_globals() };
        if w_globals.is_null() {
            return None;
        }
        // `dictmultiobject.py W_DictMultiObject.length`. The common
        // module-dict case reads `ModuleDictStorage` directly (O(1)) — this guard is on the
        // per-portal-entry path. Exact plain dict globals (exec/eval) fall back
        // to the polymorphic strategy length; dict subclasses and other
        // mappings do not carry that layout and remain unknown.
        if let Some(len) =
            unsafe { pyre_object::dictmultiobject::module_dict_storage_len(w_globals) }
        {
            Some(len)
        } else if unsafe { is_dict(w_globals) } {
            Some(unsafe { pyre_object::dictmultiobject::w_dict_len(w_globals) })
        } else {
            None
        }
    }

    pub fn local_at(&self, idx: usize) -> Option<PyObjectRef> {
        self.locals_cells_stack_array()
            .and_then(|arr| arr.as_slice().get(idx).copied())
    }

    /// Number of local variable slots.
    pub fn local_count(&self) -> usize {
        concrete_nlocals(self.live_frame()).unwrap_or(0)
    }

    /// Store one absolute slot of `locals_cells_stack_w` and re-arm the write
    /// barrier, as `store_live_frame_array_slot` and `write_back_outer_locals`
    /// do for the same array: the callers box Int/Float slots in a loop, so the
    /// next iteration can allocate, and each minor consumes the array's
    /// remembered-set entry.
    fn set_array_slot_at(&mut self, abs: usize, value: PyObjectRef) -> bool {
        let Some(frame) = self.frame_ptr() else {
            return false;
        };
        let Some(arr) = self.locals_cells_stack_array_mut() else {
            return false;
        };
        let arr_ptr = arr as *mut pyre_object::FixedObjectArray;
        if abs >= arr.len() {
            return false;
        }
        arr.set_ref(abs, value);
        frame_array_write_barrier(frame, arr_ptr);
        true
    }

    pub fn set_local_at(&mut self, idx: usize, value: PyObjectRef) -> bool {
        self.set_array_slot_at(idx, value)
    }

    /// Read a stack value at stack-relative index `idx` (0-based from stack bottom).
    pub fn stack_at(&self, idx: usize) -> Option<PyObjectRef> {
        let nlocals = self.local_count();
        self.locals_cells_stack_array()
            .and_then(|arr| arr.as_slice().get(nlocals + idx).copied())
    }

    /// Total capacity of the unified array.
    pub fn array_capacity(&self) -> usize {
        self.locals_cells_stack_array()
            .map(pyre_object::FixedObjectArray::len)
            .unwrap_or(0)
    }

    /// Set a stack value at stack-relative index `idx`.
    pub fn set_stack_at(&mut self, idx: usize, value: PyObjectRef) -> bool {
        let nlocals = self.local_count();
        self.set_array_slot_at(nlocals + idx, value)
    }

    // ── Heap accessors: single source of truth (RPython parity) ──
    // RPython's virtualizable IS the heap object — getattr/setattr go
    // directly to the heap.  These accessors do the same via frame_ptr.

    pub fn last_instr_as_usize(&self) -> usize {
        let Some(frame_ptr) = self.frame_ptr() else {
            return 0;
        };
        unsafe { (*(frame_ptr as *const PyFrame)).last_instr as usize }
    }

    pub fn set_last_instr(&mut self, value: usize) {
        let Some(frame_ptr) = self.frame_ptr() else {
            return;
        };
        unsafe {
            (*(frame_ptr as *mut PyFrame)).last_instr = value as isize;
        }
    }

    pub fn next_instr(&self) -> usize {
        let Some(frame_ptr) = self.frame_ptr() else {
            return 0;
        };
        unsafe { (&*(frame_ptr as *const PyFrame)).next_instr() }
    }

    pub fn set_next_instr(&mut self, value: usize) {
        let Some(frame_ptr) = self.frame_ptr() else {
            return;
        };
        unsafe {
            (&mut *(frame_ptr as *mut PyFrame)).set_last_instr_from_next_instr(value);
        }
    }

    pub fn valuestackdepth(&self) -> usize {
        self.read_frame_usize(PYFRAME_VALUESTACKDEPTH_OFFSET)
            .unwrap_or(0)
    }

    pub fn set_valuestackdepth(&mut self, value: usize) {
        let _ = self.write_frame_usize(PYFRAME_VALUESTACKDEPTH_OFFSET, value);
    }

    /// Null the locals_cells_stack slots at and above `depth`, the
    /// fresh-frame parity clear (`write_from_resume_data_partial` does not
    /// trim).  Used after a vsd correction so a GC scan before the next
    /// push does not observe a stale operand pointer above the live depth.
    pub fn clear_stack_above(&mut self, depth: usize) {
        if let Some(frame) = self.frame_ptr() {
            unsafe { (*(frame as *mut PyFrame)).clear_stack_above(depth) };
        }
    }

    /// Read the code pointer (pycode) from the heap frame.
    pub fn pycode_as_usize(&self) -> usize {
        self.read_frame_usize(PYFRAME_PYCODE_OFFSET).unwrap_or(0)
    }

    /// Read the execution context red independently of the virtualizable frame.
    ///
    /// `interp_jit.py reds = ['frame', 'ec']`: ec is a non-vable red
    /// inputarg in RPython. It therefore lives on `PyreJitState`, beside the
    /// frame red, and never in the `PyFrame` heap layout.
    pub fn ec_as_usize(&self) -> usize {
        self.execution_context
    }

    /// Restore the independent execution-context red from resume data.
    pub fn set_ec(&mut self, value: usize) {
        self.execution_context = value;
    }

    /// Read the code pointer (pycode) from the heap frame.
    pub fn code_as_usize(&self) -> usize {
        self.pycode_as_usize()
    }

    /// Read the namespace pointer from the heap frame.
    pub fn namespace_as_usize(&self) -> usize {
        let Some(frame_ptr) = self.frame_ptr() else {
            return 0;
        };
        unsafe {
            (&*(frame_ptr as *const pyre_interpreter::pyframe::PyFrame)).get_w_globals() as usize
        }
    }

    /// Write the pycode pointer to the heap frame.
    /// virtualizable.py write_boxes: ALL static fields written.
    pub fn set_pycode(&mut self, value: usize) {
        let _ = self.write_frame_usize(PYFRAME_PYCODE_OFFSET, value);
    }

    /// Compatibility wrapper for older callers that still speak in
    /// terms of `code` / `namespace`.
    pub fn set_code(&mut self, value: usize) {
        self.set_pycode(value);
    }

    /// `PyFrame.set_w_globals` / `PyFrame.getorcreatedebug`: a debugdata
    /// allocation failure is returned. `ExecutionContext.settrace` reaches
    /// the same debug block through frame force.
    pub fn set_namespace(&mut self, value: usize) -> Result<(), pyre_interpreter::PyError> {
        let Some(frame_ptr) = self.frame_ptr() else {
            return Ok(());
        };
        unsafe {
            (&mut *(frame_ptr as *mut pyre_interpreter::pyframe::PyFrame))
                .set_w_globals(value as pyre_object::PyObjectRef)?;
        }
        Ok(())
    }

    /// pyframe.py:82 debugdata — read from heap frame.
    pub fn debugdata_as_usize(&self) -> usize {
        self.read_frame_usize(PYFRAME_DEBUGDATA_OFFSET).unwrap_or(0)
    }

    /// pyframe.py:82 debugdata — write to heap frame.
    pub fn set_debugdata(&mut self, value: usize) {
        let _ = self.write_frame_usize(PYFRAME_DEBUGDATA_OFFSET, value);
    }

    /// Validate that the frame pointer is usable (fields readable, array present).
    fn validate_frame(&self) -> bool {
        self.frame_ptr().is_some()
            && self
                .read_frame_usize(PYFRAME_VALUESTACKDEPTH_OFFSET)
                .is_some()
            && self.locals_cells_stack_array().is_some()
    }

    fn import_virtualizable_state(&mut self, boxes: &[i64], array_lengths: &[usize]) -> bool {
        // virtualizable.py write_from_resume_data_partial parity:
        // write ALL static fields to heap via VirtualizableInfo.
        let info = crate::frame_layout::build_pyframe_virtualizable_info();
        let Some((static_boxes, items)) = boxes.split_at_checked(info.static_fields.len()) else {
            return false;
        };
        if !self.virt_import_static_boxes(&info, static_boxes) {
            return false;
        }

        // virtualizable.py:134-137: write array items to heap.
        // Validate array structure matches VirtualizableInfo.
        if array_lengths.len() != info.array_fields.len() {
            return false;
        }
        let Some(&unified_len) = array_lengths.first() else {
            return info.array_fields.is_empty();
        };
        let Some(unified) = items.get(..unified_len) else {
            return false;
        };
        let Some(frame_arr) = self.locals_cells_stack_array_mut() else {
            return false;
        };
        if frame_arr.len() != unified.len() {
            return false;
        }
        for (i, &src) in unified.iter().enumerate() {
            // `virtualizable.py write_from_resume_data_partial` stores through
            // `lst[j] = ...`, which is `setarrayitem_gc` and the array write
            // barrier. A raw `as_mut_slice` assign skips
            // `FixedObjectArray::set_ref`.
            frame_arr.set_ref(i, src as PyObjectRef);
        }
        true
    }

    fn export_virtualizable_state(&self) -> (Vec<i64>, Vec<usize>) {
        let info = crate::frame_layout::build_pyframe_virtualizable_info();
        self.virt_export_all(&info)
    }

    pub fn sync_from_virtualizable(&mut self, info: &VirtualizableInfo) -> bool {
        let _ = info;
        // Heap IS the source of truth. Just validate the frame is usable.
        self.validate_frame()
    }

    pub fn sync_to_virtualizable(&self, info: &VirtualizableInfo) -> bool {
        let Some(frame_ptr) = self.frame_ptr() else {
            return false;
        };
        // Heap is the single source of truth — no state-backed fields to
        // flush.  Only the vable_token needs resetting (virtualizable.py clear_vable_token
        // force_now: set vable_token to TOKEN_NONE).
        unsafe {
            info.reset_vable_token(frame_ptr);
        }
        true
    }
}

/// resume.py unified decode_box parity.
/// Returns `(OpRef, Value)`: symbolic OpRef for trace recording, concrete
/// Value for shadow slots / continue_tracing. Replaces the separate
/// `resolve()` + `decode_concrete()` closures so both paths always execute
/// together — no drift between symbolic and concrete materialization.
/// Decode one inlined-callee resume frame
/// (`resume_data.frames[i]`, `i >= 1`) into a [`ReconstructRecipe`] for the
/// multi-frame bridge carrier. Mirrors the per-bank `consume_boxes` decode
/// `setup_bridge_sym` runs for the portal frame (resume.py) but writes a
/// fresh recipe instead of the root `sym`, and emits NO trace IR (the
/// forward-call guard_value / callee-frame helper / no-exception guard belong
/// to a call with a LIVE caller; a reconstructed suspended frame has none).
///
/// The decoded bank vectors are indexed by pyre's semantic register index
/// (Python-bytecode `locals_cells_stack_w` position, not an RPython color),
/// so they align with `write_stack_slot`'s `nlocals + stack_idx`. The
/// assembly into a `PyFrame` + `PyreSym` is deferred to `trace_bytecode`
/// (the carrier drain), where the root concrete frame's globals/EC are
/// available and the rebuilt locals are GC-rooted immediately.
///
/// Returns `None` (→ abort the multi-frame path, fall back to the
/// single-frame bridge) when the callee cannot be faithfully rebuilt:
///   - `pc` is the no-snapshot sentinel (`< 0`),
///   - `jitcode_index` does not resolve to a code object,
///   - the callee has fresh cell variables (the forward inline constructor
///     does not yet allocate them either),
///   - the liveness enumeration count disagrees with the encoded section.
/// `rd_virtuals[vidx]` with negative-index resolution already applied by the
/// caller. Returns the `RdVirtualInfo` behind the `Rc`, or `None` when the
/// index is out of range or no virtuals were decoded.
fn rd_virtual_at(
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    vidx: usize,
) -> Option<&majit_ir::RdVirtualInfo> {
    rd_virtuals.and_then(|v| v.get(vidx)).map(|rc| &**rc)
}

/// One decoded Ref-array write from `rd_pendingfields`.
///
/// Rebuild the semantic Ref slots of a forced inline frame from its own
/// `locals_cells_stack_w` array.
///
/// The returned OpRefs are heap reads rooted at `frame_box`, not constants
/// made from the current concrete frame.  A compiled bridge therefore reloads
/// the frame image on every guard hit (resume.py consume_boxes).
///
/// `stream_covered[k]` marks a slot the caller fills from the resume stream
/// instead; the image is not read for it (the stream value is authoritative,
/// see `reconstruct_inline_recipe`), and the slot is left NONE/Void here.
fn reconstruct_materialized_frame_slots(
    ctx: &mut majit_metainterp::TraceCtx,
    frame_box: OpRef,
    frame_ref: majit_ir::GcRef,
    valuestackdepth: usize,
    pending_result_abs_slot: Option<usize>,
    stream_covered: &[bool],
    pending_ref_array_writes: &[PendingRefArrayWrite],
) -> Option<(Vec<OpRef>, Vec<majit_ir::Value>)> {
    if frame_ref.is_null() || frame_ref == majit_ir::GcRef::NO_CONCRETE {
        return None;
    }
    let concrete_frame =
        unsafe { &*(frame_ref.as_usize() as *const pyre_interpreter::pyframe::PyFrame) };
    let arr_ptr = concrete_frame.locals_cells_stack_w;
    if arr_ptr.is_null() {
        return None;
    }
    let arr = unsafe { &*arr_ptr };
    if valuestackdepth > arr.len() {
        return None;
    }

    // ResumeDataBoxReader applies pending writes before consuming frame boxes.
    // Pyre's portal-shaped frame section rediscovers locals through
    // `frame.locals_cells_stack_w`; retain the pending target's box identity
    // when it names that exact array. This is the decoded pending stream, not
    // optimizer state or a per-box side table.
    let pending_array_box = pending_ref_array_writes.iter().find_map(|write| {
        matches!(
            ctx.box_value(write.target),
            Some(majit_ir::Value::Ref(concrete))
                if concrete.as_usize() == arr_ptr as usize
        )
        .then_some(write.target)
    });
    let array_box =
        pending_array_box.unwrap_or_else(|| frame_locals_cells_stack_array(ctx, frame_box));
    // `frame_locals_cells_stack_array` is `GETFIELD_GC_R` of the array
    // field (`virtualizable.py` `read_boxes` getattr). Stamp the live
    // array GCREF so the following `GETARRAYITEM_GC_R` loads see it.
    ctx.try_set_opref_concrete(
        array_box,
        majit_ir::Value::Ref(majit_ir::GcRef(arr_ptr as usize)),
    );

    let mut registers_r = vec![OpRef::NONE; valuestackdepth];
    let mut concrete_r = vec![majit_ir::Value::Void; valuestackdepth];
    for k in 0..valuestackdepth {
        if Some(k) == pending_result_abs_slot || stream_covered.get(k).copied().unwrap_or(false) {
            continue;
        }
        // `_prepare_pendingfields` precedes `consume_boxes` in resume.py. If
        // this exact materialized locals array was just written, consume the
        // decoded value box directly. The pending descriptor may be the
        // generic virtualizable-array descriptor while the PyFrame reload uses
        // its concrete GC-array descriptor, so routing through a fresh GET
        // would hide the write from heap optimization despite identical boxes.
        if let Some(write) = pending_ref_array_writes.iter().rev().find(|write| {
            write.item_index == k
                && matches!(
                    ctx.box_value(write.target),
                    Some(majit_ir::Value::Ref(concrete))
                        if concrete.as_usize() == arr_ptr as usize
                )
        }) {
            registers_r[k] = write.value;
            let captured = ctx.box_value(write.value).unwrap_or_else(|| {
                majit_ir::Value::Ref(majit_ir::GcRef(arr.as_slice()[k] as usize))
            });
            concrete_r[k] = publish_fresh_recipe_ref(ctx, write.value, captured);
            continue;
        }
        let index = ctx.const_int(k as i64);
        let value = trace_array_getitem_value(ctx, array_box, index);
        registers_r[k] = value;
        let captured = ctx
            .box_value(value)
            .unwrap_or_else(|| majit_ir::Value::Ref(majit_ir::GcRef(arr.as_slice()[k] as usize)));
        concrete_r[k] = publish_fresh_recipe_ref(ctx, value, captured);
    }
    Some((registers_r, concrete_r))
}

/// resume.py `consume_boxes`: fill the semantic slots the resume stream
/// names straight from that stream, overriding whatever the paused frame's
/// image holds for them.
///
/// `stream_slots` is `(index into the frame's decoded value section, semantic
/// `locals_cells_stack_w` slot)`, built by inverting color -> slot with the
/// per-pc `pcdep` map the encoder used.
#[allow(clippy::too_many_arguments)]
fn overlay_stream_ref_slots(
    ctx: &mut majit_metainterp::TraceCtx,
    stream_slots: &[(usize, usize)],
    values: &[&majit_ir::resumedata::RebuiltValue],
    registers_r: &mut [OpRef],
    concrete_r: &mut [majit_ir::Value],
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    resume_data: &majit_metainterp::ResumeDataResult,
    fail_values: &[i64],
    fail_types: &[Type],
    backend: &dyn majit_backend::Backend,
    cache: &mut BridgeVirtualCache<'_>,
    _nlocals: usize,
) {
    for &(pos, slot) in stream_slots {
        let (box_ref, value) = bridge_decode_box(
            ctx,
            values[pos],
            Type::Ref,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        if !overlay_value_may_write_local(Some(&value)) {
            continue;
        }
        registers_r[slot] = box_ref;
        concrete_r[slot] = publish_fresh_recipe_ref(ctx, box_ref, value);
    }
}

/// Live boxes of a helper recipe in bank order (`get_list_of_active_boxes`).
/// The int/float/ref banks stay color-indexed; this flattens them to the
/// resume-section order `frame_value_count_at` counts.
pub(crate) fn recipe_live_boxes(recipe: &ReconstructRecipe) -> Vec<OpRef> {
    let idx = frame_liveness_reg_indices_by_bank_from_pc(recipe.jitcode_index, recipe.jitcode_pc);
    let mut boxes = Vec::with_capacity(idx.total_len());
    for &color in &idx.int {
        boxes.push(
            recipe
                .registers_i
                .get(color as usize)
                .copied()
                .unwrap_or(OpRef::NONE),
        );
    }
    for &color in &idx.ref_ {
        boxes.push(
            recipe
                .registers_r
                .get(color as usize)
                .copied()
                .unwrap_or(OpRef::NONE),
        );
    }
    for &color in &idx.float {
        boxes.push(
            recipe
                .registers_f
                .get(color as usize)
                .copied()
                .unwrap_or(OpRef::NONE),
        );
    }
    boxes
}

/// `resume.py consume_boxes` indexes `MIFrame.registers_r` by color, not by
/// `locals_cells_stack_w` slot. The color bank is that file.
#[cfg(test)]
pub(crate) fn recipe_consume_boxes_ref_at_color(recipe: &ReconstructRecipe, color: usize) -> OpRef {
    recipe
        .registers_r_color
        .get(color)
        .copied()
        .unwrap_or(OpRef::NONE)
}

/// A descended helper body (`list.pop`, `w_list_getitem`, …) is a real
/// `MIFrame` (`capture_resumedata`). Rebuild its color-indexed banks from
/// the numbered section so the carrier can walk that jitcode from the
/// guard (`blackhole.py` `_resume_mainloop`).
fn reconstruct_transparent_helper_recipe(
    ctx: &mut majit_metainterp::TraceCtx,
    frame: &majit_ir::resumedata::RebuiltFrame,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    resume_data: &majit_metainterp::ResumeDataResult,
    fail_values: &[i64],
    fail_types: &[Type],
    backend: &dyn majit_backend::Backend,
    cache: &mut BridgeVirtualCache<'_>,
    in_a_call: bool,
) -> Option<ReconstructRecipe> {
    macro_rules! decline {
        ($class:literal) => {{
            crate::jitcode_dispatch::census_record(concat!("P2Recipe::", $class));
            return None;
        }};
    }
    if frame.pc < 0 {
        decline!("NoSnapshotPc");
    }
    // `get_list_of_active_boxes(in_a_call=True)` keeps the dest in the
    // list and writes NULL/0 there. Decode that box into its color so
    // `_setup_return_value_*` can overwrite it. A paused caller whose
    // resume pc is not a call has no dest to fill.
    if in_a_call {
        let Some(pc) = usize::try_from(frame.pc).ok() else {
            decline!("NoPendingResultColor");
        };
        let Some(p) = pyjitcode_for_jitcode_index(frame.jitcode_index) else {
            decline!("NoPendingResultColor");
        };
        use crate::jitcode_dispatch::CallResultRegister;
        if matches!(
            crate::jitcode_dispatch::call_result_register_in(p.jitcode.code.as_slice(), pc),
            CallResultRegister::Unknown
        ) {
            decline!("NoPendingResultColor");
        }
    }
    let reg_indices = frame_liveness_reg_indices_by_bank_from_pc(frame.jitcode_index, frame.pc);
    if reg_indices.total_len() != frame.values.len() {
        decline!("LivenessValueCountMismatch");
    }
    let int_len = reg_indices.int.len();
    let mut registers_i: Vec<OpRef> = Vec::new();
    for (pos, &reg_idx) in reg_indices.int.iter().enumerate() {
        let (op, val) = bridge_decode_box(
            ctx,
            &frame.values[pos],
            Type::Int,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        ctx.try_set_opref_concrete(op, val);
        let reg_idx = reg_idx as usize;
        if reg_idx >= registers_i.len() {
            registers_i.resize(reg_idx + 1, OpRef::NONE);
        }
        registers_i[reg_idx] = op;
    }
    let mut registers_r: Vec<OpRef> = Vec::new();
    let ref_base = int_len;
    for (pos, &reg_idx) in reg_indices.ref_.iter().enumerate() {
        let (op, val) = bridge_decode_box(
            ctx,
            &frame.values[ref_base + pos],
            Type::Ref,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        if op.is_none() {
            decline!("HelperRefBox");
        }
        ctx.try_set_opref_concrete(op, val);
        let reg_idx = reg_idx as usize;
        if reg_idx >= registers_r.len() {
            registers_r.resize(reg_idx + 1, OpRef::NONE);
        }
        registers_r[reg_idx] = op;
    }
    let mut registers_f: Vec<OpRef> = Vec::new();
    let float_base = int_len + reg_indices.ref_.len();
    for (pos, &reg_idx) in reg_indices.float.iter().enumerate() {
        let (op, val) = bridge_decode_box(
            ctx,
            &frame.values[float_base + pos],
            Type::Float,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        ctx.try_set_opref_concrete(op, val);
        let reg_idx = reg_idx as usize;
        if reg_idx >= registers_f.len() {
            registers_f.resize(reg_idx + 1, OpRef::NONE);
        }
        registers_f[reg_idx] = op;
    }
    Some(ReconstructRecipe {
        code_ptr: std::ptr::null(),
        jitcode_index: frame.jitcode_index,
        jitcode_pc: frame.pc,
        nlocals: 0,
        valuestackdepth: 0,
        registers_i,
        registers_r: registers_r.clone(),
        registers_f,
        concrete_r: Vec::new(),
        // Helper sections are already color-indexed (`resume.py consume_boxes`).
        // Copy the decode so `setup_reconstructed_callee_frame` seeds
        // `argboxes_r` from `registers_r_color`.
        registers_r_color: registers_r,
        concrete_r_color: Vec::new(),
        frame: OpRef::NONE,
        nargs: 0,
        len_tail: false,
        ctor_tail: false,
        rebuilt_frame: None,
        rebuilt_ec: None,
    })
}

/// Fill opcode-entry `LOAD_CONST` stack holes in a slot-indexed bridge
/// mirror before the vable image overlays interned NULL onto them.
///
/// `pcdep_slot_var_resume` records Variables only. A `LOAD_CONST None`
/// sitting under `BINARY_SLICE` (`x[:n]`) lives only in
/// `const_ref_slots_at_pc`. A guard captured inside the inlined
/// `binary_slice_values_inner` body has already popped the vable array,
/// so resume data writes `Const(Ref(0))` at that slot. Overlaying that
/// image first leaves `eval_slice_index` a PY_NULL start. Predecessor
/// lookup is required: the guard's jitcode_pc is a mid-opcode offset
/// with no exact-table row. Pred fills `OpRef::NONE` only, so a CALL
/// `PUSH_NULL` (`ConstPtr(0)`) is left untouched.
fn refill_bridge_mirror_const_ref_slots(
    ctx: &mut TraceCtx,
    jitcode_index: i32,
    jitcode_pc: i32,
    nlocals: usize,
    semantic_prefix_len: usize,
    mirror: &mut [OpRef],
) {
    if semantic_prefix_len <= nlocals {
        return;
    }
    let mut concrete_r: Vec<Value> = mirror
        .iter()
        .map(|&op| ctx.box_value(op).unwrap_or(Value::Void))
        .collect();
    refill_reconstructed_const_ref_slots(
        ctx,
        jitcode_index,
        jitcode_pc,
        None,
        semantic_prefix_len,
        mirror,
        &mut concrete_r,
    );
    for s in nlocals..semantic_prefix_len.min(mirror.len()) {
        let opref = mirror[s];
        if opref.is_none() {
            continue;
        }
        if let Some(&cv) = concrete_r.get(s) {
            if !matches!(cv, Value::Void) {
                ctx.try_set_opref_concrete(opref, cv);
            }
        }
    }
}

/// Rematerialize registerless operand-stack Ref constants at `jitcode_pc`.
///
/// `pcdep_slot_var_resume` records Variables only. A Ref constant on the
/// opcode-entry stack (`LOAD_CONST` / `LOAD_SMALL_INT`, COMPARE `== 0`) lives
/// only in `const_ref_slots_at_pc`. `popvalue` then writes NULL over those
/// slots (`pyframe.py`), so a guard that resumes at the opcode start must
/// refill them or the re-pop reads PY_NULL.
fn refill_reconstructed_const_ref_slots(
    ctx: &mut TraceCtx,
    jitcode_index: i32,
    jitcode_pc: i32,
    pending_result_abs_slot: Option<usize>,
    valuestackdepth: usize,
    registers_r: &mut [OpRef],
    concrete_r: &mut [majit_ir::Value],
) {
    for (slot, raw) in const_ref_slots_from_pc_pred(jitcode_index, jitcode_pc) {
        let s = slot as usize;
        if Some(s) == pending_result_abs_slot {
            continue;
        }
        if s < valuestackdepth && s < registers_r.len() && s < concrete_r.len() {
            // A live recipe box is this frame's slot (`PUSH_NULL`
            // `ConstPtr(0)`, a Method, a local). Predecessor `LOAD_CONST`
            // None in `const_ref_slots` must not replace CALL's
            // `null_or_self` sentinel: `store_reconstructed_callee_array_image`
            // would write that None onto the callee array and CALL would
            // prepend it (`list.append() 2 given`). Portal boxes stay
            // untouched (`resume.py` `rebuild_from_resumedata`).
            if !registers_r[s].is_none() {
                continue;
            }
            let op = ctx.const_ref(raw);
            let value = value_for_slot(Type::Ref, raw);
            registers_r[s] = op;
            concrete_r[s] = value;
        }
    }
    // Interned `ConstPtr(0)` after tracing pops is a hole when this
    // exact pc lists a non-null `LOAD_CONST` (COMPARE_OP rhs). Do not
    // stamp interned 0 (`replace_box` would rewrite every NULL slot).
    // Predecessor fill stays off this arm so CALL's `PUSH_NULL` is not
    // replaced by a prior `LOAD_CONST` None.
    for (slot, raw) in const_ref_slots_from_pc_exact(jitcode_index, jitcode_pc) {
        if raw == 0 {
            continue;
        }
        let s = slot as usize;
        if Some(s) == pending_result_abs_slot {
            continue;
        }
        if s < valuestackdepth && s < registers_r.len() && s < concrete_r.len() {
            if !registers_r[s].as_const_ptr().is_some_and(|g| g.is_null()) {
                continue;
            }
            let op = ctx.const_ref(raw);
            let value = value_for_slot(Type::Ref, raw);
            registers_r[s] = op;
            concrete_r[s] = value;
        }
    }
}

/// A reconstructed level that is a helper `MIFrame`: no Python `w_code`,
/// not `descr_call`'s tail, not `operation.py len`'s operator tail.
///
/// `resume.py rebuild_from_resumedata` still `newframe(jitcode)` for these;
/// pyre's carrier drain walks the helper jitcode from the encoded pc.
pub(crate) fn recipe_is_helper_mi_frame(recipe: &ReconstructRecipe) -> bool {
    recipe.code_ptr.is_null() && !recipe.len_tail && !recipe.ctor_tail
}

/// Decode a helper jitcode section (`code_ptr` null) into a recipe the
/// carrier drain can walk. `resume.py consume_boxes` fills the helper's
/// registers from the section; there is no `PyFrame` to rebuild.
fn reconstruct_helper_mi_frame_recipe(
    ctx: &mut majit_metainterp::TraceCtx,
    frame: &majit_ir::resumedata::RebuiltFrame,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    resume_data: &majit_metainterp::ResumeDataResult,
    fail_values: &[i64],
    fail_types: &[Type],
    backend: &dyn majit_backend::Backend,
    cache: &mut BridgeVirtualCache<'_>,
) -> Option<ReconstructRecipe> {
    macro_rules! decline {
        ($class:literal) => {{
            crate::jitcode_dispatch::census_record(concat!("P2Recipe::", $class));
            return None;
        }};
    }
    if frame.pc < 0 {
        decline!("HelperNoSnapshotPc");
    }
    let Some(pjc) = pyjitcode_for_jitcode_index(frame.jitcode_index) else {
        decline!("HelperNoPjc");
    };
    let pc = frame.pc as usize;
    if !pjc.jitcode.can_decode_live_vars(pc, op_live()) {
        decline!("HelperNoLive");
    }
    // Whole-helper `has_abort_opcode` would refuse an Integer-arm pc of
    // a body that still has `abort/` on another arm. The blackhole is
    // seated at this section's pc (`convert_and_run_from_pyjitpl`).
    if crate::jitcode_dispatch::helper_resume_can_reach_abort(frame.jitcode_index as usize, pc) {
        decline!("HelperHasAbort");
    }
    let reg_indices = frame_liveness_reg_indices_by_bank_from_pc(frame.jitcode_index, frame.pc);
    let values: Vec<&majit_ir::resumedata::RebuiltValue> = frame.values.iter().collect();
    if reg_indices.total_len() != values.len() {
        decline!("HelperLivenessValueCountMismatch");
    }
    let int_len = reg_indices.int.len();
    let mut registers_i: Vec<OpRef> = Vec::new();
    let mut registers_f: Vec<OpRef> = Vec::new();
    for (pos, &reg_idx) in reg_indices.int.iter().enumerate() {
        let (op, val) = bridge_decode_box(
            ctx,
            values[pos],
            Type::Int,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        ctx.try_set_opref_concrete(op, val);
        let reg_idx = reg_idx as usize;
        if reg_idx >= registers_i.len() {
            registers_i.resize(reg_idx + 1, OpRef::NONE);
        }
        registers_i[reg_idx] = op;
    }
    let float_base = int_len + reg_indices.ref_.len();
    for (pos, &reg_idx) in reg_indices.float.iter().enumerate() {
        let (op, val) = bridge_decode_box(
            ctx,
            values[float_base + pos],
            Type::Float,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        ctx.try_set_opref_concrete(op, val);
        let reg_idx = reg_idx as usize;
        if reg_idx >= registers_f.len() {
            registers_f.resize(reg_idx + 1, OpRef::NONE);
        }
        registers_f[reg_idx] = op;
    }
    let (registers_r_color, by_color_c) = decode_ref_color_bank(
        ctx,
        &values,
        int_len,
        &reg_indices.ref_,
        rd_virtuals,
        resume_data,
        fail_values,
        fail_types,
        backend,
        cache,
    );
    let concrete_r_color = rooted_ref_color_concretes(ctx, &registers_r_color, &by_color_c);
    crate::jitcode_dispatch::census_record("P2Recipe::HelperMiFrame");
    Some(ReconstructRecipe {
        code_ptr: std::ptr::null(),
        jitcode_index: frame.jitcode_index,
        jitcode_pc: frame.pc,
        nlocals: 0,
        valuestackdepth: 0,
        registers_i,
        registers_r: registers_r_color.clone(),
        registers_f,
        concrete_r: concrete_r_color.clone(),
        registers_r_color,
        concrete_r_color,
        frame: OpRef::NONE,
        nargs: 0,
        len_tail: false,
        ctor_tail: false,
        rebuilt_frame: None,
        rebuilt_ec: None,
    })
}

/// Decode one suspended inline-callee frame's resume section into a
/// [`ReconstructRecipe`], or `None` to decline the multi-frame inline rebuild.
///
/// `resume.py rebuild_from_resumedata` (`newframe(jitcode)` +
/// `setup_resume_at_op` + `consume_boxes` per suspended frame) ALWAYS
/// allocates and refills every inlined frame — its snapshot writer guarantees
/// the liveness invariants the reader consumes. Pyre's per-function portal
/// model + super-instruction bytecode cannot guarantee those invariants for
/// every reconstructed callee, so this returns `None` exactly where a rebuild
/// would be unsound: a no-snapshot pc, an unresolved jitcode, a pure cellvar
/// band, unrecoverable callee globals, a missing callee frame red, an
/// `enumerate_vars` count that disagrees with the encoded section
/// (`consume_boxes`), or an int/float-bank register with no boxed-Ref source.
/// Existing freevar cell objects, and a cellvar that
/// overlaps a varname, are ordinary entries in the frame red's
/// `locals_cells_stack_w` array and are rebuilt with that frame, exactly as
/// `resume.py consume_boxes` rebuilds every MIFrame slot.
///
/// On `None` the caller keeps an empty multi-frame carrier and aborts through
/// `P2Drain::NoRecipes` to blackhole resume. A root-only bridge would discard
/// the pending callee result, unlike `resume.py rebuild_from_resumedata`.
pub(crate) fn reconstruct_inline_recipe(
    ctx: &mut majit_metainterp::TraceCtx,
    frame: &majit_ir::resumedata::RebuiltFrame,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    resume_data: &majit_metainterp::ResumeDataResult,
    fail_values: &[i64],
    fail_types: &[Type],
    backend: &dyn majit_backend::Backend,
    cache: &mut BridgeVirtualCache<'_>,
    in_a_call: bool,
    pending_ref_array_writes: &[PendingRefArrayWrite],
) -> Option<ReconstructRecipe> {
    // Each decline below ends the whole multi-frame path (`recipes.clear()` in
    // the caller), so name every class: an uncensused decline is invisible in
    // the corpus and shows up only as the caller's NoRecipes abort.
    macro_rules! decline {
        ($class:literal) => {{
            crate::jitcode_dispatch::census_record(concat!("P2Recipe::", $class));
            return None;
        }};
    }
    if frame.pc < 0 {
        decline!("NoSnapshotPc");
    }
    // `descr_call`'s tail reconstructs no Python frame. Its jitcode has no
    // code object, so every check below would decline it, and the whole chain
    // with it. `resume.py rebuild_from_resumedata` still fills this level's
    // registers from its section; the drain walks `descr_call_tail` from the
    // resume pc (`bh_check_init_returned_none`, then `ref_return`).
    if crate::ctor_continuation::is_installed_level(frame.jitcode_index) {
        // In-call `-live-` names r0 (the instance) alone; after
        // CALL_ASSEMBLER both r0 and r1 are live (`descr_call` after
        // `get_and_call_args`).
        if frame.values.len() != 1 && frame.values.len() != 2 {
            decline!("CtorTailArity");
        }
        let mut registers_r = Vec::with_capacity(frame.values.len());
        for value in &frame.values {
            let (boxed, _) = bridge_decode_box(
                ctx,
                value,
                Type::Ref,
                rd_virtuals,
                resume_data,
                fail_values,
                fail_types,
                backend,
                cache,
            );
            if boxed.is_none() {
                decline!("CtorTailBox");
            }
            registers_r.push(boxed);
        }
        return Some(ReconstructRecipe {
            code_ptr: std::ptr::null(),
            jitcode_index: frame.jitcode_index,
            jitcode_pc: frame.pc,
            nlocals: 0,
            valuestackdepth: 0,
            registers_i: Vec::new(),
            registers_r,
            registers_f: Vec::new(),
            concrete_r: Vec::new(),
            registers_r_color: Vec::new(),
            concrete_r_color: Vec::new(),
            frame: OpRef::NONE,
            nargs: 0,
            len_tail: false,
            ctor_tail: true,
            rebuilt_frame: None,
            rebuilt_ec: None,
        });
    }
    // An operator's tail (`crate::operator_continuation`) or the generator
    // `_send_ex` tail reconstructs no Python frame either. `capture_resumedata`
    // keeps `operation.py len` / `_send_ex` on the framestack. This level is
    // that tail: no code object, applied after `__len__` / `_send_ex` returns.
    // Decode this level's registers from its resume section and mark
    // `len_tail` so the drain walks the residual (`bh_len_tail` /
    // `bh_send_ex_tail`) after the inlined callee returns.
    if crate::operator_continuation::is_installed_level(frame.jitcode_index)
        || crate::jitcode_dispatch::send_ex_continuation_is_installed_level(frame.jitcode_index)
    {
        // `resume.py consume_boxes` fills the bank named by liveness.
        // The post-residual Truth answer is an int, while its paused
        // dunder result is a ref at the earlier resume coordinate.
        let mut recipe = reconstruct_transparent_helper_recipe(
            ctx,
            frame,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
            in_a_call,
        )?;
        recipe.len_tail = true;
        return Some(recipe);
    }
    if jitcode_is_transparent_helper(frame.jitcode_index) {
        return reconstruct_transparent_helper_recipe(
            ctx,
            frame,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
            in_a_call,
        );
    }
    let resume_py =
        crate::py_coord::resume_py_pc_for_jitcode_word(frame.jitcode_index, frame.pc) as usize;
    // `resume_py_pc_for_jitcode_word` on an `in_a_call` word is the CALL's
    // fallthrough (interpreter lasti). `get_list_of_active_boxes` still
    // counts the CALL's operands, so `stack_depth_at` uses the CALL site.
    let py_pc = if in_a_call {
        crate::py_coord::call_site_py_pc_for_resume_word(frame.jitcode_index, frame.pc)
            .map(|pc| pc as usize)
            .unwrap_or(resume_py)
    } else {
        resume_py
    };
    let Some(raw_code) = raw_code_for_jitcode_index(frame.jitcode_index) else {
        decline!("NoCodeForJitcodeIndex");
    };
    // Re-read the wrapper from the jitcode's `payload.w_code` slot, which
    // the GC forwards; a copied wrapper would go stale
    // (`gctransform/shadowstack.py`).
    let _ = raw_code;
    let w_code = recover_inline_callee_code(frame.jitcode_index);
    if w_code.is_null() {
        // A jitcode with no Python `w_code` is a helper `MIFrame`
        // (`pyjitpl.py` `_opimpl_inline_call*` / `newframe`). Decode its
        // live boxes the way `consume_boxes` fills the helper registers;
        // the drain walks that jitcode from the guard pc.
        return reconstruct_helper_mi_frame_recipe(
            ctx,
            frame,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
    }
    let raw_code = unsafe { pyre_interpreter::w_code_get_ptr(w_code as pyre_object::PyObjectRef) };
    if raw_code.is_null() {
        decline!("NullRawCode");
    }
    let code_ref = unsafe { &*raw_code };
    // Cell and free variable slots are ordinary `locals_cells_stack_w`
    // entries (`PyFrame._stack_start` puts the operand stack behind them), so
    // they are rebuilt with the frame like every other slot, as
    // `consume_boxes` rebuilds every MIFrame register.  The forward inline
    // (`try_walker_inline_resolved_user_call`) threads the closure's cells
    // into that band and stores a fresh `w_cell_new` for each pure cellvar,
    // as `PyFrame::finish_for_call_with_globals_obj` does; a cellvar that
    // also names a parameter keeps that varname's slot, which `MAKE_CELL`
    // wraps in the callee prologue.
    // pyframe.py get_w_globals get_w_globals_storage(): the reconstructed callee frame's
    // globals come from its own pycode (`assemble_bridge_inline_pending`
    // resolves them the same way via `recover_inline_callee_globals`). If the
    // payload's owner PyCode carries no globals yet, there is nothing to
    // restore, so abort to the single-frame bridge — the forward inline path
    // declines the same way.
    if recover_inline_callee_globals(frame.jitcode_index).is_null() {
        decline!("NoCalleeGlobals");
    }
    let frame_nlocals = code_ref.varnames.len();
    // PyPy's MIFrame register prefix and PyFrame's physical stack base include
    // cell/freevar slots (`pyframe.py`). All semantic slot/color maps
    // below are keyed to that full prefix, so treat it as the recipe's
    // historical `nlocals` value. This is what keeps LOAD_DEREF attached to
    // the reconstructed callee frame rather than collapsing onto its caller.
    let nlocals = frame_nlocals + pyre_interpreter::pyframe::ncells(code_ref);

    let liveness = crate::liveness::liveness_for(raw_code);
    let stack_only = match liveness.stack_depth_at(py_pc) {
        Some(d) => d,
        None => decline!("NoStackDepthAtPc"),
    };
    // `get_list_of_active_boxes` (`pyjitpl.py`): `in_a_call` is true for
    // every non-top frame (`opencoder.py` `create_snapshot` /
    // `capture_resumedata`). The destination is the call's last operand
    // (`self.bytecode[self.pc - 1]`) and the bank is
    // `self._result_argcode`. `frame.pc` is the post-call `-live-`
    // coordinate, so the call is the op that ends there. The
    // after-residual color table is keyed by the CALL offset
    // (`result_color_after_residual_for_jitcode_pc`); feeding it this
    // resume pc would read the next Python instruction's TOS.
    // `'v'` (`CallResultRegister::Void`) clears no register. A loop-header
    // CALL_ASSEMBLER residualized by `opimpl_jit_merge_point` has no
    // result at all; `call_result_register_in` returns Void for that
    // merge-point coordinate (the marker itself, the op3 `-live-` before
    // it, or the op2 `-live-` after it). Any other miss declines.
    // `'i'` / `'f'` dest is `registers_i` / `registers_f` (`CONST_FALSE` /
    // `CONST_FZERO` in `get_list_of_active_boxes`); `_setup_return_value_i`
    // / `_setup_return_value_f` overwrite that color. It is not a
    // `locals_cells_stack_w` slot, so `pending_result_color` stays None —
    // the same accept `reconstruct_transparent_helper_recipe` already
    // uses for a numbered helper parent.
    let pending_result_color = if in_a_call {
        let Some(pc) = usize::try_from(frame.pc).ok() else {
            decline!("NoPendingResultColor");
        };
        let Some(p) = pyjitcode_for_jitcode_index(frame.jitcode_index) else {
            decline!("NoPendingResultColor");
        };
        use crate::jitcode_dispatch::CallResultRegister;
        match crate::jitcode_dispatch::call_result_register_in(p.jitcode.code.as_slice(), pc) {
            CallResultRegister::Reg('r', color) => Some(color),
            CallResultRegister::Reg('i', _) | CallResultRegister::Reg('f', _) => None,
            CallResultRegister::Void => None,
            CallResultRegister::Unknown => decline!("NoPendingResultColor"),
            CallResultRegister::Reg(_, _) => decline!("PendingResultNotRef"),
        }
    } else {
        None
    };
    // `MIFrame.get_list_of_active_boxes` (`pyjitpl.py`) writes CONST_NULL into
    // `registers_r[index]` where `index = ord(self.bytecode[self.pc - 1])`
    // — the result COLOR, not the TOS semantic slot.  The recipe banks are
    // slot-indexed, so invert that color through the same pcdep map the
    // encoder used when a slot exists.  A TOS (`nlocals + stack_only - 1`)
    // skip leaves the dest color's slot filled and the live sibling that
    // owns TOS empty, which `recipe_parent_frame_from_recipe` then declines
    // as `P2Parent::RefBankHole`.
    let mut maps = bridge_semantic_maps_from_jitcode_pc(frame.jitcode_index, frame.pc);
    // `assemble_bridge_inline_pending` reads the same recipe's map via
    // `pcdep_trivia_at` (`pcdep_trivia_for_jitcode_pc`). At a loop-header
    // `-live-` whose containing py is trivia (`ExtendedArg`), that twin holds
    // `skip_python_trivia_forward`'s opcode map, which is the live color→slot
    // inversion used below.
    maps.pcdep_entries = pcdep_trivia_at(frame.jitcode_index, frame.pc).unwrap_or_default();
    // `MIFrame.get_list_of_active_boxes` (`pyjitpl.py`) under `in_a_call`
    // clears only the pending call's result register (`_result_argcode` and
    // `ord(self.bytecode[self.pc - 1])`) to `CONST_NULL` / `CONST_FALSE` /
    // `CONST_FZERO`. `MIFrame.make_result_of_lastop` and
    // `BlackholeInterpreter._setup_return_value_r` fill that color; the
    // dest is a jitcode register, not a `locals_cells_stack_w` slot. Invert
    // through pcdep when a slot exists so the recipe leaves it empty. A dest
    // color without a pcdep slot stays a register color: drop it from the
    // ref liveness bank via `pending_value_index`.
    // `unreconstructable_operand_floor` already exempts the post-call result
    // slot because it keys on `pending_result_color.is_some()`.
    let pending_result_abs_slot = match pending_result_color {
        Some(color) => {
            semantic_ref_slot_for_reg_color(nlocals, stack_only, &maps.pcdep_entries, color)
        }
        None => None,
    };
    // `stack_depth_at(pc)` is the depth BEFORE executing `pc` (`[0]` is the
    // entry depth and `[pc + 1]` is `pc`'s fallthrough depth), so at the call
    // site an `in_a_call` frame is paused on, it still counts the whole operand
    // region the call consumes — the callable and every argument.  Resuming
    // once the callee returns collapses that region to one result, which the
    // framestack walk delivers through `make_result_of_lastop` rather than from
    // resumedata, so no callee ever flushed those operands to
    // `locals_cells_stack_w` and none of them is reconstructable.  Exempt the
    // whole region from the mandatory-operand demand below, not just its
    // topmost slot: with one argument or more the top slot alone left the
    // callable and the arguments demanded, so every argument-taking inlined
    // call declined and its guard was blacklisted.  A void call consumes its
    // operands the same way, so the exemption follows `in_a_call`; only a
    // `'r'` call's result occupies the topmost post-call slot (int/float
    // results have no `locals_cells_stack_w` slot), so a void or int/float
    // call's floor stays at the post-call depth and keeps every slot below it
    // demanded.
    let unreconstructable_operand_floor = if in_a_call {
        let result_slots = usize::from(pending_result_color.is_some());
        liveness
            .stack_depth_at(resume_py)
            .map(|post| nlocals + post.saturating_sub(result_slots))
    } else {
        None
    };
    let reg_indices = frame_liveness_reg_indices_by_bank_from_pc(frame.jitcode_index, frame.pc);
    // `get_list_of_active_boxes(in_a_call=True)` keeps dest in the live list
    // and writes `CONST_NULL` (r) / `CONST_FALSE` (i) / `CONST_FZERO` (f)
    // there. `ResumeDataBoxReader.consume_boxes` decodes that box into
    // `registers_r[index]` like every other live color. Leave dest in
    // `reg_indices.ref_` and consume `frame.values` as encoded: dest
    // decodes into `by_color_r` / `registers_r_color` as that NULL constant.
    // The dest color's semantic `locals_cells_stack_w` slot still holds the
    // in-flight operand; `pending_result_abs_slot` skips filling it.
    // `make_result_of_lastop` / `call_result_register_in` overwrite dest on
    // return.
    // `consume_boxes`: the liveness enumeration count must match the encoded
    // frame section exactly (dest included).
    if reg_indices.total_len() != frame.values.len() {
        decline!("LivenessValueCountMismatch");
    }
    // resume.py rebuild_from_resumedata hands `consume_boxes` all three banks
    // (`f.registers_i, f.registers_r, f.registers_f`), so decode them all here.
    //
    // The int/float banks decode COLOR-indexed and STAY that way, unlike the
    // Ref bank which is inverted to `locals_cells_stack_w` slots below.  That
    // array is a W_Root array (virtualizable.py read_boxes), so an unboxed temp has
    // no slot to invert a color into; it has no home outside the register file
    // in the first place, which is exactly how `registers_i` holds it upstream.
    // `PyreSym::registers_i` is likewise read by color (trace_opcode.rs), and
    // `assemble_bridge_inline_pending` copies the bank across unchanged.
    //
    // Decoded before the portal-callee branch below so both its returns carry
    // the banks, and so the section offsets are computed once: the encoder
    // enumerates live boxes in bank order and `frame.values` mirrors it, so
    // the Ref section starts at `int_len` (dest is in that section as the
    // encoded NULL).
    let int_len = reg_indices.int.len();
    let mut registers_i: Vec<OpRef> = Vec::new();
    let mut registers_f: Vec<OpRef> = Vec::new();
    for (pos, &reg_idx) in reg_indices.int.iter().enumerate() {
        let (op, val) = bridge_decode_box(
            ctx,
            &frame.values[pos],
            Type::Int,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        // The failarg's value at this guard, threaded onto the OpRef-keyed
        // shadow the same way the frame red's is: without it the re-executed
        // callee reads the register as symbolic-only and stops at the first
        // condition it has to fold (`GotoIfNotValueNotConcrete`).
        ctx.try_set_opref_concrete(op, val);
        let reg_idx = reg_idx as usize;
        if reg_idx >= registers_i.len() {
            registers_i.resize(reg_idx + 1, OpRef::NONE);
        }
        registers_i[reg_idx] = op;
    }
    let float_base = int_len + reg_indices.ref_.len();
    for (pos, &reg_idx) in reg_indices.float.iter().enumerate() {
        let (op, val) = bridge_decode_box(
            ctx,
            &frame.values[float_base + pos],
            Type::Float,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        ctx.try_set_opref_concrete(op, val);
        let reg_idx = reg_idx as usize;
        if reg_idx >= registers_f.len() {
            registers_f.resize(reg_idx + 1, OpRef::NONE);
        }
        registers_f[reg_idx] = op;
    }
    // The Ref section alone, so every `reg_indices.ref_` position below indexes
    // it directly instead of carrying the `int_len` offset to each use site.
    let ref_values: Vec<&majit_ir::resumedata::RebuiltValue> =
        frame.values[int_len..float_base].iter().collect();

    // Virtualizable-callee shape (pyre's "every function is its own portal"
    // model): the callee's live ref registers are the portal reds [frame, ec]
    // (and, at a mid-expression pause, operands kept live across a CALL), while
    // its locals live in the `frame` red's own
    // `locals_cells_stack_w` virtual array — the same place the ROOT frame keeps
    // its locals — NOT in the register section. Recover them into REGISTER-
    // SECTION slots so the bridge rebuilds the callee as a plain MIFrame
    // (resume.py newframe + reload, reading `registers_r`), convergent
    // with the RPython frame shape and creating NO new vable. Locals live
    // only in that array, so the consume_boxes color bank below would not
    // recover them.
    //
    // An `in_a_call` callee suspended at one of its own CALL sites keeps dest
    // in `reg_indices.ref_` (`get_list_of_active_boxes(in_a_call=True)`),
    // decoded as `CONST_NULL` into its color (`consume_boxes`). When dest
    // coincides with the `ec` portal red, that color is already in the live
    // list, so the bank carries both reds. The classifier keys off the frame
    // red: `pec_reg` is consumed only by this gate; the reconstruction body
    // threads `pframe_reg` -> `frame_vidx` -> the `locals_cells_stack_w`
    // array and never reads `ec`. Dest's semantic slot is skipped by
    // `pending_result_abs_slot` and delivered later by `make_result_of_lastop`.
    let (pframe_reg, pec_reg) = portal_red_regs_at(frame.jitcode_index);
    let (pframe_reg, pec_reg) = (pframe_reg as u32, pec_reg as u32);
    let has_frame = reg_indices.ref_.contains(&pframe_reg);
    // The Ref bank decodes COLOR-indexed (the liveness register `reg_idx` is the
    // post-regalloc color). Built once here so both portal returns and the
    // generic tail share the same vector.
    let values: Vec<&majit_ir::resumedata::RebuiltValue> = frame.values.iter().collect();
    let (by_color_r, by_color_c) = decode_ref_color_bank(
        ctx,
        &values,
        int_len,
        &reg_indices.ref_,
        rd_virtuals,
        resume_data,
        fail_values,
        fail_types,
        backend,
        cache,
    );
    // resume.py `_callback_r` writes every live register; here the encoder
    // (`collect_outer_active_boxes`) writes `CONST_NULL` for a slot-less color
    // it could not source from the walk register, because the shared `-live-`
    // marker's union liveness can list colors dead at this PC (`pyjitpl.py`
    // `get_list_of_active_boxes` has per-PC liveness and no such marker).
    // Overlay has no slot for that color (`overlay_heap_slots_for_reg_color`
    // is empty), so it cannot write a local. It is not a reason to skip the
    // frame image restore (`ResumeDataBoxReader.consume_vable_info`); it
    // rides in `registers_r_color`. A slot-less color that carries a real
    // box stays there too. Portal reds (`pframe_reg`/`pec_reg`) are the
    // vable restore inputs.
    //
    // `get_list_of_active_boxes(in_a_call=True)` writes `CONST_NULL` into the
    // call dest (`ord(self.bytecode[self.pc - 1])`) and still lists it.
    // `clear_in_a_call_result` does the same before numbering. Dest is a
    // register `_setup_return_value_r` / `make_result_of_lastop` fill; it
    // has no `locals_cells_stack_w` slot until the after-call
    // `setarrayitem_vable_r`. After-pops CALL dests reuse opcode-entry
    // local colors (`build_pop_slot_colors`) and live in the register
    // section, not in `locals_cells_stack_w`.
    let pop_dests = pop_dest_ref_colors(frame.jitcode_index, frame.pc);
    let portal_callee = has_frame;
    if pframe_reg != u32::from(u16::MAX) && pec_reg != u32::from(u16::MAX) && portal_callee {
        // Distinguish the sibling-operand admission (a live color beyond the
        // portal reds) from the canonical reds-only shape so the corpus shows
        // what exercises the widened acceptance.
        if reg_indices
            .ref_
            .iter()
            .any(|&c| c != pframe_reg && c != pec_reg)
        {
            crate::jitcode_dispatch::census_record("P2Recipe::PortalSiblingAdmit");
        }
        use majit_ir::resumedata::{RebuiltValue, TAGVIRTUAL, UNINITIALIZED_TAG, untag};
        let Some(frame_pos) = reg_indices.ref_.iter().position(|&c| c == pframe_reg) else {
            decline!("NoFrameRedPosition");
        };
        let valuestackdepth = nlocals + stack_only;
        // resume.py `consume_boxes` refills a paused frame from the
        // resume stream alone.  Both frame images read below are pyre's
        // stand-in for the slots that stream never names — a portal callee
        // keeps its locals in `locals_cells_stack_w` rather than the register
        // section — but wherever the stream DOES name a slot it is
        // authoritative: that slot lives in a machine register neither image
        // has been written back from.  A residual call's result at the guard is
        // exactly that shape, and reading the image there yields NULL (the
        // stale pre-call array entry for a forced frame, the never-stored
        // `NewArrayClear` entry for a virtual one), so the next residual
        // consuming it would take that hole in place of the live value.
        // Invert color -> slot with the exact resume coordinate. Leftover
        // interior of `int_sub_jump_if_ovf` has no exact pcdep; predecessor
        // opcode-entry would overlay a leftover temp onto TOS
        // (`consume_boxes` / `write_from_resume_data_partial`).
        let overlay_pcdep = overlay_pcdep_at(frame.jitcode_index, frame.pc);
        let mut stream_slots: Vec<(usize, usize)> = Vec::new();
        let mut stream_covered = vec![false; valuestackdepth];
        for (pos, &color) in reg_indices.ref_.iter().enumerate() {
            let slots = overlay_heap_slots_for_reg_color(
                nlocals,
                stack_only,
                &overlay_pcdep,
                &pop_dests,
                resume_pc_hides_pop_dests(frame.jitcode_index, frame.pc),
                color as usize,
            );
            if slots.is_empty() {
                // A portal red is a scratch value only when this per-PC map
                // gives its color no semantic owner.  The entry-time frame/ec
                // colors may be reused for live operands at arbitrary resume
                // PCs; in that case the resume stream is authoritative and
                // must overlay the callee's own frame image below.
                continue;
            }
            for slot in slots {
                // The pending call result is delivered by
                // `make_result_of_lastop`, not from resumedata, so its slot
                // stays unwritten here.
                if slot >= valuestackdepth
                    || Some(slot) == pending_result_abs_slot
                    || stream_covered[slot]
                {
                    continue;
                }
                // A leftover dest / unboxed hole is `CONST_NULL` in the
                // color bank. Locals come from the vable / virtual array
                // (`write_from_resume_data_partial`); claiming the slot
                // here would skip that reconstruction and store NULL.
                if !overlay_value_may_write_local(by_color_c.get(color as usize)) {
                    continue;
                }
                stream_covered[slot] = true;
                stream_slots.push((pos, slot));
            }
        }
        if !stream_slots.is_empty() {
            crate::jitcode_dispatch::census_record("P2Recipe::StreamSlotOverImage");
        }
        // resume.py rebuild_from_resumedata consumes the saved boxes
        // for every frame without requiring the frame object itself to remain
        // virtual.  A Pyre callee frame can be forced before the guard (for
        // example Random.shuffle's loop frame), in which case the frame red is
        // a Box failarg rather than TAGVIRTUAL.  Its semantic locals/stack are
        // still recoverable from that frame's own locals_cells_stack_w array.
        //
        // Load them symbolically from the failarg-owned frame instead of
        // baking the first guard hit's concrete values as constants.  The
        // reconstructed bridge therefore reads the current frame image on
        // every execution, exactly as consume_boxes rebuilds a fresh MIFrame
        // from the current deadframe.
        if !matches!(ref_values[frame_pos], RebuiltValue::Virtual(_)) {
            let (frame_box, frame_value) = bridge_decode_box(
                ctx,
                ref_values[frame_pos],
                Type::Ref,
                rd_virtuals,
                resume_data,
                fail_values,
                fail_types,
                backend,
                cache,
            );
            let majit_ir::Value::Ref(frame_ref) = frame_value else {
                return None;
            };
            ctx.try_set_opref_concrete(frame_box, frame_value);

            let (mut registers_r, mut concrete_r) = reconstruct_materialized_frame_slots(
                ctx,
                frame_box,
                frame_ref,
                valuestackdepth,
                pending_result_abs_slot,
                &stream_covered,
                pending_ref_array_writes,
            )?;
            overlay_stream_ref_slots(
                ctx,
                &stream_slots,
                &ref_values,
                &mut registers_r,
                &mut concrete_r,
                rd_virtuals,
                resume_data,
                fail_values,
                fail_types,
                backend,
                cache,
                nlocals,
            );
            refill_reconstructed_const_ref_slots(
                ctx,
                frame.jitcode_index,
                frame.pc,
                pending_result_abs_slot,
                valuestackdepth,
                &mut registers_r,
                &mut concrete_r,
            );
            crate::jitcode_dispatch::census_record("P2Recipe::MaterializedFrameAdmit");
            let concrete_r_color = rooted_ref_color_concretes(ctx, &by_color_r, &by_color_c);
            return Some(ReconstructRecipe {
                code_ptr: raw_code as *const (),
                jitcode_index: frame.jitcode_index,
                jitcode_pc: frame.pc,
                nlocals,
                valuestackdepth,
                registers_i,
                registers_r,
                registers_f,
                concrete_r,
                registers_r_color: by_color_r,
                concrete_r_color,
                frame: frame_box,
                nargs: frame_nlocals,
                len_tail: false,
                ctor_tail: false,
                rebuilt_frame: None,
                rebuilt_ec: None,
            });
        }
        let RebuiltValue::Virtual(frame_vidx) = ref_values[frame_pos] else {
            decline!("FrameRedNotVirtual");
        };
        // The `frame` red virtual is a PyFrame VirtualInfo; its
        // `locals_cells_stack_w` array field is at PYFRAME_LOCALS_CELLS_STACK_OFFSET.
        let array_vidx = {
            let Some(frame_virtual) = rd_virtual_at(rd_virtuals, *frame_vidx) else {
                decline!("FrameVirtualMissing");
            };
            let majit_ir::RdVirtualInfo::VirtualInfo {
                fieldnums,
                fielddescrs,
                ..
            } = frame_virtual
            else {
                decline!("FrameVirtualNotStruct");
            };
            let Some(arr_field_idx) = fielddescrs
                .iter()
                .position(|fd| fd.offset == crate::frame_layout::PYFRAME_LOCALS_CELLS_STACK_OFFSET)
            else {
                decline!("NoLocalsArrayField");
            };
            let Some(&arr_fieldnum) = fieldnums.get(arr_field_idx) else {
                decline!("LocalsArrayFieldnumMissing");
            };
            let (av, tb) = untag(arr_fieldnum);
            if tb != TAGVIRTUAL {
                decline!("LocalsArrayNotVirtual");
            }
            if av < 0 {
                (rd_virtuals.map_or(0, |v| v.len()) as i32 + av) as usize
            } else {
                av as usize
            }
        };
        let Some(array_virtual) = rd_virtual_at(rd_virtuals, array_vidx) else {
            decline!("LocalsArrayVirtualMissing");
        };
        let arr: Vec<i16> = match array_virtual {
            majit_ir::RdVirtualInfo::VArrayInfoClear { fieldnums, .. }
            | majit_ir::RdVirtualInfo::VArrayInfoNotClear { fieldnums, .. } => fieldnums.clone(),
            _ => decline!("LocalsArrayNotArrayInfo"),
        };
        if valuestackdepth > arr.len() {
            decline!("LocalsArrayTooShort");
        }
        let callinfocollection = ctx.callinfocollection.clone();
        let mut registers_r = vec![OpRef::NONE; valuestackdepth];
        let mut concrete_r = vec![majit_ir::Value::Void; valuestackdepth];
        // locals_cells_stack_w is SEMANTIC-slot-ordered ([locals | stack]) and a
        // W_Root array — every live slot is Ref. An UNINITIALIZED live local is
        // CONST_NULL (`pyjitpl.py get_list_of_active_boxes`); a missing
        // operand-stack slot is unreconstructable and declines below.
        for k in 0..valuestackdepth {
            if Some(k) == pending_result_abs_slot || stream_covered[k] {
                continue;
            }
            let tag = arr[k];
            if tag == UNINITIALIZED_TAG {
                if k < nlocals {
                    let opref = ctx.const_ref(pyre_object::PY_NULL as i64);
                    registers_r[k] = opref;
                    concrete_r[k] =
                        publish_fresh_recipe_ref(ctx, opref, value_for_slot(Type::Ref, 0));
                }
                continue;
            }
            let opref = decode_fieldnum(ctx, tag, rd_virtuals, resume_data, cache);
            let bits = decode_tagged_concrete(
                tag,
                Type::Ref,
                rd_virtuals,
                fail_values,
                resume_data.num_failargs,
                resume_data.storage.as_ref(),
                backend,
                callinfocollection.as_ref(),
                cache,
            );
            registers_r[k] = opref;
            concrete_r[k] = publish_fresh_recipe_ref(ctx, opref, value_for_slot(Type::Ref, bits));
        }
        // Runs before the mandatory-operand check: a stack slot the virtual
        // array never stored is `UNINITIALIZED`/clear-NULL there but present in
        // the stream, so the overlay is what makes it reconstructable.
        overlay_stream_ref_slots(
            ctx,
            &stream_slots,
            &ref_values,
            &mut registers_r,
            &mut concrete_r,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
            nlocals,
        );
        refill_reconstructed_const_ref_slots(
            ctx,
            frame.jitcode_index,
            frame.pc,
            pending_result_abs_slot,
            valuestackdepth,
            &mut registers_r,
            &mut concrete_r,
        );
        for s in nlocals..valuestackdepth {
            if Some(s) == pending_result_abs_slot
                || unreconstructable_operand_floor.is_some_and(|floor| s >= floor)
            {
                continue;
            }
            if registers_r[s] == OpRef::NONE {
                crate::jitcode_dispatch::census_record("P2Recipe::MandatoryOperandMissing");
                return None;
            }
        }
        // The frame red itself.  A scope the parent trace still had open has
        // already materialized this virtual (the `virtualref_boxes` decode), so
        // the cache answers with that same box.
        let (frame_red, frame_red_value) = bridge_decode_box(
            ctx,
            ref_values[frame_pos],
            Type::Ref,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        ctx.try_set_opref_concrete(frame_red, frame_red_value);
        let concrete_r_color = rooted_ref_color_concretes(ctx, &by_color_r, &by_color_c);
        return Some(ReconstructRecipe {
            code_ptr: raw_code as *const (),
            jitcode_index: frame.jitcode_index,
            jitcode_pc: frame.pc,
            nlocals,
            valuestackdepth,
            registers_i,
            registers_r,
            registers_f,
            concrete_r,
            registers_r_color: by_color_r,
            concrete_r_color,
            frame: frame_red,
            nargs: frame_nlocals,
            len_tail: false,
            ctor_tail: false,
            rebuilt_frame: None,
            rebuilt_ec: None,
        });
    }

    // Without the callee frame red the rebuilt frame cannot read
    // `get_w_globals` (`debugdata.w_globals` or the code's first namespace),
    // so the reconstruction cannot know which namespace this activation
    // ran under.
    decline!("NoFrameForGlobals");
}

/// `resume.py` `consume_boxes` Ref bank, by color: decode `values[int_len..]`
/// over live `ref_colors` into `MIFrame.registers_r` (`write_a_ref` /
/// `_callback_r`). Returns `(by_color_r, by_color_c)`, `by_color_c` holding
/// what `publish_fresh_recipe_ref` published for each box.
fn decode_ref_color_bank(
    ctx: &mut majit_metainterp::TraceCtx,
    values: &[&majit_ir::resumedata::RebuiltValue],
    int_len: usize,
    ref_colors: &[u32],
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    resume_data: &majit_metainterp::ResumeDataResult,
    fail_values: &[i64],
    fail_types: &[Type],
    backend: &dyn majit_backend::Backend,
    cache: &mut BridgeVirtualCache<'_>,
) -> (Vec<OpRef>, Vec<majit_ir::Value>) {
    let mut by_color_r: Vec<OpRef> = Vec::new();
    let mut by_color_c: Vec<majit_ir::Value> = Vec::new();
    let mut value_cursor = int_len;
    for &reg_idx in ref_colors {
        let (op, val) = bridge_decode_box(
            ctx,
            values[value_cursor],
            Type::Ref,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        let reg_idx = reg_idx as usize;
        if reg_idx >= by_color_r.len() {
            by_color_r.resize(reg_idx + 1, OpRef::NONE);
            by_color_c.resize(reg_idx + 1, majit_ir::Value::Void);
        }
        by_color_r[reg_idx] = op;
        by_color_c[reg_idx] = publish_fresh_recipe_ref(ctx, op, val);
        value_cursor += 1;
    }
    (by_color_r, by_color_c)
}

/// `rooted_recipe_ref` of every live color of a decoded Ref bank.
fn rooted_ref_color_concretes(
    ctx: &mut majit_metainterp::TraceCtx,
    by_color_r: &[OpRef],
    by_color_c: &[majit_ir::Value],
) -> Vec<majit_ir::Value> {
    let mut concrete_r_color = vec![majit_ir::Value::Void; by_color_r.len()];
    for c in 0..by_color_r.len() {
        if by_color_r[c] != OpRef::NONE {
            concrete_r_color[c] = rooted_recipe_ref(ctx, by_color_r[c], by_color_c[c]);
        }
    }
    concrete_r_color
}

fn bridge_decode_box(
    ctx: &mut majit_metainterp::TraceCtx,
    v: &majit_ir::resumedata::RebuiltValue,
    expected_kind: Type,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    resume_data: &majit_metainterp::ResumeDataResult,
    fail_values: &[i64],
    fail_types: &[Type],
    backend: &dyn majit_backend::Backend,
    cache: &mut BridgeVirtualCache<'_>,
) -> (OpRef, majit_ir::Value) {
    use majit_ir::resumedata::RebuiltValue;
    let callinfocollection = ctx.callinfocollection.clone();
    let rd_consts = resume_data
        .storage
        .as_ref()
        .and_then(|s| s.rd_consts())
        .unwrap_or(&[]);
    match v {
        RebuiltValue::Box(n, tp) => {
            let opref = OpRef::input_arg_typed(*n as u32, *tp);
            let effective_tp = fail_types.get(*n).copied().unwrap_or(*tp);
            // resume.py:1264 assert box.type == kind
            assert!(
                effective_tp == expected_kind,
                "bridge_decode_box: Box({n}) type {effective_tp:?} != expected {expected_kind:?}"
            );
            // `decode_ref` reads `cpu.get_ref_value(self.deadframe, num)`.
            // `fail_values` is an unrooted copy; `fail_ref_roots` is walked.
            let bits = if effective_tp == Type::Ref {
                cache.fail_ref_root(*n).unwrap_or(fail_values[*n])
            } else {
                fail_values[*n]
            };
            (opref, value_for_slot(effective_tp, bits))
        }
        RebuiltValue::Const(_) | RebuiltValue::ConstRef(_) => {
            let c = v.const_at_use(rd_consts);
            let opref = match c.get_type() {
                Type::Ref => ctx.const_ref(c.getref_base().as_usize() as i64),
                Type::Float => ctx.const_float(c.getfloatstorage()),
                _ => ctx.const_int(c.getint()),
            };
            // resume.py:1264 assert box.type == kind
            assert!(
                c.get_type() == expected_kind,
                "bridge_decode_box: Const type {:?} != expected {:?}",
                c.get_type(),
                expected_kind,
            );
            let val = if c.get_type() == Type::Ref {
                opref
                    .inline_const_to_value()
                    .unwrap_or_else(|| value_for_slot(c.get_type(), c.as_raw_i64()))
            } else {
                value_for_slot(c.get_type(), c.as_raw_i64())
            };
            (opref, val)
        }
        RebuiltValue::Virtual(vidx) => {
            // resume.py `getvirtual_ptr`: a cache hit returns the box
            // `allocate()` already filled. Capture that before this call
            // writes the slot.
            let already = cache.get_any(*vidx).is_some() || ctx.bridge_virtual_op(*vidx).is_some();
            let opref = materialize_bridge_virtual(ctx, *vidx, rd_virtuals, resume_data, cache);
            // The applying reader allocated the object at the `NEW` it
            // recorded and stamped it there; that object is the box's value.
            // Allocating another here would give the walk a second object
            // for one box. Prefer `concrete_roots` over `concrete_of_opref`:
            // the stamp is a copy and a later `NEW` can collect.
            if expected_kind != Type::Int
                && let Some(gcref) = cache.get_concrete_ptr(*vidx)
            {
                ctx.try_set_opref_concrete(opref, majit_ir::Value::Ref(gcref));
                let live = cache.get_concrete_ptr(*vidx).unwrap_or(gcref);
                return (opref, majit_ir::Value::Ref(live));
            }
            if let Some(value) = ctx.concrete_of_opref(opref)
                && value.get_type() == expected_kind
            {
                return (opref, value);
            }
            if already {
                // Later TAGVIRTUAL: `virtuals_cache.get_ptr` hit. `allocate()`
                // already ran setfields; a second concrete SETFIELD writes
                // another `wrappeditems` array against the live tuple.
                // A recording-only hit still has to return the DirectReader
                // Box (`resume.py` `getvirtual_ptr`); Void is only the case
                // with no object on either cache.
                return (opref, majit_ir::Value::Void);
            }
            if expected_kind == Type::Int {
                let value = materialize_concrete_virtual_int(
                    *vidx,
                    rd_virtuals,
                    fail_values,
                    resume_data.num_failargs,
                    resume_data.storage.as_ref(),
                    backend,
                    callinfocollection.as_ref(),
                    cache,
                );
                (opref, majit_ir::Value::Int(value))
            } else {
                let gcref = materialize_concrete_virtual_ptr(
                    *vidx,
                    rd_virtuals,
                    fail_values,
                    resume_data.num_failargs,
                    resume_data.storage.as_ref(),
                    backend,
                    callinfocollection.as_ref(),
                    cache,
                );
                (opref, majit_ir::Value::Ref(gcref))
            }
        }
        RebuiltValue::Unassigned => (OpRef::NONE, majit_ir::Value::Void),
    }
}

/// resume.py `AbstractResumeDataReader._prepare`: virtual cache then
/// `_prepare_pendingfields`. Called before `newframe` / `consume_boxes`.
fn apply_bridge_prepare(
    ctx: &mut majit_metainterp::TraceCtx,
    resume_data: &majit_metainterp::ResumeDataResult,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    fail_values: &[i64],
    fail_types: &[Type],
    reader: &mut BridgeVirtualCache<'_>,
) {
    let (driver, _) = crate::driver::driver_pair();
    let backend = driver.shared_meta().backend();
    // resume.py `_prepare_virtuals`: the reader's cache starts with unset
    // holes (`virtual_ptr_default`, matching `rd_virtual is None`).
    // `getvirtual_ptr` lazily `allocate()`s on the first TAGVIRTUAL /
    // pending-field decode. `force_all_virtuals` is `force_from_resumedata`
    // only (direct/executing reader), not this BoxReader `_prepare`.
    prepare_bridge_pending_fields(
        ctx,
        resume_data,
        rd_virtuals,
        fail_values,
        fail_types,
        backend,
        reader,
    );
}

/// Prepare the guard-owned pending field stream for bridge tracing.
/// `resume.py _prepare_pendingfields` decodes these tagged values only after
/// virtual preparation and replays every entry through `setfield` /
/// `setarrayitem`, `ExecutionContext.sys_exc_value` included: a lazy
/// `PUSH_EXC_INFO` store parked on the guard must land before the bridge body
/// reads the handled exception (`executioncontext.py sys_exc_info`).
#[allow(clippy::too_many_arguments)]
fn prepare_bridge_pending_fields(
    ctx: &mut majit_metainterp::TraceCtx,
    resume_data: &majit_metainterp::ResumeDataResult,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    fail_values: &[i64],
    fail_types: &[Type],
    backend: &dyn majit_backend::Backend,
    cache: &mut BridgeVirtualCache<'_>,
) {
    let Some(storage) = resume_data.storage.as_ref() else {
        return;
    };
    for pending in storage.rd_pendingfields().unwrap_or(&[]) {
        let descr = &pending.descr;

        // `resume.py` `_prepare_pendingfields`: both operands use the same tagged decoder as
        // frame boxes.  Decode the target as well as the fieldbox so virtual
        // preparation and malformed-tag checks stay aligned with deopt.
        let rd_consts = storage.rd_consts().unwrap_or(&[]);
        let target = majit_ir::resumedata::decode_tagged_value(
            pending.target_tagged,
            resume_data.num_failargs,
            rd_consts,
            &resume_data.fail_arg_types,
            storage.rd_virtuals().map_or(0, <[_]>::len),
        );
        let value = majit_ir::resumedata::decode_tagged_value(
            pending.value_tagged,
            resume_data.num_failargs,
            rd_consts,
            &resume_data.fail_arg_types,
            storage.rd_virtuals().map_or(0, <[_]>::len),
        );

        // resume.py `_prepare_pendingfields`: replay the pending write as a
        // bridge-entry SETFIELD_GC / SETARRAYITEM_GC op.
        let (target_op, target_concrete) = bridge_decode_box(
            ctx,
            &target,
            Type::Ref,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        // history.py FrontendOp parity: a decoded live target carries its
        // runtime value on the box before decoding the value can allocate
        // and trigger a moving collection.
        ctx.try_set_opref_concrete(target_op, target_concrete);
        let value_kind = if pending.item_index < 0 {
            descr
                .as_field_descr()
                .map(|fd| fd.field_type())
                .unwrap_or(Type::Ref)
        } else {
            descr
                .as_array_descr()
                .map(|ad| ad.item_type())
                .unwrap_or(Type::Ref)
        };
        let (value_op, value_concrete) = bridge_decode_box(
            ctx,
            &value,
            value_kind,
            rd_virtuals,
            resume_data,
            fail_values,
            fail_types,
            backend,
            cache,
        );
        // The value box has the same FrontendOp value contract.  The target
        // stamp above also lets the later portal-frame consume recover this
        // exact pending-target box after a moving GC.
        ctx.try_set_opref_concrete(value_op, value_concrete);
        // ResumeDataBoxReader._prepare_pendingfields dispatches through
        // `execute_setfield_gc` / `execute_setarrayitem_gc`: execute the
        // write on the recording-time heap as well as recording it.  The
        // concrete execution is observable immediately when the following
        // frame-section consume reads a materialized PyFrame's locals
        // array; recording alone would leave that consume one write stale.
        // A target, descriptor or value shape this backend cannot execute
        // still has to be RECORDED below: `_prepare_pendingfields` applies
        // every decoded write, so leaving the loop here would drop the write
        // from bridge entry entirely.  Leave the execution block instead.
        'execute: {
            let target_ptr = match ctx.box_value(target_op).unwrap_or(target_concrete) {
                majit_ir::Value::Ref(ptr) if !ptr.is_null() => ptr.as_usize() as i64,
                _ => break 'execute,
            };
            if pending.item_index < 0 {
                let Some(fielddescr) = descr.as_field_descr() else {
                    break 'execute;
                };
                let bh_descr = majit_jitcode::jitcode::BhDescr::from_field_descr(fielddescr);
                match (fielddescr.field_type(), value_concrete) {
                    (Type::Ref, majit_ir::Value::Ref(value)) => {
                        backend.bh_setfield_gc_r(target_ptr, value, &bh_descr)
                    }
                    (Type::Float, majit_ir::Value::Float(value)) => {
                        backend.bh_setfield_gc_f(target_ptr, value, &bh_descr)
                    }
                    (Type::Int, majit_ir::Value::Int(value)) => {
                        backend.bh_setfield_gc_i(target_ptr, value, &bh_descr)
                    }
                    _ => break 'execute,
                }
            } else {
                let Some(arraydescr) = descr.as_array_descr() else {
                    break 'execute;
                };
                let bh_descr = majit_jitcode::jitcode::BhDescr::from_array_descr(arraydescr);
                let index = i64::from(pending.item_index);
                match (arraydescr.item_type(), value_concrete) {
                    (Type::Ref, majit_ir::Value::Ref(value)) => {
                        backend.bh_setarrayitem_gc_r(target_ptr, index, value, &bh_descr);
                        cache.push_pending_ref_array_write(PendingRefArrayWrite {
                            target: target_op,
                            item_index: pending.item_index as usize,
                            value: value_op,
                        });
                    }
                    (Type::Float, majit_ir::Value::Float(value)) => {
                        backend.bh_setarrayitem_gc_f(target_ptr, index, value, &bh_descr)
                    }
                    (Type::Int, majit_ir::Value::Int(value)) => {
                        backend.bh_setarrayitem_gc_i(target_ptr, index, value, &bh_descr)
                    }
                    _ => break 'execute,
                }
            }
        }
        // resume.py _prepare_pendingfields op-emission: replay the
        // decoded write as a bridge-entry SETFIELD_GC / SETARRAYITEM_GC and
        // seed the heapcache after recording so a later same-slot get folds
        // against it. The pending target is always non-virtual (resume.py
        // asserts only the fieldbox is virtual), so the bridge-body read hits
        // the plain get heapcache path with no on-hit sanity load, and the
        // replayed store runs at bridge entry before any body op.
        // The direct reader that preceded this entry applied these writes
        // already, so this cache is the recording-only one and the call
        // records without storing.
        majit_metainterp::emit_pending_field_op(
            ctx,
            target_op,
            value_op,
            pending.item_index,
            descr,
            cache,
        );
    }
}

/// resume.py decode_box concrete parity for tagged fieldnums.
/// Converts a tagged i16 (from `rd_virtuals[*].fieldnums`) into raw i64
/// bits suitable for backend concrete setters/calls.
fn decode_tagged_concrete(
    tagged: i16,
    expected_kind: Type,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    fail_values: &[i64],
    num_failargs: i32,
    storage: Option<&std::sync::Arc<majit_metainterp::resume::ResumeStorage>>,
    backend: &dyn majit_backend::Backend,
    callinfocollection: Option<&std::sync::Arc<majit_ir::CallInfoCollection>>,
    cache: &mut BridgeVirtualCache<'_>,
) -> i64 {
    use majit_ir::resumedata::{
        NULLREF, TAG_CONST_OFFSET, TAGBOX, TAGCONST, TAGINT, TAGVIRTUAL, UNINITIALIZED_TAG, untag,
    };
    if tagged == UNINITIALIZED_TAG {
        return 0;
    }
    let (val, tagbits) = untag(tagged);
    match tagbits {
        TAGBOX => {
            let idx = if val < 0 {
                (val + num_failargs) as usize
            } else {
                val as usize
            };
            // resume.py:1261 fail-loud: direct indexing, not silent fallback
            fail_values[idx]
        }
        TAGINT => val as i64,
        TAGCONST => {
            if tagged == NULLREF {
                return 0;
            }
            let ci = (val - TAG_CONST_OFFSET) as usize;
            // resume.py:1251 fail-loud: direct indexing
            let storage = storage.expect("decode_tagged_concrete: TAGCONST requires storage");
            storage.rd_consts().unwrap_or(&[])[ci].as_raw_i64()
        }
        TAGVIRTUAL => {
            // resume.py assign_number_to_virtual nested virtuals are numbered negatively;
            // getvirtual resolves them via Python negative list indexing
            // into rd_virtuals (resume.py:951-954).
            let vidx = if val < 0 {
                (rd_virtuals.map_or(0, |v| v.len()) as i32 + val) as usize
            } else {
                val as usize
            };
            if expected_kind == Type::Int {
                materialize_concrete_virtual_int(
                    vidx,
                    rd_virtuals,
                    fail_values,
                    num_failargs,
                    storage,
                    backend,
                    callinfocollection,
                    cache,
                )
            } else {
                let gcref = materialize_concrete_virtual_ptr(
                    vidx,
                    rd_virtuals,
                    fail_values,
                    num_failargs,
                    storage,
                    backend,
                    callinfocollection,
                    cache,
                );
                gcref.0 as i64
            }
        }
        _ => 0,
    }
}

fn bh_field_descr_from_info(fd: &majit_ir::FieldDescrInfo) -> majit_jitcode::jitcode::BhDescr {
    majit_jitcode::jitcode::BhDescr::Field {
        offset: fd.offset,
        field_size: fd.field_size,
        field_type: fd.field_type,
        field_flag: majit_ir::ArrayFlag::from_field_type(fd.field_type),
        is_field_signed: matches!(fd.field_type, Type::Int),
        is_immutable: false,
        is_quasi_immutable: false,
        // A live `FieldDescrInfo` carries a resolved index.
        index_in_parent: Some(fd.index as usize),
        parent: None,
        name: String::new(),
        owner: String::new(),
        load_is_acquire: false,
        store_is_release: false,
    }
}

fn bh_size_descr_from_size_descr(
    size_descr: &dyn majit_ir::descr::SizeDescr,
    vtable: usize,
) -> majit_jitcode::jitcode::BhDescr {
    majit_jitcode::jitcode::BhDescr::Size {
        size: size_descr.size(),
        // descr.py type_id is the dense GC tid for alloc_nursery_typed,
        // not the cache_key structural identity
        type_id: size_descr.type_id() as u64,
        vtable: vtable as u64,
        owner: String::new(),
        all_fielddescrs: majit_jitcode::jitcode::bh_field_specs_from_size_descr(size_descr),
        // Round-trip the GC-header flag off the descr.
        is_gc_managed: size_descr.is_gc_managed(),
    }
}

fn bh_array_descr_from_descr(descr: &majit_ir::DescrRef) -> majit_jitcode::jitcode::BhDescr {
    let ad = descr
        .as_array_descr()
        .expect("resume.py: allocate_array requires ArrayDescr");
    majit_jitcode::jitcode::BhDescr::from_array_descr(ad)
}

fn decode_tagged_for_kind(
    tagged: i16,
    kind: Type,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    fail_values: &[i64],
    num_failargs: i32,
    storage: Option<&std::sync::Arc<majit_metainterp::resume::ResumeStorage>>,
    backend: &dyn majit_backend::Backend,
    callinfocollection: Option<&std::sync::Arc<majit_ir::CallInfoCollection>>,
    cache: &mut BridgeVirtualCache<'_>,
) -> i64 {
    decode_tagged_concrete(
        tagged,
        kind,
        rd_virtuals,
        fail_values,
        num_failargs,
        storage,
        backend,
        callinfocollection,
        cache,
    )
}

fn live_concrete_addr(cache: &BridgeVirtualCache<'_>, vidx: usize, fallback: i64) -> i64 {
    cache
        .get_concrete_ptr(vidx)
        .map(|gcref| gcref.0 as i64)
        // `get_concrete_ptr` returns a stored `GcRef(0)` when the root is
        // unpublished and the cache holds the null `bh_call_r` wrote
        // (`BridgeVirtualCache::get_concrete_ptr`).
        .filter(|&addr| addr != 0)
        .unwrap_or(fallback)
}

fn setfield_concrete_from_tagged(
    backend: &dyn majit_backend::Backend,
    struct_ptr: i64,
    vidx: usize,
    fd: &majit_ir::FieldDescrInfo,
    fieldnum: i16,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    fail_values: &[i64],
    num_failargs: i32,
    storage: Option<&std::sync::Arc<majit_metainterp::resume::ResumeStorage>>,
    callinfocollection: Option<&std::sync::Arc<majit_ir::CallInfoCollection>>,
    cache: &mut BridgeVirtualCache<'_>,
) {
    let descr = bh_field_descr_from_info(fd);
    match fd.field_type {
        Type::Ref => {
            let value = decode_tagged_for_kind(
                fieldnum,
                Type::Ref,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let struct_ptr = live_concrete_addr(cache, vidx, struct_ptr);
            backend.bh_setfield_gc_r(struct_ptr, majit_ir::GcRef(value as usize), &descr);
        }
        Type::Float => {
            let value = decode_tagged_for_kind(
                fieldnum,
                Type::Float,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let struct_ptr = live_concrete_addr(cache, vidx, struct_ptr);
            backend.bh_setfield_gc_f(struct_ptr, f64::from_bits(value as u64), &descr);
        }
        _ => {
            let value = decode_tagged_for_kind(
                fieldnum,
                Type::Int,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let struct_ptr = live_concrete_addr(cache, vidx, struct_ptr);
            backend.bh_setfield_gc_i(struct_ptr, value, &descr);
        }
    }
}

fn setarrayitem_concrete_from_tagged(
    backend: &dyn majit_backend::Backend,
    array_ptr: i64,
    vidx: usize,
    index: usize,
    arraydescr: &dyn majit_ir::descr::ArrayDescr,
    bh_descr: &majit_jitcode::jitcode::BhDescr,
    fieldnum: i16,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    fail_values: &[i64],
    num_failargs: i32,
    storage: Option<&std::sync::Arc<majit_metainterp::resume::ResumeStorage>>,
    callinfocollection: Option<&std::sync::Arc<majit_ir::CallInfoCollection>>,
    cache: &mut BridgeVirtualCache<'_>,
) {
    if arraydescr.is_array_of_pointers() {
        let value = decode_tagged_for_kind(
            fieldnum,
            Type::Ref,
            rd_virtuals,
            fail_values,
            num_failargs,
            storage,
            backend,
            callinfocollection,
            cache,
        );
        let array_ptr = live_concrete_addr(cache, vidx, array_ptr);
        backend.bh_setarrayitem_gc_r(
            array_ptr,
            index as i64,
            majit_ir::GcRef(value as usize),
            bh_descr,
        );
    } else if arraydescr.is_array_of_floats() {
        let value = decode_tagged_for_kind(
            fieldnum,
            Type::Float,
            rd_virtuals,
            fail_values,
            num_failargs,
            storage,
            backend,
            callinfocollection,
            cache,
        );
        let array_ptr = live_concrete_addr(cache, vidx, array_ptr);
        backend.bh_setarrayitem_gc_f(
            array_ptr,
            index as i64,
            f64::from_bits(value as u64),
            bh_descr,
        );
    } else {
        let value = decode_tagged_for_kind(
            fieldnum,
            Type::Int,
            rd_virtuals,
            fail_values,
            num_failargs,
            storage,
            backend,
            callinfocollection,
            cache,
        );
        let array_ptr = live_concrete_addr(cache, vidx, array_ptr);
        backend.bh_setarrayitem_gc_i(array_ptr, index as i64, value, bh_descr);
    }
}

/// resume.py setrawbuffer_item BlackholeResumeDataReader.setinteriorfield_{int,
/// ref,float}: dispatch on the `InteriorFieldDescr.fielddescr` type to
/// `cpu.bh_setinteriorfield_gc_{i,r,f}`.
fn setinteriorfield_concrete_from_tagged(
    backend: &dyn majit_backend::Backend,
    array_ptr: i64,
    vidx: usize,
    index: usize,
    interior_descr: &dyn majit_ir::descr::Descr,
    fieldnum: i16,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    fail_values: &[i64],
    num_failargs: i32,
    storage: Option<&std::sync::Arc<majit_metainterp::resume::ResumeStorage>>,
    callinfocollection: Option<&std::sync::Arc<majit_ir::CallInfoCollection>>,
    cache: &mut BridgeVirtualCache<'_>,
) {
    let ifd = interior_descr
        .as_interior_field_descr()
        .expect("VArrayStructInfo: fielddescr is not an InteriorFieldDescr");
    let bh = majit_jitcode::jitcode::BhDescr::from_interior_field_descr(ifd);
    match ifd.field_descr().field_type() {
        Type::Ref => {
            let value = decode_tagged_for_kind(
                fieldnum,
                Type::Ref,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let array_ptr = live_concrete_addr(cache, vidx, array_ptr);
            backend.bh_setinteriorfield_gc_r(
                array_ptr,
                index as i64,
                majit_ir::GcRef(value as usize),
                &bh,
            );
        }
        Type::Float => {
            let value = decode_tagged_for_kind(
                fieldnum,
                Type::Float,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let array_ptr = live_concrete_addr(cache, vidx, array_ptr);
            backend.bh_setinteriorfield_gc_f(
                array_ptr,
                index as i64,
                f64::from_bits(value as u64),
                &bh,
            );
        }
        _ => {
            let value = decode_tagged_for_kind(
                fieldnum,
                Type::Int,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let array_ptr = live_concrete_addr(cache, vidx, array_ptr);
            backend.bh_setinteriorfield_gc_i(array_ptr, index as i64, value, &bh);
        }
    }
}

fn bh_call_r_for_oopspec(
    backend: &dyn majit_backend::Backend,
    callinfocollection: Option<&std::sync::Arc<majit_ir::CallInfoCollection>>,
    oopspec: majit_ir::OopSpecIndex,
    args_i: &[i64],
    args_r: &[i64],
) -> majit_ir::GcRef {
    let cic = callinfocollection.expect(
        "TraceCtx.callinfocollection missing — concrete VStr/VUni materialization \
         requires resume.py DirectReader funcptr_for_oopspec parity",
    );
    let (calldescr, func) = cic.callinfo_for_oopspec(oopspec);
    let calldescr = calldescr
        .expect("callinfo_for_oopspec missing entry for concrete VStr/VUni materialization");
    let cd = calldescr
        .as_call_descr()
        .expect("VStr/VUni oopspec calldescr must be CallDescr");
    let bh_calldescr = majit_jitcode::jitcode::BhCallDescr::from_call_descr(cd);
    backend.bh_call_r(func as i64, args_i, args_r, &[], &bh_calldescr)
}

/// The block a resumed `PyFrame` virtual is materialized into while a bridge
/// is traced.
///
/// The bridge walk executes that frame as the interpreter would: the
/// reconstructed callee runs on it (`setup_reconstructed_callee_frame`) and
/// holds its address across allocations, so it needs the placement
/// `FrameBox::new` gives an executing frame — a non-moving young block — rather
/// than the nursery block `bh_new_with_vtable` answers with.  `None` for any
/// other type, or before the collector hook is installed, leaves the ordinary
/// allocation in place.
fn materialize_resumed_pyframe_block(
    size_descr: &dyn majit_ir::descr::SizeDescr,
    vtable: usize,
) -> Option<i64> {
    if size_descr.type_id() != crate::descr::PYFRAME_GC_TYPE_ID {
        return None;
    }
    let size = size_descr.size();
    let raw = pyre_object::gc_hook::try_gc_alloc_young_nonmoving_raw(
        crate::descr::PYFRAME_GC_TYPE_ID,
        size,
    );
    if raw.is_null() {
        return None;
    }
    unsafe {
        // `GCREF` is `*mut GCREFOpaque` (`size_of` 0); `write_bytes` /
        // `add` on the GCREF itself move no bytes. Address through `*mut u8`.
        let bytes = raw as *mut u8;
        std::ptr::write_bytes(bytes, 0, size);
        // `llmodel.py bh_new_with_vtable`: the vtable word at
        // `vtable_offset`, which pyre's backends set to `OB_TYPE_OFFSET`.
        *(bytes.add(pyre_object::pyobject::OB_TYPE_OFFSET) as *mut usize) = vtable;
    }
    Some(raw as i64)
}

/// resume.py getvirtual_ptr concrete parity.
/// Lazily allocate a concrete object for virtual index `vidx`, caching in
/// `BridgeVirtualCache.concrete_ptr_cache` so shared/recursive virtuals
/// allocate exactly once.
///
/// resume.py polymorphic dispatch by RdVirtualInfo variant.
/// BlackholeResumeDataReader (resume.py) routes each kind
/// through the CPU backend: bh_new_with_vtable, bh_new, bh_new_array,
/// bh_newstr, bh_newunicode, bh_call_i/r.
fn materialize_concrete_virtual_ptr(
    vidx: usize,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    fail_values: &[i64],
    num_failargs: i32,
    storage: Option<&std::sync::Arc<majit_metainterp::resume::ResumeStorage>>,
    backend: &dyn majit_backend::Backend,
    callinfocollection: Option<&std::sync::Arc<majit_ir::CallInfoCollection>>,
    cache: &mut BridgeVirtualCache<'_>,
) -> majit_ir::GcRef {
    if let Some(cached) = cache.get_concrete_ptr(vidx) {
        return cached;
    }
    // resume.py:953 assert self.rd_virtuals is not None
    let virtuals = rd_virtuals.expect("materialize_concrete_virtual_ptr: rd_virtuals is None");
    // resume.py self.rd_virtuals[index].allocate(self, index) — direct indexing
    let entry = &virtuals[vidx];
    match entry.as_ref() {
        // resume.py VirtualInfo.allocate
        majit_ir::RdVirtualInfo::VirtualInfo {
            descr,
            fielddescrs,
            fieldnums,
            ..
        } => {
            let descr = descr.as_ref().expect("VirtualInfo: descr is None");
            let size_descr = descr.as_size_descr().expect("VirtualInfo: not a SizeDescr");
            let vtable = size_descr.vtable();
            // resume.py allocate_with_vtable(descr) → cpu.bh_new_with_vtable(descr)
            let bh_descr = bh_size_descr_from_size_descr(size_descr, vtable);
            let ptr = match materialize_resumed_pyframe_block(size_descr, vtable) {
                Some(ptr) => ptr,
                None => backend.bh_new_with_vtable(&bh_descr),
            };
            if ptr == 0 {
                return majit_ir::GcRef::NULL;
            }
            // `bh_new_with_vtable` writes the type word and, when the
            // backend has a class-word offset, `resolve_w_class_obj`.
            // `materialize_resumed_pyframe_block` writes only the type
            // word, so seed `w_class` here for that path.
            // `JitVirtualRef` resolves to None (`virtualref.py`).
            let gcref = majit_ir::GcRef(ptr as usize);
            // VirtualInfo.allocate stores the struct in virtuals_cache before setfields so a circular reference resolves to it
            cache.set_concrete_ptr(vidx, gcref);
            let ptr = live_concrete_addr(cache, vidx, ptr);
            if let Some(w_class) = size_descr.w_class_obj() {
                unsafe {
                    let pyobj = ptr as *mut pyre_object::PyObject;
                    (*pyobj).w_class = w_class as pyre_object::pyobject::PyObjectRef;
                }
            }
            // resume.py setfields — range(len(fielddescrs)), index
            // fieldnums[i]. The len-equality assert (resume.py) is in
            // debug_prints, not this allocate path: a short fieldnums raises
            // IndexError here, a longer one is ignored.
            for i in 0..fielddescrs.len() {
                let fd = &fielddescrs[i];
                let fnum = fieldnums[i];
                if fnum == majit_ir::resumedata::UNINITIALIZED_TAG {
                    continue;
                }
                setfield_concrete_from_tagged(
                    backend,
                    ptr,
                    vidx,
                    fd,
                    fnum,
                    rd_virtuals,
                    fail_values,
                    num_failargs,
                    storage,
                    callinfocollection,
                    cache,
                );
            }
            cache.get_concrete_ptr(vidx).unwrap_or(gcref)
        }
        // resume.py VStructInfo.allocate — no vtable
        majit_ir::RdVirtualInfo::VStructInfo {
            typedescr,
            fielddescrs,
            fieldnums,
            ..
        } => {
            let descr = typedescr.as_ref().expect("VStructInfo: typedescr is None");
            let size_descr = descr.as_size_descr().expect("VStructInfo: not a SizeDescr");
            // resume.py allocate_struct(typedescr) → cpu.bh_new(typedescr)
            let bh_descr = bh_size_descr_from_size_descr(size_descr, 0);
            let ptr = backend.bh_new(&bh_descr);
            if ptr == 0 {
                return majit_ir::GcRef::NULL;
            }
            let gcref = majit_ir::GcRef(ptr as usize);
            cache.set_concrete_ptr(vidx, gcref);
            // resume.py setfields — range(len(fielddescrs)), index
            // fieldnums[i]. The len-equality assert (resume.py) is in
            // debug_prints, not this allocate path: a short fieldnums raises
            // IndexError here, a longer one is ignored.
            for i in 0..fielddescrs.len() {
                let fd = &fielddescrs[i];
                let fnum = fieldnums[i];
                if fnum == majit_ir::resumedata::UNINITIALIZED_TAG {
                    continue;
                }
                setfield_concrete_from_tagged(
                    backend,
                    ptr,
                    vidx,
                    fd,
                    fnum,
                    rd_virtuals,
                    fail_values,
                    num_failargs,
                    storage,
                    callinfocollection,
                    cache,
                );
            }
            cache.get_concrete_ptr(vidx).unwrap_or(gcref)
        }
        // resume.py VArrayInfo.allocate
        majit_ir::RdVirtualInfo::VArrayInfoClear {
            arraydescr,
            fieldnums,
            ..
        }
        | majit_ir::RdVirtualInfo::VArrayInfoNotClear {
            arraydescr,
            fieldnums,
            ..
        } => {
            let length = fieldnums.len();
            let is_clear = matches!(
                entry.as_ref(),
                majit_ir::RdVirtualInfo::VArrayInfoClear { .. }
            );
            // resume.py allocate_array(length, arraydescr, clear)
            // → cpu.bh_new_array_clear / bh_new_array
            let descr = arraydescr
                .as_ref()
                .expect("resume.py VArrayInfoClear.allocate: self.arraydescr is required");
            let ad = descr
                .as_array_descr()
                .expect("VArrayInfo: not an ArrayDescr");
            let bh_descr = bh_array_descr_from_descr(descr);
            let ptr = if is_clear {
                backend.bh_new_array_clear(length as i64, &bh_descr)
            } else {
                backend.bh_new_array(length as i64, &bh_descr)
            };
            if ptr == 0 {
                return majit_ir::GcRef::NULL;
            }
            let gcref = majit_ir::GcRef(ptr as usize);
            cache.set_concrete_ptr(vidx, gcref);
            // resume.py setarrayitem per element
            for (i, &fnum) in fieldnums.iter().enumerate() {
                if fnum == majit_ir::resumedata::UNINITIALIZED_TAG {
                    continue;
                }
                setarrayitem_concrete_from_tagged(
                    backend,
                    ptr,
                    vidx,
                    i,
                    ad,
                    &bh_descr,
                    fnum,
                    rd_virtuals,
                    fail_values,
                    num_failargs,
                    storage,
                    callinfocollection,
                    cache,
                );
            }
            cache.get_concrete_ptr(vidx).unwrap_or(gcref)
        }
        // resume.py VArrayStructInfo.allocate
        majit_ir::RdVirtualInfo::VArrayStructInfo {
            arraydescr,
            fielddescrs,
            size,
            fieldnums,
            ..
        } => {
            // resume.py array = decoder.allocate_array(self.size,
            // self.arraydescr, clear=True) — uses the live `self.arraydescr`
            // directly.
            let array_descr = arraydescr
                .as_ref()
                .expect("resume.py VArrayStructInfo.allocate: self.arraydescr is required");
            let bh_array = bh_array_descr_from_descr(array_descr);
            // resume.py:749 clear=True → bh_new_array_clear
            let ptr = backend.bh_new_array_clear(*size as i64, &bh_array);
            if ptr == 0 {
                return majit_ir::GcRef::NULL;
            }
            let gcref = majit_ir::GcRef(ptr as usize);
            cache.set_concrete_ptr(vidx, gcref);
            // resume.py:752-759:
            //   p = 0
            //   for i in range(self.size):
            //       for j in range(len(self.fielddescrs)):
            //           num = self.fieldnums[p]
            //           if not tagged_eq(num, UNINITIALIZED):
            //               decoder.setinteriorfield(i, array, num,
            //                   self.fielddescrs[j])
            //           p += 1
            let num_fields = fielddescrs.len();
            // resume.py:752-759 reads exactly size × len(fielddescrs) entries
            // via self.fieldnums[p] with no length-equality check: a short
            // fieldnums is an out-of-bounds error here (IndexError parity), a
            // longer one leaves its tail unread.
            let mut p = 0;
            for i in 0..*size {
                for j in 0..num_fields {
                    let fnum = fieldnums[p];
                    p += 1;
                    if fnum == majit_ir::resumedata::UNINITIALIZED_TAG {
                        continue;
                    }
                    setinteriorfield_concrete_from_tagged(
                        backend,
                        ptr,
                        vidx,
                        i,
                        fielddescrs[j].as_ref(),
                        fnum,
                        rd_virtuals,
                        fail_values,
                        num_failargs,
                        storage,
                        callinfocollection,
                        cache,
                    );
                }
            }
            cache.get_concrete_ptr(vidx).unwrap_or(gcref)
        }
        // resume.py VStrPlainInfo.allocate
        majit_ir::RdVirtualInfo::VStrPlainInfo { fieldnums } => {
            let length = fieldnums.len();
            // resume.py allocate_string(length) → cpu.bh_newstr(length)
            let ptr = backend.bh_newstr(length as i64);
            if ptr == 0 {
                return majit_ir::GcRef::NULL;
            }
            let gcref = majit_ir::GcRef(ptr as usize);
            cache.set_concrete_ptr(vidx, gcref);
            // resume.py string_setitem → cpu.bh_strsetitem
            for (i, &fnum) in fieldnums.iter().enumerate() {
                if fnum == majit_ir::resumedata::UNINITIALIZED_TAG {
                    continue;
                }
                let value = decode_tagged_concrete(
                    fnum,
                    Type::Int,
                    rd_virtuals,
                    fail_values,
                    num_failargs,
                    storage,
                    backend,
                    callinfocollection,
                    cache,
                );
                let ptr = live_concrete_addr(cache, vidx, ptr);
                backend.bh_strsetitem(ptr, i as i64, value);
            }
            cache.get_concrete_ptr(vidx).unwrap_or(gcref)
        }
        // resume.py VUniPlainInfo.allocate
        majit_ir::RdVirtualInfo::VUniPlainInfo { fieldnums } => {
            let length = fieldnums.len();
            // resume.py allocate_unicode(length) → cpu.bh_newunicode(length)
            let ptr = backend.bh_newunicode(length as i64);
            if ptr == 0 {
                return majit_ir::GcRef::NULL;
            }
            let gcref = majit_ir::GcRef(ptr as usize);
            cache.set_concrete_ptr(vidx, gcref);
            // resume.py unicode_setitem → cpu.bh_unicodesetitem
            for (i, &fnum) in fieldnums.iter().enumerate() {
                if fnum == majit_ir::resumedata::UNINITIALIZED_TAG {
                    continue;
                }
                let value = decode_tagged_concrete(
                    fnum,
                    Type::Int,
                    rd_virtuals,
                    fail_values,
                    num_failargs,
                    storage,
                    backend,
                    callinfocollection,
                    cache,
                );
                let ptr = live_concrete_addr(cache, vidx, ptr);
                backend.bh_unicodesetitem(ptr, i as i64, value);
            }
            cache.get_concrete_ptr(vidx).unwrap_or(gcref)
        }
        // resume.py VStrConcatInfo / VUniConcatInfo
        majit_ir::RdVirtualInfo::VStrConcatInfo { fieldnums }
        | majit_ir::RdVirtualInfo::VUniConcatInfo { fieldnums } => {
            assert!(fieldnums.len() == 2, "concat: expected 2 fieldnums");
            let str1 = decode_tagged_concrete(
                fieldnums[0],
                Type::Ref,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let str2 = decode_tagged_concrete(
                fieldnums[1],
                Type::Ref,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let oopspec = if matches!(
                entry.as_ref(),
                majit_ir::RdVirtualInfo::VStrConcatInfo { .. }
            ) {
                majit_ir::descr::OopSpecIndex::StrConcat
            } else {
                majit_ir::descr::OopSpecIndex::UniConcat
            };
            // resume.py concat_strings DirectReader concat_* resolves funcptr
            // via callinfocollection.funcptr_for_oopspec, not a placeholder.
            let gcref =
                bh_call_r_for_oopspec(backend, callinfocollection, oopspec, &[], &[str1, str2]);
            cache.set_concrete_ptr(vidx, gcref);
            gcref
        }
        // resume.py VStrSliceInfo / VUniSliceInfo
        majit_ir::RdVirtualInfo::VStrSliceInfo { fieldnums }
        | majit_ir::RdVirtualInfo::VUniSliceInfo { fieldnums } => {
            assert!(fieldnums.len() == 3, "slice: expected 3 fieldnums");
            let strbox = decode_tagged_concrete(
                fieldnums[0],
                Type::Ref,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let start = decode_tagged_concrete(
                fieldnums[1],
                Type::Int,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let length = decode_tagged_concrete(
                fieldnums[2],
                Type::Int,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let stop = start + length;
            let oopspec = if matches!(
                entry.as_ref(),
                majit_ir::RdVirtualInfo::VStrSliceInfo { .. }
            ) {
                majit_ir::descr::OopSpecIndex::StrSlice
            } else {
                majit_ir::descr::OopSpecIndex::UniSlice
            };
            // resume.py slice_string DirectReader slice_* passes stop =
            // start + length to the funcptr resolved from callinfocollection.
            let gcref = bh_call_r_for_oopspec(
                backend,
                callinfocollection,
                oopspec,
                &[start, stop],
                &[strbox],
            );
            cache.set_concrete_ptr(vidx, gcref);
            gcref
        }
        // Raw virtuals are INT-kind — should not appear in getvirtual_ptr
        majit_ir::RdVirtualInfo::VRawBufferInfo { .. }
        | majit_ir::RdVirtualInfo::VRawSliceInfo { .. } => {
            panic!(
                "materialize_concrete_virtual_ptr: raw virtual at vidx={vidx} is INT-kind, not PTR"
            )
        }
        // resume.py getvirtual_ptr calls rd_virtuals[index].allocate()
        // directly; a None/Empty slot is never referenced by a TAGVIRTUAL tag
        // in a well-formed resume stream, so reaching it is a corrupt-stream
        // bug, not a NULL fallback (mirrors materialize_concrete_virtual_int
        // and eval.rs materialize_virtual, which already panic on Empty).
        majit_ir::RdVirtualInfo::Empty => panic!(
            "materialize_concrete_virtual_ptr: null rd_virtuals[{vidx}] (resume.py: null rd_virtuals[index])"
        ),
    }
}

/// resume.py getvirtual_int concrete parity.  Only raw-buffer
/// virtuals are INT virtuals (`VAbstractRawInfo.kind = INT`).
fn materialize_concrete_virtual_int(
    vidx: usize,
    rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
    fail_values: &[i64],
    num_failargs: i32,
    storage: Option<&std::sync::Arc<majit_metainterp::resume::ResumeStorage>>,
    backend: &dyn majit_backend::Backend,
    callinfocollection: Option<&std::sync::Arc<majit_ir::CallInfoCollection>>,
    cache: &mut BridgeVirtualCache<'_>,
) -> i64 {
    if let Some(cached) = cache.get_concrete_int(vidx) {
        return cached;
    }
    // resume.py:959 assert self.virtuals_cache is not None (cache is not None by construction)
    // resume.py:962 self.rd_virtuals[index] — direct indexing, not silent fallback
    let virtuals = rd_virtuals.expect("materialize_concrete_virtual_int: rd_virtuals is None");
    let entry = &virtuals[vidx];
    // resume.py assert v.is_about_raw and isinstance(v, VAbstractRawInfo)
    match entry.as_ref() {
        // resume.py VRawBufferInfo.allocate_int
        majit_ir::RdVirtualInfo::VRawBufferInfo {
            func,
            size,
            offsets,
            descrs,
            fieldnums,
        } => {
            // resume.py BlackholeResumeDataReader.allocate_raw_buffer:
            //   cic = self.callinfocollection
            //   calldescr, _ = cic.callinfo_for_oopspec(OS_RAW_MALLOC_VARSIZE_CHAR)
            //   return self.cpu.bh_call_i(func, [size], None, None, calldescr)
            // No fallback upstream — a missing CIC entry is a metainterp-setup
            // bug, surfaced fail-loud rather than papered over with a synthetic
            // calldescr.
            let cic = callinfocollection.expect("allocate_raw_buffer: callinfocollection is None");
            // resume.py:1455: calldescr, _ = cic.callinfo_for_oopspec(
            //   OS_RAW_MALLOC_VARSIZE_CHAR). callinfo_for_oopspec returns
            // (None, 0) on a missing entry (effectinfo.py) — no
            // lookup-time check; the calldescr is used directly.
            let (calldescr, _) =
                cic.callinfo_for_oopspec(majit_ir::descr::OopSpecIndex::RawMallocVarsizeChar);
            // resume.py:1456: self.cpu.bh_call_i(func, [size], None, None,
            //   calldescr). A missing entry surfaces here, as the calldescr is
            // consumed by the backend call, not as a separate lookup assertion.
            let descr_ref =
                calldescr.expect("OS_RAW_MALLOC_VARSIZE_CHAR calldescr (callinfocollection)");
            let cd = descr_ref
                .as_call_descr()
                .expect("OS_RAW_MALLOC_VARSIZE_CHAR: not a CallDescr");
            let bh = majit_jitcode::jitcode::BhCallDescr::from_arg_classes(
                cd.arg_classes(),
                cd.result_class(),
                cd.get_extra_info().clone(),
            );
            let buffer = backend.bh_call_i(*func, &[*size as i64], &[], &[], &bh);
            // resume.py: decoder.virtuals_cache.set_int(index, buffer)
            cache.set_concrete_int(vidx, buffer);
            // resume.py:705-708 iterate by len(self.offsets) unconditionally
            // (no buffer == 0 guard), indexing self.descrs[i] and
            // self.fieldnums[i] by the same i — a short descrs/fieldnums raises
            // IndexError here (encoder bug), a longer one is ignored. No
            // len-equality assert (VRawBufferInfo has none).
            for i in 0..offsets.len() {
                let off = offsets[i];
                let fnum = fieldnums[i];
                if fnum == majit_ir::resumedata::UNINITIALIZED_TAG {
                    continue;
                }
                let ad = descrs[i]
                    .as_array_descr()
                    .unwrap_or_else(|| panic!("resume.py VRawBufferInfo.allocate"));
                // resume.py setrawbuffer_item assert not descr.is_array_of_pointers()
                assert!(
                    !ad.is_array_of_pointers(),
                    "setrawbuffer_item: pointer arraydescr in raw buffer"
                );
                // resume.py setrawbuffer_item: the arraydescr drives
                // the store width via the backend's write_{int,float}_at_mem,
                // so the value is stored through bh_raw_store_{f,i} with the
                // real descr — no caller-side field-size truncation.
                let store_descr = majit_jitcode::jitcode::BhDescr::from_array_descr(ad);
                if ad.is_array_of_floats() {
                    let value = decode_tagged_concrete(
                        fnum,
                        Type::Float,
                        rd_virtuals,
                        fail_values,
                        num_failargs,
                        storage,
                        backend,
                        callinfocollection,
                        cache,
                    );
                    // resume.py:1548-1549 bh_raw_store_f(ptr, offset, floatval, descr)
                    backend.bh_raw_store_f(
                        buffer,
                        off as i64,
                        f64::from_bits(value as u64),
                        &store_descr,
                    );
                } else {
                    let value = decode_tagged_concrete(
                        fnum,
                        Type::Int,
                        rd_virtuals,
                        fail_values,
                        num_failargs,
                        storage,
                        backend,
                        callinfocollection,
                        cache,
                    );
                    // resume.py:1550-1552 bh_raw_store_i(ptr, offset, intval, descr)
                    backend.bh_raw_store_i(buffer, off as i64, value, &store_descr);
                }
            }
            buffer
        }
        // resume.py VRawSliceInfo.allocate_int
        majit_ir::RdVirtualInfo::VRawSliceInfo { offset, fieldnums } => {
            assert!(
                fieldnums.len() == 1,
                "VRawSliceInfo must have exactly 1 fieldnum"
            );
            let base = decode_tagged_concrete(
                fieldnums[0],
                Type::Int,
                rd_virtuals,
                fail_values,
                num_failargs,
                storage,
                backend,
                callinfocollection,
                cache,
            );
            let buffer = base + *offset;
            cache.set_concrete_int(vidx, buffer);
            buffer
        }
        // resume.py getvirtual_int asserts is_about_raw
        other => panic!(
            "materialize_concrete_virtual_int: non-raw virtual kind at vidx={vidx}: {other:?}"
        ),
    }
}

/// ResumeGuardExcDescr analog for bridge walks.
///
/// `setup_bridge_sym` runs after guard-failure resume has rebuilt the live
/// frame. `pyjitpl.py _prepare_exception_resumption` takes the exception
/// only from `cpu.grab_exc_value(deadframe)`. A null grab means
/// `clear_exception()` and the normal continuation (`GUARD_NO_EXCEPTION`).
/// Non-exception guards do not seed standing exception state, and
/// operand-stack values are never scanned to infer one.
fn seed_bridge_standing_exception_from_current(
    sym: &mut PyreSym,
    ctx: &mut majit_metainterp::TraceCtx,
) {
    if !ctx.bridge_source_is_exception_guard() {
        return;
    }
    // `pyjitpl.py prepare_resume_from_failure`: `exception_obj` is
    // `cpu.grab_exc_value(deadframe)`; a non-null one is
    // `execute_ll_raised(exception_obj)` and a null one is
    // `clear_exception()` followed by GUARD_NO_EXCEPTION. `GUARD_EXC_VALUE`
    // is that grab and the only source: the sym persists across walks and
    // `sys_exc_value` is the exception an enclosing `except` block is
    // handling, so neither may stand in for it. A GUARD_EXCEPTION whose call
    // did not raise fails with a null grab, and a walk seeded from either
    // would enter the handler under that GUARD_NO_EXCEPTION with the null
    // SAVE_EXCEPTION result as its exception.
    let exc = majit_metainterp::blackhole::GUARD_EXC_VALUE.with(|cell| cell.get())
        as pyre_object::PyObjectRef;
    let (exc_box, live) = if exc.is_null() {
        (OpRef::NONE, pyre_object::PY_NULL)
    } else {
        // Same intern-then-re-read as `seed_standing_exception_for_walk`.
        let (exc_box, concrete) = crate::jitcode_dispatch::intern_live_exc(ctx, exc as usize);
        let live = match concrete {
            ConcreteValue::Ref(p) => p,
            _ => pyre_object::PY_NULL,
        };
        (exc_box, live)
    };
    sym.current_exc_value.set(live);
    sym.current_exc_box = exc_box;
    sym.last_exc_value.set(live);
    sym.last_exc_box = exc_box;
    sym.class_of_last_exc_is_const = !live.is_null();
}

impl JitState for PyreJitState {
    /// The unified runtime registry seats runtime Python bodies and
    /// materializes frozen bodies on demand (`ensure_build_time_jitcode_at`);
    /// the driver's own `jitcodes` vector holds a skeleton at those indices.
    fn resolve_resume_jitcode(
        index: usize,
    ) -> Option<std::sync::Arc<majit_metainterp::jitcode::JitCode>> {
        ensure_build_time_jitcode_at(index).map(|payload| std::sync::Arc::clone(&payload.jitcode))
    }

    type Meta = PyreMeta;
    type Sym = PyreSym;
    type Env = PyreEnv;

    /// `sync_virtualizable_after_guard_failure` has already run by the time
    /// bridge setup is reached: guard-failure recovery selects it through
    /// `ResumeVableMode::GuardFailureSync`, and it writes each slot through
    /// `value_to_static_vable_bits` / `value_to_vable_array_item_bits`, which
    /// box an unwrapped `Value::Int` / `Value::Float` back into an object
    /// before it lands in a slot the frame reads as one.
    const SYNCHRONIZES_VIRTUALIZABLE_AFTER_GUARD_FAILURE: bool = true;

    fn build_meta(&self, _header_pc: usize, _env: &Self::Env) -> Self::Meta {
        let num_locals = self.local_count();
        let vsd = self.valuestackdepth();
        let slot_types = concrete_slot_types(self.live_frame(), num_locals, vsd);
        // `capacity` is the frame's real heap array capacity, not the
        // valuestackdepth: the meta describes the allocated slot count that
        // vable array accesses are bounds-checked against.
        let capacity = self.array_capacity();
        PyreMeta {
            num_locals,
            ns_len: self.namespace_len().unwrap_or(0),
            // Provisional seed only.  build_meta runs at trace START, before the
            // walk records any LOAD_GLOBAL/LOAD_NAME, so the true value does not
            // exist yet.  finish_trace_namespace_dependency overwrites this from
            // TraceCtx.reads_module_global on every trace_bytecode return path,
            // and the entry-bridge fold ORs the live flag mid-walk (`false` is
            // the OR identity).  Both invariants must hold for this seed to stay
            // safe to drop.
            namespace_dependent: false,
            valuestackdepth: vsd,
            array_capacity: capacity,
            // `virtualizable_gen.rs` wires `extra_reds = { ec: Ref }` per
            // interp_jit.py `reds = ['frame', 'ec']`, so the per-Sym
            // helpers (vable_collect_jump_args, NUM_EXTRA_REDS) already
            // thread the ec slot. The runtime flag here remains 0 because
            // pypy/module/pypyjit/interp_jit.py PyPyJitDriver reds=
            // ['frame', 'ec']. With vable heap-writeback landed
            // (vable heap-writeback active behind the reduced-LABEL
            // gate), the descriptor activation chain is unblocked.
            // Cluster 2 flip — pairs with `driver_descriptor() = Some(...)`
            // below.
            trace_extra_reds: 1,
            has_virtualizable: self.has_virtualizable_info(),
            slot_types,
        }
    }

    fn extract_live(&mut self, _meta: &Self::Meta) -> Vec<i64> {
        self.extract_live_values(_meta)
            .into_iter()
            .map(|value| match value {
                Value::Int(v) => v,
                Value::Float(v) => v.to_bits() as i64,
                Value::Ref(r) => r.as_usize() as i64,
                Value::Void => 0,
            })
            .collect()
    }

    fn extract_live_values(&mut self, meta: &Self::Meta) -> Vec<Value> {
        if meta.trace_extra_reds == 1 {
            self.pypyjit_live_values_with_ec(meta)
        } else {
            self.expanded_virtualizable_live_values_with_extra_reds(meta, &[])
        }
    }

    fn extract_live_values_into(
        &mut self,
        meta: &Self::Meta,
        out: &mut Vec<Value>,
        raw: &mut Vec<i64>,
        types: &mut Vec<Type>,
    ) {
        let _ = (raw, types);
        if meta.trace_extra_reds == 1 {
            // `warmstate.py WarmEnterState.make_entry_point` specializes the
            // red-argument walk and hands the already-separated `frame` and
            // `ec` values to `EnterJitAssembler`; it does not allocate a list
            // and copy it into another entry buffer. The owning method above
            // remains the cold-path API, while the warm entry refills the
            // driver's retained buffer directly.
            out.push(Value::Ref(majit_ir::GcRef(self.live_frame())));
            out.push(Value::Ref(majit_ir::GcRef(
                self.execution_context_as_usize(),
            )));
        } else {
            out.extend(self.expanded_virtualizable_live_values_with_extra_reds(meta, &[]));
        }
    }

    /// `warmstate.py WarmEnterState.maybe_compile_and_run` unspecializes the
    /// live portal reds (`interp_jit.py` `reds = ['frame', 'ec']`) already in
    /// `*args`. Same pair `extract_live_values_into` emits when
    /// `trace_extra_reds == 1`.
    fn fill_entry_reds_without_meta(&mut self, out: &mut Vec<Value>) -> bool {
        out.push(Value::Ref(majit_ir::GcRef(self.frame)));
        out.push(Value::Ref(majit_ir::GcRef(
            self.execution_context_as_usize(),
        )));
        true
    }

    fn fill_entry_raw_reds(&mut self, out: &mut Vec<i64>) -> bool {
        out.push(self.frame as i64);
        out.push(self.execution_context_as_usize() as i64);
        true
    }

    fn close_loop_live_values(
        ctx: &majit_metainterp::TraceCtx,
        sym: &Self::Sym,
        _meta: &Self::Meta,
        live_arg_boxes: &[OpRef],
    ) -> Option<Vec<Value>> {
        let mut values = Vec::with_capacity(live_arg_boxes.len());
        let num_scalars = crate::virtualizable_gen::NUM_SCALAR_INPUTARGS;
        let num_vable_scalars = crate::virtualizable_gen::NUM_VABLE_SCALARS;

        let frame_addr = sym.vable_frame_for_array();
        let frame_value = if frame_addr != 0 {
            Value::Ref(majit_ir::GcRef(frame_addr))
        } else {
            ctx.box_value(*live_arg_boxes.first()?)?
        };
        values.push(frame_value);

        if crate::virtualizable_gen::NUM_EXTRA_REDS == 1 {
            let ec_addr = sym.concrete_execution_context as usize;
            let ec_value = if ec_addr != 0 {
                Value::Ref(majit_ir::GcRef(ec_addr))
            } else {
                ctx.box_value(*live_arg_boxes.get(1)?)?
            };
            values.push(ec_value);
        }

        let vable_start = 1 + crate::virtualizable_gen::NUM_EXTRA_REDS;
        for i in 0..num_vable_scalars {
            let slot = vable_start + i;
            let value = ctx
                .virtualizable_entry_at(i)
                .map(|(_, value)| value)
                .or_else(|| {
                    live_arg_boxes
                        .get(slot)
                        .and_then(|opref| ctx.box_value(*opref))
                })?;
            values.push(value);
        }

        // Array slots are `virtualizable_boxes` (`box.getref_base()`). The
        // pyre `concrete_locals` / `concrete_stack` mirror is filled at seed
        // and is not updated by `setarrayitem_vable`, so it lags the traced
        // body (e.g. `i` still the header value after `i = i + 1`).
        // Portal interpret (`pypyjit_create_sym`) never fills
        // `concrete_locals`. Inventing `PY_NULL` for those slots makes
        // `restore_values` wipe function locals (`i`, `total`) after
        // CloseLoop. Residuals already mutated the live PyFrame, so read
        // it when the box and the seed mirror are both empty.
        let array_slots = live_arg_boxes.len().saturating_sub(num_scalars);
        for slot in 0..array_slots {
            let vable_idx = num_vable_scalars + slot;
            let value = ctx
                .virtualizable_entry_at(vable_idx)
                .map(|(_, value)| value)
                .or_else(|| {
                    live_arg_boxes
                        .get(num_scalars + slot)
                        .and_then(|opref| ctx.box_value(*opref))
                })
                .unwrap_or_else(|| {
                    if !sym.concrete_locals.is_empty() {
                        let concrete = if slot < sym.nlocals {
                            sym.concrete_locals
                                .get(slot)
                                .copied()
                                .unwrap_or(ConcreteValue::Ref(PY_NULL))
                        } else {
                            let stack_idx = slot - sym.nlocals;
                            let live_stack = sym.valuestackdepth.saturating_sub(sym.nlocals);
                            if stack_idx < live_stack {
                                sym.concrete_stack
                                    .get(stack_idx)
                                    .copied()
                                    .unwrap_or(ConcreteValue::Ref(PY_NULL))
                            } else {
                                ConcreteValue::Ref(PY_NULL)
                            }
                        };
                        Value::Ref(majit_ir::GcRef(concrete.to_pyobj() as usize))
                    } else if frame_addr != 0 {
                        let obj = concrete_stack_value(frame_addr, slot).unwrap_or(PY_NULL);
                        Value::Ref(majit_ir::GcRef(obj as usize))
                    } else {
                        Value::Ref(majit_ir::GcRef(PY_NULL as usize))
                    }
                });
            values.push(value);
        }

        Some(values)
    }

    // virtualizable.py read_boxes() + warmstate.py wrap() parity:
    // Array items (locals_cells_stack_w) are GC pointers → RefFrontendOp.
    // No pre-unboxing at function entry. Unboxing happens during tracing
    // via guard_class + getfield_gc_i when arithmetic/compare handlers
    // encounter Ref-typed operands.

    fn live_value_types(&self, meta: &Self::Meta) -> Vec<Type> {
        if meta.trace_extra_reds == 1 {
            Self::pypyjit_live_value_types_with_ec(meta)
        } else {
            Self::expanded_virtualizable_live_value_types_with_extra_reds(meta, &[])
        }
    }

    fn live_value_types_into(&self, meta: &Self::Meta, out: &mut Vec<Type>) {
        if meta.trace_extra_reds == 1 {
            out.push(Type::Ref);
            out.push(Type::Ref);
        } else {
            out.extend(Self::expanded_virtualizable_live_value_types_with_extra_reds(meta, &[]));
        }
    }

    fn create_sym(_meta: &Self::Meta, _header_pc: usize) -> Self::Sym {
        if _meta.trace_extra_reds == 1 {
            Self::pypyjit_create_sym(_meta, _header_pc)
        } else {
            let mut sym = PyreSym::new_uninit(OpRef::input_arg_typed(0, Type::Ref));
            crate::trace::arm_pyresym_exception_roots(&mut sym);
            // `extra_reds = { ec: Ref }` in virtualizable_gen.rs places ec
            // at OpRef::from_raw(1). `init_vable_indices` shifts the vable static
            // field + array_base OpRefs but does not own the extra_red
            // sym storage; initialize it explicitly. NUM_EXTRA_REDS == 1 is
            // a crate-level const-assertion (see `lib.rs`).
            sym.execution_context = OpRef::input_arg_typed(1, Type::Ref);
            sym.become_active_vable_owner();
            sym.nlocals = _meta.num_locals;
            sym.valuestackdepth = _meta.valuestackdepth;
            // virtualizable.py:44 + interp_jit.py:25-30: all locals_cells_stack_w
            // items are W_Root → Type::Ref. Unboxing happens inside trace opcode
            // handlers (guard_class + getfield_gc_pure_i/_f), not at slot setup.
            sym.symbolic_local_types =
                vec![Type::Ref; _meta.num_locals.min(_meta.slot_types.len())];
            sym.symbolic_stack_types =
                vec![Type::Ref; _meta.slot_types.len().saturating_sub(_meta.num_locals)];
            let stack_only = _meta.vable_stack_only_depth();
            sym.concrete_stack = vec![ConcreteValue::Null; stack_only];
            sym
        }
    }

    fn initialize_sym(&self, sym: &mut Self::Sym, _meta: &Self::Meta) {
        // `JitDriver::merge_point` sequencing parity: `start_bridge_tracing`
        // calls `create_sym` → `initialize_sym` → `setup_bridge_sym` BEFORE
        // `trace_bytecode` (which is where `init_symbolic` would otherwise
        // populate `concrete_vable_ptr`). Loop entry copies the interpreter
        // red (`#[vable(frame)]`); `trace.rs` publishes the live frame via
        // `set_live_vable_frame_addr` before `init_symbolic`. Bridge
        // write-back dest is not this copy: `setup_bridge_sym` sets
        // `concrete_vable_ptr` / `publish_live_vable_frame` from
        // `boxes.live_vable(0)` (`resume.py consume_vable_info` `next_ref()`,
        // consume layout `[vable, statics, array...]`). Do not follow or pin
        // the copy: after a minor the nursery slot may already hold a new
        // occupant.
        sym.set_concrete_vable_ptr_unrooted(self.frame as *mut u8);
        sym.concrete_execution_context =
            self.execution_context as *const pyre_interpreter::PyExecutionContext;
    }

    fn driver_descriptor(&self, _meta: &Self::Meta) -> Option<JitDriverStaticData> {
        // pypy/module/pypyjit/interp_jit.py PyPyJitDriver:
        //   reds = ['frame', 'ec']
        //   greens = ['next_instr', 'is_being_profiled', 'pycode']
        //   virtualizables = ['frame']
        //
        // History (now landed): the atomic flip needed a vable
        // heap-writeback pass that pyre's tracer originally did not
        // emit. Concretely,
        // `patch_new_loop_to_load_virtualizable_fields` (compile.py)
        // collapses the patched LABEL to `[reds]` and prepends a
        // GETFIELD_GC + GETARRAYITEM_GC preamble. The body then reads
        // every vable static field and locals_cells_stack_w slot from
        // the frame heap object on each iteration. pyre's tracer
        // updates symbolic state (`sym.vable_*`, `sym.registers_r[i]`)
        // but never emits the matching `SetfieldGc(frame, value, descr)`
        // or `SetarrayitemGc(array_ref, idx, value)` — only the
        // freshly-allocated W_IntObject.intval setfields appear in
        // trace dumps. With descriptor=None, this is fine because the
        // closing JUMP carries the post-loop state via expanded inputargs;
        // the patched-LABEL contract makes the heap the source of truth
        // and breaks that invariant.
        //
        // Prerequisites for the flip (all atomic with descriptor=Some):
        //   (a) `trace_extra_reds=1` (build_meta:3970) — emit
        //       `live_values=[frame, ec]` matching descriptor reds. The
        //       legacy `extract_live_values` shape relies on
        //       `descriptor=None`; flipping (a) alone breaks dynasm
        //       nested_loop / fannkuch / nbody (live_values consumers
        //       expect the expanded shape) and panics on
        //       `live_values[index>1]` access without (b).
        //   (b) `initialize_virtualizable` short-live_values gate
        //       (`pyjitpl.rs`): allow the heap-read branch when
        //       `vable_ptr` is non-null. Required to consume (a)'s
        //       reds-only live_values.
        //   (c1) `pending_frontend_boxes.clone()` (`pyjitpl.rs`):
        //        the second `compile_bridge` call needs the same stash
        //        as the first; current `take()` empties on the first
        //        call and the second hits `frontend_boxes.len()=0 vs
        //        liveboxes.len()=N`.
        //   (c2) Bridge JUMP arity vs patched LABEL: source emits the
        //        live-window shape (`num_scalars + valuestackdepth`) but
        //        the patched LABEL grows to full vable capacity. Const
        //        padding SSA-forwards `PY_NULL` into outer-loop locals
        //        on cranelift; heap-read padding via
        //        `trace_array_getitem_value` against
        //        `locals_cells_stack_array_ref` is the correct shape.
        //   (d) **Vable heap-writeback infrastructure** — *blocking*. With
        //       (a)+(b)+(c1) applied, cranelift nested_loop dispatches
        //       the bridge 5622+ times with identical inputs `[fr, ec,
        //       500, 2507475000]` because the patched parent reloads
        //       stale state from heap each iteration; the bridge body
        //       has no `SetfieldGc`/`SetarrayitemGc` to advance the
        //       heap. RPython's OptVirtualize emits these via its
        //       `force_at_end_of_preamble` pass; pyre's
        //       `OptVirtualize::force_virtualizable` (virtualize.rs)
        //       has the SETFIELD_RAW emission machinery but is not
        //       wired to fire at JUMP. An eager
        //       `gen_writeback_vable_to_heap` helper at
        //       `close_loop_args_at` / the intermediate merge point was
        //       tried, then removed once the hot-loop LABEL carried the
        //       live vable values as inputargs — the patched parent no
        //       longer reloads stale heap state each iteration, and a
        //       guard failure rebuilds the heap frame from resume-data
        //       (`consume_vref_and_vable_boxes` → `write_boxes`),
        //       matching RPython's no-eager-writeback model.
        //   (e) dynasm recursive CA frame contract — *blocking*
        //       for dynasm SIGSEGV at fib(24).
        //
        // Status: (a)+(b)+(c1)+(c2) have landed and descriptor is
        // active; (d)'s eager writeback was removed in favor of the
        // no-eager-writeback model (live values carried as inputargs,
        // heap frame rebuilt from resume-data). (e) dynasm recursive CA
        // frame contract remains a separate open item driving
        // fib_recursive on dynasm.
        Some(Self::pypyjit_driver_descriptor())
    }

    fn is_compatible(&self, meta: &Self::Meta) -> bool {
        // warmstate.py: RPython enters assembler unconditionally
        // when procedure_token exists. No next_instr check —
        // the compiled code's preamble handles entry from any PC.
        // The local-count check keeps the frame layout matching.  A frame
        // whose globals differ from the ones the trace read is told apart by
        // the trace itself: its `debugdata` guard fails, and a rebind of a
        // folded global fails `GUARD_NOT_INVALIDATED`.
        self.local_count() == meta.num_locals
    }

    fn prepare_bridge_resume(
        _sym: &mut Self::Sym,
        ctx: &mut majit_metainterp::TraceCtx,
        resume_data: &majit_metainterp::ResumeDataResult,
        rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
        fail_values: &[i64],
        fail_types: &[Type],
        reader: &mut BridgeVirtualCache<'_>,
    ) {
        apply_bridge_prepare(
            ctx,
            resume_data,
            rd_virtuals,
            fail_values,
            fail_types,
            reader,
        );
    }

    fn consume_vref_and_vable_boxes(
        _sym: &mut Self::Sym,
        ctx: &mut majit_metainterp::TraceCtx,
        resume_data: &majit_metainterp::ResumeDataResult,
        rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
        fail_values: &[i64],
        fail_types: &[Type],
        virtuals_cache: &mut BridgeVirtualCache<'_>,
    ) -> majit_metainterp::VrefVableBoxes {
        let (driver, _) = crate::driver::driver_pair();
        let backend = driver.shared_meta().backend();
        let mut boxes = majit_metainterp::VrefVableBoxes::default();
        // `consume_virtualizable_boxes` — virtualizable.py `load_list_of_boxes`
        // layout `[vable_ptr, static_fields..., array_items...]`. resume.py
        // `assert box.type == kind`: the payload is NOT uniformly Ref — the
        // static fields carry their declared kinds
        // (`PyFrame.virtualizable_fields`: last_instr/valuestackdepth are
        // Int). `virt_live_value_types` yields the full live layout WITH the
        // extra reds ([frame, <NUM_EXTRA_REDS>, <NUM_VABLE_SCALARS>,
        // array...]); the vvals stream omits the extra reds, so strip them to
        // recover the per-slot kind for each payload position.
        let vvals = &resume_data.virtualizable_boxes;
        let array_item_count = vvals
            .len()
            .saturating_sub(1 + crate::virtualizable_gen::NUM_VABLE_SCALARS);
        let full_types = crate::virtualizable_gen::virt_live_value_types(array_item_count);
        let nreds = crate::virtualizable_gen::NUM_EXTRA_REDS;
        let mut vvals_types: Vec<Type> = Vec::with_capacity(vvals.len());
        vvals_types.push(full_types.first().copied().unwrap_or(Type::Ref));
        vvals_types.extend_from_slice(&full_types[(1 + nreds).min(full_types.len())..]);
        // `resume.py` `load_box_from_cpu` reads the deadframe at use time.
        // Pin every Box GCREF before the first `bridge_decode_box` `NEW` /
        // Trace-pool append, then pin each Virtual/Const as it is decoded.
        // `try_set_opref_concrete` cannot do this: consume runs before
        // `restore_inputarg_oprefs`, so an InputArg hole skips the pin, and
        // a Const OpRef returns true without acquiring a root.
        boxes.pre_pin_vable_boxes(vvals, fail_values);
        for (idx, v) in vvals.iter().enumerate() {
            let expected_kind = vvals_types.get(idx).copied().unwrap_or(Type::Ref);
            let (op, val) = bridge_decode_box(
                ctx,
                v,
                expected_kind,
                rd_virtuals,
                resume_data,
                fail_values,
                fail_types,
                backend,
                virtuals_cache,
            );
            // A Const OpRef interned during decode (`const_ref`) may have
            // collected; `inline_const_to_value` re-reads `const_ptr_table`.
            let val = if op.is_constant() {
                op.inline_const_to_value().unwrap_or(val)
            } else {
                val
            };
            let val = boxes.reload_or_pin_vable(idx, val);
            boxes
                .virtualizable_boxes
                .push((op, publish_bridge_box_value(ctx, op, val)));
        }
        // `consume_virtualref_boxes` decodes exactly `size * 2` entries; a
        // malformed odd-length stream is a bug.
        let vref_values = resume_data.virtualref_values.as_ref();
        assert!(
            vref_values.len() % 2 == 0,
            "virtualref_values must contain an even number of entries (got {})",
            vref_values.len(),
        );
        for v in vref_values {
            let (op, val) = bridge_decode_box(
                ctx,
                v,
                Type::Ref,
                rd_virtuals,
                resume_data,
                fail_values,
                fail_types,
                backend,
                virtuals_cache,
            );
            boxes
                .virtualref_boxes
                .push((op, publish_bridge_box_value(ctx, op, val)));
        }
        boxes
    }

    fn setup_bridge_sym(
        sym: &mut Self::Sym,
        ctx: &mut majit_metainterp::TraceCtx,
        resume_data: &majit_metainterp::ResumeDataResult,
        rd_virtuals: Option<&[std::rc::Rc<majit_ir::RdVirtualInfo>]>,
        fail_values: &[i64],
        fail_types: &[Type],
        virtuals_cache: &mut BridgeVirtualCache<'_>,
        boxes: &majit_metainterp::VrefVableBoxes,
    ) {
        // rebuild_state_after_failure still consumes virtualizable and
        // virtualref boxes when the framestack stays empty. Return only
        // when those streams are empty too.
        let no_frame = resume_data.frames.is_empty();
        let no_vable = resume_data.virtualizable_boxes.is_empty();
        let no_vref = resume_data.virtualref_values.is_empty();
        let no_pending = resume_data
            .storage
            .as_ref()
            .is_none_or(|storage| storage.rd_pendingfields().is_none_or(<[_]>::is_empty));
        if no_frame && no_vable && no_vref && no_pending {
            return;
        }
        // `_prepare_pendingfields` applies SETFIELD_GC / SETARRAYITEM_GC
        // through `prepare_bridge_pending_fields` immediately after the
        // virtual cache is created (`execute_setfield_gc` /
        // `execute_setarrayitem_gc`). A nonempty pending stream is not a
        // reason to mark the replay incomplete.

        // virtualizable.py load_list_of_boxes parity: decode each
        // RebuiltValue in the resume stream into a typed Value. The type
        // is the fixed Box kind the encoder recorded at numbering time
        // (fail_arg_types[idx] for Box variants), matching RPython's
        // immutable Box.type invariant. No heap read.

        // resume.py VirtualCache parity: single cache indexed by
        // virtual number, holding both symbolic OpRef (for trace ops) and
        // concrete GcRef (for shadow values / continue_tracing). RPython's
        // VirtualCache stores both in one object; pyre unifies them here.
        //
        // `ResumeDataBoxReader.allocate_with_vtable` is
        // `execute_new_with_vtable`: the `NEW` this walk records carries the
        // object it allocates, so the box and the object this walk executes
        // on are one pair. `executing: Some` is that applying reader
        // (`jit_state.rs` `setup_bridge_sym`); `None` records only because
        // a direct reader already applied this guard's writes.
        let (driver, _) = crate::driver::driver_pair();
        let backend = driver.shared_meta().backend();
        // resume.py one `virtuals_cache` from `_prepare_virtuals`; a later
        // TAGVIRTUAL is `getvirtual_ptr` on that cache, not a second
        // `allocate()` / SETFIELD of `wrappeditems`.

        // `_prepare` ran once, in `prepare_bridge_resume`; `consume_boxes`
        // never touches the pending fields again. The reader keeps the
        // ref-array writes `_prepare_pendingfields` applied.
        let pending_ref_array_writes = virtuals_cache.pending_ref_array_writes().to_vec();

        // resume.py decode_box parity — unified via bridge_decode_box.
        // Each call returns (OpRef, Value), eliminating the separate
        // resolve()/decode_concrete() paths so symbolic and concrete
        // materialization are always invoked together.

        let nlocals = sym.nlocals;
        // virtualizable.py:44 + interp_jit.py:25-30: locals_cells_stack_w[*]
        // items are declared Ref (W_Root array). Bridge resume slots stay
        // Ref at the virtualizable contract; any Int/Float unboxing must
        // happen inside trace opcode handlers, not at the inputarg level.
        let bridge_local_types = vec![Type::Ref; nlocals];

        // resume.py `rebuild_from_resumedata` / `consume_vref_and_vable_boxes`
        // refill `virtualizable_boxes[-1]` from the deadframe; `pyjitpl.py`
        // `synchronize_virtualizable` unwraps that box at use time, so the
        // identity is always the current address. The resume payload here is
        // `load_list_of_boxes` order `[vable, static_fields..., array_items...]`,
        // so slot 0 is that identity and `live_vable` re-reads the
        // `OwnerRootGuard` consume pinned across
        // `rebuild_portal_framestack_from_resumedata`. Re-read it before the
        // first frame store: the `initialize_sym` seed of `concrete_vable_ptr`
        // is a raw copy of `PyreJitState.frame` taken before
        // `ensure_type_registry_closed` / `handle_guard_failure` /
        // `rebuild_from_resumedata` collected.
        if let Some(&(op, val)) = boxes.virtualizable_boxes.first() {
            let live = boxes.live_vable(0, ctx.lookup_opref_concrete(op).unwrap_or(val));
            let frame = value_to_usize(&live);
            if frame != 0 {
                sym.set_live_vable_frame_addr(frame);
                sym.bind_concrete_vable_ptr(frame as *mut u8);
            }
        }

        // rebuild_state_after_failure (pyjitpl.py) keeps three
        // streams apart:
        //   virtualizable_boxes ← consume_virtualizable_boxes (vable mirror)
        //   registers_r/_i/_f    ← consume_boxes(f.get_current_position_info(),
        //                                        f.registers_i/_r/_f)
        //   virtualref_boxes     ← consume_virtualref_boxes
        // The majit decoder already splits rd_numb into the same three
        // streams (`resume_data.virtualizable_boxes`,
        // `resume_data.frames[*].values`, `resume_data.virtualref_values`).
        // This function consumes them in the same order and purpose.
        //
        // Part 1 — virtualizable payload (consume_virtualizable_boxes):
        // decode scalar header into sym.vable_* and capture the array-item
        // prefix for init_virtualizable_boxes below. Matches
        // virtualizable.py `read_boxes` layout
        //   [vable_ptr, static_fields..., array_items...].
        if !(no_frame && no_vable) {
            let vvals = &resume_data.virtualizable_boxes;
            // Resume virtualizable payload mirrors RPython
            // opencoder.py _list_of_boxes_virtualizable + virtualizable.py load_list_of_boxes:
            //   [vable, vable_static_fields..., array_items...]
            // Non-vable extra reds (e.g. `ec`) are root inputargs, not part of
            // this payload, so the boundary is NUM_VABLE_SCALARS, not
            // NUM_SCALAR_INPUTARGS.
            let first_vable_scalar_idx = 1usize;
            let vable_array_start =
                first_vable_scalar_idx + crate::virtualizable_gen::NUM_VABLE_SCALARS;
            let mut oprefs: Vec<OpRef> = Vec::with_capacity(vvals.len());
            let mut concrete_values: Vec<majit_ir::Value> = Vec::with_capacity(vvals.len());
            // The boxes `consume_vref_and_vable_boxes` decoded, one per
            // payload position.
            assert_eq!(
                boxes.virtualizable_boxes.len(),
                vvals.len(),
                "consume_vref_and_vable_boxes decoded the virtualizable stream"
            );
            // resume.py `consume_vable_info`: `virtualizable = self.next_ref()`.
            // pyjitpl.py `synchronize_virtualizable` writes through
            // `virtualizable_boxes[-1]`; the consume stream is still
            // `[vable, statics, array...]`, so identity is `live_vable(0)`.
            // Pin that object (`OwnerRootGuard`) and publish it as the
            // TraceCtx heap pointer before write-back. Re-read at each use:
            // a copied `Value` is not a root.
            let resume_vable = resume_decoded_vable_addr(boxes);
            if resume_vable != 0 {
                sym.publish_live_vable_frame(resume_vable);
                sym.bind_concrete_vable_ptr(resume_vable as *mut u8);
                ctx.set_virtualizable_heap_ptr(resume_vable as *const u8);
            }
            for (idx, &(op, val)) in boxes.virtualizable_boxes.iter().enumerate() {
                // `resume.py` `load_box_from_cpu` / `consume_boxes`: the
                // decoded GCREF lives in a traced local. `live_vable` re-reads
                // the `OwnerRootGuard` consume acquired; the `(OpRef, Value)`
                // copy is not a root and `rebuild_portal_framestack_from_resumedata`
                // may have collected.
                let live = boxes.live_vable(idx, ctx.lookup_opref_concrete(op).unwrap_or(val));
                if idx >= vable_array_start {
                    store_live_frame_array_slot(
                        resume_decoded_vable_addr(boxes),
                        idx - vable_array_start,
                        live,
                    );
                }
                oprefs.push(op);
                concrete_values.push(live);
            }
            sym.restore_inputarg_oprefs(&oprefs, first_vable_scalar_idx);
            let vable_scalar_values: Vec<majit_ir::Value> = concrete_values
                .iter()
                .skip(first_vable_scalar_idx)
                .take(crate::virtualizable_gen::NUM_VABLE_SCALARS)
                .copied()
                .collect();
            let vable_array_items: Vec<OpRef> =
                oprefs.iter().skip(vable_array_start).copied().collect();
            let vable_array_values: Vec<majit_ir::Value> = concrete_values
                .iter()
                .skip(vable_array_start)
                .copied()
                .collect();
            let bridge_valuestackdepth = concrete_values
                // virtualizable_boxes has no ec red: [vable, last_instr,
                // pycode, valuestackdepth, debugdata, ...].
                .get(first_vable_scalar_idx + 2)
                .map(value_to_usize)
                .unwrap_or(sym.valuestackdepth)
                .max(nlocals);
            // `rebuild_state_after_failure` writes the virtualizable,
            // including its stack depth, before it walks frames. An empty
            // framestack still leaves that depth in place.
            sym.valuestackdepth = bridge_valuestackdepth;

            // Part 2 — frame registers (consume_boxes): walk the frame section
            // in liveness enumeration order ([int..., ref..., float...]), keep
            // each bank's register indices separate via
            // `frame_liveness_reg_indices_by_bank_at`, and write each decoded
            // value into the corresponding MIFrame register bank. This mirrors
            // resume.py `consume_boxes`
            // (`_callback_i/_r/_f(register_index)` writing to
            // `f.registers_i/_r/_f[index]` at the exact slot liveness
            // declared, not at an enumerate-order position). RPython indexes
            // a single `registers_X` vector by abstract register color —
            // there is no `idx < nlocals` decode.
            if !no_frame {
                let frame0 = &resume_data.frames[0];
                let reg_indices = crate::state::frame_liveness_reg_indices_by_bank_from_pc(
                    frame0.jitcode_index,
                    frame0.pc,
                );
                // For a kept-stack branch guard, the vable's
                // `valuestackdepth` may reflect the merge-target depth (consumed
                // stack) rather than the guard's deeper live depth. The guard PC's
                // pcdep `stack_depth_at_pc` (the `depth_pred_by_jit_pc` twin, keyed by
                // the carried `jitcode_pc`) IS the guard-time depth. Use the larger
                // of the two so the color→slot inversion covers the kept temps.
                // This is deferred until after `maps` is read (below) via a
                // re-adjustment of the semantic mirror length.
                let stack_only = bridge_valuestackdepth.saturating_sub(nlocals);
                let resume_maps = crate::state::bridge_semantic_maps_from_jitcode_pc(
                    frame0.jitcode_index,
                    frame0.pc,
                );
                let bridge_reg_len = nlocals + stack_only;
                let mut bridge_registers_r = vec![OpRef::NONE; bridge_reg_len];
                // RPython parity: after A.1 the guard-recovery path calls
                // `synchronize_virtualizable()` / `write_boxes()`
                // (pyjitpl.py) before `start_bridge_tracing`, so the
                // physical vable image the tracer is about to read is already
                // resume-data-complete. The
                // bridge register file is therefore expected to be fully
                // populated by the liveness-driven zip below; any remaining
                // OpRef::NONE signals a liveness-coverage gap (the tracer keeps a
                // local live past the `-live-` marker) and must be surfaced by
                // the assert rather than papered over with a vable-mirror read.
                assert!(
                    reg_indices.total_len() == frame0.values.len(),
                    "setup_bridge_sym: reg_indices len={} != frame.values len={} at pc={}",
                    reg_indices.total_len(),
                    frame0.values.len(),
                    frame0.pc,
                );
                // GotoIfNotValueNotConcrete (bridge sub-class): the resume
                // data carries the concrete runtime value for every live frame
                // register, but the consume_boxes loops below keep only the OpRef
                // and DROP the concrete — so a bridge resume leaves loop-carried
                // locals symbolic and a data-dependent branch derived from one
                // (`(i%7) and ...` → TO_BOOL → goto_if_not) can't fold its
                // direction, aborting the walk.  Stamp each decoded
                // concrete onto its OpRef so the symbolic walk folds the branch
                // per the actual failing-iteration path (the iteration the
                // compiled trace re-runs), emitting a real
                // GuardTrue/GuardFalse — orthodox meta-tracing ("trace the
                // concrete path, guard it"; the IR keeps the symbolic InputArg,
                // the concrete is a trace-time shadow only, so the optimizer does
                // NOT const-fold the loop-variant value).
                // `seed_deferred_to_overlay` is Ref-specific.  The Ref overlay below
                // rebuilds a SLOT-indexed mirror from the color-indexed resume decode
                // (via `pcdep_entries`).  At a kept-stack branch guard the body-internal
                // marker's Ref colors do not 1:1-correspond to semantic slots — a color
                // that lives a temp at the marker may name a different slot at the guard
                // PC — so seeding the Ref concrete at the color-indexed consume stage
                // stamps the wrong value; defer it to the post-overlay stage where the
                // mirror is slot-indexed and authoritative.  The Int and Float banks
                // (`sym.registers_i` / `sym.registers_f`) are pure scalar register reds
                // with no operand-stack slot mirror, so they reconstruct concrete at the
                // consume stage directly — matching `resume.py
                // rebuild_from_resumedata` → `consume_boxes(f.get_current_position_info(),
                // registers_i, registers_r, registers_f)`, which fills all three banks
                // uniformly at the guard's resume position.  A resolved `-live-`
                // offset alone does not identify that branch shape: after-residual
                // guards carry one too.  The branch is the shape whose guard-time
                // pcdep depth is deeper than the resumed virtualizable stack; when the
                // depths agree, the frame stream is authoritative and must be stamped
                // directly even if the frame-array image is still pre-call.
                let seed_deferred_to_overlay = resume_maps.stack_depth_at_pc > stack_only;
                // Resume-data (color, concrete) pairs for every live Ref.  Overlay
                // may leave a color unstamped (NULL frame-array hole, or a mid-opcode
                // CALL operand clipped off `semantic_prefix_len`).  A later pass
                // stamps those from this list, matching `consume_boxes`.
                let mut bridge_stamp_orphans = Vec::new();
                let mut value_cursor = 0usize;
                for &reg_idx in &reg_indices.int {
                    let value = &frame0.values[value_cursor];
                    let (resolved, concrete_val) = bridge_decode_box(
                        ctx,
                        value,
                        Type::Int,
                        rd_virtuals,
                        resume_data,
                        fail_values,
                        fail_types,
                        backend,
                        virtuals_cache,
                    );
                    // The Int bank is a scalar register red: the decoded value is paired
                    // with `reg_indices.int` by `value_cursor` and read from this guard's
                    // `fail_values`, so it is guard-accurate.  Stamp it as the trace-time
                    // concrete unconditionally (not gated on `seed_deferred_to_overlay`,
                    // which is Ref-only) so a loop-carried Int red feeding an
                    // `(i % k) == 0` kept-stack branch guard folds its `goto_if_not`
                    // instead of declining the bridge with `GotoIfNotValueNotConcrete`.
                    // Mirrors `consume_boxes(..., f.registers_i, ...)` filling the Int
                    // bank at the guard's resume position.
                    if !matches!(concrete_val, majit_ir::Value::Void) {
                        ctx.try_set_opref_concrete(resolved, concrete_val);
                    }
                    let reg_idx = reg_idx as usize;
                    if reg_idx >= sym.registers_i.len() {
                        sym.registers_i.resize(reg_idx + 1, OpRef::NONE);
                    }
                    sym.registers_i[reg_idx] = resolved;
                    value_cursor += 1;
                }
                for &reg_idx in &reg_indices.ref_ {
                    let value = &frame0.values[value_cursor];
                    let (resolved, concrete_val) = bridge_decode_box(
                        ctx,
                        value,
                        Type::Ref,
                        rd_virtuals,
                        resume_data,
                        fail_values,
                        fail_types,
                        backend,
                        virtuals_cache,
                    );
                    if !seed_deferred_to_overlay && !matches!(concrete_val, majit_ir::Value::Void) {
                        ctx.try_set_opref_concrete(resolved, concrete_val);
                    }
                    bridge_stamp_orphans.push((resolved, concrete_val));
                    let reg_idx = reg_idx as usize;
                    if reg_idx >= bridge_registers_r.len() {
                        bridge_registers_r.resize(reg_idx + 1, OpRef::NONE);
                    }
                    bridge_registers_r[reg_idx] = resolved;
                    value_cursor += 1;
                }
                for &reg_idx in &reg_indices.float {
                    let value = &frame0.values[value_cursor];
                    let (resolved, concrete_val) = bridge_decode_box(
                        ctx,
                        value,
                        Type::Float,
                        rd_virtuals,
                        resume_data,
                        fail_values,
                        fail_types,
                        backend,
                        virtuals_cache,
                    );
                    // Float bank: a scalar register red, guard-accurate like the Int
                    // bank above; stamp its concrete unconditionally (the Ref-only
                    // `seed_deferred_to_overlay` deferral does not apply), mirroring
                    // `consume_boxes(..., f.registers_f)`.
                    if !matches!(concrete_val, majit_ir::Value::Void) {
                        ctx.try_set_opref_concrete(resolved, concrete_val);
                    }
                    let reg_idx = reg_idx as usize;
                    if reg_idx >= sym.registers_f.len() {
                        sym.registers_f.resize(reg_idx + 1, OpRef::NONE);
                    }
                    sym.registers_f[reg_idx] = resolved;
                    value_cursor += 1;
                }
                // `interp_jit.py PyPyJitDriver.reds = ['frame', 'ec']`: codewriter gives both
                // portal reds dedicated Ref colors and force-keeps them live at every
                // guard. `consume_boxes` above therefore rebuilt the bridge's own EC
                // inputarg at `portal_ec_reg`; retain that OpRef before converting the
                // color-indexed register bank into the semantic locals/stack mirror.
                //
                // Two shapes leave nothing to retain: a skeleton jitcode carries
                // `u16::MAX` for both portal red colors, and a resumed register can be
                // empty. Either way the first consumer reaches
                // `MIFrame::ensure_execution_context`, which reads the thread's own
                // context instead.
                let (_, portal_ec_reg) = portal_red_regs_at(frame0.jitcode_index);
                let bridge_execution_context = recover_bridge_execution_context(
                    ctx,
                    portal_ec_reg,
                    &bridge_registers_r,
                    fail_values,
                    fail_types,
                );
                // Reconstruct the slot-indexed semantic register file
                // (`[locals.., stack_tail..]`) from the color-indexed resume decode.
                // The decode just filled `bridge_registers_r` by abstract-register
                // color (`reg_indices.ref_`); the bridge trace, however, reads
                // `sym.registers_r` and the kept-stack/local oprefs by SEMANTIC slot
                // (LOAD_FAST `registers_r[var_num]`, stack `nlocals + depth`). When
                // the per-CodeObject regalloc colors a local/stack slot at a color
                // other than its slot index, a slot-indexed read of the color bank
                // returns a foreign value (a dead temp, a portal red, or a constant)
                // — a corruption the codewriter used to mask by pinning the
                // `[0,nlocals)` prefix to identity colors (now retired). Invert each
                // live color to its slot via `semantic_ref_slot_for_reg_color` so the
                // mirror is correct under freely-colored locals.
                let maps = resume_maps;
                let semantic_prefix_len = nlocals + stack_only;
                // virtualizable.py read_boxes + pyjitpl.py synchronize_virtualizable:
                // the frame's `locals_cells_stack_w` array (the vable image) is the
                // authoritative post-guard source for the frame's locals. At an
                // arbitrary interior resume pc a local slot's jitcode color may hold
                // a dead temp that decodes to a NULL constant (`ConstPtr(0)`);
                // such a dead-temp NULL must not shadow the vable's live local, so for
                // local slots prefer the vable array item over a NONE/null-const value.
                // Stack slots keep the NONE-only fallback (a real stack value must not
                // be overwritten).
                //
                // GC-rooted concrete source for the per-local stamp below: read the
                // live virtualizable frame's slots directly (post the ref/int/float
                // decode loops above, which allocate and may trigger a minor GC) so
                // the stamp never points at a stale off-heap `vable_array_values`
                // copy whose `Ref`s a collection has since moved.  See
                // `live_frame_array_values`.
                let live_local_values = live_frame_array_values(
                    resume_decoded_vable_addr(boxes),
                    usize::MAX,
                    &vable_array_values,
                );

                let semantic_mirror: Vec<OpRef> = if !maps.has_color_map {
                    // No per-CodeObject regalloc: colors are slot-identity, so the
                    // color bank IS the slot mirror over the semantic prefix. Keep the
                    // in-place identity overlay, taking the vable image for a slot the
                    // color bank left NONE or decoded to a NULL constant.
                    // `!has_color_map` (empty `pcdep_color_slots`) is the field-free
                    // successor to the flat `local/stack_color_map.is_empty()` guard, so
                    // a zero-local frame that still owns a freely-colored operand stack
                    // (non-empty `pcdep_color_slots`) falls to the else branch (per-slot
                    // inversion) instead of reading the color-indexed bank as if it were
                    // slot-indexed.
                    //
                    // virtualizable.py `read_boxes`: with no pcdep the jitcode
                    // Ref colors are not Python local slots (a portal guard's
                    // `-live-` list starts with the portal reds). Locals come
                    // from the vable array; stack slots keep the color bank
                    // and only take the vable image for NONE/null.
                    let prefix_len = semantic_prefix_len.min(bridge_registers_r.len());
                    refill_bridge_mirror_const_ref_slots(
                        ctx,
                        frame0.jitcode_index,
                        frame0.pc as i32,
                        nlocals,
                        semantic_prefix_len,
                        &mut bridge_registers_r[..prefix_len],
                    );
                    for (idx, slot) in bridge_registers_r
                        .iter_mut()
                        .enumerate()
                        .take(semantic_prefix_len)
                    {
                        let slot_is_null_const = matches!(*slot, OpRef::ConstPtr(v) if v == 0);
                        let got_portal_red = idx < nlocals
                            && !slot.is_none()
                            && (*slot == bridge_execution_context
                                || *slot == OpRef::input_arg_ref(0));
                        let want_vable = got_portal_red || slot.is_none() || slot_is_null_const;
                        if want_vable {
                            if let Some(v) = vable_array_items.get(idx).copied() {
                                if !v.is_none() {
                                    *slot = v;
                                } else if slot.is_none() {
                                    *slot = OpRef::NONE;
                                }
                            }
                        }
                    }
                    bridge_registers_r
                        .iter()
                        .take(semantic_prefix_len)
                        .copied()
                        .collect()
                } else {
                    // Per-CodeObject: fill each live local/stack slot from its color.
                    let mut mirror = vec![OpRef::NONE; semantic_prefix_len];
                    // #348 Part (2): per-PC slot fill. `pcdep_entries` maps each live
                    // slot to its TRUE per-program-point color, so drive the fill by
                    // SLOT (not color): write `mirror[slot] = bridge_registers_r[color]`
                    // for every entry. A color shared by multiple slots — an aliased
                    // `DUP_TOP` / `ROT_THREE` operand-stack pair, or a local aliased
                    // onto the stack — writes its single value into EVERY slot it
                    // covers. A prior color→slot inversion kept only one slot per
                    // color (stack-first tie-break), leaving the sibling aliased slot
                    // `OpRef::NONE`; the vable image is also NULL for pure trace temps
                    // (`kept_stack_branch_depths` `0 < a < b < 9` keeps two copies of
                    // the same compare operand across the guard), so that slot folded
                    // to concrete `GcRef(0)` and the residual declined. Out-of-prefix
                    // slots are dropped by the `s >= semantic_prefix_len` guard.  #73:
                    // pcdep is the SOLE color→slot source here; the flat
                    // `local_color_map` / `stack_color_map` fallback is drained.
                    for &(bank, color, slot) in &maps.pcdep_entries {
                        // Only Ref-bank colors map to bridge_registers_r slots.
                        // Int/Float bank entries are structurally recorded but
                        // currently unreachable (operand stack is always Ref).
                        if bank != 1 {
                            continue;
                        }
                        let s = slot as usize;
                        if s >= semantic_prefix_len {
                            continue;
                        }
                        let col = color as usize;
                        if col < bridge_registers_r.len() {
                            mirror[s] = bridge_registers_r[col];
                        }
                    }
                    refill_bridge_mirror_const_ref_slots(
                        ctx,
                        frame0.jitcode_index,
                        frame0.pc as i32,
                        nlocals,
                        semantic_prefix_len,
                        &mut mirror,
                    );
                    let mut overlay_local = |slot: &mut OpRef, s: usize| {
                        let slot_is_null_const = matches!(*slot, OpRef::ConstPtr(v) if v == 0);
                        if slot.is_none() || slot_is_null_const {
                            if let Some(v) = vable_array_items.get(s).copied() {
                                if !v.is_none() {
                                    *slot = v;
                                    // A local resolved from the vable image: stamp its
                                    // concrete from the GC-rooted live frame slot
                                    // (`live_local_values`, not the off-heap decoded
                                    // array) so the seeded bridge walk can fold a branch
                                    // derived from it without risking a moved-pointer
                                    // stamp (bridge sub-class; see seed note above).
                                    // Skip a NULL (`GcRef(0)`) source, matching the
                                    // deferred-overlay seed below: a loop-carried local
                                    // held in a register at an interior guard reads NULL
                                    // from `locals_cells_stack_w` because it was never
                                    // written back.  Stamping that hole poisons the real
                                    // vable box with concrete NULL, folding a later
                                    // residual's Ref arg to NULL →
                                    // `MayForceNullRefArgUnsupported`.  Leaving the box
                                    // unstamped keeps it symbolic so the residual reads
                                    // the runtime value.
                                    if let Some(&cv) = live_local_values.get(s) {
                                        if !matches!(
                                            cv,
                                            majit_ir::Value::Void
                                                | majit_ir::Value::Ref(majit_ir::GcRef(0))
                                        ) {
                                            ctx.try_set_opref_concrete(v, cv);
                                        }
                                    }
                                } else if slot.is_none() {
                                    *slot = OpRef::NONE;
                                }
                            }
                        }
                    };
                    // pcdep-totality guard (#73): the drained flat-else previously
                    // inverted live operand-stack slots from `stack_color_map` when
                    // `pcdep_entries` was empty.  The corpus proof
                    // (`validate_pcdep_color_map`, injective + total) shows an empty
                    // `pcdep_entries` here carries no live operand stack — locals
                    // still refill from the vable image via `overlay_local` below.
                    // Fail loud under `PYRE_PCDEP_VALIDATE` if a live stack slot ever
                    // reaches here uncovered (a totality regression).
                    if maps.pcdep_entries.is_empty()
                        && std::env::var_os("PYRE_PCDEP_VALIDATE").is_some()
                    {
                        // `stack_depth_at_pc` never exceeds `max_stackdepth` (the retired
                        // `stack_color_map.len()` clamp), so the runtime `stack_only`
                        // bound is the only one that matters.
                        let live_stack = maps.stack_depth_at_pc.min(stack_only);
                        if live_stack > 0 {
                            eprintln!(
                                "PCDEP-TOTALITY-VIOLATION: empty pcdep_entries with \
                             {live_stack} live stack slot(s) at bridge resume \
                             (jitcode_index={}, pc={})",
                                frame0.jitcode_index, frame0.pc
                            );
                        }
                    }
                    for s in 0..nlocals {
                        overlay_local(&mut mirror[s], s);
                    }
                    // Pcdep-live kept-stack colors absent from the body marker's
                    // liveness leave their stack slots NONE after the color→slot
                    // inversion above, and a color the inversion DID cover can still
                    // decode to a dead temp's NULL constant.  The vable image
                    // (`locals_cells_stack_w`) is authoritative post-guard, so take it
                    // for either — the same null-const rule `overlay_local` applies to
                    // locals.  A NULL here does not mean the slot is empty: an empty
                    // slot reads NULL from the vable image too, so the fill is a no-op
                    // there, while a live slot whose color decoded NULL would otherwise
                    // carry that NULL into the closing JUMP's label argument and hand
                    // it back to the interpreter on the next guard failure.
                    for s in nlocals..semantic_prefix_len.min(mirror.len()) {
                        let slot_is_null_const = matches!(mirror[s], OpRef::ConstPtr(v) if v == 0);
                        if mirror[s].is_none() || slot_is_null_const {
                            if let Some(v) = vable_array_items.get(s).copied() {
                                if !v.is_none() {
                                    mirror[s] = v;
                                    if let Some(&cv) = live_local_values.get(s) {
                                        // Skip a NULL source for the same reason
                                        // `overlay_local` does: an empty stack slot
                                        // reads NULL here, and stamping that hole onto
                                        // the box would fold a later residual's Ref
                                        // arg to NULL.
                                        if !matches!(
                                            cv,
                                            majit_ir::Value::Void
                                                | majit_ir::Value::Ref(majit_ir::GcRef(0))
                                        ) {
                                            ctx.try_set_opref_concrete(v, cv);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    mirror
                };
                let bridge_locals: Vec<OpRef> =
                    semantic_mirror.iter().take(nlocals).copied().collect();
                // #124 kept operand-stack temps: the stack tail of the same
                // slot-indexed mirror (`[nlocals, nlocals + stack_only)`), so a
                // resumed conditional-expression / short-circuit value survives
                // init_symbolic's later NONE reset regardless of its abstract color.
                let bridge_stack: Vec<OpRef> = semantic_mirror
                    .iter()
                    .skip(nlocals)
                    .take(stack_only)
                    .copied()
                    .collect();

                if majit_metainterp::majit_log_enabled() {
                    eprintln!(
                        "[jit][bridge-sym] frames[0].values={} reg_indices={:?} \
                     bridge_locals={:?} vable_array_items={:?}",
                        frame0.values.len(),
                        reg_indices,
                        bridge_locals,
                        vable_array_items,
                    );
                }
                // Override sym.registers_r so subsequent LOAD_FAST sees the
                // bridge inputarg OpRefs, not the parent's vable_array_base+i
                // OpRefs that init_symbolic seeded before setup_bridge_sym ran.
                //
                // pyre's start_bridge_tracing calls initialize_sym() (which runs
                // init_symbolic) BEFORE setup_bridge_sym, so init_symbolic sees
                // bridge_local_oprefs == None and falls into the vable_array_base
                // branch (init_vable_indices derives vable_array_base = 6 for
                // pyre's `[frame, ec] + four scalars` portal header). That branch produces
                // OpRef::from_raw(base+i) values from the PARENT trace's namespace, leaving
                // stale parent OpRefs in registers_r after we set
                // bridge_local_oprefs here.
                //
                // `VirtualizableInfo.load_list_of_boxes` and `PyFrame.virtualizable_fields`: array item types are
                // all Ref; RETURN_VALUE / arithmetic paths unbox via
                // `trace_guarded_int_payload` (guard_class + getfield_gc_pure_i),
                // matching the RPython unbox-at-consumer model. The slot-level
                // type override is NOT how RPython avoids the guarded path.
                //
                // `semantic_mirror` is slot-indexed (`[locals.., stack_tail..]`),
                // matching what the trace-time mirror reads expect — NOT the
                // color-indexed `bridge_registers_r`. Portal reds (frame/ec) live in
                // their dedicated `sym` fields, so they are absent here by design.
                //
                // Deferred concrete seeding for kept-stack branch guards.
                // At the consume_boxes stage the register bank is color-indexed,
                // and the body marker's colors may not correspond 1:1 to semantic
                // slots — seeding there stamps the wrong value.  After the
                // overlay the mirror is slot-indexed and authoritative, so seed
                // each non-NONE slot from the GC-rooted live frame values.
                if seed_deferred_to_overlay {
                    for (s, opref) in semantic_mirror.iter().enumerate() {
                        if !opref.is_none() {
                            if let Some(&cv) = live_local_values.get(s) {
                                // Skip a NULL (`GcRef(0)`) source: an operand-stack slot
                                // above the frame's materialized `valuestackdepth` reads
                                // NULL from `locals_cells_stack_w` because the kept temp
                                // lives in the guard's register file / resume data, not
                                // the frame array. When a color aliases two slots
                                // (`DUP_TOP` / `ROT_THREE`), one slot may carry the real
                                // value and its sibling the NULL hole; both stamp the
                                // SAME opref, so a NULL stamp would clobber the real one
                                // (last write wins) and a later residual would consume
                                // the hole. A real frame Ref is never NULL here, so
                                // skipping NULL only drops the unmaterialized-hole case.
                                if !matches!(
                                    cv,
                                    majit_ir::Value::Void
                                        | majit_ir::Value::Ref(majit_ir::GcRef(0))
                                ) {
                                    ctx.try_set_opref_concrete(*opref, cv);
                                }
                            }
                        }
                    }
                }
                // `resume.py rebuild_from_resumedata` → `consume_boxes` fills every
                // live register from the guard's failargs.  Overlay stamps from the
                // GC-rooted frame array when that slot is materialized; a mid-opcode
                // CALL operand / kept temp sits above `valuestackdepth` and reads
                // NULL there, and the clipped `semantic_prefix_len` can still name
                // the same color as a local.  The old `semantic_mirror.contains`
                // skip then blocked the resume-data stamp, so `box_value` stayed
                // `None`, `do_residual_call` declined `ValueUnavailable`, and a
                // mutating `set.add` was recorded without running.  Stamp every
                // still-unstamped consume-decoded Ref — including a genuine
                // `Ref(0)` CALL `self_or_null` sentinel — and do not skip a color
                // just because it appears in the clipped mirror.
                for (opref, cv) in &bridge_stamp_orphans {
                    if opref.is_none() || ctx.box_value(*opref).is_some() {
                        continue;
                    }
                    if !matches!(cv, majit_ir::Value::Void) {
                        ctx.try_set_opref_concrete(*opref, *cv);
                    }
                }
                seed_bridge_standing_exception_from_current(sym, ctx);
                sym.registers_r.replace(semantic_mirror);
                sym.symbolic_local_types = {
                    let mut types = bridge_local_types.clone();
                    types.resize(sym.nlocals, Type::Ref);
                    types
                };
                // The bridge inputs do NOT have the six-slot portal header that
                // init_vable_indices assumes. Demote this frame from active
                // virtualizable owner so any later LOAD_FAST falling through to
                // the vable_array_base branch uses the heap-array path instead
                // of synthesizing parent OpRefs.
                sym.clear_active_vable();
                // `liveness.compute_liveness`: the explicit `-live-` args keep both
                // portal reds in every guard's frame-register section.  They are not
                // semantic PyFrame slots, so the color->slot inversion above correctly
                // leaves them out of `sym.registers_r`.  A bridge's inputargs come from
                // the failing guard's failargs, so the root trace's historical
                // `InputArgRef(1)` cannot be reused; `bridge_execution_context`, read
                // off the dedicated red color before the inversion, is the correctly
                // renumbered bridge input OpRef.
                sym.execution_context = bridge_execution_context;
                // Both outcomes compile, so only the tally separates the bridge that
                // carries the live red from the one whose first `ec` consumer re-derives
                // it from the thread.
                crate::trace::fbw_diag::bump(if sym.execution_context.is_none() {
                    crate::trace::fbw_diag::BRIDGE_EC_MISSING
                } else {
                    crate::trace::fbw_diag::BRIDGE_EC_FROM_PORTAL_RED
                });
                // pyjitpl.py `rebuild_state_after_failure` parity: after
                // a guard failure the tracing-time `virtualizable_boxes` mirror
                // must be rebuilt from the resume data so subsequent vable
                // ops see OpRefs drawn from the bridge's inputarg stream, not
                // the parent loop's vable_array_base+i indices that
                // init_symbolic seeded before setup_bridge_sym ran.
                //
                // Layout mirrors virtualizable.py read_boxes():
                //   boxes[0..NUM_SCALARS-1] = scalar fields 1..NUM_SCALARS
                //     (vable_last_instr, vable_pycode, vable_valuestackdepth,
                //      vable_debugdata)
                //   boxes[NUM_SCALARS-1..NUM_SCALARS-1+array_len] = array items
                //     (bridge_locals followed by reserved stack slots)
                //   boxes[-1] = vable identity (sym.frame)
                // `PyFrame.locals_cells_stack_w` length =
                // `nlocals + ncells + max_stack`. Pad beyond the bridge's live
                // local prefix with a shared const-NULL OpRef so every
                // interpreter-visible slot has a tracing-time mirror (matches
                // the portal path above).
                // pyframe.py:107-110 + pyjitpl.py: the virtualizable shape  allow-line-citation
                // committed at portal-entry time (`nlocals + ncells +
                // max_stackdepth` array slots) does not change at guard-failure
                // resume; `rebuild_state_after_failure` writes the resume blob
                // into the same `virtualizable_boxes` layout the portal seeded.
                // pyre's root portal seeds via `initialize_virtualizable` with
                // exactly that full layout, so the bridge entry must match it
                // here. Earlier `unwrap_or(nlocals)` undersized the shadow when
                // `concrete_frame_array_len` returned None (e.g. when
                // `sym.concrete_vable_ptr` had not yet been bound at
                // setup_bridge_sym time), causing pushes past `nlocals`/the
                // local prefix to panic at `set_virtualizable_entry_at: index N
                // out of range for N slots`. A probe captured the
                // mismatch directly. With the current four-scalar layout a root whose
                // array has 18 slots needs `vable_boxes_len=23` (= 4 + 18 + 1);
                // falling back to a shorter live prefix would make a later push run
                // past that shadow. Fall back to the metadata-derived
                // size — `metadata.stack_base + metadata.max_stackdepth` is the
                // same `nlocals + ncells + max_stackdepth` the codewriter
                // committed to and `PyFrame::__init__` allocates.
                let bridge_array_len = concrete_frame_array_len(resume_decoded_vable_addr(boxes))
                    .or_else(|| {
                        METAINTERP_SD.with(|r| {
                            let sd = r.borrow();
                            sd.jitcodes.get(frame0.jitcode_index as usize).map(|jc| {
                                jc.payload.metadata.stack_base + jc.payload.metadata.max_stackdepth
                            })
                        })
                    })
                    .unwrap_or(nlocals);
                let scalar_oprefs = [
                    sym.vable_last_instr,
                    sym.vable_pycode,
                    sym.vable_valuestackdepth,
                    sym.vable_debugdata,
                ];
                // virtualizable.py load_list_of_boxes parity: the OpRef half of
                // virtualizable_boxes comes from the resume-data stream
                // (`bridge_decode_box`). The CONCRETE array shadow, however, is read
                // from the restored live virtualizable — NOT from the resume-decoded
                // `vable_array_values`. Those decoded values are off-heap copies of
                // young GC pointers captured at guard-fail time; a minor collection
                // during bridge setup (residual virtual materialization / op recording
                // allocates) moves the referenced objects but cannot forward the
                // off-heap decode Vec, leaving dangling pointers that crash the walk's
                // getarrayitem_vable. The dest is the consume identity
                // (`resume.py consume_vable_info` `next_ref()`,
                // `boxes.live_vable(0)`), pinned across that collection.
                // Read its slots directly, mirroring the root-trace seed
                // (`read_boxes` from the rooted portal frame). Falls back to the
                // decoded values only when no live pointer is bound (unit-test /
                // init-before-run). The seed helper pads short arrays with const-NULL
                // OpRef; match that here by padding concrete values with
                // Value::Ref(GcRef::NULL) to the same length.
                let live_array_values = live_frame_array_values(
                    resume_decoded_vable_addr(boxes),
                    bridge_array_len,
                    &vable_array_values,
                );
                // resume.py `rebuild_from_resumedata` fills MIFrame registers
                // with `consume_boxes` and the virtualizable with
                // `consume_virtualizable_boxes` (`virtualizable.py`
                // `load_list_of_boxes`).  Those streams stay apart: stack
                // values cross an instruction boundary only through
                // `locals_cells_stack_w` (`pyopcode.py` `pushvalue` /
                // `popvalue` / `peekvalue`). A register color (including a
                // dead Const left in a reused color) is not copied into the
                // vable section. An after-residual call result stays in its
                // register until the resumed jitcode's `setarrayitem_vable`
                // stores it.
                let mut bridge_array_values = live_array_values.clone();
                bridge_array_values.resize(
                    bridge_array_len,
                    majit_ir::Value::Ref(majit_ir::GcRef::NULL),
                );
                sym.concrete_locals = (0..nlocals)
                    .map(|i| {
                        bridge_array_values
                            .get(i)
                            .copied()
                            .map(concrete_value_from_ir_value)
                            .unwrap_or(ConcreteValue::Ref(pyre_object::PY_NULL))
                    })
                    .collect();
                sym.concrete_stack = (0..stack_only)
                    .map(|i| {
                        bridge_array_values
                            .get(nlocals + i)
                            .copied()
                            .map(concrete_value_from_ir_value)
                            .unwrap_or(ConcreteValue::Ref(pyre_object::PY_NULL))
                    })
                    .collect();
                let mut concrete_values =
                    Vec::with_capacity(vable_scalar_values.len() + bridge_array_len);
                concrete_values.extend_from_slice(&vable_scalar_values);
                concrete_values.extend_from_slice(&bridge_array_values);
                crate::state::seed_and_synchronize_bridge_vable(
                    ctx,
                    sym,
                    boxes,
                    &scalar_oprefs,
                    &vable_array_items,
                    bridge_array_len,
                    &concrete_values,
                );
                // `resume.py` `decode_box`: a slot below the restored depth
                // that decoded to NULL is `CONST_NULL` (GET_ITER's
                // index-or-NULL, PUSH_NULL, an unbound local). Those boxes
                // already answer `virtualizable_slot_stored_live_null`.
                // resume.py `rebuild_from_resumedata` parity: bridge
                // tracing resumes from the full restored frame state via the
                // vable scalar reads + consume_boxes — `valuestackdepth` is
                // recovered from the decoded virtualizable resume payload
                // (`bridge_valuestackdepth` derived from vable.valuestackdepth), not
                // hardcoded to `nlocals`. Keep the stack tail in the unified
                // register file and expose Ref-typed virtualizable slots to
                // subsequent LOAD_FAST / close_loop_args_at calls.
                sym.symbolic_stack_types = vec![Type::Ref; stack_only];
                sym.valuestackdepth = bridge_valuestackdepth;
                sym.bridge_local_oprefs.replace(bridge_locals);
                // #124: preserve the resolved kept operand-stack temps. `bridge_stack`
                // is the stack tail of the slot-indexed `semantic_mirror` (computed
                // above by inverting each live color to its slot), so it is correct
                // even when the stack slot's abstract color is not `nlocals + depth`.
                // init_symbolic runs AFTER setup_bridge_sym in pyre's bridge launcher
                // and would otherwise reset this tail to NONE; keeping it lets both the
                // rebuilt registers_r and the full-body-walk argbox seed recover the
                // kept conditional-expression / short-circuit value.
                sym.bridge_stack_oprefs.replace(bridge_stack);
                // resume.py rebuild_from_resumedata / blackhole.py setposition:
                // the encoded rd_numb top-frame jitcode pc is the walk entry
                // (`MIFrame.pc`), even when it is not a startpoint `-live-`.
                // A copied guard's storage is the donor's (`get_resumestorage`);
                // the walker re-records donor→sharer from that offset.
                if frame0.pc >= 0 {
                    sym.bridge_walk_entry_pc = Some(frame0.pc as usize);
                }
                sym.bridge_walk_entry_jitcode_index = frame0.jitcode_index;
                sym.bridge_local_types = Some(bridge_local_types);
                // consume_boxes (resume.py) fills `f.registers_r` by abstract
                // register color; keep that color-indexed decode so a cross-frame
                // bridge resume snapshot can read `registers_r[color]`
                // (`_get_list_of_active_boxes`). `sym.registers_r`
                // is about to be overwritten with the slot-indexed semantic mirror and
                // then rebuilt by init_symbolic, losing this color decode.
                sym.bridge_registers_r.replace(bridge_registers_r.clone());
            } else {
                // Empty framestack, nonempty vable payload.
                // `rebuild_state_after_failure` still does
                // `self.virtualizable_boxes = virtualizable_boxes` then
                // `self.synchronize_virtualizable()` whenever `vinfo is not
                // None` (`pyjitpl.py`), independent of framestack. Frame-0
                // register overlay needs `frames[0]`; seed from the consume
                // payload already decoded above.
                let bridge_array_len =
                    concrete_frame_array_len(resume_decoded_vable_addr(boxes)).unwrap_or(nlocals);
                let scalar_oprefs = [
                    sym.vable_last_instr,
                    sym.vable_pycode,
                    sym.vable_valuestackdepth,
                    sym.vable_debugdata,
                ];
                let live_array_values = live_frame_array_values(
                    resume_decoded_vable_addr(boxes),
                    bridge_array_len,
                    &vable_array_values,
                );
                let mut seed_values =
                    Vec::with_capacity(vable_scalar_values.len() + bridge_array_len);
                seed_values.extend_from_slice(&vable_scalar_values);
                seed_values.extend_from_slice(&live_array_values);
                seed_values.resize(
                    vable_scalar_values.len() + bridge_array_len,
                    majit_ir::Value::Ref(majit_ir::GcRef::NULL),
                );
                crate::state::seed_and_synchronize_bridge_vable(
                    ctx,
                    sym,
                    boxes,
                    &scalar_oprefs,
                    &vable_array_items,
                    bridge_array_len,
                    &seed_values,
                );
            }
        }
        // `consume_vref_and_vable_boxes` decoded the virtualref stream;
        // `start_bridge_tracing` already ran
        // `MetaInterp.rebuild_state_after_failure` reconnection
        // (`self.virtualref_boxes = virtualref_boxes` then
        // `vrefinfo.continue_tracing`) before this fill.
        assert_eq!(
            boxes.virtualref_boxes.len(),
            resume_data.virtualref_values.len(),
            "consume_vref_and_vable_boxes decoded the virtualref stream"
        );

        // `sync_virtualizable_after_guard_failure` runs before bridge setup,
        // but on the multi-frame inlined-callee path its resume-decoded array
        // image is then clobbered by the vsd-correction `clear_stack_above`
        // (`decode_and_restore_guard_failure` in pyre-jit's `eval.rs`), which
        // applies a callee-coordinate depth to the root frame before
        // `setup_bridge_sym` reads it. The per-item write in the vvals loop
        // above re-asserts that array image immediately after each decode.
        // Statics are written after `seed_virtualizable_boxes` via
        // `write_seeded_vable_statics` (`rebuild_state_after_failure`
        // trailing `synchronize_virtualizable`), including the empty-
        // framestack vable-only arm.

        // Multi-frame bridge. The body above reconstructed
        // the portal (`frames[0]`) into the caller-visible root `sym`. When
        // the guard fired inside inlined callees, `frames[1..]` (OUTERMOST-
        // FIRST) must also be reconstructed and pushed so the framestack
        // matches the inline depth (`rebuild_from_resumedata` resume.py-
        // 1056: every frame via `newframe`+`consume_boxes`, then tracing
        // continues at `framestack[-1]`). Decode each into a lightweight
        // recipe here (while `resume_data` / `virtuals_cache` are in scope);
        // `trace_bytecode` assembles+pushes them right before `interpret()`.
        // Any callee that cannot be faithfully rebuilt keeps an empty carrier
        // so `P2Drain::NoRecipes` aborts the bridge to the full blackhole chain.
        // The outermost (root) frame resumes at its OWN pc once the
        // reconstructed callees return — NOT at the innermost pc that
        // `decode_and_restore_guard_failure` returns as the trace start.
        // Thread `frames[0].pc` so `trace_bytecode` can root the outermost
        // frame at its own pc while the carrier callees resume at their
        // frames[i].pc. A negative (no-snapshot) root pc aborts the
        // multi-frame path.
        if resume_data.frames.len() > 1 {
            let root_jitcode_index = resume_data.frames[0].jitcode_index;
            let root_pc_valid = resume_data.frames[0].pc >= 0;
            let root_pc = if root_pc_valid {
                resume_data.frames[0].pc as usize
            } else {
                0
            };
            let mut recipes: Vec<ReconstructRecipe> =
                Vec::with_capacity(resume_data.frames.len() - 1);
            let mut ok = root_pc_valid;
            if root_pc_valid {
                let inline_frames = &resume_data.frames[1..];
                for (idx, frame) in inline_frames.iter().enumerate() {
                    let in_a_call = idx + 1 < inline_frames.len();
                    match reconstruct_inline_recipe(
                        ctx,
                        frame,
                        rd_virtuals,
                        resume_data,
                        fail_values,
                        fail_types,
                        backend,
                        virtuals_cache,
                        in_a_call,
                        &pending_ref_array_writes,
                    ) {
                        Some(recipe) => {
                            // Publish before the next recipe, or
                            // `record_rebuilt_callee_frames`, allocates.
                            publish_recipe_refs(ctx, &recipe);
                            recipes.push(recipe);
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if !ok {
                // A multi-frame resume whose callee chain cannot be
                // reconstructed must still be MARKED as multi-frame: without a
                // carrier the trace-start routing treats the resume as a
                // single-frame bridge and walks the ROOT frame's code at the
                // INNERMOST frame's pc, compiling a degenerate bridge that
                // finishes with a root resume slot as the call result
                // (dropping the whole in-flight callee continuation — wrong
                // values, or a SEGV when the slot is not an int box).  An
                // empty-recipe carrier routes the walk to its NoRecipes abort
                // instead, degrading to the blackhole re-interpret.
                recipes.clear();
            } else if ctx.bridge_source_is_exception_guard() {
                // `prepare_resume_from_failure` records the exception guard
                // after this returns. Those frame ops have to already be in
                // the trace (`pyjitpl.py` `rebuild_from_resumedata`, then
                // `prepare_resume_from_failure`). A non-exception bridge
                // records no guard there; the walk emits its frames.
                record_rebuilt_callee_frames(ctx, sym.execution_context, &mut recipes);
            }
            ctx.set_bridge_inline_carrier(BridgeInlineCarrier {
                root_pc,
                root_jitcode_index,
                recipes,
            });
        }
    }

    /// resume.py rebuild_from_resumedata parity.
    ///
    /// Decodes rd_numb via `majit_ir::resumedata::rebuild_from_numbering`.
    /// Frame box counts come from jitcode liveness (jitcode.position_info)
    /// at the frame's resume pc — the same data the encoder uses via
    /// `get_list_of_active_boxes`.
    fn rebuild_from_resumedata(
        _meta: &mut Self::Meta,
        fail_arg_types: &[Type],
        storage: Option<&std::sync::Arc<majit_metainterp::resume::ResumeStorage>>,
    ) -> Option<majit_metainterp::ResumeDataResult> {
        use majit_ir::resumedata::rebuild_from_numbering;

        // interp_jit.py PyPyJitDriver portal reds are `[frame, ec]`;
        // virtualizable boxes are appended later by
        // MetaInterp::initialize_virtualizable(), not carried as reds.
        _meta.trace_extra_reds = 1;
        let storage = storage?;
        let rd_numb = storage.rd_numb().expect("rd_numb");
        // resume.py `self.consts = storage.rd_consts` — borrow
        // the shared pool; `ResumeDataResult` carries the Arc handle
        // so downstream virtual materialization reads the same pool
        // the GC walker updates.
        let rd_consts = storage.rd_consts().unwrap_or(&[]);

        // resume.py parity: consume_boxes(f.get_current_position_info())
        // RPython uses jitcode liveness via get_current_position_info; majit
        // routes the same lookup through `frame_value_count_at`.
        let cb = crate::state::frame_value_count_at;
        let (num_failargs, vable_values, vref_values, frames) = rebuild_from_numbering(
            rd_numb,
            rd_consts,
            fail_arg_types,
            Some(&cb),
            storage.rd_virtuals().map_or(0, <[_]>::len),
        );

        // `resume.py` `rebuild_from_resumedata` still returns the box lists
        // when the frame-section loop does not run. `rebuild_state_after_failure`
        // then keeps tracing with that empty framestack.
        Some(majit_metainterp::ResumeDataResult {
            frames: ::std::rc::Rc::from(frames),
            virtualizable_boxes: ::std::rc::Rc::from(vable_values),
            virtualref_values: ::std::rc::Rc::from(vref_values),
            storage: Some(storage.clone()),
            // resume.py rebuild_from_resumedata num_failargs from rd_numb header. Used by
            // bridge virtual materialization (resume.py decode_box
            // negative-index normalization: `num + len(liveboxes)`).
            num_failargs,
            // compile.py ResumeGuardDescr.fail_arg_types — kept so
            // `materialize_bridge_virtual::decode_fieldnum` can mint typed
            // `OpRef::input_arg_typed(idx, fail_arg_types[idx])` per
            // resume.py:1247-1264 (`return self.liveboxes[num]` whose Box
            // carries history.py:220 `box.type`).
            fail_arg_types: ::std::rc::Rc::from(fail_arg_types),
        })
    }

    fn jitcode_at_resume_index(
        index: i32,
    ) -> Option<std::sync::Arc<majit_metainterp::jitcode::JitCode>> {
        if index < 0 {
            return None;
        }
        let index = index as usize;
        if let Some(portal) = crate::jitcode_runtime::portal_metainterp_jitcode()
            && portal.try_index() == Some(index)
        {
            return Some(portal);
        }
        if let Some(canonical) = crate::jitcode_runtime::get_jitcode_by_index(index) {
            return Some(std::sync::Arc::new(
                majit_metainterp::jitcode::JitCode::from_canonical((*canonical).clone()),
            ));
        }
        // `resume.py jitcodes[jitcode_pos]`: function-entry traces number
        // the per-CodeObject body (`run_perfn_walk`). Those live in
        // `METAINTERP_SD.jitcodes` above the build-time table, which is
        // also how `blackhole_from_resumedata` resolves the same index.
        pyjitcode_for_jitcode_index(index as i32).map(|pjc| std::sync::Arc::clone(&pjc.jitcode))
    }

    /// pyjitpl.py `handle_guard_failure` → `_prepare_resume_from_failure` →
    /// `interpret()` from the rebuilt resume framestack (`resume.py`
    /// `rebuild_from_resumedata`, one MIFrame per jitcode header). Generated
    /// `#[jit_interp]` states already forward this to
    /// `trace_jitcode_at_resume_framestack`; the portal frontend was still
    /// on the trait default (`None`).
    fn trace_from_guard_resume_position<R: majit_metainterp::JitCodeRuntime>(
        ctx: &mut TraceCtx,
        _sym: &mut Self::Sym,
        frames: &[majit_metainterp::GuardResumeFrame],
        outer_program_pc: usize,
        runtime: &R,
    ) -> Option<TraceAction> {
        struct PortalResumeSym {
            header_pc: usize,
            redboxes: Vec<(OpRef, Type)>,
        }
        impl majit_metainterp::JitCodeSym for PortalResumeSym {
            fn total_slots(&self) -> usize {
                0
            }
            fn loop_header_pc(&self) -> usize {
                self.header_pc
            }
            fn set_redboxes(&mut self, redboxes: &[(OpRef, Type)]) {
                // pyjitpl.py `opimpl_jit_merge_point` → `reached_loop_header(greenboxes, redboxes)`.
                self.redboxes = redboxes.to_vec();
            }
            fn loop_carried_boxes(
                &self,
                vable_boxes: &[(OpRef, Type)],
            ) -> Option<Vec<(OpRef, Type)>> {
                // pyjitpl.py `reached_loop_header`:
                //   live_arg_boxes = greenboxes + redboxes
                //   live_arg_boxes += self.virtualizable_boxes
                //   live_arg_boxes.pop()
                let mut boxes = self.redboxes.clone();
                let n = vable_boxes.len().saturating_sub(1);
                boxes.extend_from_slice(&vable_boxes[..n]);
                if boxes.is_empty() { None } else { Some(boxes) }
            }
        }
        let mut portal_sym = PortalResumeSym {
            header_pc: outer_program_pc,
            redboxes: Vec::new(),
        };
        Some(majit_metainterp::trace_jitcode_at_resume_framestack(
            ctx,
            &mut portal_sym,
            frames,
            outer_program_pc,
            runtime,
        ))
    }

    /// pyjitpl.py get_procedure_token: compute green key for a PC.
    fn green_key_for_pc(&self, pc: usize) -> Option<u64> {
        let frame_ptr = self.live_frame() as *const pyre_interpreter::pyframe::PyFrame;
        if frame_ptr.is_null() {
            return None;
        }
        let frame = unsafe { &*frame_ptr };
        Some(crate::driver::make_green_key(
            frame.pycode,
            pc,
            frame.get_is_being_profiled(),
        ))
    }

    fn code_ptr(&self) -> usize {
        let frame_ptr = self.live_frame() as *const pyre_interpreter::pyframe::PyFrame;
        if frame_ptr.is_null() {
            return 0;
        }
        unsafe { (*frame_ptr).pycode as usize }
    }

    fn update_meta_for_cut(meta: &mut Self::Meta, _header_pc: usize, original_box_types: &[Type]) {
        // Current pyre cut traces still recover only the expanded array-item
        // count from the merge-point box vector. Preserve the provisional live
        // depth and update just the heap-array capacity until the later
        // red-only/virtualizable-box migration lands.
        // `NUM_SCALAR_INPUTARGS` already counts `NUM_EXTRA_REDS` (frame +
        // extra_reds + vable scalars), so do NOT add `trace_extra_reds`.
        use crate::virtualizable_gen::NUM_SCALAR_INPUTARGS;
        let _ = meta.trace_extra_reds; // staging copy retained for activation gates only
        if original_box_types.len() >= NUM_SCALAR_INPUTARGS {
            let new_capacity = original_box_types
                .len()
                .saturating_sub(NUM_SCALAR_INPUTARGS);
            if meta.slot_types.len() > new_capacity {
                meta.slot_types.truncate(new_capacity);
            } else if meta.slot_types.len() < new_capacity {
                meta.slot_types.resize(new_capacity, Type::Ref);
            }
            meta.array_capacity = new_capacity;
        }
    }

    fn build_meta_from_merge_point(
        provisional: &PyreMeta,
        _header_pc: usize,
        original_boxes: &[majit_metainterp::GreenBox],
    ) -> PyreMeta {
        let original_box_count = original_boxes.len();
        // `NUM_SCALAR_INPUTARGS` already counts `NUM_EXTRA_REDS` (frame +
        // extra_reds + vable scalars), so do NOT add `trace_extra_reds`.
        use crate::virtualizable_gen::NUM_SCALAR_INPUTARGS;
        let _ = provisional.trace_extra_reds; // staging copy only
        // RPython parity: Python locals/stack are always Ref.
        let slot_types = if original_box_count >= NUM_SCALAR_INPUTARGS {
            vec![Type::Ref; original_box_count.saturating_sub(NUM_SCALAR_INPUTARGS)]
        } else {
            Vec::new()
        };
        let array_capacity = if original_box_count >= NUM_SCALAR_INPUTARGS {
            original_box_count.saturating_sub(NUM_SCALAR_INPUTARGS)
        } else {
            provisional.array_capacity
        };
        PyreMeta {
            num_locals: provisional.num_locals,
            ns_len: provisional.ns_len,
            namespace_dependent: provisional.namespace_dependent,
            valuestackdepth: provisional.valuestackdepth,
            array_capacity,
            trace_extra_reds: provisional.trace_extra_reds,
            has_virtualizable: provisional.has_virtualizable,
            slot_types,
        }
    }

    fn restore_banked(&mut self, _meta: &Self::Meta, _int_values: &[i64], ref_values: &[i64]) {
        // `resume.py decode_box` / `warmspot.py handle_jitexception`: CRN
        // restores reds from the typed register banks. Portal reds are
        // `frame` and `ec` (`interp_jit.py reds = ['frame', 'ec']`), both
        // GCREF. Blackhole already wrote the virtualizable through
        // `write_from_resume_data_partial`; int-bank words are not a second
        // vable layout and must not be stored into `locals_cells_stack_w`.
        // A ref-bank red is always the live frame (`rebuild_from_resumedata`);
        // there is no null-pointer skip in `handle_jitexception`.
        if let Some(&frame) = ref_values.first() {
            self.publish_frame(frame as usize);
        }
        if let Some(&ec) = ref_values.get(1) {
            self.execution_context = ec as usize;
        }
    }

    fn restore(&mut self, meta: &Self::Meta, values: &[i64]) {
        // Untyped fail_args are TAGBOX liveboxes (`resume.py decode_box`
        // `assert box.type == kind`). There is no untyped fail_args restore
        // in upstream: every guard failure resumes through typed `rd_numb`
        // decoding. Do not sniff `values[0] in 1..=10` as a frame-count
        // header or write those words into GCREF locals.
        self.restore_banked(meta, values, &[]);
    }

    fn restore_values(&mut self, meta: &Self::Meta, values: &[Value]) {
        let Some(_frame) = values.first() else {
            return;
        };
        if majit_metainterp::majit_log_enabled() {
            let arg0 = self.local_at(0).and_then(|value| {
                if value.is_null() || !unsafe { pyre_object::pyobject::is_int(value) } {
                    return None;
                }
                Some(unsafe { pyre_object::intobject::w_int_get_value(value) })
            });
            eprintln!(
                "[jit][restore_values] before arg0={:?} meta.vsd={} has_vable={} values={:?}",
                arg0, meta.valuestackdepth, meta.has_virtualizable, values
            );
        }
        self.restore_expanded_virtualizable_with_extra_reds(meta, values, meta.trace_extra_reds);
        if majit_metainterp::majit_log_enabled() {
            let arg0 = self.local_at(0).and_then(|value| {
                if value.is_null() || !unsafe { pyre_object::pyobject::is_int(value) } {
                    return None;
                }
                Some(unsafe { pyre_object::intobject::w_int_get_value(value) })
            });
            eprintln!(
                "[jit][restore_values] after arg0={:?} ni={} vsd={}",
                arg0,
                self.next_instr(),
                self.valuestackdepth()
            );
        }
    }

    fn restore_guard_failure_values(
        &mut self,
        meta: &Self::Meta,
        values: &[Value],
        _exception: &majit_metainterp::blackhole::ExceptionState,
    ) -> bool {
        if !meta.has_virtualizable {
            self.restore_values(meta, values);
            return true;
        }

        let Some(frame) = values.first() else {
            return false;
        };
        self.publish_frame(value_to_usize(frame));
        if values.len() == 1 {
            return self.validate_frame();
        }

        // The rd_numb deopt path restores the whole virtualizable
        // positionally before this runs (`resume.rs consume_vable_info` →
        // `write_from_resume_data_partial`, resume.py).  The
        // per-frame liveness section fills the blackhole REGISTERS and never
        // touches the vable (blackhole.py:1376+), so the positional restore
        // is authoritative for the frame.  Callers trim slots above the
        // *aligned* vsd (`decode_and_restore_guard_failure` after
        // `correct_resume_vsd`; `restore_reconstructed_frame_values` at
        // the restored depth). Trimming here at the snapshot vsd would
        // NULL live locals a later raise is about to reveal.
        self.validate_frame()
    }

    /// resume.py consume_boxes(info, boxes_i, boxes_r, boxes_f) parity:
    /// Return the type of each slot in the resumed frame section.
    /// In pyre, all frame slots are PyObjectRef (GCREF), so every slot
    /// is Ref. RPython uses typed registers (boxes_i/r/f) but pyre's
    /// virtualizable array is uniformly Ref.
    fn reconstructed_frame_value_types(
        &self,
        meta: &Self::Meta,
        _frame_index: usize,
        _total_frames: usize,
        _frame_pc: u64,
    ) -> Option<Vec<Type>> {
        // resume.py: consume_boxes fills boxes_i/boxes_r/boxes_f.
        // pyre frame slots (locals_cells_stack_w) are all GCREF (Ref).
        let nlocals = meta.num_locals;
        let stack_only = self.valuestackdepth().saturating_sub(nlocals);
        // Header [frame_ptr=Ref, ni=Int, code=Ref, vsd=Int, ns=Ref] + all locals/stack as Ref.
        Some(crate::virtualizable_gen::virt_live_value_types(
            nlocals + stack_only,
        ))
    }

    /// resume.py:1049 parity: restore frame register state from decoded values.
    /// resume.py consume_boxes → _prepare_next_section → enumerate_vars:
    /// each callback_r writes a ref value to the register at the given index.
    /// In pyre, this writes values to the PyFrame's locals/stack via the
    /// virtualizable mechanism (restore_virtualizable_state handles the
    /// full [frame, ni, code, vsd, ns, locals..., stack...] layout).
    fn restore_reconstructed_frame_values(
        &mut self,
        meta: &Self::Meta,
        _frame_index: usize,
        _total_frames: usize,
        _frame_pc: u64,
        values: &[Value],
        exception: &majit_metainterp::blackhole::ExceptionState,
    ) -> bool {
        // resume.py consume_boxes parity: write values to the frame.
        if !self.restore_guard_failure_values(meta, values, exception) {
            return false;
        }
        let vsd = self.valuestackdepth();
        self.clear_stack_above(vsd);
        true
    }

    /// blackhole.py:1800 parity: multi-frame support.
    fn supports_multi_frame_restore(&self) -> bool {
        true
    }

    /// blackhole.py bhimpl_getarrayitem_gc_r parity: push outer frame for chain.
    /// Multi-frame recovery handled by blackhole chain in call_jit.rs
    /// which receives all frame sections in the typed vector.
    fn push_caller_frame(
        &mut self,
        _meta: &Self::Meta,
        _frame_index: usize,
        _total_frames: usize,
        _values: &[Value],
        _pc: u64,
        _jitcode_index: i32,
    ) -> bool {
        true
    }

    /// blackhole.py:1760 parity: frame transition via chain.
    fn pop_to_caller_frame(&mut self, _meta: &Self::Meta) -> bool {
        false // Blackhole chain handles this directly.
    }

    fn virtualizable_heap_ptr(
        &mut self,
        _meta: &Self::Meta,
        _virtualizable: &str,
        _info: &VirtualizableInfo,
    ) -> Option<*mut u8> {
        crate::virtualizable_gen::virt_heap_ptr(self, _virtualizable)
    }

    fn push_red_gcref_roots(&mut self) {
        // `interp_jit.py` reds `frame`, `ec`: both are GCREFs upstream.
        unsafe {
            majit_gc::shadow_stack::push_resume_ref_root(
                &mut *(&mut self.frame as *mut usize).cast::<majit_ir::GcRef>(),
            );
            majit_gc::shadow_stack::push_resume_ref_root(
                &mut *(&mut self.execution_context as *mut usize).cast::<majit_ir::GcRef>(),
            );
        }
    }

    fn virtualizable_array_lengths(
        &self,
        _meta: &Self::Meta,
        _virtualizable: &str,
        info: &VirtualizableInfo,
    ) -> Option<Vec<usize>> {
        if info.array_fields.is_empty() {
            return Some(Vec::new());
        }
        // virtualizable.py read_boxes parity: full array length read from the
        // live heap object (`lst = getattr(virtualizable, fieldname);
        // append(len(lst))`). Upstream has no fallback — if the heap
        // isn't readable here, return `None` so the caller skips.
        if info.can_read_all_array_lengths_from_heap() {
            if let Some(frame_ptr) = self.frame_ptr() {
                let lens = unsafe { info.read_array_lengths_from_heap(frame_ptr) };
                return Some(lens);
            }
        }
        None
    }

    fn sync_virtualizable_before_jit_without_meta(
        &mut self,
        _virtualizable: &str,
        info: &VirtualizableInfo,
    ) -> Option<bool> {
        let Some(frame_ptr) = self.frame_ptr() else {
            return Some(false);
        };
        // `virtualizable.py` `clear_vable_token` (`warmstate.py execute_assembler`):
        // a zero token is a single load/branch; a live token forces the
        // virtualizable before clearing so compiled entry never reads stale
        // heap fields.
        let live_ptr =
            unsafe { majit_metainterp::virtualizable::bh_clear_vable_token(info, frame_ptr) }
                as usize;
        if live_ptr != self.frame {
            self.frame = live_ptr;
            if let Some(root) = self.frame_root.inner.as_ref() {
                root.set(majit_ir::GcRef(live_ptr));
            }
        }
        Some(true)
    }

    fn sync_virtualizable_before_jit(
        &mut self,
        _meta: &Self::Meta,
        _virtualizable: &str,
        info: &VirtualizableInfo,
    ) -> bool {
        self.sync_virtualizable_before_jit_without_meta(_virtualizable, info)
            .unwrap_or(false)
    }

    fn sync_virtualizable_after_jit(
        &mut self,
        _meta: &Self::Meta,
        _virtualizable: &str,
        info: &VirtualizableInfo,
    ) {
        let Some(frame_ptr) = self.frame_ptr() else {
            return;
        };
        // Heap is source of truth — nothing to sync. Just reset token.
        unsafe {
            info.reset_vable_token(frame_ptr);
        }
    }

    fn import_virtualizable_boxes(
        &mut self,
        _meta: &Self::Meta,
        _virtualizable: &str,
        _info: &VirtualizableInfo,
        boxes: &[i64],
        array_lengths: &[usize],
    ) -> bool {
        self.import_virtualizable_state(boxes, array_lengths)
    }

    fn export_virtualizable_boxes(
        &self,
        _meta: &Self::Meta,
        _virtualizable: &str,
        _info: &VirtualizableInfo,
    ) -> Option<(Vec<i64>, Vec<usize>)> {
        Some(self.export_virtualizable_state())
    }

    fn collect_jump_args(sym: &Self::Sym) -> Vec<OpRef> {
        Self::pypyjit_collect_jump_args(sym)
    }

    fn collect_jump_args_with_boxes(sym: &Self::Sym, boxes: &[(OpRef, Type)]) -> Vec<OpRef> {
        // pyjitpl.py reached_loop_header:
        //
        //   live_arg_boxes = greenboxes + redboxes
        //   live_arg_boxes += self.virtualizable_boxes
        //   live_arg_boxes.pop()
        //
        // Not reached in production, and the reason matters to anyone
        // reading this as PyFrame's close: this hook is called from the
        // metainterp's `TraceAction::CloseLoop` arm, and nothing under
        // `pyre/` ever produces that action — the portal closes through
        // `CloseLoopWithArgs`, whose args the tracer builds itself in
        // `jitcode_dispatch::append_virtualizable_boxes`. That function
        // splices the same shadow by the same formula, so the two agree;
        // this one exists so the metainterp arm is also correct for PyFrame
        // rather than falling back to the register mirror.
        //
        // PyFrame's reds are [frame, ec].  The TraceCtx shadow is the
        // authoritative `virtualizable_boxes` list in upstream order
        // [static fields..., locals_cells_stack_w..., frame], with the
        // standard-virtualizable identity last.  Portal local/stack writes
        // update that shadow directly; `sym.registers_r` is only pyre's
        // semantic/color-bank adaptation and may still contain the loop-entry
        // boxes.  Splice the live shadow exactly as RPython does instead of
        // delegating to the no-context register-mirror fallback.
        let mut args = Vec::with_capacity(2 + boxes.len().saturating_sub(1));
        args.push(sym.frame);
        args.push(sym.execution_context);
        args.extend(
            boxes
                .iter()
                .take(boxes.len().saturating_sub(1))
                .map(|&(opref, _)| opref),
        );
        args
    }

    fn collect_typed_jump_args(sym: &Self::Sym) -> Vec<(OpRef, Type)> {
        Self::pypyjit_collect_typed_jump_args(sym)
    }

    fn validate_close(sym: &Self::Sym, meta: &Self::Meta) -> bool {
        let _ = (sym, meta);
        true
    }

    fn validate_close_with_jump_args(
        _sym: &Self::Sym,
        meta: &Self::Meta,
        jump_args: &[OpRef],
    ) -> bool {
        let _ = meta;
        // pyre does not close loops by re-reading symbolic stack state from
        // the trace header.  Instead it materializes explicit jump args from
        // the concrete frame-backed virtualizable state at the merge point:
        //   [frame, next_instr, valuestackdepth, locals..., stack...]
        //
        // Retraces/bridges may start from a transient stackful state
        // (e.g. direct-call trace-through in progress) and still legally
        // jump back to a target loop whose merge-point stack is smaller.
        // RPython closes those traces against the target token contract, not
        // the retrace entry state's stack depth.  So for pyre's explicit
        // jump-arg model, the trace-start `meta.valuestackdepth` is not a
        // sound validator here.
        jump_args.len() >= crate::virtualizable_gen::NUM_SCALAR_INPUTARGS
    }
}

fn value_to_usize(value: &Value) -> usize {
    match value {
        Value::Ref(gc_ref) => gc_ref.0,
        Value::Int(n) => *n as usize,
        _ => 0,
    }
}

/// Process-wide callback table for trace tests that reach `driver_pair`.
///
/// `callbacks::init` accepts one table pointer for the process. Every test
/// that needs a driver goes through this function so a second leaked table
/// cannot trip that assert.
#[cfg(test)]
pub(crate) fn ensure_trace_test_driver() -> &'static crate::driver::JitDriverPair {
    static INIT: std::sync::Once = std::sync::Once::new();
    thread_local! {
        static TEST_JIT_DRIVER: crate::driver::JitDriverPair = {
            let info = crate::frame_layout::build_pyframe_virtualizable_info();
            let mut driver = majit_metainterp::JitDriver::new(1);
            driver.set_virtualizable_info(info.clone());
            (driver, info)
        };
    }
    INIT.call_once(|| {
        let cb = Box::leak(Box::new(crate::callbacks::CallJitCallbacks {
            callee_frame_helper: |_| None,
            recursive_force_cache_safe: |_| false,
            jit_drop_callee_frame: std::ptr::null(),
            jit_force_callee_frame: std::ptr::null(),
            jit_force_recursive_call_1: std::ptr::null(),
            jit_force_recursive_call_argraw_boxed_1: std::ptr::null(),
            jit_force_self_recursive_call_argraw_boxed_1: std::ptr::null(),
            jit_create_callee_frame_1: std::ptr::null(),
            jit_create_callee_frame_1_raw_int: std::ptr::null(),
            jit_create_self_recursive_callee_frame_1: std::ptr::null(),
            jit_create_self_recursive_callee_frame_1_raw_int: std::ptr::null(),
            driver_pair: || TEST_JIT_DRIVER.with(|pair| std::ptr::from_ref(pair).cast()),
            ensure_majit_jitcode: |_, _| false,
            drain_backend_jit_exc: || {},
            walk_writer_jitcode_code_roots: |_| {},
        }));
        crate::callbacks::init(cb);
    });
    // SAFETY: the thread's driver lives until the thread exits, and libtest
    // runs each test on its own thread.
    TEST_JIT_DRIVER.with(|pair| unsafe { &*std::ptr::from_ref(pair) })
}

#[cfg(test)]
mod tests {
    //! Most tests in this module are original Rust regressions.
    //!
    //! PyPy/Pyre upstream tests usually assert behavior at the meta-interpreter
    //! level, not at the typed-raw tracer seam exercised here. These tests keep
    //! local descriptor choices, virtualizable restoration, and raw-int/raw-f64
    //! fast paths from drifting silently. Where a test is tied directly to an
    //! upstream parity point, that reference is called out inline.

    use super::*;
    use majit_metainterp::JitState;
    use pyre_interpreter::bytecode::{CodeObject, ConstantData, Instruction};
    use pyre_interpreter::pyopcode::decode_instruction_at;
    use pyre_interpreter::{Mode, compile_exec, compile_source};
    use pyre_object::pyobject::{INT_TYPE, PyType};

    /// Process-global `HOST_HOOKS` is one slot; save and restore it so this
    /// test cannot overwrite a sibling.
    static QMUT_HOOK_TEST_LOCK: parking_lot::Mutex<()> = parking_lot::const_mutex(());

    #[test]
    fn frame_debugdata_observation_requires_nullity_knowledge() {
        let _test_gil = crate::TestGilGuard::acquire();
        // pyjitpl.py MIFrame._establish_nullity guards box.nonnull() before
        // PyFrame.get_w_globals can select either namespace.
        for pointer in [0, pyre_object::w_none() as usize] {
            let mut ctx = TraceCtx::for_test_types(&[Type::Ref]);
            let debugdata = OpRef::input_arg_ref(0);
            ctx.set_opref_concrete(debugdata, Value::Ref(majit_ir::GcRef(pointer)));
            assert!(!frame_debugdata_box_is_known_null(&ctx, debugdata));
            assert!(!frame_debugdata_box_is_known_non_null(&ctx, debugdata));

            ctx.heap_cache_mut().nullity_now_known(debugdata);
            assert_eq!(
                frame_debugdata_box_is_known_null(&ctx, debugdata),
                pointer == 0
            );
            assert_eq!(
                frame_debugdata_box_is_known_non_null(&ctx, debugdata),
                pointer != 0
            );
        }
    }

    struct QmutHookGuard {
        saved: majit_metainterp::HostHooks,
        _lock: parking_lot::MutexGuard<'static, ()>,
    }

    impl QmutHookGuard {
        fn install() -> Self {
            Self::install_with(test_get_current_qmut_instance)
        }

        fn install_with(hook: fn(i64) -> std::sync::Arc<dyn majit_ir::QuasiImmutHandle>) -> Self {
            let lock = QMUT_HOOK_TEST_LOCK.lock();
            let saved = majit_metainterp::host_hooks();
            majit_metainterp::publish_host_hooks(majit_metainterp::HostHooks {
                get_current_qmut_instance: Some(hook),
                ..saved
            });
            Self { saved, _lock: lock }
        }
    }

    impl Drop for QmutHookGuard {
        fn drop(&mut self) {
            majit_metainterp::publish_host_hooks(self.saved);
        }
    }

    /// Same body as `pyre_jit::call_jit::get_current_qmut_instance`, wrapping
    /// the inner `QuasiImmut` so `instance_identity` is `Arc::as_ptr`.
    fn test_get_current_qmut_instance(
        field_addr: i64,
    ) -> std::sync::Arc<dyn majit_ir::QuasiImmutHandle> {
        assert_ne!(field_addr, 0);
        let field = unsafe {
            pyre_object::quasiimmut::QuasiImmutField::from_mutate_word(
                field_addr
                    as *const std::sync::atomic::AtomicPtr<pyre_object::quasiimmut::QuasiImmut>,
            )
        };
        std::sync::Arc::new(RecordedQuasiImmut(field.get_current_qmut_instance()))
    }

    /// Panics if the generic mutate-descr path calls
    /// `quasiimmut.py get_current_qmut_instance` for a `GcRef::NO_CONCRETE`
    /// receiver.
    fn test_get_current_qmut_instance_forbids_no_concrete(
        field_addr: i64,
    ) -> std::sync::Arc<dyn majit_ir::QuasiImmutHandle> {
        panic!(
            "get_current_qmut_instance must not run on a NO_CONCRETE receiver \
             (field_addr={field_addr:#x})"
        );
    }

    fn assert_recorded_quasiimmut_field_has_no_qmut_descr(ctx: TraceCtx) {
        let recorder = ctx.into_recorder();
        let qmut_ops: Vec<_> = recorder
            .ops()
            .iter()
            .filter(|op| op.opcode == OpCode::QuasiimmutField)
            .collect();
        assert_eq!(
            qmut_ops.len(),
            1,
            "record_quasiimmut_field records one QuasiimmutField"
        );
        assert!(
            qmut_ops[0]
                .getdescr()
                .as_ref()
                .and_then(|d| d.as_quasi_immut_descr())
                .is_none(),
            "NO_CONCRETE receiver must not mint a QuasiImmutDescr"
        );
    }

    #[test]
    fn function_code_quasiimmut_instance_identity_via_mutate_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let _hook_guard = QmutHookGuard::install();

        let raw_code = 0xDEAD_BEEF as *const ();
        let w_code = pyre_interpreter::w_code_new(raw_code).unwrap();
        let w_globals = pyre_object::w_module_dict_new();
        let func =
            pyre_interpreter::function_new(w_code as *const (), "myfunc".to_string(), w_globals);

        let mut ctx = TraceCtx::for_test_types(&[Type::Ref]);
        let obj = ctx.const_ref(func as i64);
        let field = crate::descr::function_code_descr();
        let mutate = crate::descr::function_mutate_descr_for_field(&field)
            .expect("Function.code has mutate_code");
        let mutate_fd = mutate
            .as_field_descr()
            .expect("mutate_code is a field descr");
        assert!(
            mutate_fd.get_parent_descr().is_some(),
            "Function.mutate_code must carry a parent slot"
        );

        let generic = quasi_immut_descr_from_mutate(&mut ctx, obj, &field, mutate_fd)
            .expect("generic route resolves Function.mutate_code");
        let generic_id = generic
            .as_quasi_immut_descr()
            .expect("generic QuasiImmutDescr")
            .qmut()
            .instance_identity();
        assert_ne!(generic_id, 0);
    }

    #[test]
    fn record_quasiimmut_field_declines_no_concrete_receiver_on_mutate_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let _hook_guard =
            QmutHookGuard::install_with(test_get_current_qmut_instance_forbids_no_concrete);

        let field = crate::descr::function_code_descr();
        let mutate = crate::descr::function_mutate_descr_for_field(&field)
            .expect("Function.code has mutate_code");
        let mutate_fd = mutate
            .as_field_descr()
            .expect("mutate_code is a field descr");
        assert!(
            mutate_fd.get_parent_descr().is_some(),
            "Function.mutate_code must carry a parent slot"
        );

        let mut ctx = TraceCtx::for_test_types(&[Type::Ref]);
        let obj = OpRef::input_arg_ref(0);
        ctx.set_opref_concrete(obj, Value::Ref(majit_ir::GcRef::NO_CONCRETE));
        assert!(
            quasi_immut_descr_from_mutate(&mut ctx, obj, &field, mutate_fd).is_none(),
            "generic mutate descr must decline a NO_CONCRETE receiver"
        );
        record_quasiimmut_field(&mut ctx, obj, field.clone(), Some(&mutate));
        assert_recorded_quasiimmut_field_has_no_qmut_descr(ctx);
    }

    #[test]
    fn pycode_mutate_w_globals_descr_resolves_to_embedded_quasi_immut_field() {
        let _test_gil = crate::TestGilGuard::acquire();
        let offset = std::mem::offset_of!(pyre_interpreter::pycode::PyCode, mutate_w_globals);
        let field = crate::descr::pycode_w_globals_descr();
        let mutate = crate::descr::mutate_descr_for_quasi_field(&field)
            .expect("PyCode.w_globals has mutate_w_globals");
        assert!(std::sync::Arc::ptr_eq(
            &mutate,
            &crate::descr::pycode_mutate_w_globals_descr()
        ));
        let fd = mutate
            .as_field_descr()
            .expect("PyCode.mutate_w_globals is a field descr");
        assert_eq!(fd.offset(), offset);
        assert_eq!(fd.field_key(), "mutate_w_globals");
        assert!(
            fd.get_parent_descr().is_some(),
            "PyCode.mutate_w_globals must carry a parent slot"
        );
    }

    #[test]
    fn pycode_w_globals_quasiimmut_from_mutate_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let _hook_guard = QmutHookGuard::install();

        let raw_code = 0xDEAD_BEEF as *const ();
        let w_code = pyre_interpreter::w_code_new(raw_code).unwrap();

        let mut ctx = TraceCtx::for_test_types(&[Type::Ref]);
        let obj = ctx.const_ref(w_code as i64);
        let field = crate::descr::pycode_w_globals_descr();
        let mutate = crate::descr::mutate_descr_for_quasi_field(&field)
            .expect("PyCode.w_globals has mutate_w_globals");
        let mutate_fd = mutate
            .as_field_descr()
            .expect("mutate_w_globals is a field descr");
        assert!(
            mutate_fd.get_parent_descr().is_some(),
            "PyCode.mutate_w_globals must carry a parent slot"
        );

        let generic = quasi_immut_descr_from_mutate(&mut ctx, obj, &field, mutate_fd)
            .expect("generic route resolves PyCode.mutate_w_globals");
        let qd = generic
            .as_quasi_immut_descr()
            .expect("generic QuasiImmutDescr");
        assert!(std::sync::Arc::ptr_eq(qd.fielddescr(), &field));
        assert_ne!(qd.qmut().instance_identity(), 0);
    }

    #[test]
    fn reconstructed_ref_slot_does_not_invent_color_in_mapped_frame() {
        let _test_gil = crate::TestGilGuard::acquire();
        let pcdep = [(1, 4, 0), (1, 5, 2), (1, 6, 3)];

        assert_eq!(reconstructed_ref_slot_color(&pcdep, 0), Some(4));
        assert_eq!(reconstructed_ref_slot_color(&pcdep, 1), None);
        assert_eq!(reconstructed_ref_slot_color(&[], 1), Some(1));
    }

    #[test]
    fn materialized_inline_frame_slots_are_symbolic_heap_reads() {
        let _test_gil = crate::TestGilGuard::acquire();
        // libtest runs each test on a fresh thread; object-key callbacks
        // live in the `dict_callbacks` registry
        // and `space.builtin` is built once per process.
        pyre_interpreter::test_hooks::install_hash_hook();
        let code = compile_function_body("def f(a, b, c):\n    return a if b is None else c\n");
        let mut frame = pyre_interpreter::pyframe::PyFrame::new(code).expect("frame allocation");
        let values = [w_int_new(11), pyre_object::w_none(), w_int_new(33)];
        for (index, value) in values.iter().copied().enumerate() {
            locals_w_mut!(frame)[index] = value;
        }
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut pyre_interpreter::pyframe::PyFrame as usize;

        let mut ctx = TraceCtx::for_test_types(&[Type::Ref]);
        let frame_box = OpRef::input_arg_ref(0);
        ctx.try_set_opref_concrete(frame_box, Value::Ref(majit_ir::GcRef(frame_ptr)));

        let (registers_r, concrete_r) = reconstruct_materialized_frame_slots(
            &mut ctx,
            frame_box,
            majit_ir::GcRef(frame_ptr),
            values.len(),
            Some(1),
            &[],
            &[],
        )
        .expect("forced frame slots should be reconstructable");

        assert!(!registers_r[0].is_none());
        assert!(registers_r[1].is_none());
        assert!(!registers_r[2].is_none());
        assert!(
            !matches!(registers_r[0], OpRef::ConstPtr(_))
                && !matches!(registers_r[2], OpRef::ConstPtr(_)),
            "bridge slots must reload from the current frame, not bake constants"
        );
        assert_eq!(
            concrete_r[0],
            Value::Ref(majit_ir::GcRef(values[0] as usize))
        );
        assert_eq!(concrete_r[1], Value::Void);
        assert_eq!(
            concrete_r[2],
            Value::Ref(majit_ir::GcRef(values[2] as usize))
        );

        let tree_loop = ctx.into_tree_loop();
        assert_eq!(
            tree_loop
                .ops
                .iter()
                .filter(|op| op.opcode == OpCode::GetarrayitemGcR)
                .count(),
            2
        );
    }

    #[test]
    fn materialized_inline_frame_consumes_pending_ref_array_write() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let code = compile_function_body("def f(a, b):\n    return a\n");
        let mut frame = pyre_interpreter::pyframe::PyFrame::new(code).expect("frame allocation");
        let values = [w_int_new(11), w_int_new(22)];
        for (index, value) in values.iter().copied().enumerate() {
            locals_w_mut!(frame)[index] = value;
        }
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut pyre_interpreter::pyframe::PyFrame as usize;
        let array_ptr = frame.locals_cells_stack_w as usize;

        let mut ctx = TraceCtx::for_test_types(&[Type::Ref, Type::Ref, Type::Ref]);
        let frame_box = OpRef::input_arg_ref(0);
        let target = OpRef::input_arg_ref(1);
        let value = OpRef::input_arg_ref(2);
        ctx.try_set_opref_concrete(frame_box, Value::Ref(majit_ir::GcRef(frame_ptr)));
        ctx.try_set_opref_concrete(target, Value::Ref(majit_ir::GcRef(array_ptr)));
        ctx.try_set_opref_concrete(value, Value::Ref(majit_ir::GcRef(values[1] as usize)));

        let writes = [PendingRefArrayWrite {
            target,
            item_index: 1,
            value,
        }];
        let (registers_r, concrete_r) = reconstruct_materialized_frame_slots(
            &mut ctx,
            frame_box,
            majit_ir::GcRef(frame_ptr),
            values.len(),
            None,
            &[],
            &writes,
        )
        .expect("forced frame slots should consume the pending write stream");

        assert_eq!(registers_r[1], value);
        assert_eq!(
            concrete_r[1],
            Value::Ref(majit_ir::GcRef(values[1] as usize))
        );
    }

    #[test]
    fn materialized_inline_frame_slots_skip_stream_covered_slots() {
        let _test_gil = crate::TestGilGuard::acquire();
        // A slot the resume stream names is authoritative over the frame image
        // (resume.py consume_boxes), so the image must not be read
        // for it: the caller's `overlay_stream_ref_slots` owns that slot and
        // would otherwise be overwriting a stale array entry.
        pyre_interpreter::test_hooks::install_hash_hook();
        let code = compile_function_body("def f(a, b, c):\n    return a if b is None else c\n");
        let mut frame = pyre_interpreter::pyframe::PyFrame::new(code).expect("frame allocation");
        let values = [w_int_new(11), w_int_new(22), w_int_new(33)];
        for (index, value) in values.iter().copied().enumerate() {
            locals_w_mut!(frame)[index] = value;
        }
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut pyre_interpreter::pyframe::PyFrame as usize;

        let mut ctx = TraceCtx::for_test_types(&[Type::Ref]);
        let frame_box = OpRef::input_arg_ref(0);
        ctx.try_set_opref_concrete(frame_box, Value::Ref(majit_ir::GcRef(frame_ptr)));

        let (registers_r, concrete_r) = reconstruct_materialized_frame_slots(
            &mut ctx,
            frame_box,
            majit_ir::GcRef(frame_ptr),
            values.len(),
            None,
            &[false, true, false],
            &[],
        )
        .expect("forced frame slots should be reconstructable");

        assert!(registers_r[1].is_none(), "stream-covered slot stays unread");
        assert_eq!(concrete_r[1], Value::Void);
        assert!(!registers_r[0].is_none());
        assert!(!registers_r[2].is_none());
        assert_eq!(
            concrete_r[0],
            Value::Ref(majit_ir::GcRef(values[0] as usize))
        );
        assert_eq!(
            concrete_r[2],
            Value::Ref(majit_ir::GcRef(values[2] as usize))
        );

        let tree_loop = ctx.into_tree_loop();
        assert_eq!(
            tree_loop
                .ops
                .iter()
                .filter(|op| op.opcode == OpCode::GetarrayitemGcR)
                .count(),
            2
        );
    }

    #[test]
    fn concrete_value_preserves_int_subclass_identity() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::typedef::init_typeobjects();
        let obj = pyre_object::intobject::w_int_subclass_new(7);

        assert_eq!(ConcreteValue::from_pyobj(obj), ConcreteValue::Ref(obj));
    }

    #[test]
    fn concrete_value_still_unboxes_exact_int_and_bool() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::typedef::init_typeobjects();
        let int_obj = pyre_object::w_int_new(11);
        let true_obj = pyre_object::w_bool_from(true);
        let float_obj = pyre_object::w_float_new(3.25);

        assert_eq!(ConcreteValue::from_pyobj(int_obj), ConcreteValue::Int(11));
        assert_eq!(
            ConcreteValue::from_pyobj(true_obj),
            ConcreteValue::Bool(true)
        );
        assert_eq!(
            ConcreteValue::from_pyobj(float_obj),
            ConcreteValue::Float(3.25)
        );
    }

    #[test]
    fn concrete_value_preserves_float_subclass_identity() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::typedef::init_typeobjects();
        // `float_descr_new_from` allocates with `w_float_subclass_new`
        // (`FLOAT_USER_TYPE`). Exactness is the typeptr
        // (`is_trace_plain_float` / `typedef.py _getusercls`).
        let obj = pyre_object::floatobject::w_float_subclass_new(2.5);

        assert_eq!(ConcreteValue::from_pyobj(obj), ConcreteValue::Ref(obj));
    }

    /// Minimal Backend for `field_sanity_load` / `arraylen_sanity_load`:
    /// the default `bh_getfield_gc_*` trait methods read raw memory, and
    /// `bh_arraylen_gc` mirrors the production overrides (the trait
    /// default is a stub returning 0).  Compilation/execution entry
    /// points are unreachable in these tests.
    struct FieldLoadTestCpu;
    impl majit_backend::Backend for FieldLoadTestCpu {
        fn compile_loop(
            &self,
            _inputargs: &[majit_ir::InputArgRc],
            _ops: &[majit_ir::OpRc],
            _token: &majit_backend::JitCellToken,
        ) -> Result<majit_backend::AsmInfo, majit_backend::BackendError> {
            unimplemented!("FieldLoadTestCpu::compile_loop")
        }
        fn compile_bridge(
            &self,
            _fail_descr: &dyn majit_ir::FailDescr,
            _inputargs: &[majit_ir::InputArgRc],
            _ops: &[majit_ir::OpRc],
            _original_token: &majit_backend::JitCellToken,
        ) -> Result<majit_backend::AsmInfo, majit_backend::BackendError> {
            unimplemented!("FieldLoadTestCpu::compile_bridge")
        }
        fn execute_token(
            &self,
            _token: &majit_backend::JitCellToken,
            _args: &[majit_ir::Value],
        ) -> majit_backend::DeadFrame {
            unimplemented!("FieldLoadTestCpu::execute_token")
        }
        fn get_latest_descr<'a>(
            &self,
            _frame: &'a majit_backend::DeadFrame,
        ) -> &'a dyn majit_ir::FailDescr {
            unimplemented!("FieldLoadTestCpu::get_latest_descr")
        }
        fn get_latest_descr_arc(
            &self,
            _frame: &majit_backend::DeadFrame,
        ) -> std::sync::Arc<dyn majit_ir::descr::Descr> {
            unimplemented!("FieldLoadTestCpu::get_latest_descr_arc")
        }
        fn get_int_value(&self, _frame: &majit_backend::DeadFrame, _index: usize) -> i64 {
            unimplemented!("FieldLoadTestCpu::get_int_value")
        }
        fn get_value_direct(&self, frame: &majit_backend::DeadFrame, slot: usize) -> i64 {
            // FieldLoadTestCpu's slot space is the dense fail-value vector.
            self.get_int_value(frame, slot)
        }
        fn get_float_value(&self, _frame: &majit_backend::DeadFrame, _index: usize) -> f64 {
            unimplemented!("FieldLoadTestCpu::get_float_value")
        }
        fn get_ref_value(
            &self,
            _frame: &majit_backend::DeadFrame,
            _index: usize,
        ) -> majit_ir::GcRef {
            unimplemented!("FieldLoadTestCpu::get_ref_value")
        }
        fn invalidate_loop(&self, _token: &majit_backend::JitCellToken) {
            unimplemented!("FieldLoadTestCpu::invalidate_loop")
        }
        fn bh_arraylen_gc(
            &self,
            array_ptr: i64,
            arraydescr: &majit_jitcode::jitcode::BhDescr,
        ) -> i64 {
            let ofs = arraydescr
                .array_len_offset()
                .expect("bh_arraylen_gc requires ArrayDescr.lendescr");
            unsafe { *((array_ptr as *const u8).add(ofs) as *const usize) as i64 }
        }
    }

    /// `_opimpl_getfield_gc_any_pureornot`: a `ConstPtr` receiver through
    /// an always-pure descr bypasses the heapcache and folds to the loaded
    /// value with no recorded op; a non-pure descr still records.
    #[test]
    fn getfield_gc_const_receiver_through_pure_descr_folds_without_recording() {
        let _test_gil = crate::TestGilGuard::acquire();
        let cpu = FieldLoadTestCpu;
        let mut ctx = TraceCtx::for_test(0);
        ctx.set_cpu(Some(&cpu));
        // Fake two-word struct: the field at offset 8 holds 77.
        let storage: Box<[i64; 2]> = Box::new([0, 77]);
        let ptr = storage.as_ref().as_ptr() as i64;
        let obj = ctx.const_ref(ptr);

        let pure_descr = crate::descr::make_immutable_field_descr(8, 8, majit_ir::Type::Int, true);
        let ops_before = ctx.num_ops();
        let result = opimpl_getfield_gc_i(&mut ctx, obj, pure_descr);
        assert_eq!(
            ctx.num_ops(),
            ops_before,
            "const receiver + always-pure descr records nothing"
        );
        assert_eq!(
            result.inline_const_to_value(),
            Some(majit_ir::Value::Int(77)),
            "the fold substitutes the loaded value as a Const"
        );
        let prof_folded = ctx.profiler().snapshot();
        assert_eq!(prof_folded.ops, 0);
        assert_eq!(prof_folded.recorded_ops, 0);

        // Control: a non-pure descr on the same const receiver records.
        let mutable_descr = crate::descr::make_field_descr(8, 8, majit_ir::Type::Int, true);
        let recorded = opimpl_getfield_gc_i(&mut ctx, obj, mutable_descr);
        assert_eq!(
            ctx.num_ops(),
            ops_before + 1,
            "a non-pure field read on a const receiver still records"
        );
        assert!(!recorded.is_constant());
        let prof_recorded = ctx.profiler().snapshot();
        assert_eq!(prof_recorded.ops, 1);
        assert_eq!(prof_recorded.recorded_ops, 1);
    }

    /// `opimpl_arraylen_gc` + `execute_and_record`: ARRAYLEN_GC is
    /// ALWAYS_PURE, so a `Const` array operand folds to the loaded length
    /// without recording.
    #[test]
    fn arraylen_gc_const_array_folds_to_the_loaded_length_without_recording() {
        let _test_gil = crate::TestGilGuard::acquire();
        let cpu = FieldLoadTestCpu;
        let mut ctx = TraceCtx::for_test(0);
        ctx.set_cpu(Some(&cpu));
        // Fake GcArray block: the length prefix at offset 0 holds 5.
        let storage: Box<[usize; 2]> = Box::new([5, 0]);
        let ptr = storage.as_ref().as_ptr() as i64;
        let array = ctx.const_ref(ptr);
        let descr = crate::descr::make_array_descr(8, 8, Some(0), majit_ir::Type::Int, true);

        let ops_before = ctx.num_ops();
        let prof_before = ctx.profiler().snapshot();
        let result = opimpl_arraylen_gc(&mut ctx, array, descr.clone());
        assert_eq!(
            ctx.num_ops(),
            ops_before,
            "a const array operand folds without recording an ArraylenGc"
        );
        assert_eq!(
            result.inline_const_to_value(),
            Some(majit_ir::Value::Int(5)),
            "the fold substitutes the loaded length as a ConstInt"
        );
        // execute_and_record counts OPS at entry even when `_all_constants`
        // folds; RECORDED_OPS only accompanies an actual record.
        let prof_folded = ctx.profiler().snapshot();
        assert_eq!(prof_folded.ops, prof_before.ops + 1);
        assert_eq!(prof_folded.recorded_ops, prof_before.recorded_ops);

        // The heapcache skips Const keys both ways (`arraylen` /
        // `arraylen_now_known`), so a repeat call re-folds: OPS counts
        // again, still nothing recorded or heapcached.
        let refolded = opimpl_arraylen_gc(&mut ctx, array, descr);
        assert_eq!(refolded, result);
        let prof_refolded = ctx.profiler().snapshot();
        assert_eq!(prof_refolded.ops, prof_folded.ops + 1);
        assert_eq!(prof_refolded.recorded_ops, prof_folded.recorded_ops);
        assert_eq!(prof_refolded.heapcached_ops, prof_folded.heapcached_ops);
    }

    #[test]
    fn arraylen_gc_nonconst_array_records_and_counts_ops() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = TraceCtx::for_test_types(&[majit_ir::Type::Ref]);
        let array = OpRef::input_arg_ref(0);
        let descr = crate::descr::make_array_descr(8, 8, Some(0), majit_ir::Type::Int, true);

        let ops_before = ctx.num_ops();
        let prof_before = ctx.profiler().snapshot();
        let result = opimpl_arraylen_gc(&mut ctx, array, descr);
        assert!(!result.is_constant());
        assert_eq!(
            ctx.num_ops(),
            ops_before + 1,
            "a non-const array operand records an ArraylenGc"
        );
        let prof_after = ctx.profiler().snapshot();
        assert_eq!(prof_after.ops, prof_before.ops + 1);
        assert_eq!(prof_after.recorded_ops, prof_before.recorded_ops + 1);
    }

    fn ensure_test_callbacks() {
        let _ = super::ensure_trace_test_driver();
    }

    /// pyjitpl.py `blackhole_if_trace_too_long` disables through
    /// `jd_sd.warmstate.disable_noninlinable_function` on the huge
    /// function's own driver, not portal slot 0.
    ///
    /// The shipped FBW door is `note_root_trace_too_long`. The inlined
    /// callee is the biggest function and the portal merge key is present,
    /// so `prepare_trace_segmenting` must not run: the callee cell is
    /// `JC_DONT_TRACE_HERE` and the portal cell is not.
    #[test]
    fn note_root_trace_too_long_disables_the_huge_function_driver() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::{GreenKey, Type};
        use majit_metainterp::BackEdgeAction;
        use majit_metainterp::warmstate::JcFlags;

        let pair = super::ensure_trace_test_driver();
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let portal = GreenKey::with_types(vec![7, 0, 0xC0DE], [Type::Int, Type::Int, Type::Ref]);
        let callee = GreenKey::with_types(vec![0, 0, 0xCA11], [Type::Int, Type::Int, Type::Ref]);
        let portal_hash = portal.get_uhash();
        let callee_hash = callee.get_uhash();
        assert_ne!(
            portal_hash, callee_hash,
            "fixture: portal and callee must not share a cell key"
        );
        let idx1;
        {
            let mut tracing_session = pair.0.tracing_session();
            let meta = tracing_session.meta_mut();
            let mut first = JitDriverStaticData::new(vec![], vec![]);
            first.portal_runner_adr = portal_runner_helper as *const () as i64;
            first.index = Some(0);
            let mut second = JitDriverStaticData::new(vec![], vec![]);
            second.portal_runner_adr = portal_runner_helper as *const () as i64;
            second.index = Some(1);
            second.is_recursive = true;
            let idx0 = meta.register_jitdriver_sd(first);
            idx1 = meta.register_jitdriver_sd(second.clone());
            assert_eq!(idx0, 0);
            assert_eq!(idx1, 1);
            assert_eq!(second.index, Some(1));
            meta.finish_setup_descrs_for_jitdrivers();

            let action = {
                let _zbh_pin = majit_metainterp::GreenRefPin::pin_one((0xC0DE) as usize);
                meta.bound_reached(
                    portal_hash,
                    _zbh_pin.save(),
                    7,
                    Some(portal.clone()),
                    Some(std::sync::Arc::new(second)),
                    &[],
                )
            };
            assert!(matches!(action, BackEdgeAction::StartedTracing));
            assert_eq!(meta.active_jitdriver_sd, Some(idx1));
            assert!(
                meta.portal_trace_positions.borrow().is_some(),
                "bound_reached arms portal_trace_positions"
            );

            fn pos(n: usize) -> majit_metainterp::recorder::TracePosition {
                majit_metainterp::recorder::TracePosition {
                    _pos: n,
                    _count: 0,
                    _index: 0,
                    snapshot_data_len: 0,
                    snapshot_array_data_len: 0,
                    _box_id: 0,
                }
            }
            meta.push_portal_trace_position(idx1, Some((callee_hash, callee.clone())), pos(0));
            meta.push_portal_trace_position(idx1, None, pos(10));
            assert_eq!(
                meta.find_biggest_function(meta.trace_ctx_ref()),
                Some((idx1, (callee_hash, callee.clone()))),
                "find_biggest_function names the inlined callee, not the portal"
            );
        }

        {
            let mut tracing_session = pair.0.tracing_session();
            // SAFETY: the walk reaches the history through `ctx` only.
            let (metainterp, ctx) = unsafe { tracing_session.meta_mut().split_history() }
                .expect("bound_reached opened the history");
            note_root_trace_too_long(
                Some((portal_hash, portal.clone())),
                None,
                ctx,
                Some(metainterp),
            );
        }

        {
            let mut tracing_session = pair.0.tracing_session();
            let meta = tracing_session.meta_mut();
            let callee_cell = {
                let pin = majit_metainterp::GreenRefPin::pin(&callee);
                let live = pin.live_clone(&callee);
                meta.warm_state_for_driver(idx1)
                    .lookup_chain_with_key(&pin, &live)
            }
            .expect("disable_noninlinable_function_for_key installs the callee cell");
            assert!(
                callee_cell
                    .flags
                    .get()
                    .contains(JcFlags::JC_DONT_TRACE_HERE),
                "the shipped door must disable the oversized inlined frame"
            );
            let portal_cell = {
                let pin = majit_metainterp::GreenRefPin::pin(&portal);
                let live = pin.live_clone(&portal);
                meta.warm_state_for_driver(idx1)
                    .lookup_chain_with_key(&pin, &live)
            }
            .expect("bound_reached installed the portal cell");
            assert!(
                !portal_cell
                    .flags
                    .get()
                    .contains(JcFlags::JC_DONT_TRACE_HERE),
                "the portal cell must not receive JC_DONT_TRACE_HERE"
            );
            assert!(
                !portal_cell.flags.get().contains(JcFlags::JC_FORCE_FINISH),
                "prepare_trace_segmenting must not run when an inlined frame caused the bloat"
            );
            assert!(
                meta.warm_state_for_driver(PyreJitState::PYPYJIT_JD_INDEX)
                    .can_inline_callable(callee_hash),
                "portal 0 stays inlinable"
            );
            meta.abort_trace_live(false);
        }
    }

    /// `names()`-shaped FBW abort: the portal is already the compiling
    /// driver-0 cell and the inlined callee is the biggest function.
    /// `note_root_trace_too_long` reads `portal_trace_positions` via
    /// `find_biggest_function`; `maybe_compile_and_run` must still enter
    /// the portal cell.
    #[test]
    fn note_root_trace_too_long_names_shaped_abort_keeps_portal_compilable() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::{GreenKey, Type};
        use majit_metainterp::BackEdgeAction;

        let pair = super::ensure_trace_test_driver();
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let portal = GreenKey::with_types(vec![7, 0, 0xC0DE], [Type::Int, Type::Int, Type::Ref]);
        let names = GreenKey::with_types(vec![0, 0, 0x4E41], [Type::Int, Type::Int, Type::Ref]);
        let portal_hash = portal.get_uhash();
        let names_hash = names.get_uhash();
        assert_ne!(
            portal_hash, names_hash,
            "fixture: portal and names() must not share a cell key"
        );
        {
            let mut tracing_session = pair.0.tracing_session();
            let meta = tracing_session.meta_mut();
            let mut first = JitDriverStaticData::new(vec![], vec![]);
            first.portal_runner_adr = portal_runner_helper as *const () as i64;
            first.index = Some(0);
            first.is_recursive = true;
            let idx0 = meta.register_jitdriver_sd(first);
            assert_eq!(idx0, 0);
            meta.finish_setup_descrs_for_jitdrivers();

            let action = {
                let _zbh_pin = majit_metainterp::GreenRefPin::pin_one((0xC0DE) as usize);
                meta.bound_reached(
                    portal_hash,
                    _zbh_pin.save(),
                    7,
                    Some(portal.clone()),
                    None,
                    &[],
                )
            };
            assert!(matches!(action, BackEdgeAction::StartedTracing));
            assert_eq!(meta.active_jitdriver_sd, Some(idx0));

            let token = std::sync::Arc::new(majit_backend::JitCellToken::new(11));
            token.set_compiled(Box::new(()));
            meta.warm_state_for_driver(idx0)
                .memory_manager
                .keep_loop_alive(&token);
            {
                let pin = majit_metainterp::GreenRefPin::pin(&portal);
                let mut live = pin.live_clone(&portal);
                meta.warm_state_for_driver(idx0)
                    .attach_procedure_to_interp_for_key(
                        &pin,
                        &mut live,
                        std::sync::Arc::clone(&token),
                    );
            }

            fn pos(n: usize) -> majit_metainterp::recorder::TracePosition {
                majit_metainterp::recorder::TracePosition {
                    _pos: n,
                    _count: 0,
                    _index: 0,
                    snapshot_data_len: 0,
                    snapshot_array_data_len: 0,
                    _box_id: 0,
                }
            }
            meta.push_portal_trace_position(idx0, Some((names_hash, names.clone())), pos(0));
            meta.push_portal_trace_position(idx0, None, pos(10));
            assert_eq!(
                meta.find_biggest_function(meta.trace_ctx_ref()),
                Some((idx0, (names_hash, names.clone()))),
                "find_biggest_function names the inlined names() frame"
            );
        }

        {
            let mut tracing_session = pair.0.tracing_session();
            // SAFETY: the walk reaches the history through `ctx` only.
            let (metainterp, ctx) = unsafe { tracing_session.meta_mut().split_history() }
                .expect("bound_reached opened the history");
            note_root_trace_too_long(
                Some((portal_hash, portal.clone())),
                None,
                ctx,
                Some(metainterp),
            );
        }

        {
            let mut tracing_session = pair.0.tracing_session();
            let meta = tracing_session.meta_mut();
            meta.abort_trace_live(false);
            let (step, _, _) = {
                let _zbh_pin = majit_metainterp::GreenRefPin::pin_one((0xC0DE) as usize);
                let resolved =
                    meta.resolve_jit_cell_on_driver(0, portal_hash, &portal.values, &portal.types);
                meta.maybe_compile_and_run_step(
                    resolved,
                    _zbh_pin.save(),
                    7,
                    (&portal.values, &portal.types),
                    &[],
                )
            };
            assert!(
                !matches!(step, majit_metainterp::warmstate::HotResult::NotHot),
                "maybe_compile_and_run still finds the already-compiled portal cell"
            );
        }
    }

    /// Shipped FBW abort: `note_inline_subwalk_start` is `perform_call`, then
    /// `note_root_trace_too_long` is `blackhole_if_trace_too_long`. The log
    /// must name `names()` so the portal cell is not `JC_DONT_TRACE_HERE`.
    #[test]
    fn note_inline_subwalk_start_then_too_long_keeps_portal_compilable() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::{GreenKey, Type};
        use majit_metainterp::BackEdgeAction;
        use majit_metainterp::warmstate::JcFlags;

        let pair = super::ensure_trace_test_driver();
        extern "C" fn portal_runner_helper() -> i64 {
            0
        }
        let portal = GreenKey::with_types(vec![7, 0, 0xC0DE], [Type::Int, Type::Int, Type::Ref]);
        let names = GreenKey::with_types(vec![0, 0, 0x4E41], [Type::Int, Type::Int, Type::Ref]);
        let portal_hash = portal.get_uhash();
        let names_hash = names.get_uhash();
        assert_ne!(
            portal_hash, names_hash,
            "fixture: portal and names() must not share a cell key"
        );
        {
            let mut tracing_session = pair.0.tracing_session();
            let meta = tracing_session.meta_mut();
            let mut first = JitDriverStaticData::new(vec![], vec![]);
            first.portal_runner_adr = portal_runner_helper as *const () as i64;
            first.index = Some(0);
            first.is_recursive = true;
            let idx0 = meta.register_jitdriver_sd(first);
            assert_eq!(idx0, 0);
            meta.finish_setup_descrs_for_jitdrivers();

            let action = {
                let _zbh_pin = majit_metainterp::GreenRefPin::pin_one((0xC0DE) as usize);
                meta.bound_reached(
                    portal_hash,
                    _zbh_pin.save(),
                    7,
                    Some(portal.clone()),
                    None,
                    &[],
                )
            };
            assert!(matches!(action, BackEdgeAction::StartedTracing));
            assert_eq!(meta.active_jitdriver_sd, Some(idx0));
            assert!(
                meta.portal_trace_positions.borrow().is_some(),
                "bound_reached arms portal_trace_positions"
            );

            let token = std::sync::Arc::new(majit_backend::JitCellToken::new(11));
            token.set_compiled(Box::new(()));
            meta.warm_state_for_driver(idx0)
                .memory_manager
                .keep_loop_alive(&token);
            {
                let pin = majit_metainterp::GreenRefPin::pin(&portal);
                let mut live = pin.live_clone(&portal);
                meta.warm_state_for_driver(idx0)
                    .attach_procedure_to_interp_for_key(
                        &pin,
                        &mut live,
                        std::sync::Arc::clone(&token),
                    );
            }
        }
        let started = {
            let mut tracing_session = pair.0.tracing_session();
            // SAFETY: the walk reaches the history through `ctx` only.
            let (metainterp, ctx) = unsafe { tracing_session.meta_mut().split_history() }
                .expect("bound_reached opened the history");
            note_inline_subwalk_start(
                (names_hash, names.clone()),
                None,
                &[],
                None,
                0,
                ctx,
                Some(metainterp),
            )
        };
        assert!(
            started.is_some(),
            "note_inline_subwalk_start logs names() through the portal jitcode"
        );
        {
            let mut tracing_session = pair.0.tracing_session();
            let meta = tracing_session.meta_mut();
            // pyjitpl.py `find_biggest_function`: an open frame is sized
            // `self.history.length() - pos`, so the inlined body records
            // one op after `newframe` logged its start.
            meta.trace_ctx()
                .expect("bound_reached opened the history")
                .record_same_as(majit_ir::OpRef::const_int(1), Type::Int);
            assert_eq!(
                meta.find_biggest_function(meta.trace_ctx_ref()),
                Some((0, (names_hash, names.clone()))),
                "shipped newframe log names the inlined names() frame"
            );
        }

        {
            let mut tracing_session = pair.0.tracing_session();
            // SAFETY: the walk reaches the history through `ctx` only.
            let (metainterp, ctx) = unsafe { tracing_session.meta_mut().split_history() }
                .expect("bound_reached opened the history");
            note_root_trace_too_long(
                Some((portal_hash, portal.clone())),
                None,
                ctx,
                Some(metainterp),
            );
        }

        {
            let mut tracing_session = pair.0.tracing_session();
            let meta = tracing_session.meta_mut();
            let names_cell = {
                let pin = majit_metainterp::GreenRefPin::pin(&names);
                let live = pin.live_clone(&names);
                meta.warm_state_for_driver(0)
                    .lookup_chain_with_key(&pin, &live)
            }
            .expect("disable_noninlinable_function_for_key installs the names() cell");
            assert!(
                names_cell.flags.get().contains(JcFlags::JC_DONT_TRACE_HERE),
                "the shipped abort disables the oversized inlined names() frame"
            );
            let portal_cell = {
                let pin = majit_metainterp::GreenRefPin::pin(&portal);
                let live = pin.live_clone(&portal);
                meta.warm_state_for_driver(0)
                    .lookup_chain_with_key(&pin, &live)
            }
            .expect("bound_reached installed the portal cell");
            assert!(
                !portal_cell
                    .flags
                    .get()
                    .contains(JcFlags::JC_DONT_TRACE_HERE),
                "the portal cell must not receive JC_DONT_TRACE_HERE"
            );
            assert!(
                !portal_cell.flags.get().contains(JcFlags::JC_FORCE_FINISH),
                "prepare_trace_segmenting must not run when names() caused the bloat"
            );
            // pyjitpl.py `blackhole_if_trace_too_long` raises SwitchToBlackhole;
            // the live TraceCtx is gone before the next maybe_compile_and_run.
            meta.abort_trace_live(false);
            let (step, _, _) = {
                let _zbh_pin = majit_metainterp::GreenRefPin::pin_one((0xC0DE) as usize);
                let resolved =
                    meta.resolve_jit_cell_on_driver(0, portal_hash, &portal.values, &portal.types);
                meta.maybe_compile_and_run_step(
                    resolved,
                    _zbh_pin.save(),
                    7,
                    (&portal.values, &portal.types),
                    &[],
                )
            };
            assert!(
                !matches!(step, majit_metainterp::warmstate::HotResult::NotHot),
                "maybe_compile_and_run still finds the already-compiled portal cell"
            );
        }
    }

    /// pyjitpl.py `_opimpl_recursive_call` stores `frame.pc` past the call
    /// before `perform_call`. An unindexed caller whose walk index is also
    /// `None` is that matching case: `caller_resume_pc` is the dest-byte
    /// coordinate `_setup_return_value_r` later reads as `code[position-1]`.
    #[test]
    fn publish_caller_pc_past_inlined_call_stamps_matching_walk() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_metainterp::jitcode::JitCodeBuilder;
        let mut b = JitCodeBuilder::default();
        b.inline_call_r_r(0, &[], Some(7));
        let post = b.current_pos();
        b.void_return();
        let jitcode = std::sync::Arc::new(b.finish());
        assert_eq!(jitcode.code[post - 1], 7);
        let mut caller = majit_metainterp::MIFrame::new(jitcode, 0);
        publish_caller_pc_past_inlined_call(&mut caller, None, post);
        assert_eq!(caller.pc, post);
    }

    /// A caller that already published its pc when pushing an earlier
    /// callee is left alone when the walk jitcode does not match.
    #[test]
    fn publish_caller_pc_leaves_nonzero_when_walk_differs() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_metainterp::jitcode::JitCodeBuilder;
        let mut b = JitCodeBuilder::default();
        b.void_return();
        let jitcode = std::sync::Arc::new(b.finish());
        let mut caller = majit_metainterp::MIFrame::new(jitcode, 40);
        publish_caller_pc_past_inlined_call(&mut caller, Some(99), 0);
        assert_eq!(caller.pc, 40);
    }

    #[test]
    fn callback_table_is_visible_to_new_threads() {
        let _test_gil = crate::TestGilGuard::acquire();
        ensure_test_callbacks();
        assert!(
            std::thread::spawn(|| crate::callbacks::try_get().is_some())
                .join()
                .unwrap(),
            "process-global MetaInterpStaticData callbacks disappeared on a new thread"
        );
    }

    /// Install a populated `PyJitCode` for `code_ref` so a subsequent
    /// `jitcode_for(code_ref)` returns a valid SD entry. The trace-side
    /// `MetaInterpStaticData.jitcodes` list is now populated only by
    /// `CodeWriter.make_jitcodes()` (warmspot.py:281-282); tests that
    /// exercise tracer logic directly must still arrive at that
    /// post-`make_jitcodes` state, so we install a minimal assembled
    /// jitcode with a `live/` anchor at offset 0 — every can-raise
    /// CALL_* in the tracer now emits an inline `GuardNoException`
    /// (pyjitpl.py) whose resumedata snapshot routes through
    /// `get_list_of_active_boxes` → `JitCode::get_live_vars_info`
    /// (jitcode.py), so the test fixture must satisfy that
    /// liveness lookup.
    fn install_test_jitcode(code_ref: *const ()) {
        install_test_jitcode_with_liveness(code_ref, &[0, 0, 0], 1);
    }

    /// Register a skeleton jitcode for `code_ref` in `METAINTERP_SD` (keyed
    /// on the PyCode wrapper), publishing `all_liveness` so the
    /// resume/blackhole decoder (`restore_guard_failure_values`) reads the
    /// caller's `[length_i, length_r, length_f, <colors…>]` buffer at offset
    /// 0 instead of the empty `[0, 0, 0]` default. The single `live/` op the
    /// builder emits patches to liveness offset 0.
    fn install_test_jitcode_with_liveness(
        code_ref: *const (),
        all_liveness: &[u8],
        num_liveness_ops: usize,
    ) {
        let raw_code =
            unsafe { pyre_interpreter::w_code_get_ptr(code_ref as pyre_object::PyObjectRef) };
        let mut builder = majit_metainterp::JitCodeBuilder::default();
        let live_patch = builder.live_placeholder();
        builder.patch_live_offset(live_patch, 0);
        let mut insns = indexmap::IndexMap::new();
        insns.insert(
            "live/".to_string(),
            majit_metainterp::jitcode::insns::BC_LIVE,
        );
        crate::assembler::publish_state(&insns, all_liveness, all_liveness.len(), num_liveness_ops);
        let mut pyjit = crate::PyJitCode::skeleton(raw_code);
        pyjit.jitcode = std::sync::Arc::new(builder.finish());
        pyjit.metadata.is_drained = true;
        pyjit.stamp_w_code(code_ref);
        METAINTERP_SD.with(|r| {
            r.borrow_mut()
                .set_jitcodes_from_make_result(vec![std::sync::Arc::new(pyjit)]);
        });
    }

    /// Bind `sym.jitcode` to a populated `JitCode` whose `raw_code()`
    /// resolves to a real `PyCode` (derived from `w_code`), so the
    /// methods that hard-deref `(*sym.jitcode).raw_code()` — notably the
    /// `close_loop_args_at` snapshot encoder (trace_opcode.rs) — do not
    /// null-deref. Mirrors the
    /// `get_list_of_active_boxes_reads_kind_specific_register_banks`
    /// harness (trace_opcode.rs) but with a non-null `JitCode.code`.
    ///
    /// `w_code` must be a real `PyCode` wrapper (e.g. `frame.pycode`,
    /// or `w_code_new(Box::into_raw(Box::new(code.clone())) as *const ())`
    /// for the no-frame case). `live_{i,r,f}` are the live color indices
    /// per kind bank; they seed the published `BC_LIVE` buffer so the
    /// snapshot/active-box readers find the expected registers.
    ///
    /// Returns the leaked `JitCode` pointer; the caller must reclaim it via
    /// `unsafe { Box::from_raw(ptr) }` after the test to avoid the leak.
    fn bind_real_jitcode(
        sym: &mut PyreSym,
        w_code: *const (),
        live_i: &[u8],
        live_r: &[u8],
        live_f: &[u8],
    ) -> *mut JitCode {
        use majit_jitcode::liveness::encode_liveness;
        let raw_code =
            unsafe { pyre_interpreter::w_code_get_ptr(w_code as pyre_object::PyObjectRef) };
        let mut all_liveness = vec![live_i.len() as u8, live_r.len() as u8, live_f.len() as u8];
        all_liveness.extend(encode_liveness(live_i));
        all_liveness.extend(encode_liveness(live_r));
        all_liveness.extend(encode_liveness(live_f));
        let mut insns: indexmap::IndexMap<String, u8> = indexmap::IndexMap::new();
        insns.insert(
            "live/".to_string(),
            majit_metainterp::jitcode::insns::BC_LIVE,
        );
        crate::assembler::publish_state(&insns, &all_liveness, all_liveness.len(), 1);

        let num_regs = |live: &[u8]| {
            live.iter()
                .copied()
                .max()
                .map_or(4u8, |m| m.saturating_add(1).max(4))
        };
        let runtime_jc = {
            let inner = majit_metainterp::jitcode::JitCode::new("close_loop_args_test");
            inner.set_body(majit_jitcode::jitcode::JitCodeBody {
                code: vec![majit_metainterp::jitcode::insns::BC_LIVE, 0, 0],
                c_num_regs_i: num_regs(live_i),
                c_num_regs_r: num_regs(live_r),
                c_num_regs_f: num_regs(live_f),
                startpoints: Some([0_usize].into_iter().collect()),
                ..Default::default()
            });
            inner
        };
        let mut pyjit = crate::PyJitCode::skeleton(raw_code);
        pyjit.jitcode = std::sync::Arc::new(runtime_jc);
        pyjit.metadata.is_drained = true;
        let inner_jc = JitCode {
            index: 0,
            payload: std::sync::Arc::new(pyjit),
        };
        let inner_jc_ptr = Box::into_raw(Box::new(inner_jc));
        sym.jitcode = inner_jc_ptr;
        inner_jc_ptr
    }

    #[test]
    fn semantic_ref_slot_prefers_live_stack_color_reuse() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Color 0 is owned by both local slot 0 and live operand-stack slot 0
        // (abs slot nlocals+0 = 2). With the stack slot in the live window
        // (stack_only=1) the inverse prefers the stack slot.
        assert_eq!(
            semantic_ref_slot_for_reg_color(2, 1, &[(1, 0, 0), (1, 0, 2), (1, 1, 1)], 0),
            Some(2),
        );
    }

    #[test]
    fn semantic_ref_slots_fan_out_a_copied_live_stack_color() {
        let _test_gil = crate::TestGilGuard::acquire();
        // JUMP_IF_FALSE_OR_POP/COPY can keep the same MIFrame register in two
        // semantic stack positions.  A slot-indexed reconstructed frame must
        // restore both positions from that one resume-stream value.
        assert_eq!(
            semantic_ref_slots_for_reg_color(
                2,
                2,
                &[(1, 0, 0), (1, 4, 2), (1, 4, 3), (1, 5, 4)],
                4,
            ),
            vec![2, 3],
        );
    }

    #[test]
    fn semantic_ref_slot_falls_back_to_local_color_map() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Color 1 is owned only by local slot 1 (the sole live operand-stack
        // slot carries color 3), so the inverse falls through to the local.
        assert_eq!(
            semantic_ref_slot_for_reg_color(2, 1, &[(1, 1, 1), (1, 3, 2), (1, 4, 0)], 1),
            Some(1),
        );
    }

    #[test]
    fn semantic_ref_slot_ignores_dead_local_color_reuse() {
        let _test_gil = crate::TestGilGuard::acquire();
        // A dead local is simply absent from the per-PC entries (they record
        // only live slots), so color 0 has no live owner here -> None.
        assert_eq!(semantic_ref_slot_for_reg_color(2, 0, &[(1, 1, 1)], 0), None,);
    }

    #[test]
    fn semantic_ref_slot_none_for_beyond_window_stack_color() {
        let _test_gil = crate::TestGilGuard::acquire();
        // At BUILD_LIST entry (pc=40) the runtime stack is 3 deep
        // (stack_only=3), but the compile-time entries also carry color 5 at
        // operand-stack slot 3 (abs slot nlocals+3 = 5), live only at the
        // depth-4 sibling PC.  The inverse must classify color 5 as dead-here
        // (None) — its stack slot sits past the live window (3 >= stack_only)
        // — so `collect_outer_active_boxes` substitutes a CONST_NULL
        // placeholder rather than reading an unpopulated register.
        let pcdep = [
            (1u8, 2u16, 0u16),
            (1, 2, 1),
            (1, 2, 2),
            (1, 3, 3),
            (1, 4, 4),
            (1, 5, 5),
        ];
        assert_eq!(semantic_ref_slot_for_reg_color(2, 3, &pcdep, 5), None,);
        assert!(pcdep.iter().any(|&(_, c, _)| c == 5));
    }

    /// Encode<->decode resume-symmetry round trip over a NON-IDENTITY,
    /// coalesced color map shaped exactly as the codewriter publishes it as
    /// per-PC `(color, slot)` entries. The forward map assigns one
    /// post-regalloc Ref color per semantic slot; chordal coalescing
    /// legitimately reuses a color across slots that are never simultaneously
    /// live, so the shared inverse `semantic_ref_slot_for_reg_color` — called
    /// by the decode side (restore_guard_failure_values) — must disambiguate
    /// by the live window: the live stack prefix first, then the live locals.
    ///
    /// Layout: nlocals=2, max_stackdepth=3, live stack depth 2 (stack_only=2).
    ///   local 0 -> color 5, local 1 -> color 6
    ///   stack 0 -> color 6 (shared with live local 1)
    ///   stack 1 -> color 7
    ///   stack 2 -> color 5 (shared with live local 0; DEAD, index >= stack_only)
    ///
    /// Expected inverses are DERIVED from the published entries, so this
    /// asserts a true publish<->inverse identity rather than ad-hoc literals.
    /// The per-PC entries carry every live local plus the full compile-time
    /// stack depth; the inverse clamps out-of-window stack slots by stack_only.
    #[test]
    fn resume_symmetry_roundtrip_coalesced_color_map() {
        let _test_gil = crate::TestGilGuard::acquire();
        let nlocals = 2usize;
        // live stack depth = valuestackdepth - nlocals; the published stack map
        // is the FULL max_stackdepth (3), but only the live prefix is in window.
        let stack_only = 2usize;
        let local_map = [5u16, 6u16];
        let stack_map = [6u16, 7u16, 5u16];

        // Build the per-PC (color, slot) entries the codewriter publishes:
        // one entry per live local (slot = local index) plus one per
        // compile-time operand-stack slot (slot = nlocals + depth). Sorted by
        // (color, slot) so locals precede stack within a shared color.
        let mut pcdep: Vec<(u8, u16, u16)> = Vec::new();
        for (i, &c) in local_map.iter().enumerate() {
            pcdep.push((1, c, i as u16));
        }
        for (d, &c) in stack_map.iter().enumerate() {
            pcdep.push((1, c, (nlocals + d) as u16));
        }
        pcdep.sort();

        let invert =
            |reg: u16| semantic_ref_slot_for_reg_color(nlocals, stack_only, &pcdep, reg as usize);

        // Round-trip closure: every LIVE stack slot's published color inverts
        // back to its own semantic slot (nlocals + d) — the stack map is its
        // own inverse over the live prefix.
        for d in 0..stack_only {
            assert_eq!(invert(stack_map[d]), Some(nlocals + d));
        }

        // Color 6 is shared by live local 1 and live stack slot 0. The decoder
        // scans the live stack prefix first, so it MUST resolve to the stack
        // slot (Some(2)), never the local (Some(1)). This is the kept-stack /
        // local coalescing case the guard-failure deopt depends on.
        assert_eq!(invert(stack_map[0]), Some(2));
        assert_eq!(invert(local_map[1]), Some(2));

        // Color 5 is shared by live local 0 and the DEAD stack slot 2 (index
        // >= stack_only, outside the live window). It must route to the live
        // local, not the dead stack slot.
        assert_eq!(invert(local_map[0]), Some(0));

        // The dead stack slot's color must never recover as that slot.
        assert_ne!(invert(stack_map[2]), Some(nlocals + 2));
    }

    /// `resume.py decode_box` never sniffs a TAGINT livebox as a frame-count
    /// header. A previous restore path treated `values[0] in 1..=10` as
    /// `num_frames` and then wrote the remaining words into
    /// `locals_cells_stack_w` as GCREFs, so unboxed `1` became address 0x1.
    #[test]
    fn restore_does_not_treat_a_tagint_livebox_as_a_frame_count() {
        use pyre_interpreter::pyframe::PyFrame;

        let code = compile_exec("x = 1").expect("test code should compile");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let marker = w_int_new(99);

        let mut state = empty_state();
        state.frame = frame_ptr;
        assert!(state.set_local_at(0, marker));

        // Would have been parsed as num_frames=1, outer_size=5, red frame=0.
        let values = [1i64, 5, 0, 0, 0, 0, 0];
        <PyreJitState as JitState>::restore(&mut state, &empty_meta(), &values);

        assert_eq!(state.frame, frame_ptr);
        let kept = state.local_at(0).expect("local 0 stays boxed");
        assert_eq!(unsafe { w_int_get_value(kept) }, 99);

        // Typed CRN restore reads the frame from the ref bank, not int words.
        <PyreJitState as JitState>::restore_banked(
            &mut state,
            &empty_meta(),
            &values,
            &[frame_ptr as i64, 0],
        );
        assert_eq!(state.frame, frame_ptr);
        let kept = state.local_at(0).expect("local 0 stays boxed after banked");
        assert_eq!(unsafe { w_int_get_value(kept) }, 99);
    }

    fn empty_meta() -> PyreMeta {
        PyreMeta {
            num_locals: 0,
            ns_len: 0,
            namespace_dependent: false,
            valuestackdepth: 0,
            array_capacity: 0,
            trace_extra_reds: 0,
            slot_types: Vec::new(),
            has_virtualizable: false,
        }
    }

    /// `resume.py` `rebuild_from_resumedata` returns the live box lists when
    /// `done_reading` is already true, so an empty frame section is a result.
    #[test]
    fn rebuild_from_resumedata_keeps_an_empty_frame_section() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut writer = majit_ir::resumecode::Writer::new(4);
        writer.append_int(0);
        writer.append_int(0);
        writer.append_int(0);
        writer.append_int(0);
        writer.patch_current_size(0);
        let storage = majit_metainterp::resume::new_resume_storage(
            writer.create_numbering(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let mut meta = empty_meta();
        let result = PyreJitState::rebuild_from_resumedata(&mut meta, &[], Some(&storage))
            .expect("empty frame section still returns resume data");
        assert!(result.frames.is_empty());
        assert!(result.virtualizable_boxes.is_empty());
        assert!(result.virtualref_values.is_empty());
        assert_eq!(result.num_failargs, 0);
        assert_eq!(meta.trace_extra_reds, 1);
    }

    fn empty_state() -> PyreJitState {
        PyreJitState::new(0, 0)
    }

    fn compile_function_body(src: &str) -> CodeObject {
        let module = compile_source(src, Mode::Exec).expect("compile should succeed");
        module
            .constants
            .iter()
            .find_map(|c| match c {
                ConstantData::Code { code } => Some((**code).clone()),
                _ => None,
            })
            .expect("source should contain a function body")
    }

    #[test]
    fn trace_too_long_publishes_forwarded_for_iter_stack_and_coordinate() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_interpreter::pyframe::PyFrame;

        pyre_interpreter::test_hooks::install_hash_hook();
        let code = compile_function_body("def f(xs):\n    for x in xs:\n        pass\n");
        let mut live = PyFrame::new(code).expect("frame allocation");
        let stack_base = live.stack_base();
        let iterator = pyre_object::w_none();
        let item = pyre_object::w_bool_from(true);
        live.push(iterator);
        live.push(item);
        live.last_instr = 37;

        let live_addr = (&mut *live) as *mut PyFrame as usize;
        assert!(can_publish_frame_stack(live_addr, live_addr));

        let mut captured = capture_frame_stack_for_publish(live_addr, live_addr)
            .expect("the live virtualizable's stack must be capturable");
        assert_eq!(captured.stack_base, stack_base);
        assert_eq!(captured.scalars.valuestackdepth, stack_base + 2);
        assert_eq!(captured.scalars.last_instr, 37);
        assert_eq!(captured.roots, vec![iterator as i64, item as i64]);

        // The adoption path roots this slice while publishing locals. Model a
        // moving collection forwarding both active FOR_ITER stack values and
        // prove that publication reads the updated roots.
        let forwarded_iterator = pyre_object::w_bool_from(false);
        let forwarded_item = pyre_object::w_none();
        captured.roots_mut()[0] = forwarded_iterator as i64;
        captured.roots_mut()[1] = forwarded_item as i64;

        assert!(publish_captured_frame_stack(live_addr, &captured));
        assert_eq!(live.valuestackdepth, stack_base + 2);
        assert_eq!(live.last_instr, 37);
        assert_eq!(locals_w!(live)[stack_base], forwarded_iterator);
        assert_eq!(locals_w!(live)[stack_base + 1], forwarded_item);
    }

    fn contains_instruction(code: &CodeObject, predicate: impl Fn(Instruction) -> bool) -> bool {
        (0..code.instructions.len()).any(|pc| {
            decode_instruction_at(code, pc)
                .map(|(instruction, _)| predicate(instruction))
                .unwrap_or(false)
        })
    }

    #[test]
    fn fill_entry_reds_without_meta_emits_the_live_portal_reds() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `interp_jit.py` `reds = ['frame', 'ec']`; `warmstate.py`
        // `maybe_compile_and_run` unspecializes those live args.
        let mut state = empty_state();
        state.set_frame(0x11);
        state.execution_context = 0x22;
        let mut out = Vec::new();
        assert!(<PyreJitState as JitState>::fill_entry_reds_without_meta(
            &mut state, &mut out
        ));
        assert_eq!(
            out,
            vec![
                Value::Ref(majit_ir::GcRef(0x11)),
                Value::Ref(majit_ir::GcRef(0x22)),
            ]
        );
    }

    #[test]
    fn fill_entry_raw_reds_emits_the_live_portal_reds() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut state = empty_state();
        state.set_frame(0x11);
        state.execution_context = 0x22;
        let mut out = Vec::new();
        assert!(<PyreJitState as JitState>::fill_entry_raw_reds(
            &mut state, &mut out
        ));
        assert_eq!(out, vec![0x11i64, 0x22]);
    }

    #[test]
    fn is_compatible_ignores_namespace_length_when_not_namespace_dependent() {
        let _test_gil = crate::TestGilGuard::acquire();
        // A pure-compute / builtin-only trace does not fold a module global, so
        // its compiled code is independent of the globals dict: a later
        // top-level bind (namespace growth) must not refuse re-entry.
        let state = empty_state();
        let mut meta = empty_meta();
        meta.num_locals = state.local_count();
        meta.namespace_dependent = false;
        meta.ns_len = state.namespace_len().unwrap_or(0) + 5;
        assert!(<PyreJitState as JitState>::is_compatible(&state, &meta));
    }

    #[test]
    fn is_compatible_ignores_namespace_length_when_namespace_dependent() {
        let _test_gil = crate::TestGilGuard::acquire();
        // A trace that read a module global is still compatible when the live
        // globals dict has a different length: correctness against a different
        // dict comes from guards inside the trace, not from this gate.
        let state = empty_state();
        let mut meta = empty_meta();
        meta.num_locals = state.local_count();
        meta.namespace_dependent = true;
        meta.ns_len = state.namespace_len().unwrap_or(0) + 5;
        assert!(<PyreJitState as JitState>::is_compatible(&state, &meta));
    }

    #[test]
    fn test_pre_opcode_snapshot_gate_skips_peek_only_and_no_guard_opcodes() {
        let _test_gil = crate::TestGilGuard::acquire();
        let iter_code =
            compile_function_body("def f(xs):\n    for x in xs:\n        return len(xs)\n");
        assert!(contains_instruction(&iter_code, |instruction| {
            matches!(instruction, Instruction::GetIter { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));
        assert!(contains_instruction(&iter_code, |instruction| {
            matches!(instruction, Instruction::ForIter { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let match_code = compile_function_body(
            "def f(xs):\n    match xs:\n        case [a, b]:\n            return 1\n    return 0\n",
        );
        assert!(contains_instruction(&match_code, |instruction| {
            matches!(instruction, Instruction::GetLen)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let import_code =
            compile_function_body("def f(pkg):\n    from pkg import name\n    return name\n");
        assert!(contains_instruction(&import_code, |instruction| {
            matches!(instruction, Instruction::ImportFrom { .. })
                && instruction_may_raise(instruction)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let except_code = compile_function_body(
            "def f():\n    try:\n        raise ValueError('x')\n    except ValueError:\n        return 0\n",
        );
        assert!(contains_instruction(&except_code, |instruction| {
            matches!(instruction, Instruction::CheckExcMatch)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let none_branch_code = compile_function_body(
            "def f(x):\n    if x is not None:\n        return 1\n    return 0\n",
        );
        assert!(contains_instruction(&none_branch_code, |instruction| {
            matches!(instruction, Instruction::PopJumpIfNone { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let not_none_branch_code =
            compile_function_body("def f(x):\n    if x is None:\n        return 1\n    return 0\n");
        assert!(contains_instruction(&not_none_branch_code, |instruction| {
            matches!(instruction, Instruction::PopJumpIfNotNone { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let truth_branch_code =
            compile_function_body("def f(x):\n    if x:\n        return 1\n    return 0\n");
        assert!(contains_instruction(&truth_branch_code, |instruction| {
            matches!(instruction, Instruction::PopJumpIfFalse { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let not_truth_branch_code =
            compile_function_body("def f(x):\n    if not x:\n        return 1\n    return 0\n");
        assert!(contains_instruction(
            &not_truth_branch_code,
            |instruction| {
                matches!(instruction, Instruction::PopJumpIfTrue { .. })
                    && !instruction_needs_pre_opcode_snapshot(instruction)
            }
        ));

        let contains_code = compile_function_body("def f(a, b):\n    return a in b\n");
        assert!(contains_instruction(&contains_code, |instruction| {
            matches!(instruction, Instruction::ContainsOp { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let with_except_code = compile_function_body(
            "def f(cm):\n    try:\n        with cm:\n            return 1\n    except Exception:\n        return 0\n",
        );
        assert!(contains_instruction(&with_except_code, |instruction| {
            matches!(instruction, Instruction::WithExceptStart)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let import_name_code =
            compile_function_body("def f():\n    import math\n    return math\n");
        assert!(contains_instruction(&import_name_code, |instruction| {
            matches!(instruction, Instruction::ImportName { .. })
                && !instruction_may_raise(instruction)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let call_code = compile_function_body("def f(g, x):\n    return g(x)\n");
        let call_kw_instruction = (0..call_code.instructions.len())
            .find_map(|pc| match decode_instruction_at(&call_code, pc) {
                Some((Instruction::Call { argc }, _)) => Some(Instruction::CallKw { argc }),
                _ => None,
            })
            .expect("source should contain a Call instruction to reuse argc shape");
        assert!(instruction_may_raise(call_kw_instruction));
        assert!(instruction_needs_pre_opcode_snapshot(call_kw_instruction));

        assert!(!instruction_may_raise(Instruction::CallFunctionEx));
        assert!(!instruction_needs_pre_opcode_snapshot(
            Instruction::CallFunctionEx
        ));

        let delete_attr_code = compile_function_body("def f(obj):\n    del obj.x\n");
        assert!(contains_instruction(&delete_attr_code, |instruction| {
            matches!(instruction, Instruction::DeleteAttr { .. })
                && !instruction_may_raise(instruction)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let delete_subscr_code = compile_function_body("def f(a, i):\n    del a[i]\n");
        assert!(contains_instruction(&delete_subscr_code, |instruction| {
            matches!(instruction, Instruction::DeleteSubscr)
                && !instruction_may_raise(instruction)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let store_attr_code = compile_function_body("def f(obj, v):\n    obj.x = v\n");
        assert!(contains_instruction(&store_attr_code, |instruction| {
            matches!(instruction, Instruction::StoreAttr { .. })
                && instruction_may_raise(instruction)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let dict_update_code = compile_function_body("def f(a, b):\n    return {**a, **b}\n");
        assert!(contains_instruction(&dict_update_code, |instruction| {
            matches!(instruction, Instruction::DictUpdate { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let binary_slice_code = compile_function_body("def f(a, b, c):\n    return a[b:c]\n");
        assert!(contains_instruction(&binary_slice_code, |instruction| {
            matches!(instruction, Instruction::BinarySlice)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let store_slice_code =
            compile_function_body("def f(a, b, c, v):\n    a[b:c] = v\n    return a\n");
        assert!(contains_instruction(&store_slice_code, |instruction| {
            matches!(instruction, Instruction::StoreSlice)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let list_extend_code = compile_function_body("def f(a, b):\n    return [*a, *b]\n");
        assert!(contains_instruction(&list_extend_code, |instruction| {
            matches!(instruction, Instruction::ListExtend { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let set_update_code = compile_function_body("def f(a, b):\n    return {*a, *b}\n");
        assert!(contains_instruction(&set_update_code, |instruction| {
            matches!(instruction, Instruction::SetUpdate { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let map_add_code = compile_function_body("def f(xs):\n    return {x: x for x in xs}\n");
        assert!(contains_instruction(&map_add_code, |instruction| {
            matches!(instruction, Instruction::MapAdd { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let set_add_code = compile_function_body("def f(xs):\n    return {x for x in xs}\n");
        assert!(contains_instruction(&set_add_code, |instruction| {
            matches!(instruction, Instruction::SetAdd { .. })
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let reraise_code = compile_function_body(
            "def f():\n    try:\n        raise ValueError(1)\n    except Exception:\n        raise\n",
        );
        assert!(contains_instruction(&reraise_code, |instruction| {
            matches!(instruction, Instruction::Reraise { .. })
                && !instruction_may_raise(instruction)
                && !instruction_needs_pre_opcode_snapshot(instruction)
        }));
    }

    #[test]
    fn test_pre_opcode_snapshot_gate_keeps_pop_before_guard_opcodes() {
        let _test_gil = crate::TestGilGuard::acquire();
        let call_code = compile_function_body("def f(g, x):\n    return g(x)\n");
        assert!(contains_instruction(&call_code, |instruction| {
            matches!(instruction, Instruction::Call { .. })
                && instruction_may_raise(instruction)
                && instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let unary_code = compile_function_body("def f(x):\n    return -x\n");
        assert!(contains_instruction(&unary_code, |instruction| {
            matches!(instruction, Instruction::UnaryNegative)
                && instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let store_subscr_code =
            compile_function_body("def f(a, i, v):\n    a[i] = v\n    return a\n");
        assert!(contains_instruction(&store_subscr_code, |instruction| {
            matches!(instruction, Instruction::StoreSubscr)
                && instruction_may_raise(instruction)
                && instruction_needs_pre_opcode_snapshot(instruction)
        }));

        let raise_code = compile_function_body(
            "def f():\n    try:\n        raise ValueError(1)\n    except Exception:\n        raise\n",
        );
        assert!(contains_instruction(&raise_code, |instruction| {
            matches!(instruction, Instruction::RaiseVarargs { .. })
                && !instruction_may_raise(instruction)
                && instruction_needs_pre_opcode_snapshot(instruction)
        }));

        // BUILD_TUPLE pops its operands before the specialised tuple path
        // emits the w_class guards.
        let build_tuple_code = compile_function_body("def f(a, b):\n    return (a, b)\n");
        assert!(contains_instruction(&build_tuple_code, |instruction| {
            matches!(instruction, Instruction::BuildTuple { .. })
                && instruction_needs_pre_opcode_snapshot(instruction)
        }));

        // UNPACK_SEQUENCE pops the sequence before the unpack path emits the
        // sequence class / length guards.
        let unpack_code = compile_function_body("def f(s):\n    a, b = s\n    return a + b\n");
        assert!(contains_instruction(&unpack_code, |instruction| {
            matches!(instruction, Instruction::UnpackSequence { .. })
                && instruction_needs_pre_opcode_snapshot(instruction)
        }));

        // LOAD_ATTR's foldable list-method form (lst.append) reaches the trait
        // leg load_method, which pop_value's the receiver before emitting the
        // receiver class / version_tag guards.
        let load_attr_code = compile_function_body("def f(lst, x):\n    return lst.append(x)\n");
        assert!(contains_instruction(&load_attr_code, |instruction| {
            matches!(instruction, Instruction::LoadAttr { .. })
                && instruction_needs_pre_opcode_snapshot(instruction)
        }));

        // LIST_APPEND (list comprehension) pops the appended value before the
        // strategy fast path emits its list class / strategy / unbox guards.
        let list_append_code = compile_function_body("def f(xs):\n    return [x for x in xs]\n");
        assert!(contains_instruction(&list_append_code, |instruction| {
            matches!(instruction, Instruction::ListAppend { .. })
                && instruction_needs_pre_opcode_snapshot(instruction)
        }));
    }

    #[test]
    fn test_pypyjit_driver_descriptor_matches_interp_jit_layout() {
        let _test_gil = crate::TestGilGuard::acquire();
        let descriptor = PyreJitState::pypyjit_driver_descriptor();

        assert!(descriptor.is_recursive);
        assert_eq!(descriptor.num_greens(), 3);
        assert_eq!(descriptor.num_reds(), 2);
        assert_eq!(descriptor.virtualizable.as_deref(), Some("frame"));
        assert_eq!(descriptor.index_of_virtualizable, 0);

        let greens = descriptor.greens();
        assert_eq!(greens[0].name, "next_instr");
        assert_eq!(greens[0].tp, Type::Int);
        assert_eq!(greens[1].name, "is_being_profiled");
        assert_eq!(greens[1].tp, Type::Int);
        assert_eq!(greens[2].name, "pycode");
        assert_eq!(greens[2].tp, Type::Ref);

        let reds = descriptor.reds();
        assert_eq!(reds[0].name, "frame");
        assert_eq!(reds[0].tp, Type::Ref);
        assert_eq!(reds[1].name, "ec");
        assert_eq!(reds[1].tp, Type::Ref);
    }

    #[test]
    fn test_pypyjit_live_values_with_ec_insert_execution_context_after_frame() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_interpreter::pyframe::PyFrame;

        pyre_interpreter::test_hooks::install_hash_hook();
        let code = compile_exec("x = 1").expect("test code should compile");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;

        let mut state = empty_state();
        state.set_frame(frame_ptr);
        state.execution_context = pyre_interpreter::call::getexecutioncontext() as usize;
        let meta = state.build_meta(0, &PyreEnv);
        let with_ec = state.extract_live_values(&meta);

        assert_eq!(with_ec.len(), 2);
        assert_eq!(with_ec[0], Value::Ref(majit_ir::GcRef(frame_ptr)));
        assert_eq!(
            with_ec[1],
            Value::Ref(majit_ir::GcRef(state.execution_context))
        );

        let mut reused = Vec::with_capacity(2);
        let allocation = reused.as_ptr();
        let mut raw = Vec::new();
        let mut types = Vec::new();
        state.extract_live_values_into(&meta, &mut reused, &mut raw, &mut types);
        assert_eq!(reused, with_ec);
        assert_eq!(reused.as_ptr(), allocation);
        assert!(raw.is_empty());
        assert!(types.is_empty());
    }

    #[test]
    fn test_pypyjit_live_value_types_with_ec_match_descriptor_red_prefix() {
        let _test_gil = crate::TestGilGuard::acquire();
        let meta = PyreMeta {
            num_locals: 2,
            ns_len: 0,
            namespace_dependent: false,
            valuestackdepth: 3,
            array_capacity: 4,
            trace_extra_reds: 1,
            has_virtualizable: true,
            slot_types: vec![Type::Ref; 4],
        };

        let descriptor = PyreJitState::pypyjit_driver_descriptor();
        let with_ec = <PyreJitState as JitState>::live_value_types(&empty_state(), &meta);

        assert_eq!(
            with_ec,
            vec![descriptor.reds()[0].tp, descriptor.reds()[1].tp]
        );

        let mut reused = Vec::with_capacity(2);
        let allocation = reused.as_ptr();
        <PyreJitState as JitState>::live_value_types_into(&empty_state(), &meta, &mut reused);
        assert_eq!(reused, with_ec);
        assert_eq!(reused.as_ptr(), allocation);
    }

    #[test]
    fn collect_jump_args_rejects_locals_beyond_register_storage() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = crate::trace_ctx_for_test(0);
        let mut sym = PyreSym::new_uninit(ctx.const_ref(0));
        sym.nlocals = 1;
        sym.valuestackdepth = 1;
        // Value-only iteration must retain the old slice's bounds check,
        // including when the stack window itself is empty.
        let collectors: [&dyn Fn() -> usize; 2] =
            [&|| sym.vable_collect_jump_args().len(), &|| {
                sym.vable_collect_typed_jump_args().len()
            }];
        for collect in collectors {
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(collect))
                .expect_err("one local, no register");
            let text = panic.downcast_ref::<&str>().copied();
            assert_eq!(text, Some("locals window exceeds register storage"));
        }
    }

    #[test]
    fn test_pypyjit_collect_jump_args_inserts_ec_after_frame() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = crate::trace_ctx_for_test(0);
        let frame_ref = ctx.const_ref(0x1000);
        let ec_ref = ctx.const_ref(0x7000);
        let code_ref = ctx.const_ref(0x2000);
        let namespace_ref = ctx.const_ref(0x3000);
        let local0 = ctx.const_ref(0x4000);
        let stack0 = ctx.const_ref(0x5000);
        let stack1 = ctx.const_ref(0x6000);

        let mut sym = PyreSym::new_uninit(frame_ref);
        sym.nlocals = 1;
        sym.valuestackdepth = 3;
        sym.vable_last_instr = ctx.const_int(33);
        sym.vable_pycode = code_ref;
        sym.vable_valuestackdepth = ctx.const_int(3);
        sym.vable_debugdata = ctx.const_ref(0);
        sym.frame_w_globals = namespace_ref;
        sym.execution_context = ec_ref;
        sym.registers_r.replace(vec![local0, stack0, stack1]);
        sym.symbolic_local_types = vec![Type::Ref];
        sym.symbolic_stack_types = vec![Type::Ref, Type::Ref];

        let base = sym.vable_collect_jump_args();
        let with_ec = PyreJitState::pypyjit_collect_jump_args(&sym);
        let typed_with_ec = PyreJitState::pypyjit_collect_typed_jump_args(&sym);

        assert_eq!(with_ec.len(), base.len() + 1);
        assert_eq!(with_ec[0], frame_ref);
        assert_eq!(with_ec[1], ec_ref);
        assert_eq!(&with_ec[2..], &base[1..]);
        assert_eq!(typed_with_ec[0], (frame_ref, Type::Ref));
        assert_eq!(typed_with_ec[1], (ec_ref, Type::Ref));
    }

    #[test]
    fn test_pypyjit_collect_jump_args_with_boxes_uses_live_vable_shadow() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = crate::trace_ctx_for_test(0);
        let frame_ref = ctx.const_ref(0x1000);
        let ec_ref = ctx.const_ref(0x2000);
        let stale_local = ctx.const_ref(0x3000);
        let live_last_instr = ctx.const_int(41);
        let live_pycode = ctx.const_ref(0x4000);
        let live_vsd = ctx.const_int(2);
        let live_debugdata = ctx.const_ref(0x5000);
        let live_local = ctx.const_ref(0x8000);
        let live_stack = ctx.const_ref(0x9000);

        let mut sym = PyreSym::new_uninit(frame_ref);
        sym.execution_context = ec_ref;
        sym.registers_r.replace(vec![stale_local]);

        // TraceCtx::collect_virtualizable_typed_boxes order:
        // static fields, array items, trailing standard-vable identity.
        let boxes = vec![
            (live_last_instr, Type::Int),
            (live_pycode, Type::Ref),
            (live_vsd, Type::Int),
            (live_debugdata, Type::Ref),
            (live_local, Type::Ref),
            (live_stack, Type::Ref),
            (frame_ref, Type::Ref),
        ];

        let args = <PyreJitState as JitState>::collect_jump_args_with_boxes(&sym, &boxes);

        assert_eq!(
            args,
            vec![
                frame_ref,
                ec_ref,
                live_last_instr,
                live_pycode,
                live_vsd,
                live_debugdata,
                live_local,
                live_stack,
            ]
        );
        assert!(!args.contains(&stale_local));
    }

    #[test]
    fn test_pypyjit_create_sym_shifts_virtualizable_indices_after_ec() {
        let _test_gil = crate::TestGilGuard::acquire();
        let meta = PyreMeta {
            num_locals: 2,
            ns_len: 0,
            namespace_dependent: false,
            valuestackdepth: 4,
            array_capacity: 5,
            trace_extra_reds: 1,
            has_virtualizable: true,
            slot_types: vec![Type::Ref; 5],
        };

        let sym = PyreJitState::pypyjit_create_sym(&meta, 0);

        // virtualizable derive `init_vable_indices` mints typed
        // `OpRef::input_arg_*` variants per `#[vable(inputarg, type = ...)]`
        // (`virtualizable_gen.rs`'s `inputargs`). The expected slot variants
        // must match those exact types so variant-aware OpRef Eq (`OpRef`'s
        // `PartialEq`) compares correctly against later optimizer/heap-cache keys.
        assert_eq!(sym.frame, OpRef::input_arg_ref(0));
        assert_eq!(sym.execution_context, OpRef::input_arg_ref(1));
        assert_eq!(sym.vable_last_instr, OpRef::input_arg_int(2));
        assert_eq!(sym.vable_pycode, OpRef::input_arg_ref(3));
        assert_eq!(sym.vable_valuestackdepth, OpRef::input_arg_int(4));
        assert_eq!(sym.vable_debugdata, OpRef::input_arg_ref(5));
        assert!(sym.frame_w_globals.is_none());
        assert_eq!(sym.vable_array_base, Some(6));
        assert_eq!(sym.symbolic_local_types.len(), 2);
        assert_eq!(sym.symbolic_stack_types.len(), 2);
    }

    #[test]
    fn test_restore_expanded_virtualizable_with_extra_reds_skips_ec_slot() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::GcRef;
        use pyre_interpreter::pyframe::PyFrame;
        use pyre_interpreter::{ConstantData, compile_exec};

        pyre_interpreter::test_hooks::install_hash_hook();
        let module = compile_exec("def f(a, b, c):\n    i = 0\n    return i\nf(1, 2, 3)\n")
            .expect("test code should compile");
        let code = module
            .constants
            .iter()
            .find_map(|constant| match constant {
                ConstantData::Code { code } if code.obj_name.as_str() == "f" => {
                    Some((**code).clone())
                }
                _ => None,
            })
            .expect("test source should contain function code");

        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;

        let execution_context = pyre_interpreter::call::getexecutioncontext() as usize;
        let mut state = PyreJitState::new(frame_ptr, execution_context);
        state.set_next_instr(0);
        state.set_valuestackdepth(4);
        let meta = PyreMeta {
            num_locals: 4,
            ns_len: 0,
            namespace_dependent: false,
            valuestackdepth: 4,
            array_capacity: 4,
            trace_extra_reds: 1,
            has_virtualizable: true,
            slot_types: vec![Type::Ref, Type::Ref, Type::Ref, Type::Ref],
        };
        let values = vec![
            Value::Ref(GcRef(frame_ptr)),             // frame
            Value::Ref(GcRef(execution_context)),     // ec
            Value::Int(8),                            // last_instr
            Value::Ref(GcRef(frame.pycode as usize)), // pycode
            Value::Int(4),                            // valuestackdepth
            Value::Ref(GcRef(0)),                     // debugdata
            Value::Ref(GcRef(w_int_new(1) as usize)), // local a
            Value::Ref(GcRef(w_int_new(2) as usize)), // local b
            Value::Ref(GcRef(w_int_new(3) as usize)), // local c
            Value::Int(7),                            // local i
        ];

        state.restore_expanded_virtualizable_with_extra_reds(&meta, &values, 1);

        assert_eq!(state.valuestackdepth(), 4);
        let restored_i = state.local_at(3).expect("local i should be restored");
        assert!(unsafe { is_int(restored_i) });
        assert_eq!(unsafe { w_int_get_value(restored_i) }, 7);
    }

    #[test]
    fn test_trace_unbox_int_with_resume_skips_guard_for_constant_object() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = crate::trace_ctx_for_test(0);
        let int_obj = ctx.const_ref(w_int_new(7) as i64);
        let mut sym = PyreSym::new_uninit(OpRef::NONE);

        let payload = {
            let mut state = MIFrame {
                ctx: &mut ctx,
                sym: &mut sym,
                fallthrough_pc: 0,
                pending_result_stack_idx: None,
                pending_result_type: None,
                pending_inline_frame: None,
                residual_call_pc: None,
                loop_close_marker_jit_pc: None,
                loop_close_registers_r: Vec::new(),
                close_merge_point_vsd: None,
                orgpc: 0,
                concrete_frame_addr: 0,
                pre_opcode_registers_r: None,
                pre_opcode_semantic_depth: None,
            };
            trace_unbox_int_with_resume(&mut state, int_obj, &INT_TYPE as *const PyType as i64)
        };

        let recorder = ctx.into_recorder();
        // A boxed W_Int reads its immutable payload with the plain
        // GetfieldGcI (purity re-derived from the descr by OptHeap). The
        // lowbit tag-discrimination guard (rtagged.py ll_unboxed_getclass) is elided because
        // `obj` is a Const (pyjitpl.py generate_guard const-skip), so no
        // guard is emitted at all.
        let payload_op = recorder
            .get_op_by_pos(recorder.opref_for_optimizer(payload))
            .expect("payload op should be present");
        assert_eq!(payload_op.opcode, OpCode::GetfieldGcI);
        for pos in 1..(1 + recorder.num_ops() as u32) {
            let Some(op) = recorder.get_op_by_raw_pos(pos) else {
                continue;
            };
            assert!(
                !op.opcode.is_guard(),
                "constant unbox must not emit any guard (got {:?})",
                op.opcode,
            );
        }
    }

    /// `MIFrame.opimpl_getfield_gc_i`: unboxing a constant `W_IntObject`
    /// through the always-pure `intval` descr executes the load now and
    /// yields `ConstInt`, recording no op.
    #[test]
    fn test_trace_unbox_int_const_w_intobject_records_no_op() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::typedef::init_typeobjects();
        let cpu = FieldLoadTestCpu;
        let mut ctx = crate::trace_ctx_for_test(0);
        ctx.set_cpu(Some(&cpu));
        let w_int = w_int_new(77);
        let obj = ctx.const_ref(w_int as i64);
        let ops_before = ctx.num_ops();
        let payload = crate::trace_unbox_int(
            &mut ctx,
            obj,
            &INT_TYPE as *const PyType as i64,
            crate::descr::int_intval_descr(),
        );
        assert_eq!(
            ctx.num_ops(),
            ops_before,
            "unboxing a constant W_IntObject records no op"
        );
        assert_eq!(
            payload.inline_const_to_value(),
            Some(majit_ir::Value::Int(77)),
            "the fold yields the constant intval"
        );
        let prof = ctx.profiler().snapshot();
        assert_eq!(prof.ops, 0);
        assert_eq!(prof.recorded_ops, 0);
    }

    #[test]
    fn test_init_symbolic_skips_heap_array_read_for_standard_virtualizable() {
        let _test_gil = crate::TestGilGuard::acquire();
        let _sd_guard = MetainterpSdGuard::swap(MetaInterpStaticData::new());
        use pyre_interpreter::pyframe::PyFrame;

        pyre_interpreter::test_hooks::install_hash_hook();
        let code = compile_exec("1 + 2").expect("test code should compile");
        let mut frame = PyFrame::new(code.clone()).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        install_test_jitcode(frame.pycode);
        let mut ctx = crate::trace_ctx_for_test(1);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.become_active_vable_owner();

        sym.init_symbolic(&mut ctx, frame_ptr);

        assert_eq!(sym.locals_cells_stack_array_ref, OpRef::NONE);
        let recorder = ctx.into_recorder();
        for pos in 1..(1 + recorder.num_ops() as u32) {
            let Some(op) = recorder.get_op_by_raw_pos(pos) else {
                continue;
            };
            assert_ne!(
                op.opcode,
                OpCode::GetfieldRawI,
                "standard virtualizable init should not read locals array from heap"
            );
        }
    }

    #[test]
    fn test_init_symbolic_skips_heap_array_read_for_seeded_bridge_virtualizable() {
        let _test_gil = crate::TestGilGuard::acquire();
        let _sd_guard = MetainterpSdGuard::swap(MetaInterpStaticData::new());
        use pyre_interpreter::pyframe::PyFrame;

        ensure_test_callbacks();
        let code = compile_exec("1 + 2").expect("test code should compile");
        let mut frame = PyFrame::new(code.clone()).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        install_test_jitcode(frame.pycode);
        let array_len = concrete_frame_array_len(frame_ptr).unwrap_or(1);
        let mut input_types = vec![
            Type::Ref, // frame
            Type::Ref, // ec
            Type::Int, // last_instr
            Type::Ref, // pycode
            Type::Int, // valuestackdepth
            Type::Ref, // debugdata
        ];
        input_types.extend(std::iter::repeat(Type::Ref).take(array_len));
        let mut ctx = TraceCtx::for_test_types(&input_types);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.become_active_vable_owner();
        let array_items: Vec<OpRef> = (0..array_len)
            .map(|i| OpRef::input_arg_ref(6 + i as u32))
            .collect();
        seed_virtualizable_boxes(
            &mut ctx,
            OpRef::input_arg_ref(0),
            majit_ir::Value::Ref(majit_ir::GcRef(frame_ptr)),
            &[
                OpRef::input_arg_int(2),
                OpRef::input_arg_ref(3),
                OpRef::input_arg_int(4),
                OpRef::input_arg_ref(5),
            ],
            &array_items,
            array_len,
            &[],
            std::ptr::null(),
        );
        // `setup_bridge_sym` seeds boxes then `clear_active_vable`: the
        // resume virtualizable is standard, the six-slot portal header is
        // not.
        sym.clear_active_vable();
        sym.bridge_local_oprefs.replace(Vec::new());
        assert!(ctx.has_virtualizable_boxes());
        assert!(!sym.is_active_vable_owner);
        assert!(sym.vable_array_base.is_none());

        let locals_descr = frame_locals_cells_stack_descr();
        sym.init_symbolic(&mut ctx, frame_ptr);

        assert_eq!(sym.locals_cells_stack_array_ref, OpRef::NONE);
        assert!(!sym.is_active_vable_owner);
        assert!(sym.vable_array_base.is_none());
        assert!(ctx.has_virtualizable_boxes());
        let recorder = ctx.into_recorder();
        for pos in 1..(1 + recorder.num_ops() as u32) {
            let Some(op) = recorder.get_op_by_raw_pos(pos) else {
                continue;
            };
            if op.opcode == OpCode::GetfieldGcR {
                let descr = op.getdescr();
                assert!(
                    descr
                        .as_ref()
                        .is_none_or(|d| d.index() != locals_descr.index()),
                    "bridge init_symbolic must not record GetfieldGcR(locals_cells_stack_w)"
                );
            }
        }
    }

    #[test]
    fn test_virtualizable_array_lengths_uses_full_array() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_interpreter::pyframe::PyFrame;

        pyre_interpreter::test_hooks::install_hash_hook();
        let code = compile_exec("x = 1").expect("test code should compile");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        let full_len = locals_w!(frame).len();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;

        let mut state = empty_state();
        state.set_frame(frame_ptr);
        state.set_valuestackdepth(2);
        let info = crate::frame_layout::build_pyframe_virtualizable_info();

        // virtualizable.py read_boxes parity: full array length, not valuestackdepth.
        assert_eq!(
            <PyreJitState as JitState>::virtualizable_array_lengths(
                &state,
                &empty_meta(),
                "frame",
                &info,
            ),
            Some(vec![full_len])
        );
    }

    #[test]
    fn sync_virtualizable_before_jit_without_meta_clears_vable_token() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let code = compile_exec("x = 1").expect("test code should compile");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        frame.vable_token = majit_metainterp::virtualizable::token_tracing_rescall() as usize;
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;

        let mut state = empty_state();
        state.set_frame(frame_ptr);
        let info = crate::frame_layout::build_pyframe_virtualizable_info();

        assert_eq!(
            <PyreJitState as JitState>::sync_virtualizable_before_jit_without_meta(
                &mut state, "frame", &info,
            ),
            Some(true)
        );
        assert_eq!(frame.vable_token, 0);

        let mut invalid = empty_state();
        assert_eq!(
            <PyreJitState as JitState>::sync_virtualizable_before_jit_without_meta(
                &mut invalid,
                "frame",
                &info,
            ),
            Some(false)
        );
    }

    #[test]
    fn sync_virtualizable_before_jit_without_meta_forces_live_token() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static FORCED_FRAME: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn mock_force_frame(frame: *mut PyFrame) {
            FORCED_FRAME.store(frame as usize, Ordering::SeqCst);
            if !frame.is_null() {
                unsafe { (*frame).vable_token = 0 };
            }
        }

        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let _hook_guard =
            pyre_interpreter::executioncontext::install_force_frame_hook(mock_force_frame);
        FORCED_FRAME.store(0, Ordering::SeqCst);

        let code = compile_exec("x = 1").expect("test code should compile");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        frame.vable_token = 0x1234;
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;

        let mut state = PyreJitState::new_borrowed(frame_ptr, 0);
        let info = crate::frame_layout::build_pyframe_virtualizable_info();

        assert_eq!(
            <PyreJitState as JitState>::sync_virtualizable_before_jit_without_meta(
                &mut state, "frame", &info,
            ),
            Some(true)
        );
        assert_eq!(FORCED_FRAME.load(Ordering::SeqCst), frame_ptr);
        assert_eq!(frame.vable_token, 0);
    }

    #[test]
    fn new_borrowed_avoids_owner_root_and_drives_entry_hooks() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let code = compile_exec("x = 1").expect("test code should compile");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        frame.vable_token = majit_metainterp::virtualizable::token_tracing_rescall() as usize;
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let fake_ec = 0x1000usize;

        let mut state = PyreJitState::new_borrowed(frame_ptr, fake_ec);
        assert!(state.frame_root.inner.is_none());

        let mut reds = Vec::new();
        assert!(<PyreJitState as JitState>::fill_entry_reds_without_meta(
            &mut state, &mut reds
        ));
        assert_eq!(
            reds,
            vec![
                Value::Ref(majit_ir::GcRef(frame_ptr)),
                Value::Ref(majit_ir::GcRef(fake_ec)),
            ]
        );

        let info = crate::frame_layout::build_pyframe_virtualizable_info();
        assert_eq!(
            <PyreJitState as JitState>::sync_virtualizable_before_jit_without_meta(
                &mut state, "frame", &info,
            ),
            Some(true)
        );
        assert_eq!(frame.vable_token, 0);
    }

    // the preserves-comparison-truth-across-extended-arg-trivia test was
    // removed: the last_comparison_truth cache no longer exists. Trivia
    // skipping between COMPARE_OP and POP_JUMP_IF* is now verified through
    // the fused-dispatch path (try_fused_compare_goto_if_not), which uses
    // semantic_fallthrough_pc to locate the branch across trivia.

    // Tests for concrete_popped_value, concrete_binary_operands,
    // concrete_store_subscr_operands removed: these stack-based concrete
    // read methods were replaced by direct FrontendOp.concrete parameter passing.

    // test_concrete_branch_truth_reads_last_popped_slot removed:
    // concrete_branch_truth now requires explicit concrete parameter.

    // test_concrete_branch_truth_uses_cached_comparison_truth_without_stack_value
    // and test_truth_value_direct_caches_concrete_truth_for_raw_int_branch_consumer
    // (consolidated on main as test_branch_truth_concrete_cache_paths) removed:
    // all three exercised the last_comparison_truth / last_comparison_concrete_truth
    // cache fields. Those fields were eliminated when the
    // try_fused_compare_goto_if_not dispatcher consumed the fused
    // COMPARE_OP + POP_JUMP_IF* pair directly (pyjitpl.py:541-556 parity).

    // test_close_loop_args_at_target_pc_preserves_virtualizable_stack moved
    // to `pyre-jit` so close_loop_args_at runs with a real compiled jitcode.

    /// `pyjitpl.py MIFrame.setup` parity: after
    /// `setup_kind_register_banks` runs, `registers_i` / `registers_r` /
    /// `registers_f` are sized to `num_regs_X + len(constants_X)` and
    /// the trailing `[num_regs_X..)` slots hold the constant-pool
    /// OpRefs from `pyjitpl.py copy_constants`
    /// (`ctx.const_int(constants_i[i])` for the int bank, `ctx.const_ref`
    /// for the ref bank, `ctx.const_float` for the float bank). The
    /// leading `[..num_regs_X)` register slots stay `OpRef::NONE` (the
    /// `CONST_NULL`-shaped placeholder).
    #[test]
    fn test_setup_kind_register_banks_sizes_per_num_regs_and_consts() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut runtime_jc = majit_metainterp::jitcode::JitCode::default();
        runtime_jc.body_mut().c_num_regs_i = 3;
        runtime_jc.body_mut().c_num_regs_r = 4;
        runtime_jc.body_mut().c_num_regs_f = 2;
        runtime_jc.body_mut().constants_i = vec![100, 200];
        runtime_jc.body_mut().constants_r = vec![(0xAABB_CCDD_u64 as i64).into()];
        runtime_jc.body_mut().constants_f = vec![3.25_f64.to_bits() as i64];

        let mut pyjit = crate::PyJitCode::skeleton(std::ptr::null());
        pyjit.jitcode = std::sync::Arc::new(runtime_jc);
        let inner_jc = super::JitCode {
            index: -1,
            payload: std::sync::Arc::new(pyjit),
        };
        let inner_jc_ptr = Box::into_raw(Box::new(inner_jc));

        let mut sym = PyreSym::new_uninit(OpRef::NONE);
        sym.jitcode = inner_jc_ptr;

        assert_eq!(sym.registers_i.len(), 0);
        assert_eq!(sym.registers_r.len(), 0);
        assert_eq!(sym.registers_f.len(), 0);

        let mut ctx = crate::trace_ctx_for_test(1);
        sym.setup_kind_register_banks(&mut ctx);

        // bank size = num_regs_X + len(constants_X)
        assert_eq!(sym.registers_i.len(), 3 + 2, "registers_i sized to 5");
        assert_eq!(sym.registers_r.len(), 4 + 1, "registers_r sized to 5");
        assert_eq!(sym.registers_f.len(), 2 + 1, "registers_f sized to 3");

        // Leading register slots — CONST_NULL placeholder per
        // pyjitpl.py:86-90.
        for i in 0..3 {
            assert_eq!(sym.registers_i[i], OpRef::NONE, "registers_i[{i}] reg-slot");
        }
        for i in 0..4 {
            assert_eq!(
                sym.registers_r.get(i).expect("bound Ref register"),
                OpRef::NONE,
                "registers_r[{i}] reg-slot"
            );
        }
        for i in 0..2 {
            assert_eq!(sym.registers_f[i], OpRef::NONE, "registers_f[{i}] reg-slot");
        }
        // Trailing constant slots — copy_constants populated. The pool
        // dedups by (type, raw value) so each kind's trailing slot
        // resolves to a distinct constant OpRef.
        for i in 0..2 {
            let op = sym.registers_i[3 + i];
            assert_ne!(op, OpRef::NONE, "registers_i[{}] constant slot", 3 + i);
            let val = ctx
                .constants_get_value(op)
                .expect("constants pool resolves trailing int slot");
            assert_eq!(val, majit_ir::Value::Int(100 + 100 * i as i64));
        }
        let op_r = sym.registers_r.get(4).expect("bound Ref register");
        assert_ne!(op_r, OpRef::NONE);
        assert!(matches!(
            ctx.constants_get_value(op_r),
            Some(majit_ir::Value::Ref(_))
        ));
        let op_f = sym.registers_f[2];
        assert_ne!(op_f, OpRef::NONE);
        assert!(matches!(
            ctx.constants_get_value(op_f),
            Some(majit_ir::Value::Float(_))
        ));

        // Calling twice does not shrink the register banks. `history.py:220
        // ConstInt`, `:261 ConstFloat`, `:307 ConstPtr` are all fresh-alloc
        // per construction; `Const.same_constant` (history.py) is the
        // upstream value-equality predicate. Assert value-equality across
        // both calls via `constants_get_value` rather than OpRef identity,
        // independent of whether the pool internally dedups.
        let trailing_i_value_before = ctx
            .constants_get_value(sym.registers_i[3])
            .expect("first-call trailing int slot resolves to a constant");
        let trailing_r_value_before = ctx
            .constants_get_value(sym.registers_r.get(4).expect("bound Ref register"))
            .expect("first-call trailing ref slot resolves to a constant");
        let trailing_f_value_before = ctx
            .constants_get_value(sym.registers_f[2])
            .expect("first-call trailing float slot resolves to a constant");
        sym.setup_kind_register_banks(&mut ctx);
        assert_eq!(sym.registers_i.len(), 5);
        assert_eq!(sym.registers_r.len(), 5);
        assert_eq!(sym.registers_f.len(), 3);
        assert_eq!(
            ctx.constants_get_value(sym.registers_i[3]),
            Some(trailing_i_value_before),
        );
        assert_eq!(
            ctx.constants_get_value(sym.registers_r.get(4).expect("bound Ref register")),
            Some(trailing_r_value_before),
        );
        assert_eq!(
            ctx.constants_get_value(sym.registers_f[2]),
            Some(trailing_f_value_before),
        );

        // SAFETY: drop the boxed JitCode; sym.jitcode now dangles but goes
        // out of scope at the end of this test.
        unsafe {
            let _ = Box::from_raw(inner_jc_ptr);
        }
    }

    /// `setup_kind_register_banks` is safe to call when `self.jitcode`
    /// points at the process-global `null_jitcode()` placeholder — the
    /// skeleton's `num_regs_and_consts_X` values are zero and the
    /// constant pools are empty so the resize and the constant fill are
    /// both no-ops.
    #[test]
    fn test_setup_kind_register_banks_is_no_op_for_null_jitcode_placeholder() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sym = PyreSym::new_uninit(OpRef::NONE);
        // sym.jitcode was initialized by new_uninit to null_jitcode().
        let mut ctx = crate::trace_ctx_for_test(1);
        sym.setup_kind_register_banks(&mut ctx);
        assert_eq!(sym.registers_i.len(), 0);
        assert_eq!(sym.registers_f.len(), 0);
        assert_eq!(sym.registers_r.len(), 0);
    }

    #[test]
    fn test_setup_bridge_sym_preserves_vable_locals_and_resumed_stack() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::resumedata::{RebuiltFrame, RebuiltValue};
        use majit_metainterp::jitcode::JitCodeBuilder;
        use pyre_interpreter::pyframe::PyFrame;

        pyre_interpreter::test_hooks::install_hash_hook();
        ensure_test_callbacks();

        let raw_code = compile_exec("len(x)").expect("test code should compile");
        let mut frame = PyFrame::new(raw_code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let code_ref = frame.pycode as *const ();

        // Seed the live/ -> BC_LIVE opcode mapping so the jitcode decoder
        // recognises the pc=0 liveness marker. `op_live` defaults to
        // `u8::MAX` until published; without this the decode underflows
        // (`pc -= OFFSET_SIZE + 1` at jitcode.rs). `publish_state` clears
        // `all_liveness`, so it must run before `intern_liveness` below.
        {
            let mut insns = indexmap::IndexMap::new();
            insns.insert(
                "live/".to_string(),
                majit_metainterp::jitcode::insns::BC_LIVE,
            );
            crate::assembler::publish_state(&insns, &[], 0, 0);
        }
        // Three semantic frame colors followed by the two dedicated portal
        // reds. `PyPyJitDriver.reds = ['frame', 'ec']` keeps the latter in
        // the frame-register resume section even though they are not locals.
        let live_off = crate::state::intern_liveness(&[], &[0, 1, 2, 3, 4], &[])
            .expect("bridge liveness must fit in the shared buffer");
        let mut builder = JitCodeBuilder::new();
        let patch = builder.live_placeholder();
        builder.patch_live_offset(patch, live_off);
        let runtime_jitcode = std::sync::Arc::new(builder.finish());
        let pyjit = std::sync::Arc::new(crate::PyJitCode::from_parts(
            runtime_jitcode,
            crate::PyJitCodeMetadata {
                inline_call_continuations: Vec::new(),
                forward_py_pc_marker_by_jit_pc: Vec::new(),
                forward_py_pc_pred_by_jit_pc: Vec::new(),
                after_residual_call_resume_marker_by_jit_pc: Vec::new(),
                after_residual_call_resume_pred_by_jit_pc: Vec::new(),
                n_py_instrs: 0,
                block_head_py_by_jit_pc: vec![(0, 0)],
                py_floor_by_jit_pc: Vec::new(),
                py_exact_by_jit_pc: Vec::new(),
                abort_permanent_py_pc_by_jit_pc: Vec::new(),
                merge_entry_by_green: Vec::new(),
                loop_header_by_green: Vec::new(),
                dispatch_switch_pc: None,
                dispatch_head_by_jit_pc: Vec::new(),
                pcdep_by_jit_pc: vec![(0, Vec::new())],
                pcdep_after_pops_by_jit_pc: Vec::new(),
                depth_pred_by_jit_pc: vec![(0, 1)],
                depth_trivia_marker_by_jit_pc: vec![(0, Some(1))],
                depth_trivia_pred_by_jit_pc: vec![(0, Some(1))],
                depth_containing_by_jit_pc: Vec::new(),
                pcdep_trivia_marker_by_jit_pc: Vec::new(),
                pcdep_trivia_pred_by_jit_pc: Vec::new(),
                pop_slot_color_by_py_pc: Vec::new(),
                const_ref_trivia_marker_by_jit_pc: Vec::new(),
                const_ref_trivia_pred_by_jit_pc: Vec::new(),
                result_color_trivia_marker_by_jit_pc: Vec::new(),
                result_color_trivia_pred_by_jit_pc: Vec::new(),
                resume_marker_marker_by_jit_pc: Vec::new(),
                resume_marker_pred_by_jit_pc: vec![(0, Some(0))],
                after_residual_marker_marker_by_jit_pc: Vec::new(),
                after_residual_marker_pred_by_jit_pc: Vec::new(),
                result_color_after_residual_marker_by_jit_pc: Vec::new(),
                result_color_after_residual_pred_by_jit_pc: Vec::new(),
                depth_after_residual_marker_by_jit_pc: Vec::new(),
                depth_after_residual_pred_by_jit_pc: Vec::new(),
                after_residual_fallthrough_py_pc_marker_by_jit_pc: Vec::new(),
                after_residual_fallthrough_py_pc_pred_by_jit_pc: Vec::new(),
                has_color_map: false,
                portal_frame_reg: 3,
                portal_ec_reg: 4,
                built_as_portal: true,
                stack_base: 1,
                max_stackdepth: 0,
                const_ref_slots_by_jit_pc: Vec::new(),
                is_drained: true,
            },
            std::ptr::null(),
            false,
            std::ptr::null(),
        ));
        let jitcode_index = METAINTERP_SD.with(|r| unsafe {
            let ptr = r.borrow_mut().jitcode_for(code_ref, Some(pyjit));
            (*ptr).index
        });

        let input_types = [
            Type::Ref, // frame
            Type::Ref, // ec
            Type::Int, // next_instr
            Type::Ref, // pycode
            Type::Int, // valuestackdepth
            Type::Ref, // debugdata
            Type::Ref, // local0
            Type::Ref, // stale cell
            Type::Ref, // stack0
            Type::Ref, // live cell from the vable image
        ];
        let mut ctx = TraceCtx::for_test_types(&input_types);
        // Slots 0 (frame) and 1 (ec) are both Ref-typed per `input_types`
        // — production `init_vable_indices` mints typed `InputArgRef`
        // variants here (resoperation.py, `virtualizable_gen.rs`'s
        // `inputargs`), so variant-aware Eq (`OpRef`'s `PartialEq`) requires
        // the matching `OpRef::input_arg_ref` shape.
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.frame = OpRef::input_arg_ref(0);
        sym.execution_context = OpRef::input_arg_ref(1);
        sym.nlocals = 2;
        sym.valuestackdepth = 2;
        sym.set_concrete_vable_ptr_unrooted(frame_ptr as *mut u8);

        let local0 = w_int_new(41) as i64;
        let stale_cell = w_int_new(42) as i64;
        let stack0 = w_int_new(43) as i64;
        let live_cell = w_int_new(45) as i64;
        let execution_context = w_int_new(40) as i64;
        let fail_values = [
            frame_ptr as i64,
            execution_context,
            77,
            code_ref as i64,
            3,
            0,
            local0,
            stale_cell,
            stack0,
            live_cell,
        ];
        let fail_types = [
            Type::Ref,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Ref,
            Type::Ref,
            Type::Ref,
            Type::Ref,
        ];
        let resume_data = majit_metainterp::ResumeDataResult {
            frames: vec![RebuiltFrame {
                jitcode_index,
                pc: 0,
                values: vec![
                    RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
                    RebuiltValue::Box(7, Type::Ref),
                    RebuiltValue::Box(8, Type::Ref),
                    RebuiltValue::Box(0, Type::Ref),
                    RebuiltValue::Box(1, Type::Ref),
                ],
            }]
            .into(),
            // Locals: FRAME color 0 is a dead null and color 1 is a stale
            // non-null; both vable entries are live (local0, live_cell).
            // Stack: dest is in the virtualizable stream — after-residual
            // capture writes dest onto TOS (`make_result_of_lastop` /
            // `residual_dest_on_post_call_tos`). FRAME leftover does not
            // fill the vable (`resume.py` `consume_boxes` and
            // `consume_virtualizable_boxes` stay apart).
            virtualizable_boxes: vec![
                RebuiltValue::Box(0, Type::Ref),
                RebuiltValue::Box(2, Type::Int),
                RebuiltValue::Box(3, Type::Ref),
                RebuiltValue::Box(4, Type::Int),
                RebuiltValue::Box(5, Type::Ref),
                RebuiltValue::Box(6, Type::Ref),
                RebuiltValue::Box(9, Type::Ref),
                RebuiltValue::Box(8, Type::Ref),
            ]
            .into(),
            virtualref_values: Vec::new().into(),
            storage: None,
            num_failargs: fail_values.len() as i32,
            fail_arg_types: fail_types.to_vec().into(),
        };

        let mut reader = BridgeVirtualCache::new(4);
        let boxes = <PyreJitState as majit_metainterp::JitState>::consume_vref_and_vable_boxes(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &fail_values,
            &fail_types,
            &mut reader,
        );
        <PyreJitState as majit_metainterp::JitState>::setup_bridge_sym(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &fail_values,
            &fail_types,
            &mut reader,
            &boxes,
        );

        assert_eq!(sym.valuestackdepth, 3);
        // setup_bridge_sym now restores typed `InputArg*` OpRefs from
        // `RebuiltValue::Box(idx, tp)`. The resolve closure produces
        // `OpRef::input_arg_typed(idx, tp)`; expectations
        // must match so variant-aware Eq lines up with the resolved
        // bridge inputarg list.
        assert_eq!(
            sym.registers_r.to_vec(),
            vec![
                OpRef::input_arg_ref(6),
                OpRef::input_arg_ref(7),
                OpRef::input_arg_ref(8),
            ]
        );
        assert_eq!(sym.symbolic_local_types, vec![Type::Ref, Type::Ref]);
        assert_eq!(sym.symbolic_stack_types, vec![Type::Ref]);
        assert_eq!(sym.execution_context, OpRef::input_arg_ref(1));
        assert_eq!(
            sym.bridge_local_oprefs.as_ref().map(|regs| regs.to_vec()),
            Some(vec![OpRef::input_arg_ref(6), OpRef::input_arg_ref(7)])
        );
        assert_eq!(
            sym.concrete_locals,
            vec![ConcreteValue::Int(41), ConcreteValue::Int(45)]
        );
        let array_base = crate::virtualizable_gen::NUM_VABLE_SCALARS;
        assert_eq!(
            ctx.virtualizable_entry_at(array_base),
            Some((
                OpRef::input_arg_ref(6),
                majit_ir::Value::Ref(majit_ir::GcRef(local0 as usize)),
            )),
        );
        assert_eq!(
            ctx.virtualizable_entry_at(array_base + 1),
            Some((
                OpRef::input_arg_ref(9),
                majit_ir::Value::Ref(majit_ir::GcRef(live_cell as usize)),
            )),
        );
        // The array item comes from the vable section (`resume.py consume_vable_info`),
        // which this after-call fixture explicitly seeds with the result.
        assert_eq!(
            ctx.virtualizable_entry_at(array_base + 2),
            Some((
                OpRef::input_arg_ref(8),
                majit_ir::Value::Ref(majit_ir::GcRef(stack0 as usize)),
            )),
        );
        assert_eq!(
            ctx.box_value(OpRef::input_arg_ref(8)),
            Some(majit_ir::Value::Ref(majit_ir::GcRef(stack0 as usize))),
        );
    }

    fn zip_two_tuple_next_helper_index_and_live_pc() -> (i32, i32) {
        let zip = crate::jitcode_runtime::pathed_jitcode(
            "pyre_interpreter::baseobjspace::zip_two_tuple_next",
        )
        .expect("zip_two_tuple_next must be a discovered jitcode");
        let helper_index =
            zip.try_index()
                .expect("zip_two_tuple_next must have a jitcode index") as i32;
        let helper_pjc = ensure_build_time_jitcode_at(helper_index as usize)
            .expect("zip helper must install as a PyJitCode");
        assert!(
            helper_pjc.code_ptr.is_null(),
            "zip_two_tuple_next is a helper jitcode"
        );
        let live_pc = crate::jitcode_runtime::decoded_ops(&zip.code)
            .find(|op| op.opname == "live")
            .map(|op| op.pc as i32)
            .expect("zip_two_tuple_next must have a -live-");
        let op_live = crate::state::op_live();
        assert!(
            zip.can_decode_live_vars(live_pc as usize, op_live),
            "helper resume pc must be a decodable -live-"
        );
        (helper_index, live_pc)
    }

    fn rebuilt_values_for_banks(
        banks: &FrameLivenessRegIndices,
    ) -> Vec<majit_ir::resumedata::RebuiltValue> {
        use majit_ir::resumedata::RebuiltValue;
        let mut values = Vec::with_capacity(banks.total_len());
        for _ in &banks.int {
            values.push(RebuiltValue::Const(majit_ir::Const::Int(0)));
        }
        for _ in &banks.ref_ {
            values.push(RebuiltValue::Const(majit_ir::Const::from_gcref(
                majit_ir::GcRef::NULL,
            )));
        }
        for _ in &banks.float {
            values.push(RebuiltValue::Const(majit_ir::Const::Float(0.0)));
        }
        values
    }

    /// `rebuild_from_resumedata` `newframe(jitcode)` rebuilds a helper
    /// section with no `CodeObject`. `setup_bridge_sym` must keep that
    /// level as a resume-only recipe instead of `NullWCode` wiping the
    /// carrier.
    #[test]
    fn setup_bridge_sym_keeps_helper_resume_recipe() {
        let _test_gil = crate::TestGilGuard::acquire();
        ensure_test_callbacks();
        let (index, pc) = zip_two_tuple_next_helper_index_and_live_pc();
        assert_setup_bridge_sym_keeps_codeless_resume_recipe(index, pc, false);
    }

    #[test]
    fn setup_bridge_sym_keeps_completed_constructor_tail_resume_recipe() {
        let _test_gil = crate::TestGilGuard::acquire();
        ensure_test_callbacks();
        let index = crate::ctor_continuation::jitcode_index().expect("constructor tail");
        let pc = crate::ctor_continuation::assembler_resume_pc().expect("post-call tail");
        assert_eq!(frame_value_count_at(index, pc as i32), 2);
        assert_setup_bridge_sym_keeps_codeless_resume_recipe(index, pc as i32, true);
    }

    fn assert_setup_bridge_sym_keeps_codeless_resume_recipe(
        helper_index: i32,
        live_pc: i32,
        ctor_tail: bool,
    ) {
        use majit_ir::resumedata::{RebuiltFrame, RebuiltValue};
        use majit_metainterp::jitcode::JitCodeBuilder;
        use pyre_interpreter::pyframe::PyFrame;

        ensure_test_callbacks();

        let helper_banks = frame_liveness_reg_indices_by_bank_from_pc(helper_index, live_pc);
        let mut helper_values = rebuilt_values_for_banks(&helper_banks);
        if ctor_tail {
            helper_values.fill(RebuiltValue::Const(majit_ir::Const::from_gcref(
                majit_ir::GcRef(pyre_object::w_none() as usize),
            )));
        }
        assert_eq!(helper_values.len(), helper_banks.total_len());

        let raw_code = compile_exec("len(x)").expect("test code should compile");
        let mut frame = PyFrame::new(raw_code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let code_ref = frame.pycode as *const ();
        let live_off = crate::state::intern_liveness(&[], &[0, 1, 2, 3, 4], &[])
            .expect("bridge liveness must fit in the shared buffer");
        let mut builder = JitCodeBuilder::new();
        if ctor_tail {
            builder.inline_call_r_r(0, &[], Some(0));
        }
        let root_pc = builder.current_pos();
        let patch = builder.live_placeholder();
        builder.patch_live_offset(patch, live_off);
        let runtime_jitcode = std::sync::Arc::new(builder.finish());
        let pyjit = std::sync::Arc::new(crate::PyJitCode::from_parts(
            runtime_jitcode,
            crate::PyJitCodeMetadata {
                inline_call_continuations: Vec::new(),
                forward_py_pc_marker_by_jit_pc: vec![(root_pc, 0)],
                forward_py_pc_pred_by_jit_pc: Vec::new(),
                after_residual_call_resume_marker_by_jit_pc: Vec::new(),
                after_residual_call_resume_pred_by_jit_pc: Vec::new(),
                n_py_instrs: 0,
                block_head_py_by_jit_pc: vec![(0, 0)],
                py_floor_by_jit_pc: Vec::new(),
                py_exact_by_jit_pc: Vec::new(),
                abort_permanent_py_pc_by_jit_pc: Vec::new(),
                merge_entry_by_green: Vec::new(),
                loop_header_by_green: Vec::new(),
                dispatch_switch_pc: None,
                dispatch_head_by_jit_pc: Vec::new(),
                pcdep_by_jit_pc: vec![(0, Vec::new())],
                pcdep_after_pops_by_jit_pc: Vec::new(),
                depth_pred_by_jit_pc: vec![(0, 1)],
                depth_trivia_marker_by_jit_pc: vec![(0, Some(1))],
                depth_trivia_pred_by_jit_pc: vec![(0, Some(1))],
                depth_containing_by_jit_pc: Vec::new(),
                pcdep_trivia_marker_by_jit_pc: Vec::new(),
                pcdep_trivia_pred_by_jit_pc: Vec::new(),
                pop_slot_color_by_py_pc: Vec::new(),
                const_ref_trivia_marker_by_jit_pc: Vec::new(),
                const_ref_trivia_pred_by_jit_pc: Vec::new(),
                result_color_trivia_marker_by_jit_pc: Vec::new(),
                result_color_trivia_pred_by_jit_pc: Vec::new(),
                resume_marker_marker_by_jit_pc: Vec::new(),
                resume_marker_pred_by_jit_pc: vec![(0, Some(root_pc))],
                after_residual_marker_marker_by_jit_pc: Vec::new(),
                after_residual_marker_pred_by_jit_pc: Vec::new(),
                result_color_after_residual_marker_by_jit_pc: Vec::new(),
                result_color_after_residual_pred_by_jit_pc: Vec::new(),
                depth_after_residual_marker_by_jit_pc: Vec::new(),
                depth_after_residual_pred_by_jit_pc: Vec::new(),
                after_residual_fallthrough_py_pc_marker_by_jit_pc: Vec::new(),
                after_residual_fallthrough_py_pc_pred_by_jit_pc: Vec::new(),
                has_color_map: false,
                portal_frame_reg: 3,
                portal_ec_reg: 4,
                built_as_portal: true,
                stack_base: 1,
                max_stackdepth: 0,
                const_ref_slots_by_jit_pc: Vec::new(),
                is_drained: true,
            },
            frame.getcode() as *const CodeObject,
            false,
            code_ref,
        ));
        let portal_index = METAINTERP_SD.with(|r| unsafe {
            let ptr = r.borrow_mut().jitcode_for(code_ref, Some(pyjit));
            (*ptr).index
        });

        let mut ctx = TraceCtx::for_test_types(&[Type::Ref, Type::Ref]);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.frame = OpRef::input_arg_ref(0);
        sym.execution_context = OpRef::input_arg_ref(1);
        sym.nlocals = 2;
        sym.valuestackdepth = 2;
        sym.set_concrete_vable_ptr_unrooted(frame_ptr as *mut u8);

        let portal_values = vec![
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
        ];
        let resume_data = majit_metainterp::ResumeDataResult {
            frames: vec![
                RebuiltFrame {
                    jitcode_index: portal_index,
                    pc: root_pc as i32,
                    values: portal_values,
                },
                RebuiltFrame {
                    jitcode_index: helper_index,
                    pc: live_pc,
                    values: helper_values,
                },
            ]
            .into(),
            // [vable, last_instr, pycode, valuestackdepth, debugdata]
            virtualizable_boxes: vec![
                RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef(frame_ptr))),
                RebuiltValue::Const(majit_ir::Const::Int(0)),
                RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef(
                    code_ref as usize,
                ))),
                RebuiltValue::Const(majit_ir::Const::Int(2)),
                RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            ]
            .into(),
            virtualref_values: Vec::new().into(),
            storage: None,
            num_failargs: 0,
            fail_arg_types: Vec::new().into(),
        };

        let mut reader = BridgeVirtualCache::new(4);
        let boxes = <PyreJitState as majit_metainterp::JitState>::consume_vref_and_vable_boxes(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &[],
            &[],
            &mut reader,
        );
        <PyreJitState as majit_metainterp::JitState>::setup_bridge_sym(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &[],
            &[],
            &mut reader,
            &boxes,
        );

        let carrier = ctx
            .take_bridge_inline_carrier()
            .expect("two-section numbering must publish a carrier");
        assert_eq!(
            carrier.recipes.len(),
            1,
            "helper section must become one resume recipe, not NullWCode wipe"
        );
        let recipe = &carrier.recipes[0];
        assert!(
            jitcode_is_transparent_helper(recipe.jitcode_index) || recipe.ctor_tail,
            "innermost recipe must be a helper resume"
        );
        assert!(recipe.code_ptr.is_null());
        assert_eq!(recipe.jitcode_index, helper_index);
        assert_eq!(recipe.jitcode_pc, live_pc);
        assert_eq!(recipe.ctor_tail, ctor_tail);
        let live_boxes = recipe_live_boxes(recipe);
        assert_eq!(live_boxes.len(), helper_banks.total_len());
        assert!(live_boxes.iter().all(|value| !value.is_none()));
        assert!(!reconstructed_callee_recipe_is_portable(recipe));

        let helper_pjc = pyjitcode_for_jitcode_index(helper_index)
            .expect("helper recipe must resolve through the jitcode table");
        assert_eq!(helper_pjc.jitcode.index() as i32, helper_index);
        let entry = resolve_bridge_walk_entry_at(helper_index, live_pc);
        assert!(
            entry.is_some(),
            "helper recipe must select a drive_bridge_frame_subwalk entry"
        );
        if ctor_tail {
            let wrapper = Box::new(JitCode {
                index: portal_index,
                payload: pyjitcode_for_jitcode_index(portal_index).expect("root payload"),
            });
            sym.jitcode = &*wrapper;
            let session = std::cell::RefCell::new(crate::jitcode_dispatch::WalkSession::default());
            let outcome = crate::jitcode_dispatch::drive_bridge_carrier_subwalk(
                &mut ctx,
                None,
                &session,
                &sym,
                root_pc,
                &helper_pjc,
                0,
                0,
                entry.unwrap(),
                &recipe.registers_r,
                &recipe.registers_i,
                &recipe.registers_f,
                &[],
                &[],
                &[],
                &[],
                0,
                OpRef::NONE,
                OpRef::NONE,
                &[],
                None,
            )
            .expect("constructor tail bridge frame")
            .expect("constructor tail return");
            assert!(matches!(
                outcome.0,
                crate::jitcode_dispatch::DispatchOutcome::SubReturn { .. }
            ));
            let resume_position = ctx
                .ops()
                .iter()
                .find(|op| op.opcode == majit_ir::OpCode::GuardNoException)
                .expect("tail check records its exception guard")
                .rd_resume_position();
            let snapshot = ctx.get_snapshot(resume_position).expect("tail snapshot");
            assert_eq!(
                snapshot.frames.len(),
                2,
                "tail guard keeps the paused root and the tail"
            );
            assert_eq!(snapshot.frames[1].jitcode_index as i32, helper_index);
            assert_eq!(
                snapshot.frames[1].boxes.len(),
                1,
                "instance remains live after the init check"
            );
        }
    }

    /// Numbered FOR_ITER + zip helper: the portal dest is null-seeded
    /// (`get_list_of_active_boxes(in_a_call=True)`), the helper recipe
    /// reconstructs at its `-live-`, and `_setup_return_value_r` writes
    /// that dest.
    #[test]
    fn setup_bridge_sym_null_seeds_for_iter_zip_call_result() {
        let _test_gil = crate::TestGilGuard::acquire();
        use crate::jitcode_runtime::insns_opname_to_byte;
        use majit_ir::resumedata::{RebuiltFrame, RebuiltValue};
        use pyre_interpreter::pyframe::PyFrame;

        ensure_test_callbacks();

        let (helper_index, live_pc) = zip_two_tuple_next_helper_index_and_live_pc();
        let helper_banks = frame_liveness_reg_indices_by_bank_from_pc(helper_index, live_pc);
        let helper_values = rebuilt_values_for_banks(&helper_banks);
        assert_eq!(helper_values.len(), helper_banks.total_len());

        let residual_byte = *insns_opname_to_byte()
            .get("residual_call_r_r/iRd>r")
            .expect("`residual_call_r_r/iRd>r` must be in insns table");
        let live_off = crate::state::intern_liveness(&[], &[0, 1, 2, 3, 4], &[])
            .expect("bridge liveness must fit in the shared buffer");
        let mut code = vec![
            residual_byte,
            0x00, // funcptr i0
            0x01, // one ref arg
            0x00,
            0x00,
            0x00, // descr 0
            0x00, // dest r0
        ];
        let portal_live_pc = code.len();
        code.push(crate::state::op_live());
        code.push(live_off as u8);
        code.push((live_off >> 8) as u8);
        let runtime_jc = majit_metainterp::jitcode::JitCode::new("zip_for_iter_portal");
        runtime_jc.set_body(majit_jitcode::jitcode::JitCodeBody {
            code,
            startpoints: Some([0_usize, portal_live_pc].into_iter().collect()),
            c_num_regs_i: 1,
            c_num_regs_r: 5,
            ..Default::default()
        });
        let runtime_jitcode = std::sync::Arc::new(runtime_jc);
        assert_eq!(
            crate::jitcode_dispatch::call_result_register_in(
                runtime_jitcode.code.as_slice(),
                portal_live_pc
            ),
            crate::jitcode_dispatch::CallResultRegister::Reg('r', 0),
            "FOR_ITER post-call -live- names dest color 0"
        );

        let raw_code = compile_exec("for x in y: pass").expect("test code should compile");
        let mut frame = PyFrame::new(raw_code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let code_ref = frame.pycode as *const ();
        let pyjit = std::sync::Arc::new(crate::PyJitCode::from_parts(
            runtime_jitcode,
            crate::PyJitCodeMetadata {
                inline_call_continuations: Vec::new(),
                forward_py_pc_marker_by_jit_pc: Vec::new(),
                forward_py_pc_pred_by_jit_pc: Vec::new(),
                after_residual_call_resume_marker_by_jit_pc: Vec::new(),
                after_residual_call_resume_pred_by_jit_pc: Vec::new(),
                n_py_instrs: 0,
                block_head_py_by_jit_pc: vec![(0, 0)],
                py_floor_by_jit_pc: Vec::new(),
                py_exact_by_jit_pc: Vec::new(),
                abort_permanent_py_pc_by_jit_pc: Vec::new(),
                merge_entry_by_green: Vec::new(),
                loop_header_by_green: Vec::new(),
                dispatch_switch_pc: None,
                dispatch_head_by_jit_pc: Vec::new(),
                pcdep_by_jit_pc: vec![(0, Vec::new())],
                pcdep_after_pops_by_jit_pc: Vec::new(),
                depth_pred_by_jit_pc: vec![(0, 1)],
                depth_trivia_marker_by_jit_pc: vec![(portal_live_pc, Some(1))],
                depth_trivia_pred_by_jit_pc: vec![(0, Some(1))],
                depth_containing_by_jit_pc: Vec::new(),
                pcdep_trivia_marker_by_jit_pc: Vec::new(),
                pcdep_trivia_pred_by_jit_pc: Vec::new(),
                pop_slot_color_by_py_pc: Vec::new(),
                const_ref_trivia_marker_by_jit_pc: Vec::new(),
                const_ref_trivia_pred_by_jit_pc: Vec::new(),
                result_color_trivia_marker_by_jit_pc: Vec::new(),
                result_color_trivia_pred_by_jit_pc: Vec::new(),
                resume_marker_marker_by_jit_pc: Vec::new(),
                resume_marker_pred_by_jit_pc: vec![(0, Some(0))],
                after_residual_marker_marker_by_jit_pc: Vec::new(),
                after_residual_marker_pred_by_jit_pc: Vec::new(),
                result_color_after_residual_marker_by_jit_pc: vec![(0, Some(0))],
                result_color_after_residual_pred_by_jit_pc: Vec::new(),
                depth_after_residual_marker_by_jit_pc: vec![(0, Some(1))],
                depth_after_residual_pred_by_jit_pc: Vec::new(),
                after_residual_fallthrough_py_pc_marker_by_jit_pc: vec![(0, 0)],
                after_residual_fallthrough_py_pc_pred_by_jit_pc: Vec::new(),
                has_color_map: false,
                portal_frame_reg: 3,
                portal_ec_reg: 4,
                built_as_portal: true,
                stack_base: 1,
                max_stackdepth: 0,
                const_ref_slots_by_jit_pc: Vec::new(),
                is_drained: true,
            },
            std::ptr::null(),
            false,
            std::ptr::null(),
        ));
        // from_parts takes ownership of metadata inside Arc; stamp code after.
        let portal_index = METAINTERP_SD.with(|r| unsafe {
            let ptr = r.borrow_mut().jitcode_for(code_ref, Some(pyjit));
            (*ptr).index
        });

        let mut ctx = TraceCtx::for_test_types(&[Type::Ref, Type::Ref]);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.frame = OpRef::input_arg_ref(0);
        sym.execution_context = OpRef::input_arg_ref(1);
        sym.nlocals = 2;
        sym.valuestackdepth = 2;
        sym.set_concrete_vable_ptr_unrooted(frame_ptr as *mut u8);

        let portal_values = vec![
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
        ];
        let resume_data = majit_metainterp::ResumeDataResult {
            frames: vec![
                RebuiltFrame {
                    jitcode_index: portal_index,
                    pc: portal_live_pc as i32,
                    values: portal_values,
                },
                RebuiltFrame {
                    jitcode_index: helper_index,
                    pc: live_pc,
                    values: helper_values,
                },
            ]
            .into(),
            virtualizable_boxes: vec![
                RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef(frame_ptr))),
                RebuiltValue::Const(majit_ir::Const::Int(0)),
                RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef(
                    code_ref as usize,
                ))),
                RebuiltValue::Const(majit_ir::Const::Int(2)),
                RebuiltValue::Const(majit_ir::Const::from_gcref(majit_ir::GcRef::NULL)),
            ]
            .into(),
            virtualref_values: Vec::new().into(),
            storage: None,
            num_failargs: 0,
            fail_arg_types: Vec::new().into(),
        };

        let mut reader = BridgeVirtualCache::new(4);
        let boxes = <PyreJitState as majit_metainterp::JitState>::consume_vref_and_vable_boxes(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &[],
            &[],
            &mut reader,
        );
        <PyreJitState as majit_metainterp::JitState>::setup_bridge_sym(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &[],
            &[],
            &mut reader,
            &boxes,
        );

        let carrier = ctx
            .take_bridge_inline_carrier()
            .expect("two-section numbering must publish a carrier");
        assert_eq!(carrier.recipes.len(), 1);
        let recipe = &carrier.recipes[0];
        assert!(jitcode_is_transparent_helper(recipe.jitcode_index));
        assert_eq!(recipe.jitcode_index, helper_index);
        assert_eq!(recipe.jitcode_pc, live_pc);
        assert!(!reconstructed_callee_recipe_is_portable(recipe));

        struct UnusedCpu;
        impl majit_backend::Backend for UnusedCpu {
            fn compile_loop(
                &self,
                _inputargs: &[majit_ir::InputArgRc],
                _ops: &[majit_ir::OpRc],
                _token: &majit_backend::JitCellToken,
            ) -> Result<majit_backend::AsmInfo, majit_backend::BackendError> {
                unimplemented!("UnusedCpu::compile_loop")
            }
            fn compile_bridge(
                &self,
                _fail_descr: &dyn majit_ir::FailDescr,
                _inputargs: &[majit_ir::InputArgRc],
                _ops: &[majit_ir::OpRc],
                _original_token: &majit_backend::JitCellToken,
            ) -> Result<majit_backend::AsmInfo, majit_backend::BackendError> {
                unimplemented!("UnusedCpu::compile_bridge")
            }
            fn execute_token(
                &self,
                _token: &majit_backend::JitCellToken,
                _args: &[majit_ir::Value],
            ) -> majit_backend::DeadFrame {
                unimplemented!("UnusedCpu::execute_token")
            }
            fn get_latest_descr<'a>(
                &self,
                _frame: &'a majit_backend::DeadFrame,
            ) -> &'a dyn majit_ir::FailDescr {
                unimplemented!("UnusedCpu::get_latest_descr")
            }
            fn get_latest_descr_arc(
                &self,
                _frame: &majit_backend::DeadFrame,
            ) -> std::sync::Arc<dyn majit_ir::descr::Descr> {
                unimplemented!("UnusedCpu::get_latest_descr_arc")
            }
            fn get_int_value(&self, _frame: &majit_backend::DeadFrame, _index: usize) -> i64 {
                unimplemented!("UnusedCpu::get_int_value")
            }
            fn get_value_direct(&self, frame: &majit_backend::DeadFrame, slot: usize) -> i64 {
                self.get_int_value(frame, slot)
            }
            fn get_float_value(&self, _frame: &majit_backend::DeadFrame, _index: usize) -> f64 {
                unimplemented!("UnusedCpu::get_float_value")
            }
            fn get_ref_value(
                &self,
                _frame: &majit_backend::DeadFrame,
                _index: usize,
            ) -> majit_ir::GcRef {
                unimplemented!("UnusedCpu::get_ref_value")
            }
            fn invalidate_loop(&self, _token: &majit_backend::JitCellToken) {
                unimplemented!("UnusedCpu::invalidate_loop")
            }
        }
        let mut cache = BridgeVirtualCache::new(0);
        let helper_recipe = super::reconstruct_inline_recipe(
            &mut ctx,
            &resume_data.frames[1],
            None,
            &resume_data,
            &[],
            &[],
            &UnusedCpu,
            &mut cache,
            false,
            &[],
        )
        .expect("zip helper section must reconstruct as a transparent helper recipe");
        assert_eq!(helper_recipe.jitcode_index, helper_index);
        assert_eq!(helper_recipe.jitcode_pc, live_pc);
        assert!(helper_recipe.code_ptr.is_null());

        // Dest color 0 was null-seeded on the portal section. A non-null
        // helper return writes that color (`_setup_return_value_r`); a
        // null return leaves it null so FOR_ITER takes the end target.
        let pending =
            crate::jitcode_dispatch::call_result_register(portal_index as u32, portal_live_pc);
        assert_eq!(
            pending,
            crate::jitcode_dispatch::CallResultRegister::Reg('r', 0)
        );
        let dest_null = matches!(
            resume_data.frames[0].values.first(),
            Some(RebuiltValue::Const(c)) if c.getref_base() == majit_ir::GcRef::NULL
        );
        assert!(dest_null, "portal pending dest is CONST_NULL on decode");
    }

    /// Strict zip mismatch is a raise in the helper, not a null FOR_ITER
    /// result. `zip_two_tuple_second_stopped` is `inline(never)` so the
    /// zip body `inline_call`s it; the strict arm is `dont_look_inside`
    /// and records as `residual_call`, which a raising residual surfaces
    /// as `SubRaise`.
    #[test]
    fn zip_two_tuple_next_strict_mismatch_is_a_raise() {
        let zip = crate::jitcode_runtime::pathed_jitcode(
            "pyre_interpreter::baseobjspace::zip_two_tuple_next",
        )
        .expect("zip_two_tuple_next must be a discovered jitcode");
        let zip_ops: Vec<&str> = crate::jitcode_runtime::decoded_ops(&zip.code)
            .map(|op| op.opname)
            .collect();
        assert!(
            zip_ops.iter().any(|op| op.starts_with("inline_call_r_r")),
            "second-stopped is an inline_call from zip_two_tuple_next; ops={zip_ops:?}"
        );
        let stopped = crate::jitcode_runtime::pathed_jitcode(
            "pyre_interpreter::baseobjspace::zip_two_tuple_second_stopped",
        )
        .expect("zip_two_tuple_second_stopped must be a discovered jitcode");
        let ops: Vec<&str> = crate::jitcode_runtime::decoded_ops(&stopped.code)
            .map(|op| op.opname)
            .collect();
        assert!(
            ops.iter().any(|op| op.contains("residual_call")
                || op.starts_with("raise")
                || *op == "reraise"),
            "strict mismatch must surface as SubRaise; ops={ops:?}"
        );
    }

    /// `rebuild_state_after_failure` still runs `consume_virtualizable_boxes`
    /// when `framestack` stays empty. An empty frame list must not return
    /// before that payload is applied, and `synchronize_virtualizable` then
    /// writes those boxes onto the live frame (`pyjitpl.py`).
    #[test]
    fn setup_bridge_sym_applies_vable_payload_when_frames_are_empty() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::resumedata::RebuiltValue;
        use pyre_interpreter::pyframe::PyFrame;

        pyre_interpreter::test_hooks::install_hash_hook();
        ensure_test_callbacks();
        let raw_code = compile_exec("None").expect("test code should compile");
        let mut frame = PyFrame::new(raw_code).expect("frame allocation");
        frame.fix_array_ptrs();
        // Compiled-loop leftover on the live frame (pathlib 24-over-23 shape).
        frame.valuestackdepth = 24;
        frame.last_instr = 11;
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let code_ref = frame.pycode as *const ();
        let input_types = [
            Type::Ref,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Int,
            Type::Ref,
        ];
        let mut ctx = TraceCtx::for_test_types(&input_types);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.nlocals = 0;
        sym.valuestackdepth = 1;
        sym.set_concrete_vable_ptr_unrooted(frame_ptr as *mut u8);
        let fail_values = [frame_ptr as i64, 0, 9, code_ref as i64, 4, 0];
        let fail_types = [
            Type::Ref,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Int,
            Type::Ref,
        ];
        let resume_data = majit_metainterp::ResumeDataResult {
            frames: Vec::new().into(),
            virtualizable_boxes: vec![
                RebuiltValue::Box(0, Type::Ref),
                RebuiltValue::Box(2, Type::Int),
                RebuiltValue::Box(3, Type::Ref),
                RebuiltValue::Box(4, Type::Int),
                RebuiltValue::Box(5, Type::Ref),
            ]
            .into(),
            virtualref_values: Vec::new().into(),
            storage: None,
            num_failargs: fail_values.len() as i32,
            fail_arg_types: fail_types.to_vec().into(),
        };
        let mut reader = BridgeVirtualCache::new(4);
        let boxes = <PyreJitState as majit_metainterp::JitState>::consume_vref_and_vable_boxes(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &fail_values,
            &fail_types,
            &mut reader,
        );
        <PyreJitState as majit_metainterp::JitState>::setup_bridge_sym(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &fail_values,
            &fail_types,
            &mut reader,
            &boxes,
        );
        assert_eq!(sym.valuestackdepth, 4);
        assert_eq!(
            frame.valuestackdepth, 4,
            "empty framestack still writes resume valuestackdepth onto the live frame",
        );
        assert_eq!(
            frame.last_instr, 9,
            "empty framestack still writes resume last_instr onto the live frame",
        );
    }

    /// `virtualizable.py write_boxes` writes the consume-pinned identity
    /// (`unwrap_virtualizable_box(virtualizable_boxes[-1])`; pyre stores it
    /// first). `sym.concrete_vable_ptr` is an unrooted copy and may name a
    /// recycled nursery address after two minors; the payload stores must
    /// still land on the consume-pinned frame.
    #[test]
    fn setup_bridge_sym_writes_array_to_consume_pin_when_concrete_vable_unbound() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::resumedata::RebuiltValue;
        use pyre_interpreter::pyframe::PyFrame;

        // Tests run in parallel so bootstrap the GIL here.
        pyre_interpreter::module::thread::ensure_runtime_thread();
        ensure_test_callbacks();
        let code = compile_function_body("def f(x):\n    return x\n");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let code_ref = frame.pycode as *const ();
        let item = w_int_new(41);
        let input_types = [
            Type::Ref,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Ref,
        ];
        let mut ctx = TraceCtx::for_test_types(&input_types);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.nlocals = 1;
        sym.valuestackdepth = 1;
        // Unbound / recycled concrete: bind must take live_vable(0).
        sym.set_concrete_vable_ptr_unrooted(std::ptr::null_mut());
        let fail_values = [frame_ptr as i64, 0, 9, code_ref as i64, 1, 0, item as i64];
        let fail_types = [
            Type::Ref,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Ref,
        ];
        let resume_data = majit_metainterp::ResumeDataResult {
            frames: Vec::new().into(),
            virtualizable_boxes: vec![
                RebuiltValue::Box(0, Type::Ref),
                RebuiltValue::Box(2, Type::Int),
                RebuiltValue::Box(3, Type::Ref),
                RebuiltValue::Box(4, Type::Int),
                RebuiltValue::Box(5, Type::Ref),
                RebuiltValue::Box(6, Type::Ref),
            ]
            .into(),
            virtualref_values: Vec::new().into(),
            storage: None,
            num_failargs: fail_values.len() as i32,
            fail_arg_types: fail_types.to_vec().into(),
        };
        let mut reader = BridgeVirtualCache::new(4);
        let boxes = <PyreJitState as majit_metainterp::JitState>::consume_vref_and_vable_boxes(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &fail_values,
            &fail_types,
            &mut reader,
        );
        <PyreJitState as majit_metainterp::JitState>::setup_bridge_sym(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &fail_values,
            &fail_types,
            &mut reader,
            &boxes,
        );
        assert_eq!(
            concrete_stack_value(frame_ptr, 0),
            Some(item),
            "write_boxes must store the consume-pinned frame, not a null concrete_vable_ptr"
        );
    }

    /// `resume.py` `_prepare` runs `_prepare_pendingfields` once, before
    /// `consume_boxes`; it applies SETFIELD_GC through
    /// `execute_setfield_gc`. An applying reader (`executing: Some`) with a
    /// nonempty pending stream must keep the bridge complete.
    #[test]
    fn prepare_bridge_resume_applies_pending_fields_without_marking_incomplete() {
        let _test_gil = crate::TestGilGuard::acquire();
        ensure_test_callbacks();
        #[repr(C)]
        struct FieldTarget {
            value: i64,
        }
        let mut field_target = FieldTarget { value: 1 };
        let field_descr: majit_ir::DescrRef = std::sync::Arc::new(
            majit_ir::descr::SimpleFieldDescr::new(1, 0, 8, Type::Int, false),
        );
        let tagged = |index| {
            majit_metainterp::resume::tag(index, majit_metainterp::resume::TAGBOX)
                .expect("small fail-argument index is taggable")
        };
        let pending = vec![majit_ir::GuardPendingFieldEntry {
            descr: field_descr,
            item_index: -1,
            target: majit_ir::operand::Operand::None,
            value: majit_ir::operand::Operand::None,
            target_tagged: tagged(0),
            value_tagged: tagged(1),
        }];
        let storage = majit_metainterp::resume::new_resume_storage(
            majit_ir::NumberingRef::from_bytes(&[]),
            vec![],
            vec![],
            pending,
        );
        let fail_values = [&mut field_target as *mut FieldTarget as i64, 9];
        let fail_types = [Type::Ref, Type::Int];
        let resume_data = majit_metainterp::ResumeDataResult {
            frames: Vec::new().into(),
            virtualizable_boxes: Vec::new().into(),
            virtualref_values: Vec::new().into(),
            storage: Some(storage),
            num_failargs: fail_values.len() as i32,
            fail_arg_types: fail_types.to_vec().into(),
        };
        let mut ctx = TraceCtx::for_test_types(&fail_types);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        let allocator = majit_metainterp::resume::NullAllocator;
        let mut reader = BridgeVirtualCache::executing(0, &allocator, &fail_values, &fail_types);
        <PyreJitState as majit_metainterp::JitState>::prepare_bridge_resume(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &fail_values,
            &fail_types,
            &mut reader,
        );
        assert_eq!(field_target.value, 9, "_prepare applies the pending field");
        field_target.value = 1;
        let boxes = <PyreJitState as majit_metainterp::JitState>::consume_vref_and_vable_boxes(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &fail_values,
            &fail_types,
            &mut reader,
        );
        <PyreJitState as majit_metainterp::JitState>::setup_bridge_sym(
            &mut sym,
            &mut ctx,
            &resume_data,
            None,
            &fail_values,
            &fail_types,
            &mut reader,
            &boxes,
        );
        assert!(
            !ctx.bridge_replay_incomplete(),
            "ResumeDataBoxReader applies pending fields; the bridge stays complete"
        );
        assert_eq!(
            field_target.value, 1,
            "consume_boxes does not apply them again"
        );
    }

    /// BoxReader `_prepare` is `_prepare_virtuals` (cache only) then
    /// `_prepare_pendingfields`. `getvirtual_ptr` materializes the virtual a
    /// pending field names; Empty holes and unnamed nonempty `rd_virtuals`
    /// entries stay unset. `force_all_virtuals` is not this path.
    #[test]
    fn prepare_bridge_resume_materializes_only_named_virtuals() {
        let _test_gil = crate::TestGilGuard::acquire();
        ensure_test_callbacks();
        #[repr(C)]
        struct FieldTarget {
            value: i64,
        }
        let mut field_target = FieldTarget { value: 1 };
        let field_descr: majit_ir::DescrRef = std::sync::Arc::new(
            majit_ir::descr::SimpleFieldDescr::new(1, 0, 8, Type::Int, false),
        );
        let tagged_box = |index| {
            majit_metainterp::resume::tag(index, majit_metainterp::resume::TAGBOX)
                .expect("small fail-argument index is taggable")
        };
        let tagged_virtual = |index| {
            majit_metainterp::resume::tag(index, majit_metainterp::resume::TAGVIRTUAL)
                .expect("small virtual index is taggable")
        };
        let tag_int = |value: i32| {
            majit_metainterp::resume::tag(value, majit_metainterp::resume::TAGINT)
                .expect("small TAGINT is taggable")
        };
        let named = std::rc::Rc::new(majit_ir::RdVirtualInfo::VRawSliceInfo {
            offset: 7,
            fieldnums: vec![tag_int(5)],
        });
        let unnamed = std::rc::Rc::new(majit_ir::RdVirtualInfo::VRawSliceInfo {
            offset: 99,
            fieldnums: vec![tag_int(1)],
        });
        let virtuals = vec![
            named,
            std::rc::Rc::new(majit_ir::RdVirtualInfo::Empty),
            unnamed,
        ];
        let pending = vec![majit_ir::GuardPendingFieldEntry {
            descr: field_descr,
            item_index: -1,
            target: majit_ir::operand::Operand::None,
            value: majit_ir::operand::Operand::None,
            target_tagged: tagged_box(0),
            value_tagged: tagged_virtual(0),
        }];
        let storage = majit_metainterp::resume::new_resume_storage(
            majit_ir::NumberingRef::from_bytes(&[]),
            vec![],
            virtuals.clone(),
            pending,
        );
        let fail_values = [&mut field_target as *mut FieldTarget as i64];
        let fail_types = [Type::Ref];
        let resume_data = majit_metainterp::ResumeDataResult {
            frames: Vec::new().into(),
            virtualizable_boxes: Vec::new().into(),
            virtualref_values: Vec::new().into(),
            storage: Some(storage),
            num_failargs: fail_values.len() as i32,
            fail_arg_types: fail_types.to_vec().into(),
        };
        let mut ctx = TraceCtx::for_test_types(&fail_types);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        assert!(ctx.bridge_virtual_op(0).is_none());
        assert!(ctx.bridge_virtual_op(1).is_none());
        assert!(ctx.bridge_virtual_op(2).is_none());
        <PyreJitState as majit_metainterp::JitState>::prepare_bridge_resume(
            &mut sym,
            &mut ctx,
            &resume_data,
            Some(&virtuals),
            &fail_values,
            &fail_types,
            &mut BridgeVirtualCache::new(4),
        );
        assert_eq!(ctx.bridge_virtual_op(0), Some(OpRef::const_int(12)));
        assert!(
            ctx.bridge_virtual_op(1).is_none(),
            "Empty hole stays unset; BoxReader `_prepare` never names it"
        );
        assert!(
            ctx.bridge_virtual_op(2).is_none(),
            "unnamed nonempty virtual stays unset until TAGVIRTUAL / pending decode"
        );
        assert_eq!(field_target.value, 12);
    }

    /// `ResumeDataBoxReader.virtuals_cache` is created in `_prepare_virtuals`
    /// and reused by a later TAGVIRTUAL `getvirtual_ptr`. `allocate()` runs
    /// setfields once; `setup_bridge_sym` must not SETFIELD a second
    /// `wrappeditems` array.
    #[test]
    fn setup_bridge_sym_reuses_prepare_virtuals_cache_on_later_tagvirtual() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::resumedata::RebuiltValue;

        ensure_test_callbacks();
        #[repr(C)]
        struct FieldTarget {
            value: i64,
        }
        let mut field_target = FieldTarget { value: 0 };
        let field: std::sync::Arc<dyn majit_ir::FieldDescr> = std::sync::Arc::new(
            majit_ir::descr::SimpleFieldDescr::new(0, 0, 8, Type::Ref, false),
        );
        let size_descr: majit_ir::DescrRef = std::sync::Arc::new(
            majit_ir::descr::SimpleSizeDescr::new(0, 16, 0)
                .with_all_fielddescrs(vec![field.clone()]),
        );
        let pending_descr: majit_ir::DescrRef = std::sync::Arc::new(
            majit_ir::descr::SimpleFieldDescr::new(1, 0, 8, Type::Ref, false),
        );
        let tagged_box = |index| {
            majit_metainterp::resume::tag(index, majit_metainterp::resume::TAGBOX)
                .expect("small fail-argument index is taggable")
        };
        let tagged_virtual = |index| {
            majit_metainterp::resume::tag(index, majit_metainterp::resume::TAGVIRTUAL)
                .expect("small virtual index is taggable")
        };
        let virtuals = vec![std::rc::Rc::new(majit_ir::RdVirtualInfo::VirtualInfo {
            descr: Some(size_descr),
            type_id: 0,
            known_class: None,
            fielddescrs: vec![majit_ir::FieldDescrInfo {
                index: 0,
                offset: 0,
                field_type: Type::Ref,
                field_size: 8,
            }],
            fieldnums: vec![majit_ir::resumedata::NULLREF],
            descr_size: 16,
        })];
        let pending = vec![majit_ir::GuardPendingFieldEntry {
            descr: pending_descr,
            item_index: -1,
            target: majit_ir::operand::Operand::None,
            value: majit_ir::operand::Operand::None,
            target_tagged: tagged_box(0),
            value_tagged: tagged_virtual(0),
        }];
        let storage = majit_metainterp::resume::new_resume_storage(
            majit_ir::NumberingRef::from_bytes(&[]),
            vec![],
            virtuals.clone(),
            pending,
        );
        let fail_values = [&mut field_target as *mut FieldTarget as i64];
        let fail_types = [Type::Ref];
        let resume_data = majit_metainterp::ResumeDataResult {
            frames: Vec::new().into(),
            virtualizable_boxes: Vec::new().into(),
            virtualref_values: Vec::new().into(),
            storage: Some(storage),
            num_failargs: fail_values.len() as i32,
            fail_arg_types: fail_types.to_vec().into(),
        };
        let mut ctx = TraceCtx::for_test_types(&fail_types);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        // One reader for `_prepare` and the later fill, as `start_bridge_tracing` builds it.
        let mut reader = BridgeVirtualCache::new(virtuals.len());
        <PyreJitState as majit_metainterp::JitState>::prepare_bridge_resume(
            &mut sym,
            &mut ctx,
            &resume_data,
            Some(&virtuals),
            &fail_values,
            &fail_types,
            &mut reader,
        );
        let first = ctx
            .bridge_virtual_op(0)
            .expect("pending TAGVIRTUAL allocate()s once");
        assert_eq!(reader.get_any(0), Some(first));
        let ops_after_prepare = ctx.num_ops();
        let mut resume_later = resume_data.clone();
        resume_later.virtualref_values =
            vec![RebuiltValue::Virtual(0), RebuiltValue::Box(0, Type::Ref)].into();
        let boxes = <PyreJitState as majit_metainterp::JitState>::consume_vref_and_vable_boxes(
            &mut sym,
            &mut ctx,
            &resume_later,
            Some(&virtuals),
            &fail_values,
            &fail_types,
            &mut reader,
        );
        let virtualref_boxes: Vec<(OpRef, usize)> = boxes
            .virtualref_boxes
            .iter()
            .map(|&(op, val)| (op, super::value_to_usize(&val)))
            .collect();
        majit_metainterp::reconnect_virtualrefs(&mut ctx, virtualref_boxes, &reader);
        <PyreJitState as majit_metainterp::JitState>::setup_bridge_sym(
            &mut sym,
            &mut ctx,
            &resume_later,
            Some(&virtuals),
            &fail_values,
            &fail_types,
            &mut reader,
            &boxes,
        );
        assert_eq!(ctx.bridge_virtual_op(0), Some(first));
        assert_eq!(
            ctx.num_ops(),
            ops_after_prepare,
            "later TAGVIRTUAL is a virtuals_cache hit; allocate() must not SETFIELD again"
        );
    }

    /// Recording-only `getvirtual_ptr` parks an `OpRef` without a concrete.
    /// The reader was constructed with the object the DirectReader
    /// allocated (`BridgeVirtualCache::recording`'s `all_virtuals`); a
    /// later TAGVIRTUAL must return that object, not `Value::Void`.
    #[test]
    fn setup_bridge_sym_recovers_direct_reader_object_on_recording_only_hit() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_ir::resumedata::RebuiltValue;

        ensure_test_callbacks();
        #[repr(C)]
        struct FieldTarget {
            value: i64,
        }
        let mut field_target = FieldTarget { value: 0 };
        let field: std::sync::Arc<dyn majit_ir::FieldDescr> = std::sync::Arc::new(
            majit_ir::descr::SimpleFieldDescr::new(0, 0, 8, Type::Ref, false),
        );
        let size_descr: majit_ir::DescrRef = std::sync::Arc::new(
            majit_ir::descr::SimpleSizeDescr::new(0, 16, 0)
                .with_all_fielddescrs(vec![field.clone()]),
        );
        let pending_descr: majit_ir::DescrRef = std::sync::Arc::new(
            majit_ir::descr::SimpleFieldDescr::new(1, 0, 8, Type::Ref, false),
        );
        let tagged_box = |index| {
            majit_metainterp::resume::tag(index, majit_metainterp::resume::TAGBOX)
                .expect("small fail-argument index is taggable")
        };
        let tagged_virtual = |index| {
            majit_metainterp::resume::tag(index, majit_metainterp::resume::TAGVIRTUAL)
                .expect("small virtual index is taggable")
        };
        let virtuals = vec![std::rc::Rc::new(majit_ir::RdVirtualInfo::VirtualInfo {
            descr: Some(size_descr),
            type_id: 0,
            known_class: None,
            fielddescrs: vec![majit_ir::FieldDescrInfo {
                index: 0,
                offset: 0,
                field_type: Type::Ref,
                field_size: 8,
            }],
            fieldnums: vec![majit_ir::resumedata::NULLREF],
            descr_size: 16,
        })];
        let pending = vec![majit_ir::GuardPendingFieldEntry {
            descr: pending_descr,
            item_index: -1,
            target: majit_ir::operand::Operand::None,
            value: majit_ir::operand::Operand::None,
            target_tagged: tagged_box(0),
            value_tagged: tagged_virtual(0),
        }];
        let storage = majit_metainterp::resume::new_resume_storage(
            majit_ir::NumberingRef::from_bytes(&[]),
            vec![],
            virtuals.clone(),
            pending,
        );
        let fail_values = [&mut field_target as *mut FieldTarget as i64];
        let fail_types = [Type::Ref];
        let resume_data = majit_metainterp::ResumeDataResult {
            frames: Vec::new().into(),
            virtualizable_boxes: Vec::new().into(),
            virtualref_values: Vec::new().into(),
            storage: Some(storage),
            num_failargs: fail_values.len() as i32,
            fail_arg_types: fail_types.to_vec().into(),
        };
        let mut ctx = TraceCtx::for_test_types(&fail_types);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        let direct_object = majit_ir::GcRef(&mut field_target as *mut FieldTarget as usize);
        let mut reader = BridgeVirtualCache::recording(
            virtuals.len(),
            &[Some(direct_object)],
            &fail_values,
            &fail_types,
        );
        <PyreJitState as majit_metainterp::JitState>::prepare_bridge_resume(
            &mut sym,
            &mut ctx,
            &resume_data,
            Some(&virtuals),
            &fail_values,
            &fail_types,
            &mut reader,
        );
        let first = ctx
            .bridge_virtual_op(0)
            .expect("pending TAGVIRTUAL allocate()s once");
        let ops_after_prepare = ctx.num_ops();
        let mut resume_later = resume_data.clone();
        resume_later.virtualref_values =
            vec![RebuiltValue::Virtual(0), RebuiltValue::Box(0, Type::Ref)].into();
        let boxes = <PyreJitState as majit_metainterp::JitState>::consume_vref_and_vable_boxes(
            &mut sym,
            &mut ctx,
            &resume_later,
            Some(&virtuals),
            &fail_values,
            &fail_types,
            &mut reader,
        );
        let virtualref_boxes: Vec<(OpRef, usize)> = boxes
            .virtualref_boxes
            .iter()
            .map(|&(op, val)| (op, super::value_to_usize(&val)))
            .collect();
        majit_metainterp::reconnect_virtualrefs(&mut ctx, virtualref_boxes, &reader);
        <PyreJitState as majit_metainterp::JitState>::setup_bridge_sym(
            &mut sym,
            &mut ctx,
            &resume_later,
            Some(&virtuals),
            &fail_values,
            &fail_types,
            &mut reader,
            &boxes,
        );
        assert_eq!(ctx.bridge_virtual_op(0), Some(first));
        assert_eq!(
            ctx.num_ops(),
            ops_after_prepare,
            "later TAGVIRTUAL is a virtuals_cache hit; allocate() must not SETFIELD again"
        );
        assert_eq!(
            reader.get_concrete_ptr(0),
            Some(direct_object),
            "getvirtual_ptr cache holds the DirectReader Box"
        );
    }

    #[test]
    fn bridge_semantic_maps_keep_width_but_drop_pcdep_at_non_live_jitcode_offset() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_interpreter::pyframe::PyFrame;

        pyre_interpreter::test_hooks::install_hash_hook();
        ensure_test_callbacks();

        let raw_code = compile_exec("x = 1").expect("test code should compile");
        let frame = PyFrame::new(raw_code).expect("frame allocation");
        let code_ref = frame.pycode as *const ();

        // A CALL/residual operation start can be a valid JitCode coordinate
        // without being a `-live-`-anchored decode point.  The codewriter still
        // publishes containing-depth and pcdep sidecars for that coordinate.
        // The static width remains usable, but pcdep describes the register
        // stream consumed by get_current_position_info; without a live marker
        // at pc=9 that stream cannot be decoded and the map must be dropped.
        let mut metadata = crate::PyJitCodeMetadata::degenerate();
        metadata.depth_containing_by_jit_pc = vec![(0, 4)];
        metadata.pcdep_by_jit_pc = vec![(0, vec![(1, 7, 3)])];
        metadata.has_color_map = true;
        metadata.is_drained = true;
        let pyjit = std::sync::Arc::new(crate::PyJitCode::from_parts(
            std::sync::Arc::new(majit_metainterp::jitcode::JitCode::default()),
            metadata,
            std::ptr::null(),
            false,
            std::ptr::null(),
        ));
        let jitcode_index = METAINTERP_SD.with(|r| unsafe {
            let ptr = r.borrow_mut().jitcode_for(code_ref, Some(pyjit));
            (*ptr).index
        });

        let maps = bridge_semantic_maps_from_jitcode_pc(jitcode_index, 9);
        assert_eq!(maps.stack_depth_at_pc, 4);
        assert!(maps.pcdep_entries.is_empty());
    }

    #[test]
    fn pop_dest_colors_do_not_overlay_opcode_entry_locals() {
        let _test_gil = crate::TestGilGuard::acquire();
        // CALL opcode-entry pcdep: color 0 owns local `heap`, color 1 owns
        // local `pos`. After `emit_popvalue_ref` those colors hold dests
        // (color 1 is PUSH_NULL). Predecessor pcdep at the after-pops
        // `-live-` still names the locals; overlay must not write dests
        // there (`jtransform.py handle_regular_call`).
        let pcdep = [(1u8, 0u16, 0u16), (1, 1, 1)];
        let pop_dests = [0u16, 1, 4];
        let nlocals = 7;
        let stack_only = 0;
        assert!(
            overlay_heap_slots_for_reg_color(nlocals, stack_only, &pcdep, &pop_dests, true, 1)
                .is_empty()
        );
        assert!(
            overlay_heap_slots_for_reg_color(nlocals, stack_only, &pcdep, &pop_dests, true, 0)
                .is_empty()
        );
        // Locals stay with the vable (`write_from_resume_data_partial`);
        // opcode-entry pcdep naming a local is not an overlay slot.
        assert!(
            overlay_heap_slots_for_reg_color(nlocals, stack_only, &pcdep, &[], true, 1).is_empty()
        );
        // Interior leftover dests: dest-hide is still dest colors only.
        // A non-dest color (0) whose predecessor pcdep names local `cls`
        // does not overlay that local (`consume_boxes` keeps the temp in
        // `registers_r[index]`).
        let leftover_one = [1u16];
        let cls_pcdep = [(1u8, 0u16, 3u16), (1, 1, 1)];
        assert!(
            overlay_heap_slots_for_reg_color(6, 2, &cls_pcdep, &leftover_one, false, 0).is_empty()
        );
        assert!(overlay_interior_leftover_skips_nonnull_local(false, true));
        assert!(!overlay_interior_leftover_skips_nonnull_local(true, true));
        assert!(!overlay_interior_leftover_skips_nonnull_local(false, false));
        assert!(overlay_heap_slots_for_reg_color(6, 2, &cls_pcdep, &[], true, 0).is_empty());
        // A color that still names a local does not overlay that local
        // (`write_from_resume_data_partial`). Its operand-stack copy at an
        // exact resume coordinate does (`leftover_store_operand_from_color`
        // `slot < stack_base`).
        let stack_and_local = [(1u8, 2u16, 3u16), (1, 2, 7)];
        assert_eq!(
            overlay_heap_slots_for_reg_color(6, 2, &stack_and_local, &leftover_one, false, 2),
            vec![7]
        );
        // Operand-stack slots of a stack-only non-dest color still overlay
        // when the resume coordinate is exact (opcode-entry / marker).
        let stack_only_pcdep = [(1u8, 2u16, 7u16)];
        assert_eq!(
            overlay_heap_slots_for_reg_color(6, 2, &stack_only_pcdep, &leftover_one, false, 2),
            vec![7]
        );
        // Leftover interior: no exact pcdep, so overlay is empty even for
        // a stack-only color (`overlay_pcdep_at` / `consume_boxes`).
        assert!(overlay_heap_slots_for_reg_color(6, 2, &[], &leftover_one, false, 2).is_empty());
        // Opcode-entry dest colors still hold the pre-pop operands; their
        // stack copies overlay (`leftover_store_operand_from_color`).
        // After-pops dest colors are registers: fallthrough pcdep still
        // names a live operand below the call, and overlaying there swaps
        // slots (`len(self._entries)` seeing `_Dir`).
        let stack_pcdep = [(1u8, 1u16, 8u16)];
        assert_eq!(
            overlay_heap_slots_for_reg_color(nlocals, 2, &stack_pcdep, &pop_dests, false, 1),
            vec![8]
        );
        assert!(
            overlay_heap_slots_for_reg_color(nlocals, 2, &stack_pcdep, &pop_dests, true, 1)
                .is_empty()
        );
        // Encode-side analog: after-pops dest color 1 must not name local
        // `pos` or a fallthrough stack slot. Opcode-entry still does.
        assert_eq!(
            snapshot_ref_slot_for_reg_color(nlocals, stack_only, &pcdep, &pop_dests, true, 1),
            None
        );
        assert_eq!(
            snapshot_ref_slot_for_reg_color(nlocals, 2, &stack_pcdep, &pop_dests, true, 1),
            None
        );
        assert_eq!(
            snapshot_ref_slot_for_reg_color(nlocals, stack_only, &pcdep, &pop_dests, false, 1),
            Some(1)
        );
        // Reconstruct inverse: dest color 1 never takes a frame-array slot.
        assert!(!reconstructed_local_may_seed_color(
            1, nlocals, 1, &pop_dests
        ));
        assert!(!reconstructed_local_may_seed_color(
            0, nlocals, 0, &pop_dests
        ));
        assert!(reconstructed_local_may_seed_color(1, nlocals, 1, &[]));
        assert!(!reconstructed_local_may_seed_color(
            8, nlocals, 1, &pop_dests
        ));
        // A leftover dest / unboxed hole is NULL. Overlay must not store
        // it into a reconstructed local (`write_from_resume_data_partial`).
        assert!(!overlay_ref_may_write_local(majit_ir::GcRef::NULL));
        assert!(!overlay_ref_may_write_local(majit_ir::GcRef::NO_CONCRETE));
        assert!(overlay_ref_may_write_local(majit_ir::GcRef(0x1000)));
    }

    #[test]
    fn sync_inlined_section_heap_frame_keeps_restored_vsd_when_overlay_pcdep_depth_is_zero() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_interpreter::pyframe::PyFrame;

        pyre_interpreter::test_hooks::install_hash_hook();
        ensure_test_callbacks();

        let module =
            compile_exec("def f(x):\n    return x + x\n").expect("test code should compile");
        let code = module
            .constants
            .iter()
            .find_map(|constant| match constant {
                ConstantData::Code { code } if code.obj_name.as_str() == "f" => {
                    Some((**code).clone())
                }
                _ => None,
            })
            .expect("test source should contain function code");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let nlocals = concrete_nlocals(frame_ptr).expect("frame nlocals");
        let stack_cap = concrete_frame_array_len(frame_ptr)
            .expect("frame array")
            .saturating_sub(nlocals);
        assert!(
            stack_cap >= 2,
            "fixture needs two operand slots (nlocals={nlocals} cap={stack_cap})"
        );
        let restored_vsd = nlocals + 2;
        let _root = pyre_object::gc_roots::push_roots();
        let iter0 = pyre_object::gc_roots::pin_root(w_int_new(11));
        let iter1 = pyre_object::gc_roots::pin_root(w_int_new(22));
        store_live_frame_array_slot(
            frame_ptr,
            nlocals,
            majit_ir::Value::Ref(majit_ir::GcRef(iter0 as usize)),
        );
        store_live_frame_array_slot(
            frame_ptr,
            nlocals + 1,
            majit_ir::Value::Ref(majit_ir::GcRef(iter1 as usize)),
        );
        store_live_frame_static_int(frame_ptr, 2, restored_vsd as i64);
        assert_eq!(concrete_stack_depth(frame_ptr), Some(restored_vsd));

        let mut metadata = crate::PyJitCodeMetadata::degenerate();
        metadata.pcdep_trivia_marker_by_jit_pc = vec![(
            0,
            vec![(1, 3, nlocals as u16), (1, 4, (nlocals + 1) as u16)],
        )];
        metadata.depth_pred_by_jit_pc = vec![(0, 0)];
        metadata.depth_containing_by_jit_pc = vec![(0, 0)];
        metadata.is_drained = true;
        let pyjit = std::sync::Arc::new(crate::PyJitCode::from_parts(
            std::sync::Arc::new(majit_metainterp::jitcode::JitCode::default()),
            metadata,
            std::ptr::null(),
            false,
            std::ptr::null(),
        ));
        let jitcode_index = METAINTERP_SD.with(|r| unsafe {
            let ptr = r
                .borrow_mut()
                .jitcode_for(frame.pycode as *const (), Some(pyjit));
            (*ptr).index
        });
        assert!(
            !overlay_pcdep_at(jitcode_index, 0).is_empty(),
            "exact coordinate must have non-empty pcdep"
        );
        let maps = bridge_semantic_maps_at_with_jitcode_pc(jitcode_index, Some(0), 0);
        assert_eq!(maps.stack_depth_at_pc, 0);
        let banks = frame_liveness_reg_indices_by_bank_from_pc(jitcode_index, 0);
        assert_eq!(
            banks.total_len(),
            0,
            "empty JitCode has no live banks; empty values must enter overlay"
        );

        sync_inlined_section_heap_frame(jitcode_index, 0, frame_ptr, &[]);
        assert_eq!(concrete_stack_depth(frame_ptr), Some(restored_vsd));
        let slot0 = concrete_stack_value(frame_ptr, nlocals).expect("operand 0");
        let slot1 = concrete_stack_value(frame_ptr, nlocals + 1).expect("operand 1");
        assert!(unsafe { is_int(slot0) });
        assert!(unsafe { is_int(slot1) });
        assert_eq!(unsafe { w_int_get_value(slot0) }, 11);
        assert_eq!(unsafe { w_int_get_value(slot1) }, 22);
    }

    #[test]
    fn test_close_loop_args_preserves_ec_between_frame_and_virtualizable_header() {
        let _test_gil = crate::TestGilGuard::acquire();
        ensure_test_callbacks();
        let input_types = [
            Type::Ref, // frame
            Type::Ref, // ec
            Type::Int, // next_instr
            Type::Ref, // pycode
            Type::Int, // valuestackdepth
            Type::Ref, // debugdata
            Type::Ref, // local0
            Type::Ref, // stack0
            Type::Ref, // stack1
        ];
        let mut ctx = TraceCtx::for_test_types(&input_types);

        // The vable static-field types come from `virtualizable_gen.rs`'s
        // `inputargs` annotations: int/ref/int/ref.
        // Mint typed `OpRef::input_arg_*` variants matching
        // those tags so variant-aware Eq (`OpRef`'s `PartialEq`) lines up
        // with what the production `init_vable_indices` produces.
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.execution_context = OpRef::input_arg_ref(1);
        sym.nlocals = 1;
        sym.valuestackdepth = 3;
        sym.vable_last_instr = OpRef::input_arg_int(2);
        sym.vable_pycode = OpRef::input_arg_ref(3);
        sym.vable_valuestackdepth = OpRef::input_arg_int(4);
        sym.vable_debugdata = OpRef::input_arg_ref(5);
        // local0 / stack0 / stack1 are Ref-typed per `symbolic_local_types`
        // / `symbolic_stack_types` below — the macro mints the matching
        // `InputArgRef` variant.
        sym.registers_r.replace(vec![
            OpRef::input_arg_ref(6),
            OpRef::input_arg_ref(7),
            OpRef::input_arg_ref(8),
        ]);
        sym.symbolic_local_types = vec![Type::Ref];
        sym.symbolic_stack_types = vec![Type::Ref, Type::Ref];
        sym.concrete_stack = vec![ConcreteValue::Null, ConcreteValue::Null];
        // Bind a populated jitcode with a real PyCode so the
        // close_loop_args_at snapshot encoder (trace_opcode.rs) reads
        // code.varnames/ncells/max_stackdepth instead of null-derefing. No
        // frame here, so build a standalone wrapper (pattern B). The three
        // live Ref colors map to local0/stack0/stack1 in registers_r.
        let code = compile_exec("len(x)").expect("test code should compile");
        let w_code =
            pyre_interpreter::w_code_new(Box::into_raw(Box::new(code.clone())) as *const ())
                .unwrap() as *const ();
        let jc_ptr = bind_real_jitcode(&mut sym, w_code, &[], &[0, 1, 2], &[]);

        let mut state = MIFrame {
            ctx: &mut ctx,
            sym: &mut sym,
            fallthrough_pc: 0,
            pending_result_stack_idx: None,
            pending_result_type: None,
            pending_inline_frame: None,
            residual_call_pc: None,
            loop_close_marker_jit_pc: None,
            loop_close_registers_r: Vec::new(),
            close_merge_point_vsd: None,
            orgpc: 0,
            concrete_frame_addr: 0,
            pre_opcode_registers_r: None,
            pre_opcode_semantic_depth: None,
        };

        let jump_args =
            state.with_ctx(|this, ctx| this.close_loop_args_at(ctx, None, None, &[], true));

        assert_eq!(jump_args.len(), 9);
        assert_eq!(jump_args[0], OpRef::input_arg_ref(0));
        assert_eq!(jump_args[1], OpRef::input_arg_ref(1));
        assert_eq!(
            &jump_args[6..],
            &[
                OpRef::input_arg_ref(6),
                OpRef::input_arg_ref(7),
                OpRef::input_arg_ref(8)
            ]
        );
        assert_eq!(state.sym().execution_context, OpRef::input_arg_ref(1));

        unsafe {
            let _ = Box::from_raw(jc_ptr);
        }
    }

    #[test]
    fn test_close_loop_args_uses_full_root_virtualizable_array_capacity() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_interpreter::pyframe::PyFrame;

        pyre_interpreter::test_hooks::install_hash_hook();
        ensure_test_callbacks();
        let code = compile_exec("len(x)").expect("test code should compile");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        locals_w_mut!(frame)[0] = w_int_new(41);
        locals_w_mut!(frame)[1] = w_int_new(7);
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let array_len =
            concrete_frame_array_len(frame_ptr).expect("frame should expose locals_cells_stack_w");
        assert!(
            array_len >= 2,
            "test frame must have stack capacity beyond nlocals"
        );

        let n = crate::virtualizable_gen::NUM_SCALAR_INPUTARGS;
        let mut input_types = vec![
            Type::Ref, // frame
            Type::Ref, // ec
            Type::Int, // next_instr
            Type::Ref, // pycode
            Type::Int, // valuestackdepth
            Type::Ref, // debugdata
        ];
        input_types.extend(std::iter::repeat(Type::Ref).take(array_len));
        let mut ctx = TraceCtx::for_test_types(&input_types);

        // Mint typed `OpRef::input_arg_*` matching each `input_types`
        // slot — production `init_vable_indices` (over
        // `virtualizable_gen.rs`'s `inputargs`) always selects `InputArgInt`
        // / `InputArgRef` (resoperation.py/739) per the static-field
        // tag, so variant-aware Eq (`OpRef`'s `PartialEq`) requires the
        // matching variant here too.
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.execution_context = OpRef::input_arg_ref(1);
        sym.nlocals = 1;
        sym.valuestackdepth = 1;
        sym.vable_last_instr = OpRef::input_arg_int(2);
        sym.vable_pycode = OpRef::input_arg_ref(3);
        sym.vable_valuestackdepth = OpRef::input_arg_int(4);
        sym.vable_debugdata = OpRef::input_arg_ref(5);
        sym.frame_w_globals = ctx.const_ref(frame.get_w_globals() as usize as i64);
        sym.registers_r.replace(vec![OpRef::input_arg_ref(6)]);
        sym.symbolic_local_types = vec![Type::Ref];
        sym.symbolic_stack_types = Vec::new();
        sym.set_concrete_vable_ptr_unrooted(frame_ptr as *mut u8);
        // Bind a populated jitcode (real PyCode = frame.pycode) so
        // any sym.jitcode/payload read is well-formed; the single live Ref
        // color 0 maps to local0 in registers_r.
        let jc_ptr = bind_real_jitcode(&mut sym, frame.pycode, &[], &[0], &[]);
        // Seed ctx.virtualizable_array_lengths with the full root array
        // capacity so close_loop_args' target_array_capacity equals the
        // concrete array length (the nlocals+stack_only fallback would only
        // yield 1). Empty input_values leaves InputArg boxes unstamped; the
        // non-owner path then reads local0 from registers_r and PY_NULLs the
        // dead stack tail (trace_opcode.rs).
        seed_virtualizable_boxes(
            &mut ctx,
            OpRef::input_arg_ref(0),
            majit_ir::Value::Ref(majit_ir::GcRef(frame_ptr)),
            &[
                OpRef::input_arg_int(2),
                OpRef::input_arg_ref(3),
                OpRef::input_arg_int(4),
                OpRef::input_arg_ref(5),
            ],
            &[OpRef::input_arg_ref(6)],
            array_len,
            &[],
            std::ptr::null(),
        );

        let mut state = MIFrame {
            ctx: &mut ctx,
            sym: &mut sym,
            fallthrough_pc: 0,
            pending_result_stack_idx: None,
            pending_result_type: None,
            pending_inline_frame: None,
            residual_call_pc: None,
            loop_close_marker_jit_pc: None,
            loop_close_registers_r: Vec::new(),
            close_merge_point_vsd: None,
            orgpc: 0,
            concrete_frame_addr: frame_ptr,
            pre_opcode_registers_r: None,
            pre_opcode_semantic_depth: None,
        };

        let jump_args =
            state.with_ctx(|this, ctx| this.close_loop_args_at(ctx, None, None, &[], true));

        assert_eq!(
            jump_args.len(),
            n + array_len,
            "root close_loop_args must carry full virtualizable array capacity"
        );
        assert!(
            jump_args[n..].iter().all(|arg| !arg.is_none()),
            "full-capacity root jump args must materialize missing stack slots"
        );

        unsafe {
            let _ = Box::from_raw(jc_ptr);
        }
    }

    /// `init_symbolic` must not replace `initialize_virtualizable`'s
    /// `read_boxes` layout with the live valuestackdepth prefix. That shrink
    /// left `append_virtualizable_boxes` one slot short of the LABEL
    /// registered from `inputarg_types`.
    #[test]
    fn init_symbolic_does_not_shrink_an_already_seeded_virtualizable_array() {
        let _test_gil = crate::TestGilGuard::acquire();
        ensure_test_callbacks();
        // Seed a full `read_boxes` layout, then call init_symbolic with no
        // concrete frame so the live_prefix fallback would be 0.
        let array_len = 8;
        let mut input_types = vec![
            Type::Ref,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Int,
            Type::Ref,
        ];
        input_types.extend(std::iter::repeat(Type::Ref).take(array_len));
        let mut ctx = TraceCtx::for_test_types(&input_types);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.become_active_vable_owner();
        let array_items: Vec<OpRef> = (0..array_len)
            .map(|i| OpRef::input_arg_ref(6 + i as u32))
            .collect();
        seed_virtualizable_boxes(
            &mut ctx,
            OpRef::input_arg_ref(0),
            majit_ir::Value::Ref(majit_ir::GcRef(0x1000)),
            &[
                OpRef::input_arg_int(2),
                OpRef::input_arg_ref(3),
                OpRef::input_arg_int(4),
                OpRef::input_arg_ref(5),
            ],
            &array_items,
            array_len,
            &[],
            std::ptr::null(),
        );
        let seeded = ctx.virtualizable_boxes_len();
        // concrete_frame=0: array_len would fall back to live_prefix=0
        // without keeping the already-seeded layout.
        sym.init_symbolic(&mut ctx, 0);
        assert_eq!(
            ctx.virtualizable_boxes_len(),
            seeded,
            "init_symbolic must not shrink initialize_virtualizable's read_boxes layout"
        );
        assert_eq!(
            ctx.virtualizable_array_lengths()
                .map(|l| l.iter().copied().sum::<usize>()),
            Some(array_len),
        );
        assert_eq!(
            ctx.virtualizable_data_boxes().len(),
            crate::virtualizable_gen::NUM_VABLE_SCALARS + array_len,
        );
    }

    /// virtualizable.py `read_boxes` wraps every `len(lst)` item, including
    /// leftover refs above `valuestackdepth`. Those slots are InputArg
    /// boxes, not a const-NULL pad.
    #[test]
    fn init_symbolic_boxes_dead_stack_slots_from_the_heap_array() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_interpreter::pyframe::PyFrame;

        ensure_test_callbacks();
        let code = compile_exec("len(x)").expect("test code should compile");
        let mut frame = PyFrame::new(code.clone()).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        install_test_jitcode(frame.pycode);
        let array_len =
            concrete_frame_array_len(frame_ptr).expect("frame should expose locals_cells_stack_w");
        assert!(
            array_len >= 2,
            "need a heap array longer than the live valuestackdepth window"
        );
        let tail = array_len - 1;
        let sentinel = w_int_new(99);
        locals_w_mut!(frame)[tail] = sentinel;
        frame.valuestackdepth = 0;

        let mut input_types = vec![
            Type::Ref,
            Type::Ref,
            Type::Int,
            Type::Ref,
            Type::Int,
            Type::Ref,
        ];
        input_types.extend(std::iter::repeat(Type::Ref).take(array_len));
        let mut ctx = TraceCtx::for_test_types(&input_types);
        let mut sym = PyreSym::new_uninit(OpRef::input_arg_ref(0));
        sym.become_active_vable_owner();
        sym.set_live_vable_frame_addr(frame_ptr);
        sym.init_symbolic(&mut ctx, frame_ptr);

        let boxes = ctx.virtualizable_data_boxes();
        let nstatic = crate::virtualizable_gen::NUM_VABLE_SCALARS;
        assert_eq!(boxes.len(), nstatic + array_len);
        let tail_box = boxes[nstatic + tail];
        assert!(
            !tail_box.is_constant(),
            "dead stack slots are read_boxes inputargs, not const NULL"
        );
        ctx.check_synchronized_virtualizable();
    }

    /// A walk that resumed from a guard leaves `PyFrame.valuestackdepth` at
    /// the resume PC's depth. Closing on a merge point at a different offset
    /// must recover that offset's own depth, or every operand-stack slot the
    /// header binds is force-nulled into the JUMP.
    #[test]
    fn merge_point_stack_depth_recovers_the_header_depth() {
        let _test_gil = crate::TestGilGuard::acquire();
        use pyre_interpreter::pyframe::PyFrame;

        ensure_test_callbacks();
        let code = compile_exec("for i in x:\n    pass\n").expect("test code should compile");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        frame.fix_array_ptrs();
        let frame_ptr = (&mut *frame) as *mut PyFrame as usize;
        let w_code = frame.pycode as usize;
        let base = concrete_nlocals(frame_ptr).expect("frame should expose a stack base");
        let array_len =
            concrete_frame_array_len(frame_ptr).expect("frame should expose locals_cells_stack_w");

        // A `for` body puts the iterator on the stack, so some offset has a
        // deeper static depth than the empty-stack base.
        let (deep_pc, deep_vsd) = (0..array_len * 64)
            .find_map(|pc| {
                depth_based_vsd_for_wcode(w_code, pc)
                    .filter(|&vsd| vsd > base)
                    .map(|vsd| (pc, vsd))
            })
            .expect("a for-loop body must have an offset with a non-empty operand stack");
        let shallow_pc = (0..array_len * 64)
            .find(|&pc| depth_based_vsd_for_wcode(w_code, pc) == Some(base))
            .expect("a for-loop must have an offset with an empty operand stack");

        // Stale frame (resumed at an empty-stack offset), closing on the
        // deeper header: recover the header's depth.
        frame.valuestackdepth = base;
        assert_eq!(
            merge_point_stack_depth_to_recover(frame_ptr, deep_pc),
            Some(deep_vsd),
        );

        // Same frame, header at its own depth: nothing to recover.
        assert_eq!(
            merge_point_stack_depth_to_recover(frame_ptr, shallow_pc),
            None,
        );

        // Stale frame (resumed at a deeper offset), closing on the shallower
        // header: slots above the header's static depth are dead capacity.
        frame.valuestackdepth = deep_vsd + 1;
        assert_eq!(
            merge_point_stack_depth_to_recover(frame_ptr, deep_pc),
            Some(deep_vsd),
        );

        // An offset the code object has no liveness entry for keeps the frame.
        frame.valuestackdepth = base;
        assert_eq!(
            merge_point_stack_depth_to_recover(frame_ptr, usize::MAX),
            None,
        );

        // A null frame cannot answer either.
        assert_eq!(merge_point_stack_depth_to_recover(0, deep_pc), None);
    }

    /// `_fwalk` (`os.py`): nlocals=18, slot prefix `[0, 28)`, dedicated
    /// `portal_frame_reg` = 26 = `nlocals + 8`. A slot-identity stack seed
    /// wrote stack[8] (an int fd) into color 26; preflight then read that
    /// word as a `PyFrame`. The convert-image seed inverts through
    /// `pcdep_color_slots` so slot 26 lands on its live color and the
    /// frame red is left alone.
    #[test]
    fn opcode_entry_seed_does_not_overwrite_frame_color_inside_slot_prefix() {
        let _test_gil = crate::TestGilGuard::acquire();
        let nlocals = 18;
        let stack_slot = 8;
        let semantic = nlocals + stack_slot;
        let frame_color = 26;
        let stack_color = 12;
        let stack_value = OpRef::input_arg_ref(99);
        let frame_value = OpRef::input_arg_ref(1);
        // Live stack[8] at color 12; no slot owns the dedicated frame color.
        let pcdep = [(1u8, stack_color as u16, semantic as u16)];
        let mut bank = vec![OpRef::NONE; 28];
        bank[frame_color] = frame_value;
        seed_ref_slots_at_pcdep_colors(&pcdep, [(semantic, stack_value)], |color, opref| {
            if color >= bank.len() {
                bank.resize(color + 1, OpRef::NONE);
            }
            bank[color] = opref;
        });
        assert_eq!(bank[stack_color], stack_value);
        assert_eq!(
            bank[frame_color], frame_value,
            "frame color inside the slot prefix must not take the stack seed"
        );
    }

    /// The portal `JitState` override must hand the rebuilt framestack to
    /// `trace_jitcode_at_resume_framestack` (`pyjitpl.py handle_guard_failure`
    /// → `interpret()`). The trait default returns `None` without walking.
    #[test]
    fn portal_guard_resume_hands_framestack_to_trace_walk() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_metainterp::{GuardResumeFrame, JitCodeBuilder, JitCodeRuntime};

        struct LabelOnlyRuntime;
        impl JitCodeRuntime for LabelOnlyRuntime {
            fn label_at(&self, pc: usize) -> usize {
                pc
            }
        }

        let mut builder = JitCodeBuilder::new();
        builder.void_return();
        let jitcode = std::sync::Arc::new(builder.finish());
        let frames = [GuardResumeFrame {
            jitcode,
            pc: 0,
            regs: Vec::new(),
            result_slot: None,
            sub_idx: None,
        }];
        let mut ctx = crate::trace_ctx_for_test(0);
        let mut sym = PyreSym::new_uninit(OpRef::NONE);
        let action = PyreJitState::trace_from_guard_resume_position(
            &mut ctx,
            &mut sym,
            &frames,
            0,
            &LabelOnlyRuntime,
        );
        assert!(
            action.is_some(),
            "portal frontend must not sit on the JitState default (None)"
        );
        match action {
            Some(TraceAction::Finish {
                finish_args,
                finish_arg_types,
                exit_with_exception: false,
                ..
            }) => {
                assert!(finish_args.is_empty());
                assert!(finish_arg_types.is_empty());
            }
            other => panic!("void_return resume walk expected Finish, got {other:?}"),
        }
    }
}

// ── Virtualizable configuration ──────────────────────────────────────
//
// PyPy's `pypy/interpreter/pyframe.py` declares:
//
//     _virtualizable_ = ['locals_stack_w[*]', 'valuestackdepth',
//                         'last_instr', ...]
//
// Our Rust equivalent uses explicit byte offsets instead of name-based
// introspection. The JIT optimizer's Virtualize pass uses this info
// to keep frame fields in CPU registers, eliminating heap accesses
// for LoadFast/StoreFast and stack push/pop during compiled code.
//
// The shared frame layout contract now also lives in `pyre-jit/src/frame_layout.rs`
// so the tracer can compute the same offsets without depending on
// `pyre-interpreter`. Driver registration still happens in `pyre-jit/src/eval.rs`.

/// TODO: deferred `MetaInterp.perform_call`
/// (`rpython/jit/metainterp/pyjitpl.py`) for pyre.  RPython constructs
/// and pushes the callee `MIFrame` directly inside `perform_call`; pyre
/// returns this struct from the trace step so the framestack mutation
/// happens after the trace handler releases its borrow on
/// `MetaInterpFrame`.  No upstream counterpart.
pub struct PendingInlineFrame {
    pub sym: PyreSym,
    pub green_key: u64,
    /// Raw `(code_ptr, target_pc)` greenkey components for element-
    /// wise recursion-depth comparison. `green_key` above is the u64
    /// hash derived from this pair and stays the identity key for
    /// HashMap lookups; `green_key_raw` element-wise equality matches
    /// rpython/jit/metainterp/pyjitpl.py:1396-1401 `for i in
    /// range(len(gk)): if not gk[i].same_constant(greenboxes[i])`
    /// without the hash-collision risk a u64-only comparison carries.
    pub green_key_raw: (usize, usize),
    /// opencoder.py capture_resumedata: accumulated parent frame chain.
    pub parent_frames: Vec<ResumeFrameState>,
    pub nargs: usize,
    pub caller_result_stack_idx: Option<usize>,
    pub caller_result_type: Option<Type>,
    /// Symbolic callable + arg OpRefs of the CALL that pushed this frame.
    /// Consumed by the inline back-edge CALL_ASSEMBLER path
    /// (`do_recursive_call`) to shape the GuardNotForced /
    /// GuardNoException resume via `push_call_replay_stack` — on guard
    /// failure the parent re-executes the CALL, mirroring the residual
    /// call capture. `OpRef::NONE` when the path is unavailable
    /// (bridge-reconstructed frames).
    pub replay_callable: OpRef,
    pub replay_args: Vec<OpRef>,
}

/// Reify one Ref-bank recipe slot as the boxed `W_Root` pointer that
/// `locals_cells_stack_w` (a W_Root array, virtualizable.py read_boxes) must
/// hold. `reconstruct_inline_recipe` gates int/float banks out of multi-
/// frame recipes, so a live slot is always `Value::Ref` (the decoded box,
/// possibly null) and a dead slot is `Value::Void`; the int/float arms only
/// exist defensively (box back to a heap object) and never fire in practice.
fn recipe_slot_to_pyobj(v: majit_ir::Value) -> PyObjectRef {
    match v {
        majit_ir::Value::Ref(gc) => gc.0 as PyObjectRef,
        majit_ir::Value::Void => pyre_object::PY_NULL,
        majit_ir::Value::Int(i) => w_int_new(i),
        majit_ir::Value::Float(f) => pyre_object::w_float_new(f),
    }
}

/// Recover the callee's owner `PyCode` for a reconstructed inline frame.
///
/// `code_for_jitcode_index` reads `payload.w_code` on the resume header's
/// jitcode. A reconstructed frame's `pycode` red has to be this object, not
/// the raw body the recipe carries for layout: every consumer treats it as a
/// `W_Code` (constant pool reads, `PyTraceback` node construction). Returns
/// `PY_NULL` when the payload carries no owner.
pub(crate) fn recover_inline_callee_code(jitcode_index: i32) -> pyre_object::PyObjectRef {
    code_for_jitcode_index(jitcode_index)
        .map(|w| w as pyre_object::PyObjectRef)
        .unwrap_or(pyre_object::PY_NULL)
}

/// Recover the callee module's globals OBJECT for a reconstructed inline frame.
///
/// Reads `w_globals` off the owner `PyCode` [`recover_inline_callee_code`]
/// returns. Returns `PY_NULL` when that wrapper is missing or carries no
/// globals yet — the callers (`reconstruct_inline_recipe` and
/// `assemble_bridge_inline_pending`) treat a null result as "decline the
/// multi-frame path".
///
/// Reading the globals off the code object is `PyFrame.get_w_globals`
/// (pyframe.py): with no `FrameDebugData` override it returns
/// `jit.promote(self.pycode).w_globals`, the namespace `frame_stores_global`
/// (pycode.py) recorded first. The override case never reaches here: the
/// forward inline declines a callee whose function globals differ from that
/// first-seen namespace (`w_code_frame_stores_global` in `inline_call.rs`),
/// so every callee a bridge can reconstruct carries the code's own globals.
pub(crate) fn recover_inline_callee_globals(jitcode_index: i32) -> pyre_object::PyObjectRef {
    let live = recover_inline_callee_code(jitcode_index);
    if live.is_null() {
        return pyre_object::PY_NULL;
    }
    let globals = unsafe { pyre_interpreter::w_code_get_w_globals(live) };
    if globals.is_null() {
        pyre_object::PY_NULL
    } else {
        globals
    }
}

/// Globals for a reconstructed inline callee: `PyFrame.get_w_globals` on the
/// resume-decoded frame when a concrete `PyFrame` is still attached, else the
/// constructor `debugdata.w_globals` still sitting in that frame red's
/// heapcache. With a frame red present, `pycode.w_globals` is used only when
/// that frame's `debugdata` is known null (`heapcache.py is_nullity_known`,
/// a constructor `ConstPtr(0)`, or a constant 0). An unknown `debugdata`
/// returns `PY_NULL`. Every caller declines that result rather than
/// substituting the code's first namespace: `emit_reconstructed_callee_pyframe`
/// and `setup_reconstructed_callee_frame` return `None`;
/// `assemble_bridge_inline_pending` is reached only after that decline;
/// `drive_bridge_carrier` discards the walk; `drive_middle_frame_*` return
/// `None`; `record_carrier_crossed_frame_traceback` aborts the carrier walk
/// so the blackhole/`pytraceback.record_application_traceback` attaches the
/// real frame. A Python callee with no frame red is declined at reconstruct
/// time (`NoFrameForGlobals`). Recipes that carry no frame red (transparent
/// helpers, `len_tail`, `ctor_tail`) keep the
/// first-namespace fallback; the portal/root is `resume_data.frames[0]` and
/// is not recovered here.
pub(crate) fn recover_inline_callee_globals_from_recipe(
    ctx: &mut TraceCtx,
    recipe: &ReconstructRecipe,
) -> pyre_object::PyObjectRef {
    if let Some(g) = recipe_frame_live_w_globals(ctx, recipe) {
        return g;
    }
    if recipe.frame.is_none() || recipe_frame_debugdata_is_known_null(ctx, recipe) {
        return recover_inline_callee_globals(recipe.jitcode_index);
    }
    pyre_object::PY_NULL
}

/// One-shot read of the reconstructed callee's live globals. Nursery frames
/// are allowed here: the pointer is not held across an allocation.
fn recipe_frame_live_w_globals(
    ctx: &mut TraceCtx,
    recipe: &ReconstructRecipe,
) -> Option<pyre_object::PyObjectRef> {
    if recipe.frame.is_none() {
        return None;
    }
    let w_code = recover_inline_callee_code(recipe.jitcode_index) as *const ();
    if !w_code.is_null()
        && let Some(majit_ir::Value::Ref(frame_ref)) = ctx.concrete_of_opref(recipe.frame)
        && !frame_ref.is_null()
        && frame_ref != majit_ir::GcRef::NO_CONCRETE
    {
        // `PyFrame.pycode == w_code` is pointer identity. Pin both words
        // before the compare (`gctransform/shadowstack.py` `push_roots`).
        let _id_roots = pyre_object::gc_roots::push_roots();
        let id_slot = _id_roots.pin_roots(&[
            w_code as pyre_object::PyObjectRef,
            frame_ref.as_usize() as pyre_object::PyObjectRef,
        ]);
        let w_code = _id_roots.get(id_slot) as *const ();
        let frame = _id_roots.get(id_slot + 1) as *mut pyre_interpreter::PyFrame;
        if unsafe { (*frame).pycode == w_code } {
            let g = unsafe { (*frame).get_w_globals() };
            if !g.is_null() {
                return Some(g);
            }
        }
    }
    // Resume decoded the virtual frame, debugdata included: the constructor
    // store is still in the heapcache when the frame was not escaped.
    let debug_idx = crate::descr::pyframe_debugdata_descr().index();
    let debugdata = ctx.heapcache_getfield_cached(recipe.frame, debug_idx)?;
    if !frame_debugdata_box_is_known_non_null(ctx, debugdata) {
        return None;
    }
    let g_idx = crate::descr::frame_debug_data_w_globals_descr().index();
    let g_op = ctx.heapcache_getfield_cached(debugdata, g_idx)?;
    if let Some(word) = ctx.const_value(g_op)
        && word != 0
    {
        return Some(word as pyre_object::PyObjectRef);
    }
    match ctx.box_value(g_op) {
        Some(majit_ir::Value::Ref(r)) if r.as_usize() != 0 && r != majit_ir::GcRef::NO_CONCRETE => {
            Some(r.as_usize() as pyre_object::PyObjectRef)
        }
        _ => None,
    }
}

/// Constructor store of PY_NULL, a constant 0, or heapcache nullity knowledge
/// plus a null concrete (`pyjitpl.py _establish_nullity` / `heapcache.py
/// is_nullity_known`). Unknown is false: the first namespace is not the
/// answer until that question is closed.
fn recipe_frame_debugdata_is_known_null(ctx: &mut TraceCtx, recipe: &ReconstructRecipe) -> bool {
    let debug_idx = crate::descr::pyframe_debugdata_descr().index();
    let Some(debugdata) = ctx.heapcache_getfield_cached(recipe.frame, debug_idx) else {
        return false;
    };
    frame_debugdata_box_is_known_null(ctx, debugdata)
}

/// Assemble one decoded inline-callee [`ReconstructRecipe`]
/// into a [`PendingInlineFrame`] (concrete `PyFrame` + symbolic `PyreSym`)
/// for `trace_bytecode` to push onto the bridge framestack.
///
/// Mirrors the retired inline-frame builder's IR-FREE FAST branch: set
/// `jitcode` FIRST (the
/// `setup_kind_register_banks` debug_assert requires a non-null jitcode),
/// then fill the per-bank register files + the lazy-boxing concrete shadow.
/// It emits NO trace IR — the forward FAST branch's guard_value /
/// callee-frame helper / GUARD_NO_EXCEPTION belong to a LIVE caller making a
/// call; a reconstructed suspended frame is simply pushed.
///
/// The callee frame's globals come from `PyFrame.get_w_globals` on the
/// resume-decoded frame when that frame is still concrete (or from its
/// heapcached `debugdata` override), else from `pycode.w_globals` when
/// `debugdata` is known null. An unknown `debugdata` is `PY_NULL` and the
/// caller declines. A cross-module inlined callee's LOAD_GLOBAL then
/// resolves against the callee's own namespace. `execution_context` is the
/// per-thread singleton and comes from the bridge's root concrete frame.
///
/// `parent_frames` is the OUTER chain (immediate parent first) the drain
/// builds from the framestack.  The caller result slot travels in this
/// struct's own `caller_result_stack_idx` / `caller_result_type`; nothing
/// stamps `parent_frames.first().pending_result_*`, which stays `None`.
/// `None` when a SOME non-constant Ref slot is `GcRef::NO_CONCRETE`.
pub(crate) fn assemble_bridge_inline_pending(
    ctx: &mut TraceCtx,
    is_being_profiled: bool,
    recipe: &ReconstructRecipe,
    execution_context: *const pyre_interpreter::PyExecutionContext,
    parent_frames: Vec<ResumeFrameState>,
) -> Option<PendingInlineFrame> {
    let nlocals = recipe.nlocals;
    let valuestackdepth = recipe.valuestackdepth;

    // Owner PyCode stamped on this resume header's jitcode (`payload.w_code`).
    // It is the SAME wrapper the forward inline push obtains via
    // `getcode(callable)`, so keying the reconstructed frame's greenkey by it
    // preserves the recursion-depth / inline-position identity.
    let w_code = recover_inline_callee_code(recipe.jitcode_index) as *const ();
    // Nursery `PyCode`: pin before `recover_inline_callee_globals_from_recipe`
    // / `recipe_slot_to_pyobj` / `jitcode_for` (`gctransform/shadowstack.py`
    // `push_roots`). Re-read the slot at every use.
    let _pending_roots = pyre_object::gc_roots::push_roots();
    let pending_code_slot = _pending_roots.pin_roots(&[w_code as pyre_object::PyObjectRef]);

    // pyframe.py get_w_globals: the resume-decoded callee frame, when it
    // still has a concrete `PyFrame` or a heapcached `debugdata` override,
    // answers with that namespace so `emit_new_pyframe_inline_with_params`
    // rebuilds the override. `pycode.w_globals` is the fallback when
    // `debugdata` is known null. PY_NULL here is an unknown `debugdata`:
    // the caller declines rather than taking the first namespace.
    let w_globals = recover_inline_callee_globals_from_recipe(ctx, recipe);
    debug_assert!(
        !w_globals.is_null(),
        "setup_reconstructed_callee_frame declined a PY_NULL globals result"
    );
    let _ = _pending_roots.pin_root(w_globals);
    let pending_ns_slot = pending_code_slot + 1;
    let w_code = _pending_roots.get(pending_code_slot) as *const ();

    // resume.py rebuild_from_resumedata newframe + reload: the decoded boxes are reloaded
    // into the symbolic frame below. `setup_reconstructed_callee_frame`
    // supplies the matching recording-time PyFrame for residual execution.
    // Symbolic side: mirror the FAST branch field-for-field.
    let mut sym = PyreSym::new_uninit(OpRef::NONE);
    sym.nlocals = nlocals;
    sym.valuestackdepth = valuestackdepth;
    // jitcode FIRST — setup_kind_register_banks debug_asserts non-null.
    sym.jitcode = jitcode_for(w_code);
    // The Ref bank IS the unified locals+stack register file decoded by
    // `reconstruct_inline_recipe`; int/float banks are empty (gated out).
    sym.registers_i = recipe.registers_i.clone();
    sym.registers_r.replace(recipe.registers_r.clone());
    sym.registers_f = recipe.registers_f.clone();
    // locals_cells_stack_w is a W_Root array — every live slot is Ref.
    sym.symbolic_local_types = vec![Type::Ref; nlocals];
    sym.symbolic_stack_types = vec![Type::Ref; valuestackdepth - nlocals];
    // Box-identity shadow: unbox per the FAST branch, preserving PY_NULL
    // frame slots as Ref(PY_NULL) so uninitialized locals stay distinct from
    // untracked values. `NO_CONCRETE` is not a `W_Root`.
    let mut concrete_locals = Vec::with_capacity(nlocals);
    for k in 0..nlocals {
        let captured = recipe.concrete_r[k];
        let opref = recipe.registers_r.get(k).copied().unwrap_or(OpRef::NONE);
        let live = rooted_recipe_ref(ctx, opref, captured);
        if matches!(live, majit_ir::Value::Ref(gc) if gc == majit_ir::GcRef::NO_CONCRETE) {
            return None;
        }
        concrete_locals.push(concrete_value_from_slot(recipe_slot_to_pyobj(live)));
    }
    sym.concrete_locals = concrete_locals;
    let mut concrete_stack = Vec::with_capacity(valuestackdepth.saturating_sub(nlocals));
    for k in nlocals..valuestackdepth {
        let captured = recipe
            .concrete_r
            .get(k)
            .copied()
            .unwrap_or(majit_ir::Value::Void);
        let opref = recipe.registers_r.get(k).copied().unwrap_or(OpRef::NONE);
        let live = rooted_recipe_ref(ctx, opref, captured);
        if matches!(live, majit_ir::Value::Ref(gc) if gc == majit_ir::GcRef::NO_CONCRETE) {
            return None;
        }
        concrete_stack.push(concrete_value_from_slot(recipe_slot_to_pyobj(live)));
    }
    sym.concrete_stack = concrete_stack;
    let w_globals = _pending_roots.get(pending_ns_slot);
    sym.frame_w_globals = ctx.const_ref(w_globals as usize as i64);
    sym.concrete_execution_context = execution_context;
    // perform_call threads the caller's `ec` down to every inlined callee
    // (reds=['frame','ec'], interp_jit.py:67), so the callee shares the
    // caller's ExecutionContext OpRef. Seed `sym.execution_context` from the
    // immediate parent's symbolic ec (the root caller's `setup_bridge_sym`
    // resolved it from `portal_ec_reg`) so an in-callee
    // `ensure_execution_context` returns it directly. `sym.frame` is NONE for
    // a reconstructed inline frame, so without this seed the recovery path
    // would emit `GetfieldGcR(NONE)` (an unbacked VoidOp arg) and fail
    // bridge regalloc.
    if let Some(parent) = parent_frames.first() {
        let parent_ec = unsafe { (*parent.sym).execution_context };
        if !parent_ec.is_none() {
            sym.execution_context = parent_ec;
        }
    }
    // pyjitpl.py MIFrame.setup: size the per-kind banks + copy_constants.
    // The constant tail lands at `[num_regs_X..]`, beyond the live
    // valuestackdepth prefix (`num_regs_r` is the full Ref register file),
    // so the live slots set above are preserved. `locals_cells_stack_array_
    // ref` stays NONE: dead (NONE) slots are never read — the liveness stream
    // only carries live values, so no heap fall-through is needed (and
    // `s.frame` is NONE, so emitting the array getfield would be invalid).
    sym.setup_kind_register_banks(ctx);

    Some(PendingInlineFrame {
        sym,
        // The reconstructed frame represents the same inlined call the
        // forward trace pushed at function entry; match its (code, 0)
        // greenkey identity for recursion-depth + inline-position tracking.
        green_key: crate::driver::make_green_key(
            _pending_roots.get(pending_code_slot) as *const (),
            0,
            is_being_profiled,
        ),
        green_key_raw: (_pending_roots.get(pending_code_slot) as usize, 0),
        parent_frames,
        nargs: recipe.nargs,
        caller_result_stack_idx: None,
        caller_result_type: Some(Type::Ref),
        // Reconstructed frames carry no CALL-site OpRefs, and the inline
        // back-edge CALL_ASSEMBLER path is gated out for them anyway.
        replay_callable: OpRef::NONE,
        replay_args: Vec::new(),
    })
}

/// Build the per-frame setup for ONE reconstructed bridge-carrier callee so
/// the full-body walker can drive it (issue #215 item 2):
///
///   - emit the frame vable seeded with the recipe's LOCALS (slots
///     `0..nlocals`); the live operand-stack temps stay in the abstract
///     register file, seeded into `argboxes_r` below.  `valuestackdepth`
///     passed to the vable builder is `nlocals`, matching the forward-inline
///     callee (the stack is rebuilt in registers as the body runs);
///   - assemble the symbolic + concrete frame
///     (`assemble_bridge_inline_pending`) and bind `sym.frame` to the emitted
///     vable so the portal body reads its locals through `getarrayitem_vable`
///     (a NONE `sym.frame` would take the nonstandard-vable Void leg);
///   - seed the walk's initial register file: frame/ec at their portal-red
///     colors + each live local/stack slot at the color `pcdep_color_slots`
///     names at the resume pc (`seed_ref_slots_at_pcdep_colors`, the same
///     inversion the root opcode-entry seed in `trace.rs` uses).
///
/// Returns `(pending, argboxes_r)`; `None` when the callee body/layout is
/// unavailable. The frame's trace ops were recorded by
/// [`record_rebuilt_callee_frames`] before `prepare_resume_from_failure`
/// (`rebuild_from_resumedata`, then the guard). This binds that box and
/// the concrete `PyFrame`. Emitting another allocation after the exception
/// guard would name an op the guard's snapshot has not recorded yet.
/// Recipe checks [`setup_reconstructed_callee_frame`] applies before it
/// allocates a concrete `PyFrame`. The carrier drain uses this so a
/// catching middle that cannot be reconstructed declines before any
/// `carrier_ec_leave` shortens `topframeref`.
fn recipe_records_callee_frame(recipe: &ReconstructRecipe) -> bool {
    // A decoded `frame` red is already in the trace (`consume_boxes` /
    // `decode_ref_color_bank`) before `prepare_resume_from_failure`.
    // Emitting another PyFrame would be the constructor-fingerprint
    // second frame `resume.py` never builds.
    !recipe.len_tail
        && !recipe.ctor_tail
        && reconstructed_callee_recipe_is_portable(recipe)
        && recipe.frame.is_none()
}

/// Stamp a resume-decoded GCREF onto its box (`RefFrontendOp._resref` /
/// `set_concrete_at`) before a later `bridge_decode_box` or
/// `rebuild_portal_framestack_from_resumedata` appends to a nursery-backed
/// Trace pool. The `(OpRef, Value)` copy in `VrefVableBoxes` is not a root.
fn publish_bridge_box_value(
    ctx: &mut TraceCtx,
    op: OpRef,
    captured: majit_ir::Value,
) -> majit_ir::Value {
    if let majit_ir::Value::Ref(gc) = captured
        && !gc.is_null()
        && gc != majit_ir::GcRef::NO_CONCRETE
    {
        let _ = ctx.try_set_opref_concrete(op, captured);
    }
    ctx.lookup_opref_concrete(op).unwrap_or(captured)
}

/// `concrete_r` stores a copy of a ref. `walk_const_ptr_refs` forwards the
/// recorder cell and leaves that copy behind, so a later stamp must re-read
/// the cell. `resume.py consume_boxes` / `_callback_r` and
/// `blackhole.py _copy_data_from_miframe` read `box.getref_base()`; a SOME
/// non-constant box with no live value is not the captured word.
pub(crate) fn rooted_recipe_ref(
    ctx: &TraceCtx,
    opref: OpRef,
    captured: majit_ir::Value,
) -> majit_ir::Value {
    ctx.recipe_ref_from_box(opref, captured)
}

/// `resume.py ResumeDataBoxReader.decode_box` / `consume_boxes`: a
/// reconstructed register holds a live object. Interned `CONST_NULL` and a
/// stamped `Ref(0)` are encoder holes (`get_list_of_active_boxes` writes
/// `CONST_NULL` for a slot-less color), not decoded operands.
pub(crate) fn reconstructed_box_holds_live_ref(ctx: &TraceCtx, op: OpRef) -> bool {
    if op.is_none() || crate::jitcode_dispatch::opref_is_null_const_ptr(op) {
        return false;
    }
    match ctx.box_value(op) {
        Some(majit_ir::Value::Ref(r)) => !r.is_null() && r != majit_ir::GcRef::NO_CONCRETE,
        _ => false,
    }
}

/// Operand-stack boxes of a reconstructed frame, color-first.
///
/// `resume.py consume_boxes` fills `MIFrame.registers_r` by color. The
/// walker's `vstack_boxes` is that same file at the live stack slots. The
/// semantic `registers_r` image (from `locals_cells_stack_w`) can still
/// hold encoder `CONST_NULL`; using it as the CALL operand list replaces
/// the decoded class with interned NULL.
pub(crate) fn reconstructed_operand_stack_boxes(
    ctx: &TraceCtx,
    recipe: &ReconstructRecipe,
    argboxes_r: &[OpRef],
) -> (Vec<OpRef>, Vec<majit_ir::Value>) {
    let nlocals = recipe.nlocals;
    let stack_len = recipe.valuestackdepth.saturating_sub(nlocals);
    let mut boxes = vec![OpRef::NONE; stack_len];
    let mut concretes = vec![majit_ir::Value::Void; stack_len];
    let semantic_boxes = recipe
        .registers_r
        .get(nlocals..nlocals.saturating_add(stack_len))
        .unwrap_or(&[]);
    let semantic_vals = recipe
        .concrete_r
        .get(nlocals..nlocals.saturating_add(stack_len))
        .unwrap_or(&[]);
    for s in 0..stack_len {
        if let Some(&op) = semantic_boxes.get(s) {
            boxes[s] = op;
        }
        if let Some(&v) = semantic_vals.get(s) {
            concretes[s] = v;
        }
    }
    let pcdep = overlay_pcdep_at(recipe.jitcode_index, recipe.jitcode_pc);
    let pop_dests = pop_dest_ref_colors(recipe.jitcode_index, recipe.jitcode_pc);
    for s in 0..stack_len {
        let Some(color) = reconstructed_ref_slot_color(&pcdep, nlocals + s) else {
            continue;
        };
        // Dest / leftover-local colors stay in `registers_r[index]`
        // (`resume.py consume_boxes`); the vable TOS is already in `boxes`.
        if overlay_heap_slots_for_reg_color(
            nlocals,
            stack_len,
            &pcdep,
            &pop_dests,
            resume_pc_hides_pop_dests(recipe.jitcode_index, recipe.jitcode_pc),
            color,
        )
        .is_empty()
        {
            continue;
        }
        let Some(&op) = argboxes_r.get(color) else {
            continue;
        };
        if !reconstructed_box_holds_live_ref(ctx, op) {
            continue;
        }
        boxes[s] = op;
        if let Some(v) = ctx.box_value(op) {
            concretes[s] = v;
        }
    }
    (boxes, concretes)
}

/// `resume.py ResumeDataBoxReader._callback_r` writes the decoded
/// reference, including null, into the register box (`write_a_ref`).
/// `NONE` and constants have no recorder cell; `GcRef::NO_CONCRETE` is
/// not a box value (`consume_boxes`).
fn publish_recipe_ref(ctx: &mut TraceCtx, opref: OpRef, value: majit_ir::Value) {
    if let majit_ir::Value::Ref(gc) = value
        && !opref.is_none()
        && !opref.is_constant()
        && gc != majit_ir::GcRef::NO_CONCRETE
    {
        ctx.try_set_opref_concrete(opref, value);
    }
}

/// Attach a ref that was just read. The captured word is still the current
/// address; publishing it here lets the recorder forward it across the next
/// minor. A later read uses [`rooted_recipe_ref`] rather than the copy.
fn publish_fresh_recipe_ref(
    ctx: &mut TraceCtx,
    opref: OpRef,
    captured: majit_ir::Value,
) -> majit_ir::Value {
    publish_recipe_ref(ctx, opref, captured);
    captured
}

pub(crate) fn publish_recipe_refs(ctx: &mut TraceCtx, recipe: &ReconstructRecipe) {
    publish_recipe_ref_bank(ctx, &recipe.registers_r, &recipe.concrete_r);
    publish_recipe_ref_bank(ctx, &recipe.registers_r_color, &recipe.concrete_r_color);
}

fn publish_recipe_ref_bank(ctx: &mut TraceCtx, registers: &[OpRef], concretes: &[majit_ir::Value]) {
    for (k, &opref) in registers.iter().enumerate() {
        let Some(captured) = concretes.get(k).copied() else {
            continue;
        };
        // A decoded null is the box value (`_callback_r`); stamp it even
        // over a stale live cell. A live captured word may already have
        // been forwarded on the box.
        let value = if matches!(captured, majit_ir::Value::Ref(gc) if gc.is_null()) {
            captured
        } else {
            rooted_recipe_ref(ctx, opref, captured)
        };
        publish_recipe_ref(ctx, opref, value);
    }
}

pub(crate) fn publish_carrier_recipe_refs(
    ctx: &mut TraceCtx,
    carrier: &majit_metainterp::BridgeInlineCarrier,
) {
    for recipe in &carrier.recipes {
        publish_recipe_refs(ctx, recipe);
    }
}

#[cfg(test)]
mod rooted_recipe_ref_tests {
    use super::{publish_fresh_recipe_ref, publish_recipe_refs, rooted_recipe_ref};
    use majit_ir::{OpCode, OpRef, Type, Value};
    use majit_metainterp::{ReconstructRecipe, TraceCtx};

    fn recipe_with_refs(registers_r: Vec<OpRef>, concrete_r: Vec<Value>) -> ReconstructRecipe {
        ReconstructRecipe {
            code_ptr: std::ptr::null(),
            jitcode_index: 0,
            jitcode_pc: 0,
            nlocals: registers_r.len(),
            valuestackdepth: 0,
            registers_i: Vec::new(),
            registers_r,
            registers_f: Vec::new(),
            concrete_r,
            registers_r_color: Vec::new(),
            concrete_r_color: Vec::new(),
            frame: OpRef::NONE,
            nargs: 0,
            ctor_tail: false,
            len_tail: false,
            rebuilt_frame: None,
            rebuilt_ec: None,
        }
    }

    /// Same rule as `TraceCtx::recipe_ref_from_box`: a SOME non-constant
    /// box is the value (`resume.py consume_boxes` / `_callback_r`).
    #[test]
    fn rooted_recipe_ref_uses_box_and_marks_unreconstructable() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = TraceCtx::for_test_types(&[Type::Ref, Type::Ref, Type::Ref]);
        let live_op = OpRef::input_arg_ref(0);
        let null_op = OpRef::input_arg_ref(1);
        let hole_op = OpRef::input_arg_ref(2);
        let absent_op = ctx.record_op(OpCode::NewWithVtable, &[]);
        let captured = Value::Ref(majit_ir::GcRef(0x5c100));
        let live = Value::Ref(majit_ir::GcRef(0x1000));
        let null = Value::Ref(majit_ir::GcRef::NULL);
        assert!(ctx.try_set_opref_concrete(live_op, live));
        assert!(ctx.try_set_opref_concrete(null_op, null));
        assert!(ctx.try_set_opref_concrete(hole_op, Value::Ref(majit_ir::GcRef::NO_CONCRETE)));
        assert_eq!(rooted_recipe_ref(&ctx, live_op, captured), live);
        assert_eq!(rooted_recipe_ref(&ctx, null_op, captured), null);
        assert_eq!(
            rooted_recipe_ref(&ctx, hole_op, captured),
            Value::Ref(majit_ir::GcRef::NO_CONCRETE)
        );
        assert_eq!(
            rooted_recipe_ref(&ctx, absent_op, captured),
            Value::Ref(majit_ir::GcRef::NO_CONCRETE)
        );
        assert_eq!(rooted_recipe_ref(&ctx, OpRef::NONE, captured), captured);
        let constant = OpRef::const_ptr(majit_ir::GcRef(0x3000));
        assert_eq!(
            rooted_recipe_ref(&ctx, constant, captured),
            Value::Ref(majit_ir::GcRef(0x3000))
        );
    }

    /// A decoded NULL is written onto its box (`ResumeDataBoxReader._callback_r`
    /// / `write_a_ref`) so a later `recipe_ref_from_box` round-trips as NULL
    /// rather than `NO_CONCRETE`.
    #[test]
    fn publish_null_recipe_ref_reconstructs_null() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = TraceCtx::for_test_types(&[Type::Ref, Type::Ref]);
        let fresh_op = OpRef::input_arg_ref(0);
        let recipe_op = OpRef::input_arg_ref(1);
        let null = Value::Ref(majit_ir::GcRef::NULL);
        let captured = Value::Ref(majit_ir::GcRef(0x5c100));

        assert_eq!(publish_fresh_recipe_ref(&mut ctx, fresh_op, null), null);
        let recipe = recipe_with_refs(vec![fresh_op], vec![null]);
        let current = ctx.reconstruct_recipe_with_current_refs(&recipe);
        assert_eq!(current.concrete_r[0], null);
        assert_eq!(rooted_recipe_ref(&ctx, fresh_op, captured), null);
        assert_eq!(ctx.recipe_ref_from_box(fresh_op, captured), null);

        let recipe = recipe_with_refs(vec![recipe_op], vec![null]);
        publish_recipe_refs(&mut ctx, &recipe);
        let current = ctx.reconstruct_recipe_with_current_refs(&recipe);
        assert_eq!(current.concrete_r[0], null);
        assert_eq!(rooted_recipe_ref(&ctx, recipe_op, captured), null);
        assert_eq!(ctx.recipe_ref_from_box(recipe_op, captured), null);
    }

    /// Publishing a decoded NULL overwrites a stale live stamp on the same box.
    #[test]
    fn publish_null_recipe_ref_overwrites_stale_live_stamp() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = TraceCtx::for_test_types(&[Type::Ref, Type::Ref]);
        let fresh_op = OpRef::input_arg_ref(0);
        let recipe_op = OpRef::input_arg_ref(1);
        let live = Value::Ref(majit_ir::GcRef(0x1000));
        let null = Value::Ref(majit_ir::GcRef::NULL);
        let captured = Value::Ref(majit_ir::GcRef(0x5c100));
        assert!(ctx.try_set_opref_concrete(fresh_op, live));
        assert!(ctx.try_set_opref_concrete(recipe_op, live));

        assert_eq!(publish_fresh_recipe_ref(&mut ctx, fresh_op, null), null);
        let recipe = recipe_with_refs(vec![fresh_op], vec![null]);
        let current = ctx.reconstruct_recipe_with_current_refs(&recipe);
        assert_eq!(current.concrete_r[0], null);
        assert_eq!(rooted_recipe_ref(&ctx, fresh_op, captured), null);
        assert_eq!(ctx.recipe_ref_from_box(fresh_op, captured), null);

        let recipe = recipe_with_refs(vec![recipe_op], vec![null]);
        publish_recipe_refs(&mut ctx, &recipe);
        let current = ctx.reconstruct_recipe_with_current_refs(&recipe);
        assert_eq!(current.concrete_r[0], null);
        assert_eq!(rooted_recipe_ref(&ctx, recipe_op, captured), null);
        assert_eq!(ctx.recipe_ref_from_box(recipe_op, captured), null);
    }

    /// Encoder `CONST_NULL` / stamped `Ref(0)` are holes; a decoded class is live.
    #[test]
    fn reconstructed_box_holds_live_ref_rejects_encoder_null() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut ctx = TraceCtx::for_test_types(&[Type::Ref, Type::Ref]);
        let live_op = OpRef::input_arg_ref(0);
        let null_op = OpRef::input_arg_ref(1);
        let live = Value::Ref(majit_ir::GcRef(0x1000));
        let null = Value::Ref(majit_ir::GcRef::NULL);
        assert!(ctx.try_set_opref_concrete(live_op, live));
        assert!(ctx.try_set_opref_concrete(null_op, null));
        assert!(super::reconstructed_box_holds_live_ref(&ctx, live_op));
        assert!(!super::reconstructed_box_holds_live_ref(&ctx, null_op));
        assert!(!super::reconstructed_box_holds_live_ref(
            &ctx,
            OpRef::const_ptr(majit_ir::GcRef::NULL)
        ));
        assert!(!super::reconstructed_box_holds_live_ref(&ctx, OpRef::NONE));
    }
}

#[cfg(test)]
mod reconstructed_stack_slot_value_tests {
    use super::reconstructed_stack_slot_value;
    use majit_ir::{GcRef, Value};
    use pyre_object::{PY_NULL, PyObjectRef};

    /// Allocate-path operand-stack pin: `ResumeDataBoxReader.decode_box`
    /// maps `NULLREF` to `CONST_NULL`, so a decoded null is the slot value.
    #[test]
    fn reconstructed_stack_slot_value_decoded_null_is_not_orig_fallback() {
        let _test_gil = crate::TestGilGuard::acquire();
        let orig = 0x2000 as PyObjectRef;
        let p = 0x1000 as PyObjectRef;
        assert_eq!(
            reconstructed_stack_slot_value(Value::Ref(GcRef::NULL), Some(orig)),
            Some(PY_NULL)
        );
        assert_eq!(
            reconstructed_stack_slot_value(Value::Ref(GcRef(p as usize)), Some(orig)),
            Some(p)
        );
        assert_eq!(
            reconstructed_stack_slot_value(Value::Void, Some(orig)),
            Some(orig)
        );
        assert_eq!(
            reconstructed_stack_slot_value(Value::Void, None),
            Some(PY_NULL)
        );
        assert_eq!(
            reconstructed_stack_slot_value(Value::Ref(GcRef::NO_CONCRETE), Some(orig)),
            None
        );
    }
}

/// `registers_r` are the paused root's OpRefs, whose trace concrete can still
/// read as a stale NULL once reused as the reconstructed callee's locals,
/// while `concrete_r[k]` holds the value captured at guard failure. A
/// residual call consuming such a local would fold its Ref arg to that hole
/// instead of the captured live value. Restamp each local from its captured
/// value; a NULL/Void capture is an unmaterialized hole and is left
/// alone, matching how `setup_bridge_sym` seeds the root frame's slots.
/// `GcRef::NO_CONCRETE` is not a box value (`resume.py consume_boxes`)
/// and is not stamped. A ref the recorder already holds is that cell, not
/// the recipe copy: the copy is not a root.
fn restamp_reconstructed_callee_prefix(
    ctx: &mut TraceCtx,
    recipe: &ReconstructRecipe,
    _stack_base: usize,
) {
    // Locals *and* the captured operand stack. COMPARE_OP at opcode-start
    // resume re-pops the const operand; restamping only `[..stack_base]`
    // left that slot as interned `ConstPtr(0)` and the walk aborted on
    // `MayForceNullRefArgUnsupported`. Do not stamp interned NULL — that
    // would rewrite every PUSH_NULL slot.
    let end = recipe.valuestackdepth.min(recipe.registers_r.len());
    for k in 0..end {
        let opref = recipe.registers_r[k];
        if opref.is_none() || opref.as_const_ptr().is_some_and(|g| g.is_null()) {
            continue;
        }
        let Some(&captured) = recipe.concrete_r.get(k) else {
            continue;
        };
        let captured = rooted_recipe_ref(ctx, opref, captured);
        if matches!(
            captured,
            majit_ir::Value::Void | majit_ir::Value::Ref(majit_ir::GcRef(0))
        ) || matches!(
            captured,
            majit_ir::Value::Ref(gc) if gc == majit_ir::GcRef::NO_CONCRETE
        ) {
            continue;
        }
        ctx.try_set_opref_concrete(opref, captured);
    }
}

/// Box for reconstructed slot `k`: a live recipe register, or a fresh
/// `ConstRef` of an immortal/old capture when the register cannot carry
/// that capture. Interned NULL plus a NULL capture is PUSH_NULL and stays
/// the sentinel.
///
/// `set_opref_concrete` no-ops constants (`history.py` Const has a fixed
/// value). A ConstPtr from the originating trace can name a different
/// boxing than `concrete_r[k]` (the word `store_reconstructed_callee_array_image`
/// writes). `_do_getarrayitem_gc_any` then sanity-loads that word against
/// the heapcache box (`pyjitpl.py`). Pair the heapcache box to the live
/// capture: a restampable FrontendOp, otherwise a `ConstRef` of that word.
fn recipe_slot_box(
    ctx: &mut TraceCtx,
    registers_r: &[OpRef],
    concrete_r: &[majit_ir::Value],
    k: usize,
) -> OpRef {
    let opref = registers_r.get(k).copied().unwrap_or(OpRef::NONE);
    match concrete_r.get(k).copied() {
        Some(majit_ir::Value::Ref(gc)) if !gc.is_null() && gc != majit_ir::GcRef::NO_CONCRETE => {
            if opref.is_none() || opref.is_constant() {
                ctx.const_ref(gc.as_usize() as i64)
            } else {
                ctx.try_set_opref_concrete(opref, majit_ir::Value::Ref(gc));
                match ctx.box_value(opref) {
                    Some(majit_ir::Value::Ref(r)) if r == gc => opref,
                    _ => ctx.const_ref(gc.as_usize() as i64),
                }
            }
        }
        Some(majit_ir::Value::Void) | Some(majit_ir::Value::Ref(_)) | None => opref,
        Some(v) => {
            if !opref.is_none() && !opref.as_const_ptr().is_some_and(|g| g.is_null()) {
                ctx.try_set_opref_concrete(opref, v);
            }
            opref
        }
    }
}

fn emit_reconstructed_callee_pyframe(
    ctx: &mut TraceCtx,
    recipe: &ReconstructRecipe,
) -> Option<OpRef> {
    if !reconstructed_callee_recipe_is_portable(recipe) {
        return None;
    }
    let raw_code = recipe.code_ptr as *const pyre_interpreter::CodeObject;
    let code_ref = unsafe { &*raw_code };
    let (stack_base, frame_array_size) = callee_layout_for_call_assembler(code_ref);
    let nlocals = code_ref.varnames.len();
    let w_code = recover_inline_callee_code(recipe.jitcode_index) as pyre_object::PyObjectRef;
    // Pin the walked wrapper before `recover_inline_callee_globals_from_recipe`
    // and the two `const_ref` interns (`history.py` `ConstPtr` /
    // `id_or_identityhash` / `_allocate_shadow`). Re-read each word from
    // its extra-area slot (`gctransform/shadowstack.py` `push_roots`).
    let _recon_roots = pyre_object::gc_roots::push_roots();
    let recon_code_slot = _recon_roots.pin_roots(&[w_code]);
    let w_globals = recover_inline_callee_globals_from_recipe(ctx, recipe);
    if w_globals.is_null() {
        return None;
    }
    let _ = _recon_roots.pin_root(w_globals);
    let recon_ns_slot = recon_code_slot + 1;
    let pycode_const = ctx.const_ref(_recon_roots.get(recon_code_slot) as i64);
    let w_globals_const = ctx.const_ref(_recon_roots.get(recon_ns_slot) as i64);
    let locals_boxes: Vec<OpRef> = (0..nlocals)
        .map(|k| recipe_slot_box(ctx, &recipe.registers_r, &recipe.concrete_r, k))
        .collect();
    let freevar_cells: Vec<OpRef> = (nlocals..stack_base)
        .map(|k| recipe_slot_box(ctx, &recipe.registers_r, &recipe.concrete_r, k))
        .collect();
    // The operands live at the guard, at their `locals_cells_stack_w` slots:
    // the walk resumes mid-body and reads the frame image there (a callee
    // loop header's FOR_ITER peeks `array[valuestackdepth - 1]`, pyframe.py
    // `peekvalue`). Store the slots *and* the absolute depth; a prefix-only
    // `valuestackdepth` (`stack_base`) makes that peek a local/cell instead
    // of the iterator (`rebuild_from_resumedata` / `consume_boxes` refill
    // the rebuilt MIFrame's live image, including operand-stack depth).
    let stack_items: Vec<OpRef> = (stack_base..recipe.valuestackdepth)
        .map(|k| recipe_slot_box(ctx, &recipe.registers_r, &recipe.concrete_r, k))
        .collect();
    restamp_reconstructed_callee_prefix(ctx, recipe, stack_base);
    crate::helpers::emit_new_pyframe_inline_with_params(
        ctx,
        &locals_boxes,
        &freevar_cells,
        &stack_items,
        nlocals,
        frame_array_size,
        recipe.valuestackdepth,
        pycode_const,
        w_globals_const,
    )
}

/// Record one `PyFrame` per rebuilt callee of an exception-guard bridge,
/// before `prepare_resume_from_failure` records that guard. `len` tails
/// and `descr_call`'s tail build no frame.
fn record_rebuilt_callee_frames(
    ctx: &mut TraceCtx,
    ec_box: OpRef,
    recipes: &mut [ReconstructRecipe],
) {
    if !recipes.iter().any(recipe_records_callee_frame) {
        return;
    }
    let mut ec_seed = if !ec_box.is_none() {
        Some(ec_box)
    } else {
        None
    };
    for recipe in recipes.iter_mut() {
        if !recipe_records_callee_frame(recipe) {
            continue;
        }
        let Some(frame) = emit_reconstructed_callee_pyframe(ctx, recipe) else {
            continue;
        };
        let ec = match ec_seed {
            Some(ec) => ec,
            None => {
                let ec = crate::helpers::emit_current_execution_context(
                    ctx,
                    "ExecutionContext::ReconstructedCallee",
                );
                ec_seed = Some(ec);
                ec
            }
        };
        recipe.rebuilt_frame = Some(frame);
        recipe.rebuilt_ec = Some(ec);
    }
}

/// A SOME non-constant Ref slot whose box had no reconstructable value.
/// `resume.py consume_boxes` never fills `registers_r` with a box that has
/// no `getref_base()`. Consumers decline rather than store `NO_CONCRETE`.
fn recipe_has_unreconstructable_ref(recipe: &ReconstructRecipe) -> bool {
    recipe.concrete_r.iter().enumerate().any(|(k, slot)| {
        let Some(&opref) = recipe.registers_r.get(k) else {
            return false;
        };
        !opref.is_none()
            && !opref.is_constant()
            && matches!(slot, majit_ir::Value::Ref(r) if *r == majit_ir::GcRef::NO_CONCRETE)
    })
}

pub(crate) fn reconstructed_callee_recipe_is_portable(recipe: &ReconstructRecipe) -> bool {
    let raw_code = recipe.code_ptr as *const pyre_interpreter::CodeObject;
    if raw_code.is_null() {
        return false;
    }
    let code_ref = unsafe { &*raw_code };
    let (stack_base, _frame_array_size) = callee_layout_for_call_assembler(code_ref);
    let valuestackdepth = recipe.valuestackdepth;
    if recipe.nlocals != stack_base
        || recipe.registers_r.len() < valuestackdepth
        || stack_base > valuestackdepth
    {
        return false;
    }
    let (frame_reg, ec_reg) = portal_red_regs_at(recipe.jitcode_index);
    frame_reg != u16::MAX && ec_reg != u16::MAX
}

/// The resumed callee's own frame, when its resume section carried one the
/// walk can run on.
///
/// `resume.py consume_boxes` refills every register of the rebuilt `MIFrame`,
/// the `frame` red included, so the callee keeps running on the frame the
/// parent trace built: the one its `virtual_ref` scope names and its callees'
/// `f_backref` reach.  A second frame built here would be the one a traceback
/// records while `ExecutionContext.topframeref` still names the first, so the
/// traceback frame's `f_back` reads as `None` and a callee's `f_back` names the
/// other copy.
///
/// The walk runs the frame the way [`setup_reconstructed_callee_frame`]'s own
/// constructor would, so it is left in the same state that constructor leaves
/// its frame in: the locals/cells prefix stored through the heap cache, with
/// `valuestackdepth` at the recipe's captured depth. The frame's
/// `valuestackdepth` is a field of the resumed frame whose value the resume
/// data carries (`resume.py` `rebuild_from_resumedata` rebuilds one frame per
/// section with its own stack state); a FOR_ITER that already consumed its
/// item before the abort leaves that item above the stale depth otherwise.
/// Operand-stack temps stay as the deopt restore left them.  `None` — the
/// caller builds a frame — when the level carried no frame red.
///
/// An inlined callee's `PyFrame` is a nursery object (`NewWithVtable`).  The
/// store below can allocate, so the frame is pinned and the pointer is
/// re-read after; declining the nursery object and emitting a second
/// `PyFrame` is the split this function exists to prevent.
fn resume_reconstructed_callee_frame(
    ctx: &mut TraceCtx,
    recipe: &ReconstructRecipe,
    w_code: *const (),
    stack_base: usize,
) -> Option<(OpRef, *mut pyre_interpreter::PyFrame)> {
    let frame = recipe.frame;
    if frame.is_none() {
        return None;
    }
    let Some(majit_ir::Value::Ref(frame_ref)) = ctx.concrete_of_opref(frame) else {
        return None;
    };
    if frame_ref.is_null() || frame_ref == majit_ir::GcRef::NO_CONCRETE {
        return None;
    }
    let _roots = pyre_object::gc_roots::push_roots();
    // Pin the frame and the nursery `W_Code` together: `pin_root` can
    // collect, and `PyFrame.pycode == w_code` is pointer identity
    // (`gctransform/shadowstack.py` `push_roots`).
    let pin = _roots.pin_roots(&[
        frame_ref.as_usize() as pyre_object::PyObjectRef,
        w_code as pyre_object::PyObjectRef,
    ]);
    let concrete_frame = _roots.get(pin) as *mut pyre_interpreter::PyFrame;
    let w_code = _roots.get(pin + 1) as *const ();
    if concrete_frame.is_null() {
        return None;
    }
    let arr_ptr = unsafe {
        if (*concrete_frame).pycode != w_code {
            return None;
        }
        (*concrete_frame).locals_cells_stack_w
    };
    if arr_ptr.is_null() || unsafe { (*arr_ptr).len() } < stack_base {
        return None;
    }
    store_reconstructed_callee_array_image(
        ctx,
        frame,
        concrete_frame,
        recipe,
        &recipe.concrete_r,
        stack_base,
    )?;
    let live = pyre_object::gc_roots::shadow_stack_get(pin) as *mut pyre_interpreter::PyFrame;
    if live.is_null() {
        return None;
    }
    let _ = ctx.try_set_opref_concrete(frame, majit_ir::Value::Ref(majit_ir::GcRef(live as usize)));
    Some((frame, live))
}

/// The concrete `PyFrame` of a pending inline level, read from the frame
/// box's recorder cell, which the collector forwards.  A resumed callee keeps
/// its own nursery frame (`resume_reconstructed_callee_frame`), so a raw
/// pointer captured before a collecting call can name from-space.
pub(crate) fn pending_concrete_frame(ctx: &TraceCtx, pending: &PendingInlineFrame) -> usize {
    match ctx.concrete_of_opref(pending.sym.frame) {
        Some(majit_ir::Value::Ref(gc)) if !gc.is_null() && gc != majit_ir::GcRef::NO_CONCRETE => {
            gc.as_usize()
        }
        _ => pending.sym.concrete_vable_ptr() as usize,
    }
}

/// The app-level frame `recipe.frame` still names, including a nursery
/// object. `rebuild_from_resumedata` / `consume_virtualizable_boxes` do not
/// write the virtualizable, so locals the except handler stored before the
/// inlined loop (`e` in `except … as e`) remain in this array even when they
/// are dead at the loop-header live list.
fn original_callee_concrete_frame(
    ctx: &TraceCtx,
    recipe: &ReconstructRecipe,
    w_code: *const (),
    stack_base: usize,
) -> Option<*mut pyre_interpreter::PyFrame> {
    let Some(majit_ir::Value::Ref(frame_ref)) = ctx.concrete_of_opref(recipe.frame) else {
        return None;
    };
    if frame_ref.is_null() || frame_ref == majit_ir::GcRef::NO_CONCRETE {
        return None;
    }
    let concrete_frame = frame_ref.as_usize() as *mut pyre_interpreter::PyFrame;
    unsafe {
        if (*concrete_frame).pycode != w_code {
            return None;
        }
        let arr_ptr = (*concrete_frame).locals_cells_stack_w;
        if arr_ptr.is_null() || (*arr_ptr).len() < stack_base {
            return None;
        }
    }
    Some(concrete_frame)
}

/// Store the reconstructed `locals_cells_stack_w` image into a concrete
/// `PyFrame` the walk is about to run.
///
/// Locals/cells are always written. Operand-stack slots whose recipe
/// concrete is a real Ref are written too: opcode-start resume re-pops
/// those slots (`pyframe.py` `popvalue`), and a COMPARE `== 0` keeps the
/// const operand only in `const_ref_slots`. Skipping them left the array
/// as the tracing pops NULLed it, so the bridge walk's `getarrayitem_vable`
/// folded `ConstPtr(0)` into `CallMayForceR` and aborted
/// (`MayForceNullRefArgUnsupported`). `PUSH_NULL` `ConstPtr(0)` is also
/// written: skipping the null store left a leftover local (`names` on
/// `frame_names`) that CALL prepends (`list.append() 2 given`). A
/// mid-CALL recipe that dropped a slot still has Void / `NO_CONCRETE`
/// there; those are not written, so a CALL sentinel the deopt restore
/// already placed is left alone.
///
/// `concrete_r` is the image to write now: a minor collection between capture
/// and this store can move young objects, so the caller passes the current
/// words (re-read from roots taken before the allocation) rather than the
/// addresses captured in `recipe.concrete_r`.
fn store_reconstructed_callee_array_image(
    ctx: &mut TraceCtx,
    frame: OpRef,
    concrete_frame: *mut pyre_interpreter::PyFrame,
    recipe: &ReconstructRecipe,
    concrete_r: &[majit_ir::Value],
    stack_base: usize,
) -> Option<()> {
    let arr_ptr = unsafe { (*concrete_frame).locals_cells_stack_w };
    if arr_ptr.is_null() {
        return Some(());
    }
    let arr_len = unsafe { (*arr_ptr).len() };
    let store_end = stack_base.min(arr_len).min(recipe.registers_r.len());
    let locals_array = frame_locals_cells_stack_array(ctx, frame);
    ctx.try_set_opref_concrete(
        locals_array,
        majit_ir::Value::Ref(majit_ir::GcRef(arr_ptr as usize)),
    );
    // Keyed like `emit_new_pyframe_inline_with_params`: the walk reads the
    // locals through `getarrayitem_vable`, whose descr is the virtualizable
    // info's array item descr.
    let array_descr = pyobject_gcarray_descr();
    let heapcache_item_descr_index = ctx
        .virtualizable_info()
        .map(|info| info.array_item_descr(0).index())
        .unwrap_or_else(|| array_descr.index());
    // `frame_locals_cells_stack_array` records GETFIELD_GC_R and can collect.
    // `push_roots` / `pop_roots` (`shadowstack.py`) pin the array, the frame,
    // and each prefix word first so a minor rewrites them; the GETFIELD then
    // re-reads the forwarded array from the shadow stack before stamping it.
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(arr_ptr as pyre_object::PyObjectRef);
    let _ = pyre_object::gc_roots::pin_root(concrete_frame as pyre_object::PyObjectRef);
    for k in 0..store_end {
        let opref = recipe.registers_r.get(k).copied().unwrap_or(OpRef::NONE);
        let captured = concrete_r.get(k).copied().unwrap_or(majit_ir::Value::Void);
        let live = rooted_recipe_ref(ctx, opref, captured);
        if matches!(live, majit_ir::Value::Ref(gc) if gc == majit_ir::GcRef::NO_CONCRETE) {
            return None;
        }
        let ptr = match live {
            majit_ir::Value::Ref(gc) if !gc.is_null() && gc != majit_ir::GcRef::NO_CONCRETE => {
                gc.as_usize() as pyre_object::PyObjectRef
            }
            _ => PY_NULL,
        };
        let _ = pyre_object::gc_roots::pin_root(ptr);
    }
    // `_opimpl_setfield_gc_any` → `heapcache.setfield` of the array SSA
    // `emit_new_pyframe_inline_with_params` already cached (`NewArrayClear`),
    // not a `ConstPtr` of the tracing-time nursery pointer. `FrameBox::new`
    // allocated a different array; bind that SSA's concrete to it so
    // GETFIELD sanity (`_opimpl_getfield_gc_any_pureornot`) sees the same
    // object. A constant pointer here bakes the trace-time array into
    // every later resume of the compiled guard (`rec()` then answers a
    // constant `n`).
    let live_arr =
        pyre_object::gc_roots::shadow_stack_get(root_base) as *mut pyre_object::FixedObjectArray;
    if !live_arr.is_null() {
        let locals_descr = frame_locals_cells_stack_descr();
        let locals_idx = locals_descr.index();
        if let Some(array_ssa) = ctx
            .heapcache_getfield_cached(frame, locals_idx)
            .filter(|b| !b.is_constant() && b.ty() == Some(majit_ir::Type::Ref))
        {
            ctx.try_set_opref_concrete(
                array_ssa,
                majit_ir::Value::Ref(majit_ir::GcRef(live_arr as usize)),
            );
            ctx.record_op_with_descr(OpCode::SetfieldGc, &[frame, array_ssa], locals_descr);
            ctx.heapcache_setfield_cached(frame, locals_idx, array_ssa);
        }
    }
    let locals_array = frame_locals_cells_stack_array(ctx, frame);
    let live_arr =
        pyre_object::gc_roots::shadow_stack_get(root_base) as *mut pyre_object::FixedObjectArray;
    if !live_arr.is_null() {
        ctx.try_set_opref_concrete(
            locals_array,
            majit_ir::Value::Ref(majit_ir::GcRef(live_arr as usize)),
        );
    }
    for k in 0..store_end {
        let value = recipe_slot_box(ctx, &recipe.registers_r, concrete_r, k);
        // `execute_setarrayitem_gc` then `heapcache.setarrayitem` of the
        // same box (`pyjitpl.py`). The live word is `concrete_r[k]`; the
        // heapcache box must name that object so `_do_getarrayitem_gc_any`
        // sanity agrees.
        let value = match concrete_r.get(k).copied() {
            Some(majit_ir::Value::Ref(gc))
                if gc != majit_ir::GcRef::NO_CONCRETE && !gc.is_null() =>
            {
                match ctx.box_value(value) {
                    Some(majit_ir::Value::Ref(r)) if r == gc => value,
                    _ => ctx.const_ref(gc.as_usize() as i64),
                }
            }
            _ => value,
        };
        if !value.is_none() {
            let idx = ctx.const_int(k as i64);
            ctx.record_op_with_descr(
                OpCode::SetarrayitemGc,
                &[locals_array, idx, value],
                array_descr.clone(),
            );
            ctx.heapcache_setarrayitem(locals_array, idx, heapcache_item_descr_index, value);
        }
        let live_arr = pyre_object::gc_roots::shadow_stack_get(root_base)
            as *mut pyre_object::FixedObjectArray;
        let live_val = pyre_object::gc_roots::shadow_stack_get(root_base + 2 + k);
        if !live_arr.is_null() {
            if !live_val.is_null() {
                unsafe { (*live_arr).set_ref(k, live_val) };
            } else if value.as_const_ptr().is_some_and(|g| g.is_null())
                || matches!(
                    concrete_r.get(k),
                    Some(&majit_ir::Value::Ref(gc))
                        if gc.is_null() && gc != majit_ir::GcRef::NO_CONCRETE
                )
            {
                // `PUSH_NULL` `ConstPtr(0)` must land in the array.
                // Skipping the null write left a leftover local that CALL
                // prepends (`list.append() 2 given`). `NO_CONCRETE` still
                // skips so a mid-CALL deopt sentinel the restore already
                // placed is left alone.
                unsafe { (*live_arr).set_ref(k, PY_NULL) };
            }
        }
    }
    let live_arr =
        pyre_object::gc_roots::shadow_stack_get(root_base) as *mut pyre_object::FixedObjectArray;
    let live_frame =
        pyre_object::gc_roots::shadow_stack_get(root_base + 1) as *mut pyre_interpreter::PyFrame;
    if !live_arr.is_null() {
        ctx.try_set_opref_concrete(
            locals_array,
            majit_ir::Value::Ref(majit_ir::GcRef(live_arr as usize)),
        );
    }
    // The frame may already be old, and the stores above can hand it young
    // references.
    frame_array_write_barrier(live_frame as *mut u8, live_arr);
    let published_vsd = recipe
        .valuestackdepth
        .min(arr_len)
        .max(stack_base.min(arr_len));
    let vsd = ctx.const_int(published_vsd as i64);
    let vsd_descr = crate::descr::pyframe_stack_depth_descr();
    ctx.execute_setfield_gc(frame, vsd, vsd_descr);
    let live_frame =
        pyre_object::gc_roots::shadow_stack_get(root_base + 1) as *mut pyre_interpreter::PyFrame;
    if !live_frame.is_null() {
        unsafe { (*live_frame).valuestackdepth = published_vsd };
    }
    Some(())
}

/// Operand-stack pin for the allocate path of
/// [`setup_reconstructed_callee_frame`].
///
/// `ResumeDataBoxReader.decode_box` maps `NULLREF` to `CONST_NULL`: a
/// decoded `Ref`, including null, is the slot value and is never permission
/// to read another frame. CALL pushes a null self sentinel, so `Ref(0)` is
/// real. `GcRef::NO_CONCRETE` is not a decoded box. A non-Ref capture (the
/// slot was not decoded) falls back to a non-null `orig_value`, else
/// `PY_NULL`.
fn reconstructed_stack_slot_value(
    captured: majit_ir::Value,
    orig_value: Option<pyre_object::PyObjectRef>,
) -> Option<pyre_object::PyObjectRef> {
    match captured {
        majit_ir::Value::Ref(gc) if gc == majit_ir::GcRef::NO_CONCRETE => None,
        majit_ir::Value::Ref(gc) => Some(gc.as_usize() as pyre_object::PyObjectRef),
        _ => orig_value
            .filter(|p| !p.is_null())
            .or(Some(pyre_object::PY_NULL)),
    }
}

pub(crate) fn setup_reconstructed_callee_frame(
    ctx: &mut TraceCtx,
    is_being_profiled: bool,
    recipe: &ReconstructRecipe,
    execution_context: *const pyre_interpreter::PyExecutionContext,
    ec_box: OpRef,
    parent_frames: Vec<ResumeFrameState>,
) -> Option<(PendingInlineFrame, Vec<OpRef>)> {
    if !reconstructed_callee_recipe_is_portable(recipe) {
        return None;
    }
    let recipe = &ctx.reconstruct_recipe_with_current_refs(recipe);
    if recipe_has_unreconstructable_ref(recipe) {
        return None;
    }
    let raw_code = recipe.code_ptr as *const pyre_interpreter::CodeObject;
    let code_ref = unsafe { &*raw_code };
    let (stack_base, _frame_array_size) = callee_layout_for_call_assembler(code_ref);
    let nlocals = code_ref.varnames.len();
    let valuestackdepth = recipe.valuestackdepth;
    let (frame_reg, ec_reg) = portal_red_regs_at(recipe.jitcode_index);

    let w_code = recover_inline_callee_code(recipe.jitcode_index) as *const ();
    // Nursery `PyCode`: pin before `recover_inline_callee_globals_from_recipe`
    // / `restamp` / `resume_reconstructed_callee_frame`
    // (`gctransform/shadowstack.py` `push_roots`).
    let _setup_roots = pyre_object::gc_roots::push_roots();
    let setup_code_slot = _setup_roots.pin_roots(&[w_code as pyre_object::PyObjectRef]);
    let w_globals = recover_inline_callee_globals_from_recipe(ctx, recipe);
    if w_globals.is_null() {
        return None;
    }
    let _ = _setup_roots.pin_root(w_globals);
    let setup_ns_slot = setup_code_slot + 1;
    restamp_reconstructed_callee_prefix(ctx, recipe, stack_base);
    // The resume section's own frame red (`resume.py consume_boxes`).
    // Building a second frame would split the traceback `f_back` chain.
    let w_code = _setup_roots.get(setup_code_slot) as *const ();
    let resumed = if w_code.is_null() {
        None
    } else {
        resume_reconstructed_callee_frame(ctx, recipe, w_code, stack_base)
    };
    // The box recorded before `prepare_resume_from_failure`. A missing box
    // after that guard must not be allocated here: the snapshot would name it.
    // Resume keeps the original frame, including a nursery object.  When it
    // does not (no frame red, pycode mismatch, empty array), emit a new
    // virtual for a new concrete; stamping a fresh FrameBox onto the same
    // virtual would leave the heapcache holding the old
    // `locals_cells_stack_w` while the new concrete has a new array
    // (`_opimpl_getfield_gc_any_pureornot` sanity check). Copy dead locals
    // off the original array below so `consume_virtualizable_boxes` not
    // writing the virtualizable is still true of the app-level frame.
    let frame_vable = if let Some((frame, _)) = resumed {
        frame
    } else if let Some(frame) = recipe.rebuilt_frame {
        frame
    } else if ctx.bridge_exception_resume_prepared() {
        return None;
    } else {
        emit_reconstructed_callee_pyframe(ctx, recipe)?
    };
    // `PyPyJitDriver.reds = ['frame', 'ec']`: `perform_call` gives an inlined
    // callee the caller's own `ec` Box. Prefer the box paired with the
    // pre-guard frame. A bridge whose resume data held no value at the portal
    // `ec` color arrives with an empty `ec_box` (`bridge_ec_missing`). Read
    // the thread's own context instead — a ConstPtr built from the concrete
    // pointer would bake the recording thread's ExecutionContext into every
    // bridge compiled from this loop.
    let ec_seed = if let Some(ec) = recipe.rebuilt_ec {
        ec
    } else if !ec_box.is_none() {
        ec_box
    } else if ctx.bridge_exception_resume_prepared() {
        return None;
    } else {
        crate::helpers::emit_current_execution_context(ctx, "ExecutionContext::ReconstructedCallee")
    };

    // A callee whose payload carries no owner PyCode cannot receive a
    // concrete frame; its residual calls and the blackhole preflight would
    // both decline on the unset frame pointer, so decline here.
    let w_code = _setup_roots.get(setup_code_slot) as *const ();
    if w_code.is_null() {
        return None;
    }
    // Allocate-path stack pins stay live until after `set_opref_concrete`.
    // `store_reconstructed_callee_array_image` and `assemble_bridge_inline_pending`
    // can minor-collect; a `Vec<Value>` copy of those refs is not a root.
    let mut held_callee_roots: Option<pyre_object::gc_roots::RootScope> = None;
    let mut stack_slot_root = 0usize;
    let concrete_frame_ptr = if let Some((_, ptr)) = resumed {
        ptr
    } else {
        // `perform_call` (`pyjitpl.py`) is three lines — `newframe` +
        // `setup_call` + `raise ChangeFrame` — and `newframe` builds an
        // `MIFrame` and nothing else: upstream has no recording-time app-level
        // frame to hand out here, because the app-level frame appears only as
        // ordinary traced code when PyPy traces the interpreter's own frame
        // construction.  pyre does not trace that construction, so the concrete
        // `PyFrame` an inlined callee needs has to be built explicitly.
        // The forward-inline callee does so with a GC-managed `FrameBox`
        // whose pointer is stamped onto the emitted vable
        // (`try_walker_inline_resolved_user_call_inner` in `inline_call.rs`).  The
        // reconstructed carrier callee needs the same object: its residual calls
        // run through `execute_inline_residual_call(frame, nargs)`, and the abort
        // image names
        // this framestack level by its frame pointer.  A vable with no concrete
        // makes both decline — the residual call on its frame argument, and the
        // blackhole preflight on the unset frame pointer — so the drain aborts
        // after its sub-walk already executed a side effect and the rollback to the
        // guard then replays it.
        // `perform_call` (pyjitpl.py) and a bridge resume
        // (resume.py) both allocate the callee MIFrame and then fill its
        // boxes — `newframe(jitcode)` + `setup_call` / `consume_boxes`. Neither
        // allocates an app-level frame; upstream never needs to, because there the
        // app-level frame is built by traced interpreter code. pyre has to supply
        // it. The emitted `frame_vable` above is the runtime half; give
        // it the matching recording-time PyFrame so residuals that consume the
        // frame red can execute while tracing. Without this value the very first
        // such residual sees a symbolic-only Ref and the carrier sub-walk aborts.
        //
        // Root the code, globals, optional original frame, the locals/cells
        // prefix, and one slot per operand position before any allocation.
        // Operand k lives at the fixed index `slot_root+k` (the Ref value or
        // PY_NULL). The cell list is allocated after those pins and sits at
        // `slot_root+valuestackdepth`, so a freevar callee with a FOR_ITER
        // iterator on the stack does not hand the iterator to the frame as
        // its closure.
        // `resume.py rebuild_from_resumedata` / `consume_boxes` fill the
        // rebuilt frame from the current box values; the shadow-stack slot
        // is the box value that survives a collection. The resulting
        // GC-managed FrameBox relinquishes only its host handle after the
        // frontend op becomes its trace root.
        let concrete_roots = pyre_object::gc_roots::push_roots();
        let root_base = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(_setup_roots.get(setup_code_slot));
        let _ = pyre_object::gc_roots::pin_root(_setup_roots.get(setup_ns_slot));
        // Pin the parent-trace frame before reading it: a nursery object
        // moves on the FrameBox allocation below. Dead locals at the
        // loop-header live list (`get_list_of_active_boxes`) still sit in
        // that array; `consume_virtualizable_boxes` does not write them,
        // and the prefix and operand pins both fall back to it.
        let orig_frame = original_callee_concrete_frame(
            ctx,
            recipe,
            pyre_object::gc_roots::shadow_stack_get(root_base) as *const (),
            stack_base,
        );
        if let Some(orig) = orig_frame {
            let _ = pyre_object::gc_roots::pin_root(orig as pyre_object::PyObjectRef);
        }
        let slot_root = pyre_object::gc_roots::shadow_stack_len();
        for (slot, &captured) in recipe.concrete_r[..stack_base].iter().enumerate() {
            let opref = recipe.registers_r.get(slot).copied().unwrap_or(OpRef::NONE);
            let captured = rooted_recipe_ref(ctx, opref, captured);
            if matches!(captured, majit_ir::Value::Ref(gc) if gc == majit_ir::GcRef::NO_CONCRETE) {
                return None;
            }
            let from_recipe = match captured {
                majit_ir::Value::Ref(gc) if gc != majit_ir::GcRef::NO_CONCRETE && !gc.is_null() => {
                    Some(gc.as_usize() as pyre_object::PyObjectRef)
                }
                majit_ir::Value::Ref(_) | majit_ir::Value::Void => None,
                _ => return None,
            };
            let from_orig = orig_frame.and_then(|orig| {
                concrete_stack_value(orig as usize, slot).filter(|ptr| !ptr.is_null())
            });
            let value = match (from_recipe, from_orig) {
                (Some(ptr), _) => ptr,
                (None, Some(ptr)) => ptr,
                (None, None) if slot >= nlocals && slot < stack_base => return None,
                (None, None) => pyre_object::PY_NULL,
            };
            let _ = pyre_object::gc_roots::pin_root(value);
        }
        // `consume_boxes` / `ResumeDataBoxReader.decode_box` read the box's
        // current GCREF (`liveboxes` / `get_ref_value`). This recipe is a
        // clone; a preceding publication or allocation can forward the
        // recorder cell without rewriting `concrete_r`, so re-read it here.
        // `decode_box` maps `NULLREF` to `CONST_NULL`: a decoded Ref,
        // including null, is the slot value. CALL pushes a null self
        // sentinel, so `Ref(0)` is real and is never permission to read
        // `orig_frame`. `GcRef::NO_CONCRETE` is not a decoded box; a non-Ref
        // capture (the slot was not decoded) still falls back to a non-null
        // `orig_frame` slot, else PY_NULL.
        for k in stack_base..valuestackdepth {
            let opref = recipe.registers_r.get(k).copied().unwrap_or(OpRef::NONE);
            let captured = recipe
                .concrete_r
                .get(k)
                .copied()
                .unwrap_or(majit_ir::Value::Void);
            let captured = rooted_recipe_ref(ctx, opref, captured);
            let orig_value = match captured {
                majit_ir::Value::Ref(_) => None,
                _ => orig_frame.and_then(|orig| {
                    concrete_stack_value(orig as usize, k).filter(|p| !p.is_null())
                }),
            };
            let value = reconstructed_stack_slot_value(captured, orig_value)?;
            let _ = pyre_object::gc_roots::pin_root(value);
        }
        // `initialize_frame_scopes` reads the closure as the freevar cells
        // alone and allocates each pure cellvar itself; the rebuilt cells of
        // both bands are stored over the array by
        // `store_reconstructed_callee_array_image` below.
        let freevar_base = nlocals + pyre_interpreter::pyframe::npure_cellvars(code_ref);
        let closure = if stack_base == freevar_base {
            pyre_object::PY_NULL
        } else {
            let cells: Vec<_> = (freevar_base..stack_base)
                .map(|i| pyre_object::gc_roots::shadow_stack_get(slot_root + i))
                .collect();
            let arr = unsafe { pyre_object::alloc_mro_block_young_gc(&cells) };
            if arr.is_null() && pyre_object::gc_hook::gc_alloc_failed_pending() {
                return None;
            }
            pyre_object::gc_roots::pin_root(arr as pyre_object::PyObjectRef)
        };
        let closure_root = (stack_base != freevar_base).then_some(slot_root + valuestackdepth);
        let current_code = pyre_object::gc_roots::shadow_stack_get(root_base) as *const ();
        let current_globals = pyre_object::gc_roots::shadow_stack_get(root_base + 1);
        let current_closure = closure_root
            .map(pyre_object::gc_roots::shadow_stack_get)
            .unwrap_or(closure);
        let mut concrete_frame = match pyre_interpreter::pyframe::FrameBox::new(
            match pyre_interpreter::pyframe::PyFrame::try_new_for_call_with_closure_and_globals_obj(
                current_code,
                current_globals,
                execution_context,
                current_closure,
                pyre_interpreter::pyframe::FrameLocalsArrayAllocation::NurseryGc,
            ) {
                Ok(frame) => frame,
                Err(err) => {
                    crate::trace::set_walk_end_propagated_exception(err);
                    return None;
                }
            },
        ) {
            Ok(frame) => frame,
            Err(err) => {
                crate::trace::set_walk_end_propagated_exception(err);
                return None;
            }
        };
        // `function.py` writes locals after `createframe`. The prefix
        // already sits on the shadow stack (`slot_root`).
        for i in 0..nlocals {
            concrete_frame.set_locals_w(i, pyre_object::gc_roots::shadow_stack_get(slot_root + i));
        }
        // The `drop(concrete_frame)` below relinquishes only the host handle for a
        // GC-owned frame. `FrameBox::new` falls back to `new_boxed` whenever the
        // stable allocator answers null, and that box's `drop` FREES the frame —
        // which would leave the `pending.sym.concrete_vable_ptr` published further
        // down dangling for the rest of the recording. Decline rather than publish
        // a pointer this scope is about to invalidate; the `FrameBox` then frees
        // itself on the way out, as it should.
        if !concrete_frame.is_gc_owned() {
            return None;
        }
        // FrameBox::new (and w_tuple_new) may have moved young objects; the
        // pinned slots hold the forwarded addresses, recipe.concrete_r does not.
        let live_prefix: Vec<majit_ir::Value> = (0..stack_base)
            .map(|k| {
                majit_ir::Value::Ref(majit_ir::GcRef(pyre_object::gc_roots::shadow_stack_get(
                    slot_root + k,
                ) as usize))
            })
            .collect();
        let mut live_stack = vec![majit_ir::Value::Void; valuestackdepth];
        for k in 0..stack_base.min(valuestackdepth) {
            live_stack[k] = live_prefix[k];
        }
        for k in stack_base..valuestackdepth {
            let pinned = pyre_object::gc_roots::shadow_stack_get(slot_root + k);
            live_stack[k] = if !pinned.is_null() {
                majit_ir::Value::Ref(majit_ir::GcRef(pinned as usize))
            } else {
                match recipe.concrete_r.get(k).copied() {
                    Some(majit_ir::Value::Ref(_)) | None => majit_ir::Value::Void,
                    Some(other) => other,
                }
            };
        }
        // `PyFrame::new_for_call_*` leaves `valuestackdepth` at the locals/cells
        // prefix. Write the operand stack from the shadow-stack slots (`consume_boxes`
        // fills the rebuilt frame from the current box values) and bump the depth
        // so a residual `FOR_ITER` peek on this recording-time frame sees
        // the same iterator the symbolic image holds.
        let frame_ptr = concrete_frame.as_mut_ptr() as usize;
        for k in stack_base..valuestackdepth {
            store_live_frame_array_slot(frame_ptr, k, live_stack[k]);
        }
        store_live_frame_static_int(frame_ptr, 2, valuestackdepth as i64);
        let concrete_frame_ptr = concrete_frame.as_mut_ptr();
        ctx.set_opref_concrete(
            frame_vable,
            majit_ir::Value::Ref(majit_ir::GcRef(concrete_frame_ptr as usize)),
        );
        // Pins sit at `slot_root+k` (before the closure tuple). Later
        // `stack_slot_root + (k - stack_base)` therefore equals `slot_root+k`
        // for every live register, locals included.
        stack_slot_root = slot_root + stack_base;
        store_reconstructed_callee_array_image(
            ctx,
            frame_vable,
            concrete_frame_ptr,
            recipe,
            &live_prefix,
            stack_base,
        )?;
        let vsd = ctx.const_int(valuestackdepth as i64);
        let vsd_descr = crate::descr::pyframe_stack_depth_descr();
        let vsd_idx = vsd_descr.index();
        ctx.record_op_with_descr(OpCode::SetfieldGc, &[frame_vable, vsd], vsd_descr);
        ctx.heapcache_setfield_cached(frame_vable, vsd_idx, vsd);
        drop(concrete_frame);
        // Keep the pins across `assemble_bridge_inline_pending` and the
        // `set_opref_concrete` loop. Re-read via `shadow_stack_get`, matching
        // `store_reconstructed_callee_array_image` / `consume_boxes`.
        held_callee_roots = Some(concrete_roots);
        concrete_frame_ptr
    };

    let mut pending = assemble_bridge_inline_pending(
        ctx,
        is_being_profiled,
        recipe,
        execution_context,
        parent_frames,
    )?;
    pending.sym.frame = frame_vable;
    // A resumed callee keeps its own nursery `PyFrame`, which
    // `assemble_bridge_inline_pending` may have moved; the recorder cell is
    // forwarded by the collector, the raw copy is not.
    if resumed.is_some() {
        let frame = pending_concrete_frame(ctx, &pending) as *mut u8;
        pending.sym.bind_concrete_vable_ptr(frame);
    } else {
        pending
            .sym
            .set_concrete_vable_ptr_unrooted(concrete_frame_ptr as *mut u8);
    }
    // The portal reds are [frame, ec], force-alive at every pc; a guard snapshot
    // (`collect_outer_active_boxes`) reads ec at portal_ec_reg via
    // `sym.execution_context`.  `assemble_bridge_inline_pending` only seeds it
    // from `parent_frames.first()`, so seed it directly here for the
    // walker-driven callee (an unset ec surfaces as a liveness-active NONE
    // panic at the first in-callee guard).
    if pending.sym.execution_context.is_none() {
        pending.sym.execution_context = ec_seed;
    }

    let max_reg = valuestackdepth
        .max(frame_reg as usize + 1)
        .max(ec_reg as usize + 1)
        .max(recipe.registers_r_color.len());
    let mut argboxes_r: Vec<OpRef> = vec![OpRef::NONE; max_reg];
    let pop_dests = pop_dest_ref_colors(recipe.jitcode_index, recipe.jitcode_pc);
    // `resume.py consume_boxes` fills `MIFrame.registers_r` by color. Seed
    // that bank first, then invert semantic slots onto colors so a live
    // decoded box (`ResumeDataBoxReader.decode_box`) is not replaced by
    // encoder `CONST_NULL` from the frame-array image. Portal reds are
    // written after the color bank and before the slot inversion.
    // After-pops dest `CONST_NULL` (`PUSH_NULL`) is a decoded register,
    // not an encoder hole: skip only non-dest nulls so inversion cannot
    // put the opcode-entry local (`siftup.pos`) on that color.
    for (c, &opref) in recipe.registers_r_color.iter().enumerate() {
        if opref.is_none() || c == frame_reg as usize || c == ec_reg as usize {
            continue;
        }
        if crate::jitcode_dispatch::opref_is_null_const_ptr(opref)
            && pop_dests.iter().all(|&d| d as usize != c)
        {
            continue;
        }
        if c >= argboxes_r.len() {
            argboxes_r.resize(c + 1, OpRef::NONE);
        }
        argboxes_r[c] = opref;
        if !opref.is_constant() {
            if let Some(v @ majit_ir::Value::Int(_)) = recipe.concrete_r_color.get(c).copied() {
                ctx.set_opref_concrete(opref, v);
            } else if let Some(majit_ir::Value::Ref(gc)) = recipe.concrete_r_color.get(c).copied()
                && !gc.is_null()
                && gc != majit_ir::GcRef::NO_CONCRETE
            {
                let live = rooted_recipe_ref(ctx, opref, majit_ir::Value::Ref(gc));
                if let majit_ir::Value::Ref(g) = live
                    && !g.is_null()
                    && g != majit_ir::GcRef::NO_CONCRETE
                {
                    ctx.set_opref_concrete(opref, live);
                }
            }
        }
    }
    argboxes_r[frame_reg as usize] = frame_vable;
    argboxes_r[ec_reg as usize] = ec_seed;
    // The recipe's `registers_r` is SEMANTIC-slot-indexed (filled from the
    // frame vable's `locals_cells_stack_w` array), but the re-executed callee
    // reads its registers by post-rename COLOR. After stack-slot-pinning
    // removal a live operand-stack slot's color is per-program-point
    // (`pcdep_color_slots`) and need not equal `nlocals + d` — the encoder
    // (`get_list_of_active_boxes`) maps color→slot via
    // `semantic_ref_slot_for_reg_color`, so invert it here to land each stack
    // value at the color the dispatcher will touch. Placing it at the raw slot
    // index (the old identity assumption) lands it under the wrong register and
    // leaves the true color still holding the portal-red seed (frame/ec) whose
    // color the register allocator reused for this stack slot. A slot image
    // does not replace a box the numbering stream put in that color; it still
    // replaces a frame/ec red seed whose color the register allocator reused
    // for this stack slot.
    // Falls back to identity when no live color owns the slot (empty map /
    // non-diverging coloring).
    //
    // `consume_boxes` (`resume.py rebuild_from_resumedata`) refills every live
    // register of the rebuilt MIFrame, so the locals/cells prefix lands at its
    // colors too: a local the body keeps in a color across the resume
    // coordinate is read from that color, not reloaded from the frame. A
    // colored jitcode with no color for a prefix slot at this coordinate keeps
    // that local in the frame alone; only an uncolored skeleton/fixture has the
    // identity layout.
    let pcdep_trivia = pcdep_trivia_at(recipe.jitcode_index, recipe.jitcode_pc);
    let colored = pcdep_trivia.is_some();
    let pcdep = pcdep_trivia.unwrap_or_default();
    // The allocate path re-reads Refs from the still-live shadow-stack pins
    // after every collecting call. The resume path uses the recorder cell
    // (`rooted_recipe_ref`) so a copy in `recipe.concrete_r` cannot go stale
    // across `assemble_bridge_inline_pending`.
    for k in 0..valuestackdepth {
        let opref = recipe.registers_r[k];
        if opref.is_none() {
            continue;
        }
        let color = if k < stack_base && colored {
            semantic_slot_color_for_ref_slot(&pcdep, k)
        } else {
            reconstructed_ref_slot_color(&pcdep, k)
        };
        let color = match color {
            Some(color) => color,
            // An entirely uncolored skeleton/fixture retains the historical
            // identity layout.  Once a per-PC color map exists, however, an
            // unmapped semantic slot has no register at this coordinate (for
            // example PUSH_NULL's call sentinel).  Treating its slot number as
            // a color can overwrite a different mapped value: `_richcmp`'s
            // `[op, NULL, lhs, rhs]` resume otherwise writes the NULL sentinel
            // over `op`'s color and the bridge calls a null callable.
            None => continue,
        };
        if !reconstructed_local_may_seed_color(k, stack_base, color, &pop_dests) {
            continue;
        }
        if color >= argboxes_r.len() {
            argboxes_r.resize(color + 1, OpRef::NONE);
        }
        let existing = argboxes_r[color];
        // A color already holding a decoded live object is the `consume_boxes`
        // register. Encoder `CONST_NULL` in the frame-array image must not
        // replace it (`ResumeDataBoxReader.decode_box`).
        if !reconstructed_box_holds_live_ref(ctx, existing) {
            argboxes_r[color] = opref;
        }
        let opref = argboxes_r[color];
        // `box.value` parity at the frame boundary (mirror `ref_return/r`):
        // thread the reconstructed slot's concrete onto the OpRef-keyed shadow
        // so the re-executed callee's speculation gates
        // see the live value's class. The
        // emitted specialization stays runtime-correct (guard_class + int_op on
        // the unboxed register); the concrete is only the tracing shadow, as for
        // any resumed operand. Skips constants (`constants.get_value` is
        // authoritative) and non-value (`Void`) slots, and the prefix, which
        // `restamp_reconstructed_callee_prefix` already stamped.
        if k >= stack_base && !opref.is_constant() && !reconstructed_box_holds_live_ref(ctx, opref)
        {
            if let Some(v @ majit_ir::Value::Int(_)) = recipe.concrete_r.get(k).copied() {
                ctx.set_opref_concrete(opref, v);
            } else if let Some(majit_ir::Value::Ref(gc)) = recipe.concrete_r.get(k).copied()
                && !gc.is_null()
                && gc != majit_ir::GcRef::NO_CONCRETE
            {
                // A NULL recipe concrete is an unmaterialized frame-image
                // hole, not evidence that the symbolic box is Python NULL.
                // Keep any stronger fact already attached to the OpRef (for
                // example the non-null callable pinned by GUARD_VALUE), just
                // as the locals-prefix restamp above does.
                let live = if held_callee_roots.is_some() {
                    majit_ir::Value::Ref(majit_ir::GcRef(pyre_object::gc_roots::shadow_stack_get(
                        stack_slot_root + (k - stack_base),
                    ) as usize))
                } else {
                    rooted_recipe_ref(ctx, opref, majit_ir::Value::Ref(gc))
                };
                if let majit_ir::Value::Ref(g) = live
                    && !g.is_null()
                    && g != majit_ir::GcRef::NO_CONCRETE
                {
                    ctx.set_opref_concrete(opref, live);
                }
            }
        }
    }
    drop(held_callee_roots);

    Some((pending, argboxes_r))
}

pub fn execute_inline_residual_call(
    frame: &mut pyre_interpreter::pyframe::PyFrame,
    nargs: usize,
) -> Result<(), pyre_interpreter::PyError> {
    let required = nargs + 2; // callable + null/self + args
    if frame.valuestackdepth < frame.stack_base() + required {
        return Err(pyre_interpreter::PyError::type_error(
            "inline residual call stack underflow",
        ));
    }

    let mut args = Vec::with_capacity(nargs);
    for _ in 0..nargs {
        args.push(frame.pop());
    }
    args.reverse();
    let _null_or_self = frame.pop();
    let callable = frame.pop();
    let result = pyre_interpreter::call::call_callable_inline_residual(frame, callable, &args)?;
    frame.push(result);
    Ok(())
}

// inline_trace_and_execute / trace_through_callee removed — the trait
// meta-interpreter that replaced them (PyreMetaInterp.interpret() +
// push_inline_frame) is itself retired (#203); the FBW walker
// handles both root and inline frames.

/// `pypy/objspace/std/listobject.py is_plain_int1` parity.
///
/// IntegerListStrategy stores raw i64 and so cannot preserve the
/// W_*Object pointer identity of its elements. PyPy therefore demotes
/// to object strategy on insertion of any value whose exact type is
/// not `W_IntObject` — bools, int subclasses (PyPy `W_IntObjectUser`
/// from `interpreter/typedef.py subcls`), and `W_LongObject` whose
/// value doesn't fit in a machine int.
///
/// Delegates to the single `pyre_object::is_plain_int1` helper that
/// already implements the full upstream predicate including the
/// int-subclass rejection (`listobject.rs`).
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn int_strategy_preserves_identity(value: pyre_object::PyObjectRef) -> bool {
    unsafe { pyre_object::is_plain_int1(value) }
}

/// Test-only RAII guard: swap a `MetaInterpStaticData` into the process-global
/// `METAINTERP_SD` and restore the previous value on drop.
#[cfg(test)]
pub(crate) struct MetainterpSdGuard {
    _gil: crate::TestGilGuard,
    prev: Option<MetaInterpStaticData>,
}

#[cfg(test)]
impl MetainterpSdGuard {
    pub(crate) fn swap(sd: MetaInterpStaticData) -> Self {
        let gil = crate::TestGilGuard::acquire();
        let prev = METAINTERP_SD.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), sd));
        invalidate_finish_setup();
        Self {
            _gil: gil,
            prev: Some(prev),
        }
    }
}

#[cfg(test)]
impl Drop for MetainterpSdGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.prev.take() {
            METAINTERP_SD.with(|slot| *slot.borrow_mut() = prev);
            invalidate_finish_setup();
        }
    }
}

#[cfg(test)]
mod indirectcalltargets_tests {
    //! Line-by-line parity tests for `pyjitpl.py setup_indirectcalltargets` and
    //! `pyjitpl.py bytecode_for_address`.  Tests exercise the local
    //! `MetaInterpStaticData` methods directly — independent of the
    //! process-global `METAINTERP_SD` singleton.
    use super::{
        MetaInterpStaticData, MetainterpSdGuard, code_for_jitcode_index,
        pyjitcode_for_jitcode_index, raw_code_for_jitcode_index, walk_jitcode_code_roots_in,
        walk_jitcode_constants_refs_in,
    };
    use majit_metainterp::jitcode::{JitCode, JitCodeBuilder};
    use pyre_interpreter::bytecode::CodeObject;
    use std::sync::Arc;

    fn make_jitcode_with_fnaddr(fnaddr: usize) -> Arc<JitCode> {
        let mut jc = JitCodeBuilder::default().finish();
        jc.fnaddr = fnaddr as i64;
        Arc::new(jc)
    }

    /// Freshly-constructed staticdata has no indirect-call targets.
    /// Delegates through `canonical`; matches the behaviour of
    /// `majit_metainterp::MetaInterpStaticData::new()` where the
    /// `MetaInterpGlobalData` inside starts with every lazy cache
    /// (`indirectcall_dict`, `addr2name`) set to `None`.
    #[test]
    fn bytecode_for_address_none_when_empty() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        assert!(sd.bytecode_for_address(0xdeadbeef).is_none());
    }

    /// `pyjitpl.py bytecode_for_address` hit path: registered fnaddrs resolve to
    /// their JitCode.
    #[test]
    fn bytecode_for_address_returns_jitcode_when_registered() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        let j100 = make_jitcode_with_fnaddr(0x100);
        let j200 = make_jitcode_with_fnaddr(0x200);
        let j300 = make_jitcode_with_fnaddr(0x300);
        sd.setup_indirectcalltargets(vec![j100.clone(), j200.clone(), j300.clone()]);

        assert!(Arc::ptr_eq(&sd.bytecode_for_address(0x100).unwrap(), &j100));
        assert!(Arc::ptr_eq(&sd.bytecode_for_address(0x200).unwrap(), &j200));
        assert!(Arc::ptr_eq(&sd.bytecode_for_address(0x300).unwrap(), &j300));
        assert!(sd.bytecode_for_address(0x400).is_none());
    }

    /// `pyjitpl.py` `setup_indirectcalltargets` parity:
    /// every call replaces the targets list and invalidates the lazy
    /// dict so the next lookup rebuilds from the new list.
    #[test]
    fn setup_indirectcalltargets_invalidates_cache() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        sd.setup_indirectcalltargets(vec![make_jitcode_with_fnaddr(0x100)]);
        assert!(sd.bytecode_for_address(0x100).is_some());
        sd.setup_indirectcalltargets(vec![
            make_jitcode_with_fnaddr(0x200),
            make_jitcode_with_fnaddr(0x300),
        ]);
        assert!(sd.bytecode_for_address(0x100).is_none());
        assert!(sd.bytecode_for_address(0x200).is_some());
        assert!(sd.bytecode_for_address(0x300).is_some());
    }

    fn make_code(source: &str) -> (*const (), *const CodeObject) {
        let raw_code = pyre_interpreter::compile_exec(source).expect("source must compile");
        let code = pyre_interpreter::w_code_new(Box::into_raw(Box::new(raw_code)) as *const ())
            .unwrap() as *const ();
        let raw_code =
            unsafe { pyre_interpreter::w_code_get_ptr(code as pyre_object::PyObjectRef) };
        (code, raw_code)
    }

    fn populated_pyjit(raw_code: *const CodeObject, w_code: *const ()) -> Arc<crate::PyJitCode> {
        let mut pyjit = crate::PyJitCode::skeleton(raw_code);
        // A drained PerCodeObject install has non-empty `code` and
        // `is_drained` set; give the fixture both so it is not classified
        // as a skeleton (`is_skeleton()` now tests `code.is_empty()`).
        let runtime_jc = majit_metainterp::jitcode::JitCode::new("populated_pyjit_test");
        runtime_jc.set_body(majit_jitcode::jitcode::JitCodeBody {
            code: vec![majit_metainterp::jitcode::insns::BC_LIVE, 0, 0],
            startpoints: Some([0_usize].into_iter().collect()),
            ..Default::default()
        });
        pyjit.jitcode = Arc::new(runtime_jc);
        pyjit.metadata.is_drained = true;
        pyjit.stamp_w_code(w_code);
        Arc::new(pyjit)
    }

    fn pyjit_with_ref_constant(value: usize) -> Arc<crate::PyJitCode> {
        let runtime_jc = majit_metainterp::jitcode::JitCode::new("ref_constant_test");
        runtime_jc.set_body(majit_jitcode::jitcode::JitCodeBody {
            code: vec![majit_metainterp::jitcode::insns::BC_LIVE, 0, 0],
            constants_r: vec![(value as i64).into()],
            startpoints: Some([0_usize].into_iter().collect()),
            ..Default::default()
        });
        let mut pyjit = crate::PyJitCode::skeleton(std::ptr::null());
        pyjit.jitcode = Arc::new(runtime_jc);
        Arc::new(pyjit)
    }

    /// `incminimark.py old_objects_pointing_to_young`: publishing a JitCode
    /// remembers its off-GC constant pool for exactly the next minor. A major
    /// still follows the complete `MetaInterpStaticData.jitcodes` graph.
    #[test]
    fn jitcode_constants_minor_walk_consumes_publication_remembered_set() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_gc::shadow_stack::{ExtraRootWalkKind, set_extra_root_walk_kind};

        let mut sd = MetaInterpStaticData::new();
        sd.jitcodes.push(Box::new(super::JitCode {
            index: 0,
            payload: pyjit_with_ref_constant(0x1000),
        }));
        sd.remember_jitcode_constants_write(0);

        set_extra_root_walk_kind(ExtraRootWalkKind::Minor);
        let mut minor_seen = 0;
        walk_jitcode_constants_refs_in(&sd, &mut |slot| {
            minor_seen += 1;
            slot.0 = 0x2000;
        });
        assert_eq!(minor_seen, 1);
        assert_eq!(sd.jitcodes[0].payload.jitcode.constants_r[0].get(), 0x2000);

        walk_jitcode_constants_refs_in(&sd, &mut |_| minor_seen += 1);
        assert_eq!(minor_seen, 1, "clean pool is absent from the next minor");

        set_extra_root_walk_kind(ExtraRootWalkKind::Major);
        let mut major_seen = 0;
        walk_jitcode_constants_refs_in(&sd, &mut |_| major_seen += 1);
        assert_eq!(major_seen, 1, "major walks every live JitCode pool");
    }

    fn pyjit_with_const_ref_slot(value: usize) -> Arc<crate::PyJitCode> {
        let runtime_jc = majit_metainterp::jitcode::JitCode::new("const_ref_slot_test");
        runtime_jc.set_body(majit_jitcode::jitcode::JitCodeBody {
            code: vec![majit_metainterp::jitcode::insns::BC_LIVE, 0, 0],
            startpoints: Some([0_usize].into_iter().collect()),
            ..Default::default()
        });
        let mut pyjit = crate::PyJitCode::skeleton(std::ptr::null());
        pyjit.jitcode = Arc::new(runtime_jc);
        pyjit.metadata.const_ref_slots_by_jit_pc = vec![(
            0,
            vec![(
                1,
                majit_jitcode::codewriter::jitcode::ConstSlotR::new(value as i64),
            )],
        )];
        Arc::new(pyjit)
    }

    /// Registerless `const_ref_slots` GCREFs are the same MiniMark field as
    /// `constants_r`. A raw `i64` copy is not forwarded; intern() of that
    /// stale nursery word panics in `allocate_shadow`.
    #[test]
    fn jitcode_const_ref_slots_minor_walk_forwards_the_gcref() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_gc::shadow_stack::{ExtraRootWalkKind, set_extra_root_walk_kind};

        let mut sd = MetaInterpStaticData::new();
        sd.jitcodes.push(Box::new(super::JitCode {
            index: 0,
            payload: pyjit_with_const_ref_slot(0x1000),
        }));
        sd.remember_jitcode_constants_write(0);

        set_extra_root_walk_kind(ExtraRootWalkKind::Minor);
        let mut seen = 0;
        walk_jitcode_constants_refs_in(&sd, &mut |slot| {
            seen += 1;
            slot.0 = 0x2000;
        });
        assert_eq!(seen, 1);
        assert_eq!(
            sd.jitcodes[0].payload.const_ref_slots_for_jitcode_pc(0),
            Some(vec![(1, 0x2000)]),
        );
        set_extra_root_walk_kind(ExtraRootWalkKind::Major);
    }

    #[should_panic(expected = "make_jitcodes returned an unpopulated JitCode skeleton")]
    #[test]
    fn install_jitcodes_rejects_skeleton_payload() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        let (_code, raw_code) = make_code("x = 1\n");
        let skeleton = Arc::new(crate::PyJitCode::skeleton(raw_code));
        sd.set_jitcodes_from_make_result(vec![skeleton]);
    }

    #[test]
    fn compiled_jitcode_lookup_returns_populated_entry() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        let (code, raw_code) = make_code("x = 1\n");
        sd.set_jitcodes_from_make_result(vec![populated_pyjit(raw_code, code)]);

        let hit = sd
            .compiled_jitcode_lookup(code)
            .expect("populated payload should be installed by make_jitcodes");
        // Runtime entries append above the reserved build-time index space, so
        // read the slot back through the entry's own index.
        let index = unsafe { (*hit).index } as usize;
        assert!(std::ptr::eq(sd.jitcodes[index].as_ref(), hit));
    }

    #[test]
    fn walk_jitcode_code_roots_forwards_payload_w_code() {
        let mut sd = MetaInterpStaticData::new();
        let pyjit = crate::PyJitCode::skeleton(std::ptr::null());
        pyjit.w_code.set(0x1000);
        sd.jitcodes.push(Box::new(super::JitCode {
            index: 0,
            payload: Arc::new(pyjit),
        }));

        let mut seen = 0;
        walk_jitcode_code_roots_in(&sd, &mut |slot| {
            if slot.0 == 0x1000 {
                seen += 1;
                slot.0 = 0x2000;
            }
        });
        assert_eq!(seen, 1);
        assert_eq!(sd.jitcodes[0].payload.w_code.get(), 0x2000);
    }

    #[test]
    fn compiled_jitcode_lookup_scans_by_raw_code_identity() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        let (code, raw_code) = make_code("x = 1\n");
        sd.set_jitcodes_from_make_result(vec![populated_pyjit(raw_code, code)]);

        let hit = sd
            .compiled_jitcode_lookup(code)
            .expect("wrapper pointer should resolve through raw CodeObject identity");
        assert_eq!(unsafe { (*hit).raw_code() }, raw_code);
    }

    #[test]
    fn raw_code_for_jitcode_index_returns_canonical_graph_pointer() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        let (code, expected_raw) = make_code("x = 1\n");
        sd.set_jitcodes_from_make_result(vec![populated_pyjit(expected_raw, code)]);
        // The install appends above the reserved build-time index space.
        let index = sd.jitcodes.len() as i32 - 1;
        let _sd_guard = MetainterpSdGuard::swap(sd);

        let hit = raw_code_for_jitcode_index(index).expect("installed jitcode index must resolve");
        assert_eq!(hit, expected_raw);
        let wrapper = code_for_jitcode_index(index).expect("payload.w_code is the wrapper");
        assert_eq!(wrapper, code);
    }
}

#[derive(Clone, Copy)]
pub struct ResumeFrameState {
    pub sym: *mut PyreSym,
    pub concrete_frame_addr: usize,
    pub resume_pc: usize,
    /// Jitcode-space twin of the pc word this frame will encode (gh#369).
    pub resume_marker_jit_pc: Option<usize>,
    /// Python pc of the CALL whose residual call this frame is the caller
    /// of (the call still on this frame's stack when the callee was
    /// inlined).  When that call sits in a try-block the jitcode emits a
    /// post-call `-live-`/`catch_exception` keyed by this pc
    /// (the post-call catch-marker twin); on a guard that deopts mid-callee
    /// the blackhole must resume this frame AT that catch
    /// (`blackhole.py handle_exception_in_frame`,
    /// `pyjitpl.py:2601-2602`).  `None` for frames whose call has no catch
    /// marker.
    pub call_pc: Option<usize>,
    /// pyjitpl.py `get_list_of_active_boxes(in_a_call=True)`.
    /// Non-top frames clear the caller's pending result slot before
    /// snapshotting liveness so the undefined call result does not leak
    /// stale boxes into guard fail_args.
    pub pending_result_stack_idx: Option<usize>,
    pub pending_result_type: Option<Type>,
}

#[cfg(test)]
mod finish_setup_tests {
    use super::{MetaInterpStaticData, MetainterpSdGuard, blackhole_control_opcodes};
    use crate::assembler::publish_state;

    #[test]
    fn finish_setup_refreshes_opcode_cache_after_initial_empty_snapshot() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        let empty: indexmap::IndexMap<String, u8> = indexmap::IndexMap::new();
        sd.finish_setup_if_needed(&empty, Vec::new());
        assert_eq!(sd.op_live, u8::MAX);
        assert_eq!(sd.op_goto, u8::MAX);

        let mut insns = indexmap::IndexMap::new();
        insns.insert("live/".to_string(), 88u8);
        insns.insert("goto/L".to_string(), 16u8);
        insns.insert("catch_exception/L".to_string(), 89u8);
        insns.insert("rvmprof_code/ii".to_string(), 91u8);
        insns.insert("int_return/i".to_string(), 148u8);
        insns.insert("ref_return/r".to_string(), 76u8);
        insns.insert("float_return/f".to_string(), 149u8);
        insns.insert("void_return/".to_string(), 150u8);

        sd.finish_setup_if_needed(&insns, vec![1, 2, 3]);
        assert_eq!(sd.op_live, 88);
        assert_eq!(sd.op_goto, 16);
        assert_eq!(sd.op_catch_exception, 89);
        assert_eq!(sd.op_rvmprof_code, 91);
        assert_eq!(sd.op_int_return, 148);
        assert_eq!(sd.op_ref_return, 76);
        assert_eq!(sd.op_float_return, 149);
        assert_eq!(sd.op_void_return, 150);
        assert_eq!(sd.liveness_info.snapshot_arc().as_ref(), &[1u8, 2, 3][..]);
        assert!(sd.finish_setup_done);
    }

    #[test]
    fn blackhole_control_opcodes_reflect_finish_setup_cache() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        let mut insns = indexmap::IndexMap::new();
        insns.insert("live/".to_string(), 88u8);
        insns.insert("catch_exception/L".to_string(), 89u8);
        insns.insert("rvmprof_code/ii".to_string(), 91u8);
        sd.finish_setup_if_needed(&insns, Vec::new());
        let _sd_guard = MetainterpSdGuard::swap(sd);

        assert_eq!(blackhole_control_opcodes(), (88, 89, 91));
    }

    #[test]
    fn blackhole_control_opcodes_refresh_after_initial_empty_snapshot() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut sd = MetaInterpStaticData::new();
        let empty: indexmap::IndexMap<String, u8> = indexmap::IndexMap::new();
        sd.finish_setup_if_needed(&empty, Vec::new());
        let _sd_guard = MetainterpSdGuard::swap(sd);

        let mut insns = indexmap::IndexMap::new();
        insns.insert("live/".to_string(), 88u8);
        insns.insert("catch_exception/L".to_string(), 89u8);
        insns.insert("rvmprof_code/ii".to_string(), 91u8);
        publish_state(&insns, &[], 0, 0);

        assert_eq!(blackhole_control_opcodes(), (88, 89, 91));
    }
}
