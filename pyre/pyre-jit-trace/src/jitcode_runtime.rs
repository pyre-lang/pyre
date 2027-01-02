//! Runtime access to the build-time `pipeline.jitcodes` table.
//!
//! RPython: `MetaInterpStaticData.jitcodes` in `warmspot.py` — the list
//! of `JitCode` objects produced by `CodeWriter.make_jitcodes()`
//! (codewriter.py). In RPython this list is passed by reference from
//! `CallControl.jitcodes` directly into `MetaInterpStaticData`; the two
//! stores reference the same Python objects.
//!
//! majit's build-time side lives in `majit_jitcode::jitcode::JitCode`
//! (serde-serializable, emitted by `build.rs` into `$OUT_DIR/jitcodes.bin`).
//! This module uses the separately encoded name/offset index to deserialize
//! each `Arc<JitCode>` on first access. The configured portal index is read
//! from the separately serialized generic `CompiledJitDriver` metadata.
//!
//! No opcode-body side table is serialized: `pipeline.jitcodes`, in allocation
//! order, remains the single executable store matching RPython's model
//! (`feedback_single_jitcodes_store`). Driver metadata only identifies indices
//! in that store; it does not duplicate JitCode bodies.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, LazyLock, Once, OnceLock};

use majit_ir::{DescrRef, ExtraEffect, GcRef, Type, Value};
pub(crate) use majit_jitcode::artifacts::CompiledJitDriver;
use majit_jitcode::jitcode::{BhDescr, DescrTable, JitCode};

#[cfg(test)]
use majit_jitcode::artifacts::JitCodeIndex;
use majit_jitcode::parse::GraphSpecialization;

/// Runtime-frozen canonical JitCode.
///
/// The serialized body skips `_ssarepr`, the sole path from this type into
/// translation-time `Rc<RefCell<Variable>>` graphs. `load_jitcode` performs
/// every address patch while its Arc is still unique, then this wrapper
/// publishes the immutable result. Its remaining interior cells are
/// `std::sync::OnceLock` caches. Keeping this proof on the runtime wrapper
/// avoids falsely declaring the translation-time `JitCode` Sync.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InlineCalleeSpecialKind {
    None,
    Invert,
    Pos,
    WIntNew,
    OperationErrorAccessDirect,
}

pub(crate) const INLINE_DISPATCH_IS_PORTAL: u8 = 1 << 0;
pub(crate) const INLINE_DISPATCH_IS_GENERATOR_PORTAL: u8 = 1 << 1;
pub(crate) const INLINE_DISPATCH_SPECIAL_KIND: u8 = 1 << 2;
pub(crate) const INLINE_DISPATCH_BINARY_FROM_TAG: u8 = 1 << 3;
pub(crate) const INLINE_DISPATCH_COMPARE_FROM_TAG: u8 = 1 << 4;
pub(crate) const INLINE_DISPATCH_SPACE_BINOP: u8 = 1 << 5;
pub(crate) const INLINE_DISPATCH_FUNCCALL_BODY: u8 = 1 << 6;

struct FrozenJitCode {
    code: Arc<JitCode>,
    decoded: OnceLock<Box<[DecodedOp]>>,
    arg_class_counts: Option<(usize, usize, usize)>,
    entry_reaches_blocker: std::sync::atomic::AtomicU8,
    is_portal: bool,
    special_kind: InlineCalleeSpecialKind,
    inline_dispatch_flags: u8,
}

// SAFETY: see the publication/frozen-payload invariant above.
unsafe impl Send for FrozenJitCode {}
unsafe impl Sync for FrozenJitCode {}

struct FrozenJitCodeSlice(Box<[Arc<JitCode>]>);

// SAFETY: every Arc in this slice comes from a published `FrozenJitCode`.
unsafe impl Send for FrozenJitCodeSlice {}
unsafe impl Sync for FrozenJitCodeSlice {}

/// RPython `MetaInterpStaticData.jitcodes`: one process-global table shared by
/// every execution context. Runtime patching finishes before each cell is
/// published.
static JITCODE_CELLS: LazyLock<Vec<OnceLock<FrozenJitCode>>> =
    LazyLock::new(|| (0..jitcode_count()).map(|_| OnceLock::new()).collect());

/// Intern table for this process's jitcode set (`assembler.py`
/// `constants_dict` retained the container). The lazy per-index loader
/// materializes one jitcode at a time, so the table must outlive each
/// `load_jitcode` call.
static ASSEMBLY_CONST_INTERN: LazyLock<Mutex<crate::runtime_fnaddr_patch::AssemblyConstIntern>> =
    LazyLock::new(|| Mutex::new(crate::runtime_fnaddr_patch::AssemblyConstIntern::new()));

include!(concat!(env!("OUT_DIR"), "/pathed_jitcode_index.rs"));

/// Test-only decode of `jitcodes_index.bin` that checks the generated static tables.
#[cfg(test)]
static JITCODE_INDEX: LazyLock<JitCodeIndex> = LazyLock::new(load_jitcode_index);

/// Compatibility accessor storage for callers requesting the complete table.
static FORCED_ALL_JITCODES: LazyLock<FrozenJitCodeSlice> = LazyLock::new(|| {
    FrozenJitCodeSlice(
        (0..jitcode_count())
            .map(|index| get_jitcode_by_index(index).unwrap())
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    )
});

/// Explicit build-time JIT-driver metadata for every configured driver.
static COMPILED_JIT_DRIVERS: LazyLock<Vec<CompiledJitDriver>> =
    LazyLock::new(load_compiled_jit_drivers);

/// Frozen source-translation indirect-call-target family.
static INDIRECTCALLTARGETS: LazyLock<Box<[Arc<majit_metainterp::jitcode::JitCode>]>> =
    LazyLock::new(build_indirectcalltargets);

#[cfg(test)]
fn load_jitcode_index() -> JitCodeIndex {
    const INDEX_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/jitcodes_index.bin"));
    const BODY_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/jitcodes.bin"));
    JitCodeIndex::decode(INDEX_BYTES, BODY_BYTES).expect("pyre JitCode index")
}

#[cfg(test)]
fn jitcode_index() -> &'static JitCodeIndex {
    &JITCODE_INDEX
}

pub fn jitcode_count() -> usize {
    JITCODE_ARCHIVE_OFFSETS.len() - 1
}

fn load_jitcode(index: usize) -> Arc<JitCode> {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/jitcodes.bin"));
    let start = JITCODE_ARCHIVE_OFFSETS.get(index).copied();
    let end = index
        .checked_add(1)
        .and_then(|i| JITCODE_ARCHIVE_OFFSETS.get(i))
        .copied();
    let bytes = start
        .zip(end)
        .and_then(|(s, e)| BYTES.get(s as usize..e as usize));
    let mut jitcode: Arc<JitCode> = match bytes {
        Some(bytes) => bincode::deserialize(bytes).unwrap_or_else(|e| {
            panic!("pyre-jit-trace: failed to deserialize jitcodes.bin entry {index}: {e}")
        }),
        None => panic!(
            "pyre-jit-trace: failed to deserialize jitcodes.bin entry {index}: \
             JitCode index out of bounds"
        ),
    };
    // RPython's translator AOT-compiles every helper into the same binary so
    // `JitCode.fnaddr` / `constants_i` funcptrs are linker-resolved.  Pyre's
    // codewriter ran in `build.rs` (a separate process) and captured stale
    // build-time addresses; patch each Arc<JitCode> in place — refcount is
    // still 1 here, no consumer has cloned yet — using
    // `pyre_interpreter::jit_trace_fnaddrs()`'s runtime values.
    crate::runtime_fnaddr_patch::patch_constants_i_fnaddrs(std::slice::from_mut(&mut jitcode));
    crate::runtime_fnaddr_patch::clear_abi_unsound_fnaddrs(std::slice::from_mut(&mut jitcode));
    // Host-static *data* addresses the assembler tagged on `reloc_consts_i`
    // (`ConstIRelocKind::StaticAddr`; exception-class llexitcase) and
    // `reloc_consts_r` (prebuilt `HostStaticAddrs.refs`). Re-pair those
    // with the runtime addresses while refcount is still 1.
    crate::runtime_fnaddr_patch::patch_static_addr_constants(std::slice::from_mut(&mut jitcode));
    // Deferred prebuilt-string constants the codewriter could not allocate
    // at build time (separate process) carry a non-canonical sentinel in
    // `constants_r`; materialize their immortal STR blocks and overwrite the
    // sentinels here, while refcount is still 1 — before any consumer can
    // observe a sentinel as a forged GCREF.
    {
        let mut intern = ASSEMBLY_CONST_INTERN.lock();
        crate::runtime_fnaddr_patch::materialize_str_consts_in(
            std::slice::from_mut(&mut jitcode),
            &mut intern,
        );
        crate::runtime_fnaddr_patch::materialize_prebuilt_instance_consts_in(
            std::slice::from_mut(&mut jitcode),
            &mut intern,
        );
    }
    // Deferred unit-variant singleton constants follow the same contract:
    // materialize each variant's immortal discriminant cell and overwrite
    // the sentinel while refcount is still 1.
    crate::runtime_fnaddr_patch::materialize_unit_variant_consts(std::slice::from_mut(
        &mut jitcode,
    ));
    crate::runtime_fnaddr_patch::materialize_exc_instance_consts(std::slice::from_mut(
        &mut jitcode,
    ));
    crate::runtime_fnaddr_patch::materialize_type_static_consts(std::slice::from_mut(&mut jitcode));
    crate::runtime_fnaddr_patch::materialize_empty_array_consts(std::slice::from_mut(&mut jitcode));
    if !jitcode.body().prebuilt_gcarray_consts.is_empty() {
        crate::runtime_fnaddr_patch::materialize_prebuilt_arrays(
            Arc::get_mut(&mut jitcode)
                .expect("unpublished JitCode")
                .body_mut(),
            &mut ASSEMBLY_CONST_INTERN.lock(),
        );
    }
    // RPython codewriter.py:80: `all_jitcodes[jitcode.index] is jitcode`.
    // Check per entry so any regression in
    // `collect_jitcodes_in_alloc_order` is caught immediately.
    assert_eq!(
        jitcode.index(),
        index,
        "pyre-jit-trace: jitcode[{index}].index = {} (expected {index}); \
         RPython invariant `all_jitcodes[i].index == i` broken",
        jitcode.index(),
    );
    jitcode
}

fn compute_arg_class_counts(code: &JitCode) -> Option<(usize, usize, usize)> {
    let classes = code.calldescr().arg_classes.as_str();
    if classes.is_empty() {
        return None;
    }
    let (mut need_i, mut need_r, mut need_f) = (0, 0, 0);
    for class in classes.bytes() {
        match class {
            b'i' => need_i += 1,
            b'r' => need_r += 1,
            b'f' => need_f += 1,
            _ => {}
        }
    }
    Some((need_i, need_r, need_f))
}

fn compute_special_kind(index: usize, code: &JitCode) -> InlineCalleeSpecialKind {
    if is_operation_error_access_directly_jitcode(index) {
        return InlineCalleeSpecialKind::OperationErrorAccessDirect;
    }
    let name = code.name.as_str();
    if name == "invert" || name.ends_with("::invert") || name.ends_with("::invert_inner") {
        InlineCalleeSpecialKind::Invert
    } else if name == "pos" || name.ends_with("::pos") || name.ends_with("::pos_inner") {
        InlineCalleeSpecialKind::Pos
    } else if name == "w_int_new" {
        InlineCalleeSpecialKind::WIntNew
    } else {
        InlineCalleeSpecialKind::None
    }
}

fn compute_inline_dispatch_flags(
    index: usize,
    code: &JitCode,
    is_portal: bool,
    special_kind: InlineCalleeSpecialKind,
) -> u8 {
    use crate::jitcode_dispatch::specialize;
    let mut flags = 0u8;
    if is_portal {
        flags |= INLINE_DISPATCH_IS_PORTAL;
    }
    if code.jitdriver_sd() == Some(crate::genentry_state::GENERATORENTRY_JD_INDEX) {
        flags |= INLINE_DISPATCH_IS_GENERATOR_PORTAL;
    }
    if matches!(
        special_kind,
        InlineCalleeSpecialKind::Invert
            | InlineCalleeSpecialKind::Pos
            | InlineCalleeSpecialKind::WIntNew
    ) || code.name == "w_float_new"
    {
        flags |= INLINE_DISPATCH_SPECIAL_KIND;
    }
    let name = code.name.as_str();
    if name.ends_with("binary_value_from_tag")
        || compute_pathed_jitcode_index(specialize::BINARY_OP_DESCENT.path) == Some(index)
    {
        flags |= INLINE_DISPATCH_BINARY_FROM_TAG;
    }
    if compute_pathed_jitcode_index(specialize::COMPARE_OP_DESCENT.path) == Some(index) {
        flags |= INLINE_DISPATCH_COMPARE_FROM_TAG;
    }
    if specialize::SPACE_BINOPS
        .iter()
        .any(|&(path, _)| compute_pathed_jitcode_index(path) == Some(index))
    {
        flags |= INLINE_DISPATCH_SPACE_BINOP;
    }
    if [
        specialize::FUNCCALL_RESULT_DESCENT.path,
        specialize::FUNCCALL_FLAT_FROM_ARGS_DESCENT.path,
        specialize::FUNCCALL_FLAT_1_DESCENT.path,
        specialize::FUNCCALL_FLAT_2_DESCENT.path,
        specialize::GET_AND_CALL_FUNCTION_DESCENT.path,
    ]
    .into_iter()
    .any(|path| compute_pathed_jitcode_index(path) == Some(index))
    {
        flags |= INLINE_DISPATCH_FUNCCALL_BODY;
    }
    flags
}

fn frozen_jitcode_at(index: usize) -> Option<&'static FrozenJitCode> {
    let cell = JITCODE_CELLS.get(index)?;
    Some(cell.get_or_init(|| {
        let code = load_jitcode(index);
        let arg_class_counts = compute_arg_class_counts(&code);
        let is_portal = code.jitdriver_sd().is_some();
        let special_kind = compute_special_kind(index, &code);
        let inline_dispatch_flags =
            compute_inline_dispatch_flags(index, &code, is_portal, special_kind);
        let entry_reaches_blocker = std::sync::atomic::AtomicU8::new(0);
        FrozenJitCode {
            code,
            decoded: OnceLock::new(),
            arg_class_counts,
            entry_reaches_blocker,
            is_portal,
            special_kind,
            inline_dispatch_flags,
        }
    }))
}

#[inline]
pub(crate) fn get_jitcode_ref_by_index(index: usize) -> Option<&'static Arc<JitCode>> {
    Some(&frozen_jitcode_at(index)?.code)
}

#[inline]
pub(crate) fn jitcode_arg_class_counts_by_index(index: usize) -> Option<(usize, usize, usize)> {
    frozen_jitcode_at(index)?.arg_class_counts
}

#[inline]
pub(crate) fn jitcode_entry_reaches_blocker_cached(index: usize) -> Option<bool> {
    match frozen_jitcode_at(index)?
        .entry_reaches_blocker
        .load(Ordering::Acquire)
    {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

#[inline]
pub(crate) fn store_jitcode_entry_reaches_blocker(index: usize, reaches: bool) {
    if let Some(frozen) = frozen_jitcode_at(index) {
        frozen
            .entry_reaches_blocker
            .store(if reaches { 2 } else { 1 }, Ordering::Release);
    }
}

#[inline]
pub(crate) fn jitcode_is_portal(index: usize) -> bool {
    frozen_jitcode_at(index).is_some_and(|frozen| frozen.is_portal)
}

#[inline]
pub(crate) fn jitcode_special_kind(index: usize) -> InlineCalleeSpecialKind {
    frozen_jitcode_at(index).map_or(InlineCalleeSpecialKind::None, |frozen| frozen.special_kind)
}

#[inline]
pub(crate) fn jitcode_special_kind_for_body(
    index: usize,
    code_ptr: *const u8,
) -> InlineCalleeSpecialKind {
    frozen_jitcode_at(index)
        .filter(|frozen| frozen.code.code.as_ptr() == code_ptr)
        .map_or(InlineCalleeSpecialKind::None, |frozen| frozen.special_kind)
}

#[inline]
pub(crate) fn jitcode_inline_dispatch_flags_for_body(
    index: usize,
    sub_body_index: Option<usize>,
    code_ptr: *const u8,
) -> Option<u8> {
    if sub_body_index.is_some_and(|sub_idx| sub_idx != index) {
        return None;
    }
    frozen_jitcode_at(index)
        .filter(|frozen| frozen.code.code.as_ptr() == code_ptr)
        .map(|frozen| frozen.inline_dispatch_flags)
}

/// Linear decode of the body at `index`, filled once on the frozen cell.
pub(crate) fn decoded_ops_for_jitcode_index(index: usize) -> Option<&'static [DecodedOp]> {
    let frozen = frozen_jitcode_at(index)?;
    Some(frozen.decoded.get_or_init(|| {
        decoded_ops(frozen.code.code.as_slice())
            .collect::<Vec<_>>()
            .into_boxed_slice()
    }))
}

/// Already-published body at `index`, or `None` if that cell was never
/// decoded. Does not run [`load_jitcode`].
#[cfg(test)]
pub(crate) fn peek_jitcode_ref_by_index(index: usize) -> Option<&'static Arc<JitCode>> {
    JITCODE_CELLS.get(index)?.get().map(|frozen| &frozen.code)
}

fn load_compiled_jit_drivers() -> Vec<CompiledJitDriver> {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/jit_drivers.bin"));
    let vec: Vec<CompiledJitDriver> = bincode::deserialize(BYTES).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize jit_drivers.bin \
             ({} bytes): {e}",
            BYTES.len(),
        )
    });
    vec
}

/// RPython: `metainterp_sd.jitcodes` — explicitly force the full table.
pub fn all_jitcodes() -> &'static [Arc<JitCode>] {
    &FORCED_ALL_JITCODES.0
}

/// RPython: `metainterp_sd.jitcodes[index]` where `index == jitcode.index`.
///
/// The dense invariant (`all_jitcodes[i].index == i`) is asserted when each
/// entry is decoded, so direct indexed lookup is correct.
pub fn get_jitcode_by_index(index: usize) -> Option<Arc<JitCode>> {
    get_jitcode_ref_by_index(index).cloned()
}

/// Whether two jitcodes are entered at one runtime address, which identical-code
/// folding makes of two graphs with the same machine code. A jitcode without a
/// callable `fnaddr` shares it with none.
pub(crate) fn jitcodes_share_fnaddr(left: usize, right: usize) -> bool {
    let runtime = |index| {
        get_jitcode_ref_by_index(index)
            .map(|jitcode| crate::runtime_fnaddr_patch::runtime_fnaddr(jitcode.fnaddr))
            .filter(|&fnaddr| majit_jitcode::codewriter::call::is_callable_fnaddr(fnaddr))
    };
    runtime(left).is_some_and(|fnaddr| runtime(right) == Some(fnaddr))
}

/// Runtime wrappers for canonical source-translator JitCodes embedded as
/// `AbstractDescr` operands in per-Python-function bytecode.  RPython owns
/// these in the process-wide `CallControl.jitcodes[graph]` map, so this cache
/// is process-wide too rather than another copy in each thread.  The slots are
/// index-aligned with the canonical JitCode table.
static RUNTIME_JITCODE_CELLS: std::sync::OnceLock<
    Box<[std::sync::OnceLock<Arc<majit_metainterp::jitcode::JitCode>>]>,
> = std::sync::OnceLock::new();

fn runtime_jitcode_cells() -> &'static [std::sync::OnceLock<Arc<majit_metainterp::jitcode::JitCode>>]
{
    RUNTIME_JITCODE_CELLS.get_or_init(|| {
        (0..jitcode_count())
            .map(|_| std::sync::OnceLock::new())
            .collect::<Vec<_>>()
            .into_boxed_slice()
    })
}

fn reachable_symbolic_residuals_at(index: usize) -> (&'static [i64], u32) {
    let start = JITCODE_REACHABLE_SYMBOLIC_OFFSETS.get(index).copied();
    let end = index
        .checked_add(1)
        .and_then(|i| JITCODE_REACHABLE_SYMBOLIC_OFFSETS.get(i))
        .copied();
    let values = start
        .zip(end)
        .and_then(|(s, e)| JITCODE_REACHABLE_SYMBOLIC_RESIDUALS.get(s as usize..e as usize));
    let visited = JITCODE_REACHABLE_SYMBOLIC_VISITED.get(index).copied();
    match (values, visited) {
        (Some(values), Some(visited)) => (values, visited),
        _ => panic!("jitcode {index} has no reachable symbolic residual row"),
    }
}

fn seeded_reachable_symbolic_residuals(
    index: usize,
) -> majit_metainterp::jitcode::ReachableSymbolicResiduals {
    let (values, visited) = reachable_symbolic_residuals_at(index);
    // Constants this process rewrote are no longer symbolic in the patched
    // body. The table still names the build-time hashes.
    let targets = values
        .iter()
        .copied()
        .filter(|value| !crate::runtime_fnaddr_patch::is_bound_symbolic_fnaddr(*value))
        .collect();
    majit_metainterp::jitcode::ReachableSymbolicResiduals {
        targets,
        visited_jitcodes: visited as usize,
    }
}

pub fn get_runtime_jitcode_by_index(
    index: usize,
) -> Option<Arc<majit_metainterp::jitcode::JitCode>> {
    let cell = runtime_jitcode_cells().get(index)?;
    Some(
        cell.get_or_init(|| {
            let canonical = get_jitcode_by_index(index)
                .expect("runtime JitCode cell index must resolve canonically");
            Arc::new(
                majit_metainterp::jitcode::JitCode::from_canonical((*canonical).clone())
                    .with_reachable_symbolic_residuals(seeded_reachable_symbolic_residuals(index)),
            )
        })
        .clone(),
    )
}

/// The source translator's exact `Assembler.indirectcalltargets` set as
/// references into `all_jitcodes`.
///
/// `assembler.indirectcalltargets` is filled once while the graphs are being
/// assembled and holds the same `JitCode` objects the codewriter already
/// handed to `metainterp_sd.jitcodes` — one object per graph for the whole
/// process. The wrapper conversion below still has to own its core, so the
/// family is materialized once for the process and handed out by reference
/// afterwards; every publisher sees the same objects.
pub fn indirectcalltargets() -> &'static [Arc<majit_metainterp::jitcode::JitCode>] {
    &INDIRECTCALLTARGETS
}

/// Build-time `(index, jitcode.fnaddr)` rows of `indirectcalltargets.bin`.
///
/// `codewriter.py setup_indirectcalltargets` records the assembler set; the
/// prepass writes each target's dense index beside the shell `fnaddr` so
/// `pyjitpl.py bytecode_for_address` can key the translated-mode dict
/// without deserializing every body.
fn decode_indirectcalltargets_bin() -> Vec<(usize, i64)> {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/indirectcalltargets.bin"));
    bincode::deserialize(BYTES).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize indirectcalltargets.bin \
             ({} bytes): {e}",
            BYTES.len(),
        )
    })
}

fn build_indirectcalltargets() -> Box<[Arc<majit_metainterp::jitcode::JitCode>]> {
    let entries = decode_indirectcalltargets_bin();
    let vec: Vec<Arc<majit_metainterp::jitcode::JitCode>> = entries
        .into_iter()
        .map(|(index, _)| {
            get_runtime_jitcode_by_index(index).unwrap_or_else(|| {
                panic!(
                    "pyre-jit-trace: indirect-call target index {index} is \
                     outside all_jitcodes (len={})",
                    jitcode_count()
                )
            })
        })
        .collect();
    vec.into_boxed_slice()
}

/// RPython `bytecode_for_address`'s translated-mode dictionary, represented
/// without eagerly materializing its AOT JitCode values.
///
/// In a translated PyPy binary the JitCode shells already exist as static
/// objects and the first lookup only builds `fnaddr -> object`.  Pyre's shells
/// are serialized build artifacts, so deserializing all ~1,500 bodies to make
/// that dictionary turns static binary data into a large first-loop RSS tax.
/// Preserve the same dict lookup while keeping `index` as the value; only the
/// matched JitCode body is decoded.
static INDIRECTCALLTARGET_BY_FNADDR: LazyLock<indexmap::IndexMap<usize, usize>> =
    LazyLock::new(|| {
        let entries = decode_indirectcalltargets_bin();
        let mut by_fnaddr = indexmap::IndexMap::with_capacity(entries.len());
        let mut declined: Vec<usize> = Vec::new();
        let paths = JITCODE_PATH_DISPLAY_NAMES;
        let impls = pyre_interpreter::dyn_impl_vtables();
        let slot_offsets = vtable_method_slot_offsets();
        let inherited = JITCODE_INHERITED_TRAIT_DEFAULTS;
        let adapter_rows = crate::runtime_fnaddr_patch::generated_fnaddr_rows();
        let adapter_by_path = ict_adapter_addrs_by_path(&adapter_rows);
        // The address a `MethodOwner` stores, when it is another copy of the
        // function than the one published for its path.
        let owner_rows: Vec<(&'static str, i64, i64)> =
            pyre_interpreter::typedef::method_owner_fnaddrs()
                .into_iter()
                .map(|(path, addr)| (path, addr, addr))
                .collect();
        let owner_by_path = ict_adapter_addrs_by_path(&owner_rows);
        for &(index, build_fnaddr) in &entries {
            let path = paths.get(index).copied().unwrap_or("");
            let method = path.rsplit_once("::").map(|(_, m)| m).unwrap_or("");
            let fnaddr = crate::runtime_fnaddr_patch::runtime_fnaddr(build_fnaddr) as usize;
            // Identical-code folding can map several graphs onto one runtime
            // address (`/OPT:ICF`, Mach-O coalescing). `pyjitpl.py
            // bytecode_for_address` asserts the address is absent, because
            // RPython never folds two graphs onto one entry point. The map
            // is only sound when each address names one jitcode; keep-first
            // would bind the first impl's body at every colliding slot.
            // Decline an address only when two graphs with different
            // method names share it. Same-name ICF (`length` on two
            // impls) keeps the first target: declining both left
            // `bytecode_for_address` empty and `len(d)` a residual
            // CallI. The same graph is inserted once per alias
            // (`runtime_fnaddr`, `runtime_fnaddr_by_path`, the rustc
            // vtable slot); that is one jitcode, not a collision.
            ict_insert_fnaddr(
                &mut by_fnaddr,
                &mut declined,
                fnaddr,
                index,
                method,
                paths,
                build_fnaddr,
            );
            if let Some(runtime) = crate::runtime_fnaddr_patch::runtime_fnaddr_by_path(path) {
                ict_insert_fnaddr(
                    &mut by_fnaddr,
                    &mut declined,
                    runtime as usize,
                    index,
                    method,
                    paths,
                    build_fnaddr,
                );
            }
            // `setup_indirectcalltargets` / `bytecode_for_address` key
            // `getfunctionptr(graph)`. The generated adapter is that
            // word-ABI pointer; the interpreter stores the real Rust fn
            // (`BuiltinCode.func__args__`). Bind both to this jitcode.
            for by_path in [&adapter_by_path, &owner_by_path] {
                ict_insert_generated_adapter_addrs(
                    &mut by_fnaddr,
                    &mut declined,
                    path,
                    by_path,
                    index,
                    method,
                    paths,
                    build_fnaddr,
                );
            }
            // GraphStore aliases of this jitcode (`JitCodeIndex.alias_groups`)
            // share the one body. Host `jit_trace_fnaddrs` publishes some
            // wrappers only under the identity spelling while `paths[i]` is
            // the harvest canonical; bind every alias the same way the
            // rustc vtable slot is bound — one jitcode, many addresses.
            if let Some(aliases) = jitcode_alias_display_names_at(index) {
                for asked in aliases {
                    if let Some(runtime) =
                        crate::runtime_fnaddr_patch::runtime_fnaddr_by_path(asked)
                    {
                        ict_insert_fnaddr(
                            &mut by_fnaddr,
                            &mut declined,
                            runtime as usize,
                            index,
                            method,
                            paths,
                            build_fnaddr,
                        );
                    }
                    for by_path in [&adapter_by_path, &owner_by_path] {
                        ict_insert_generated_adapter_addrs(
                            &mut by_fnaddr,
                            &mut declined,
                            &asked,
                            by_path,
                            index,
                            method,
                            paths,
                            build_fnaddr,
                        );
                    }
                }
            }
            // Bind the rustc vtable slot the tracer loads (`FieldDescr.offset`
            // of `method_{leaf}` on the matching `{vtable}`). The identity
            // segment names the trait whose vtable holds the slot. Mirrors
            // `CodeWriter.setup_indirectcalltargets` / `CallControl.graphs_from`
            // without a method-name list.
            let Some((impl_path, method)) = path.rsplit_once("::") else {
                continue;
            };
            // Most targets are no trait method; they have no slot in any vtable.
            if !slot_offsets.iter().any(|(_, slot, _)| slot == method) {
                continue;
            }
            let (owner_path, identity_trait) = ict_split_impl_identity(impl_path);
            for impl_entry in impls {
                if let Some(t) = identity_trait {
                    if t != impl_entry.trait_leaf {
                        continue;
                    }
                }
                let Some(offset) =
                    slot_offsets
                        .iter()
                        .find_map(|(trait_leaf, slot_method, off)| {
                            (trait_leaf == impl_entry.trait_leaf && slot_method == method)
                                .then_some(*off)
                        })
                else {
                    continue;
                };
                // Last: it builds the two suffixes it compares.
                if !pyre_interpreter::dyn_impl_key_matches(owner_path, impl_entry.impl_key) {
                    continue;
                }
                let slot = unsafe {
                    let p = (impl_entry.vtable as *const u8).add(offset) as *const usize;
                    *p
                };
                ict_insert_fnaddr(
                    &mut by_fnaddr,
                    &mut declined,
                    slot,
                    index,
                    method,
                    paths,
                    build_fnaddr,
                );
            }
        }
        // Trait-default jitcode (`Trait::method`, no `<impl ...>`
        // segment): `CallControl.graphs_from` / `getfunctionptr(graph)`
        // share that graph, so `bytecode_for_address` finds the base
        // jitcode. Bind after the per-impl pass so an override already
        // in the map wins (`ict_insert_fnaddr` keep-first).
        for &(index, build_fnaddr) in &entries {
            let path = paths.get(index).copied().unwrap_or("");
            let Some(method) = ict_trait_default_method(path, impls) else {
                continue;
            };
            let owner_leaf = path
                .rsplit_once("::")
                .map(|(impl_path, _)| {
                    let (owner_path, _) = ict_split_impl_identity(impl_path);
                    owner_path.rsplit("::").next().unwrap_or(owner_path)
                })
                .unwrap_or("");
            for &(impl_key, trait_leaf, inherited_method) in inherited {
                if trait_leaf != owner_leaf || inherited_method != method {
                    continue;
                }
                let Some(impl_entry) = impls.iter().find(|entry| {
                    entry.trait_leaf == trait_leaf
                        && pyre_interpreter::dyn_impl_key_matches(impl_key, entry.impl_key)
                }) else {
                    continue;
                };
                let Some(offset) =
                    slot_offsets
                        .iter()
                        .find_map(|(slot_trait, slot_method, off)| {
                            (slot_trait == impl_entry.trait_leaf && slot_method == method)
                                .then_some(*off)
                        })
                else {
                    continue;
                };
                let slot = unsafe {
                    let p = (impl_entry.vtable as *const u8).add(offset) as *const usize;
                    *p
                };
                ict_insert_fnaddr(
                    &mut by_fnaddr,
                    &mut declined,
                    slot,
                    index,
                    method,
                    paths,
                    build_fnaddr,
                );
            }
        }
        by_fnaddr
    });

/// A trait-default ICT jitcode: owner leaf is a registered `trait_leaf`
/// and the path has no `<impl ...>` identity segment.
fn ict_trait_default_method<'a>(
    path: &'a str,
    impls: &[pyre_interpreter::DynImplVtable],
) -> Option<&'a str> {
    let (impl_path, method) = path.rsplit_once("::")?;
    let (owner_path, identity_trait) = ict_split_impl_identity(impl_path);
    if identity_trait.is_some() {
        return None;
    }
    let owner_leaf = owner_path.rsplit("::").next().unwrap_or(owner_path);
    impls
        .iter()
        .any(|entry| entry.trait_leaf == owner_leaf)
        .then_some(method)
}

fn ict_split_impl_identity(impl_path: &str) -> (&str, Option<&str>) {
    if !impl_path.ends_with('>') {
        return (impl_path, None);
    }
    let (owner_path, after_impl) = if let Some(idx) = impl_path.rfind("::<impl ") {
        (&impl_path[..idx], &impl_path[idx + "::<impl ".len()..])
    } else if impl_path.starts_with("<impl ") {
        ("", &impl_path["<impl ".len()..])
    } else {
        return (impl_path, None);
    };
    let Some(identity) = after_impl.strip_suffix('>') else {
        return (impl_path, None);
    };
    let without_generics = identity
        .split_once('<')
        .map(|(head, _)| head)
        .unwrap_or(identity);
    let trait_leaf = without_generics
        .rsplit_once("::")
        .map(|(_, leaf)| leaf)
        .unwrap_or(without_generics);
    (owner_path, Some(trait_leaf))
}

fn jitcode_alias_display_names_at(index: usize) -> Option<&'static [&'static str]> {
    let start = *JITCODE_ALIAS_OFFSETS.get(index)? as usize;
    let end = *JITCODE_ALIAS_OFFSETS.get(index + 1)? as usize;
    JITCODE_ALIAS_DISPLAY_NAMES.get(start..end)
}

/// Crate-prefix / crate-stripped spellings of one function
/// (`dyn_impl_key_matches`). The `::` boundary is checked on the
/// bytes so ICT setup does not allocate per (jitcode, adapter) pair.
#[cfg(test)]
fn ict_fnaddr_path_matches(published: &str, asked: &str) -> bool {
    published == asked
        || ict_path_is_crate_prefixed(published, asked)
        || ict_path_is_crate_prefixed(asked, published)
}

#[cfg(test)]
fn ict_path_is_crate_prefixed(longer: &str, shorter: &str) -> bool {
    match longer.len().checked_sub(shorter.len()) {
        Some(prefix_len) if prefix_len >= 2 => {
            longer.ends_with(shorter)
                && longer.as_bytes()[prefix_len - 1] == b':'
                && longer.as_bytes()[prefix_len - 2] == b':'
        }
        _ => false,
    }
}

/// Adapter row keyed by the published path and, when the first
/// segment is a crate prefix, by the remainder (`dyn_impl_key_matches`).
/// A remainder with no `::` is a leaf; indexing it would bind every
/// same-named leaf across modules. Two published functions that share a
/// remainder leave it unindexed: only the full path names one of them.
/// Each row carries the path it was published under.
fn ict_adapter_addrs_by_path(
    adapter_rows: &[(&'static str, i64, i64)],
) -> indexmap::IndexMap<&'static str, (&'static str, i64, i64)> {
    let mut by_path = indexmap::IndexMap::with_capacity(adapter_rows.len() * 2);
    for &(published, adapter, real) in adapter_rows {
        by_path
            .entry(published)
            .or_insert(Some((published, adapter, real)));
    }
    let full_paths = by_path.len();
    for &(published, adapter, real) in adapter_rows {
        let Some((_, stripped)) = published.split_once("::") else {
            continue;
        };
        if !stripped.contains("::") {
            continue;
        }
        let entry = by_path.entry(stripped);
        let is_full_path = entry.index() < full_paths;
        let row = entry.or_insert(Some((published, adapter, real)));
        if !is_full_path && row.is_some_and(|(_, a, r)| (a, r) != (adapter, real)) {
            *row = None;
        }
    }
    by_path
        .into_iter()
        .filter_map(|(path, row)| Some((path, row?)))
        .collect()
}

/// The adapter row `asked` names. Its first segment may be a crate prefix the
/// published path lacks; a row published under another prefix is a different
/// function, so the remainder has to match a published path in full.
fn ict_lookup_generated_adapter_addrs(
    asked: &str,
    adapter_by_path: &indexmap::IndexMap<&str, (&str, i64, i64)>,
) -> Option<(i64, i64)> {
    if let Some(&(_, adapter, real)) = adapter_by_path.get(asked) {
        return Some((adapter, real));
    }
    let (_, stripped) = asked.split_once("::")?;
    if !stripped.contains("::") {
        return None;
    }
    let &(published, adapter, real) = adapter_by_path.get(stripped)?;
    (published == stripped).then_some((adapter, real))
}

fn ict_insert_generated_adapter_addrs(
    by_fnaddr: &mut indexmap::IndexMap<usize, usize>,
    declined: &mut Vec<usize>,
    asked: &str,
    adapter_by_path: &indexmap::IndexMap<&str, (&str, i64, i64)>,
    index: usize,
    method: &str,
    paths: &[&str],
    build_fnaddr: i64,
) {
    let Some((adapter, real)) = ict_lookup_generated_adapter_addrs(asked, adapter_by_path) else {
        return;
    };
    ict_insert_fnaddr(
        by_fnaddr,
        declined,
        adapter as usize,
        index,
        method,
        paths,
        build_fnaddr,
    );
    ict_insert_fnaddr(
        by_fnaddr,
        declined,
        real as usize,
        index,
        method,
        paths,
        build_fnaddr,
    );
}

fn ict_insert_fnaddr(
    by_fnaddr: &mut indexmap::IndexMap<usize, usize>,
    declined: &mut Vec<usize>,
    fnaddr: usize,
    index: usize,
    method: &str,
    paths: &[&str],
    build_fnaddr: i64,
) {
    if fnaddr == 0 || declined.contains(&fnaddr) {
        return;
    }
    match by_fnaddr.entry(fnaddr) {
        indexmap::map::Entry::Vacant(slot) => {
            slot.insert(index);
        }
        indexmap::map::Entry::Occupied(kept) => {
            let kept_index = *kept.get();
            if kept_index == index {
                return;
            }
            let kept_method = paths
                .get(kept_index)
                .and_then(|p| p.rsplit_once("::"))
                .map(|(_, m)| m);
            if kept_method != Some(method) {
                majit_ir::debug::log_one(
                    "jit-indirectcalltargets",
                    &format!(
                        "runtime fnaddr {fnaddr:#x} is shared by {method} \
                         (index {index}, build {build_fnaddr:#x}) and {} \
                         (index {kept_index}); declining both",
                        kept_method.unwrap_or("?")
                    ),
                );
                declined.push(fnaddr);
                kept.shift_remove();
            } else {
                majit_ir::debug::log_one(
                    "jit-indirectcalltargets",
                    &format!(
                        "runtime fnaddr {fnaddr:#x} already resolves to target {kept_index}; \
                         dropping target {index} (build fnaddr {build_fnaddr:#x})"
                    ),
                );
            }
        }
    }
}

/// `{vtable}` `method_*` FieldDescr offsets, scanned once for ICT slot
/// binding. Mirrors the descr table `setup_descrs` already owns; not a
/// new side table.
fn vtable_method_slot_offsets() -> Vec<(String, String, usize)> {
    let mut slots = Vec::new();
    const OWNER_LEAF: &[u8] = b"{vtable}";
    for i in 0..descr_count() {
        // The owner is stored as its plain bytes, so a record without the leaf
        // cannot be a vtable slot and need not be decoded.
        if !wire_descr_bytes(i)
            .windows(OWNER_LEAF.len())
            .any(|window| window == OWNER_LEAF)
        {
            continue;
        }
        let BhDescr::Field {
            name,
            owner,
            offset,
            ..
        } = load_wire_descr(i)
        else {
            continue;
        };
        if !name.starts_with("method_") {
            continue;
        }
        if !(owner == "{vtable}" || owner.ends_with("::{vtable}")) {
            continue;
        }
        let method = name.trim_start_matches("method_").to_string();
        let trait_leaf = owner
            .trim_end_matches("::{vtable}")
            .trim_end_matches("{vtable}")
            .rsplit("::")
            .next()
            .unwrap_or("")
            .to_string();
        if trait_leaf.is_empty() {
            continue;
        }
        if slots
            .iter()
            .any(|(t, m, _)| t == &trait_leaf && m == &method)
        {
            continue;
        }
        slots.push((trait_leaf, method, offset));
    }
    slots
}

pub(crate) fn indirectcalltarget_index_for_address(fnaddress: usize) -> Option<usize> {
    INDIRECTCALLTARGET_BY_FNADDR.get(&fnaddress).copied()
}

pub(crate) fn indirectcalltarget_by_index(
    index: usize,
) -> Option<Arc<majit_metainterp::jitcode::JitCode>> {
    get_runtime_jitcode_by_index(index)
}

// Cached index of the build-time portal jitcode within `ALL_JITCODES`.
//
// RPython `warmspot.py:281-282` + `call.py:147-148`:
// `jd.mainjitcode = self.get_jitcode(jd.portal_graph)` followed by
// `jd.mainjitcode.jitdriver_sd = jd`. The build artifact serializes that
// index directly in `CompiledJitDriver`; runtime validates the referenced
// JitCode still carries the driver marker instead of rediscovering portal
// identity from a name or flag scan.
/// Cached process-global portal JitCode index. The driver metadata and JitCode
/// table it resolves are process-global too.
static PORTAL_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();

fn compute_portal_jitcode_index_for_key(key: &str) -> Option<usize> {
    let driver = COMPILED_JIT_DRIVERS
        .iter()
        .find(|driver| driver.portal.canonical_key() == key)?;
    let index = driver.main_jitcode_index;
    let jitcode = get_jitcode_ref_by_index(index).unwrap_or_else(|| {
        panic!("configured portal `{key}` refers to missing JitCode index {index}",)
    });
    assert!(
        jitcode.jitdriver_sd().is_some(),
        "configured portal `{}` does not carry its JitDriverStaticData marker",
        driver.portal.canonical_key(),
    );
    Some(index)
}

fn compute_portal_jitcode_index() -> Option<usize> {
    let mut matching = COMPILED_JIT_DRIVERS.iter().filter(|driver| {
        get_jitcode_ref_by_index(driver.main_jitcode_index)
            .is_some_and(|jitcode| jitcode.jitdriver_sd() == Some(0))
    });
    let driver = matching.next()?;
    assert!(
        matching.next().is_none(),
        "multiple compiled JIT drivers carry JitDriverStaticData index 0"
    );
    Some(driver.main_jitcode_index)
}

/// RPython: `metainterp_sd.jitcodes[jitdriver_sd.mainjitcode.index]`
/// (warmspot.py:281-282 + call.py:147-148) — the main
/// portal jitcode for JitDriverStaticData index 0, which
/// `find_all_graphs(portal, policy)` seeds the jitcode closure from. For a
/// per-driver path resolver, use [`portal_jitcode_for_key`]. Returns `None`
/// when driver index 0 is absent from the compiled metadata.
///
/// Trace-side user-function calls route through this accessor instead of
/// emitting runtime per-CodeObject jitcodes.
/// The orthodox model treats every user CodeObject as the portal's
/// `pycode` input argument and reuses the single portal JitCode for
/// every call — see RPython `pypy/module/pypyjit/interp_jit.py
/// portal_runner` and `rpython/jit/codewriter/jtransform.py handle_regular_call`
/// `inline_call_*` emit.
pub fn portal_jitcode() -> Option<Arc<JitCode>> {
    let idx = (*PORTAL_JITCODE_INDEX.get_or_init(compute_portal_jitcode_index))?;
    get_jitcode_by_index(idx)
}

/// `newframe` takes the metainterp wrapper around the same portal body.
///
/// `warmspot.py` / `call.py` `jd.mainjitcode` — the portal JitCode
/// lives on `JitDriverStaticData`, not a process-global cache.
pub fn portal_metainterp_jitcode() -> Option<Arc<majit_metainterp::jitcode::JitCode>> {
    crate::driver::try_driver_pair()?.0.dispatch_jitcode()
}

/// `call.py grab_initial_jitcodes` `jd.mainjitcode = self.get_jitcode(jd.portal_graph)`:
/// the metainterp wrapper around the portal body, with the reachable symbolic
/// residual rows every runtime jitcode carries. Installed once on the driver.
pub fn new_portal_metainterp_jitcode() -> Option<Arc<majit_metainterp::jitcode::JitCode>> {
    let canonical = portal_jitcode()?;
    let index = canonical.index();
    Some(Arc::new(
        majit_metainterp::jitcode::JitCode::from_canonical((*canonical).clone())
            .with_reachable_symbolic_residuals(seeded_reachable_symbolic_residuals(index)),
    ))
}

/// Resolve the portal `JitCode` for the configured driver whose portal
/// graph has canonical key `key` (e.g. a secondary driver's
/// `baseobjspace::unpackiterable_portal`). Per-driver analogue of
/// [`portal_jitcode`] — `warmspot.py:281-282`
/// `jd.mainjitcode = self.get_jitcode(jd.portal_graph)`.
pub fn portal_jitcode_for_key(key: &str) -> Option<Arc<JitCode>> {
    let idx = compute_portal_jitcode_index_for_key(key)?;
    get_jitcode_by_index(idx)
}

/// Wrapped `jd.mainjitcode` for the portal named by `key`.
///
/// `call.py grab_initial_jitcodes` binds this object once. The process-wide
/// runtime wrapper table is that owner: one `from_canonical` per index,
/// later readers take an `Arc`. `from_canonical` takes an owned core because
/// the wrapper stores it by value; the RunCompiled path does not mutate it
/// (`JitCodeExecState` OnceLocks are caches).
pub fn portal_mainjitcode_for_key(key: &str) -> Option<Arc<majit_metainterp::jitcode::JitCode>> {
    let idx = compute_portal_jitcode_index_for_key(key)?;
    get_runtime_jitcode_by_index(idx)
}

/// Compiled driver metadata for the portal graph with canonical key `key`.
///
/// `warmspot.py` `split_graph_and_record_jitdriver` / `make_args_specification`
/// keep one `JitDriverStaticData` per portal; this is that record after
/// codewriting.
pub fn compiled_jit_driver_for_key(key: &str) -> Option<&'static CompiledJitDriver> {
    COMPILED_JIT_DRIVERS
        .iter()
        .find(|driver| driver.portal.canonical_key() == key)
}

fn required_red_marker_positions<'a>(driver: &'a CompiledJitDriver, key: &str) -> &'a [u32] {
    driver
        .red_marker_positions
        .as_deref()
        .unwrap_or_else(|| panic!("compiled JIT driver `{key}` requires red_marker_positions"))
}

/// `red_marker_positions` of `driver`. The canonical key is built only if
/// the field is missing (the panic in [`required_red_marker_positions`]).
fn red_marker_positions_of(driver: &CompiledJitDriver) -> &[u32] {
    match driver.red_marker_positions.as_deref() {
        Some(positions) => positions,
        None => required_red_marker_positions(driver, &driver.portal.canonical_key()),
    }
}

/// Marker-operand items in rewritten merge-point red order.
///
/// Linear scan: a driver has at most four reds. The marker's explicit red
/// operands are this port's declaration of which live variable is which;
/// `jtransform.py` `autodetect_jit_markers_redvars` / `warmspot.py`
/// `make_args_specification` consume the rewritten list, and
/// `red_marker_positions[i]` is the marker index of recorded slot `i`.
/// An operand that no slot names is not seeded. Requires `Some` on the
/// compiled driver: a portal whose reds are not marker operands does not
/// seed through this helper.
fn permute_marker_reds_slots<'a, T>(
    driver: &'a CompiledJitDriver,
    marker_order: &'a [T],
) -> impl Iterator<Item = &'a T> + 'a {
    let positions = red_marker_positions_of(driver);
    assert_eq!(
        positions.len(),
        driver.red_args_types.len(),
        "compiled JIT driver `{}` red_marker_positions/types length",
        driver.portal.canonical_key()
    );
    positions.iter().map(move |&k| {
        marker_order.get(k as usize).unwrap_or_else(|| {
            panic!(
                "compiled JIT driver `{}` marker position {k} is out of range (marker len {})",
                driver.portal.canonical_key(),
                marker_order.len()
            )
        })
    })
}

/// [`permute_marker_reds_on`] into a caller-owned buffer.
pub fn permute_marker_reds_into<T: Copy>(driver: &CompiledJitDriver, marker: &[T], out: &mut [T]) {
    let n = red_marker_positions_of(driver).len();
    assert_eq!(
        out.len(),
        n,
        "compiled JIT driver `{}` permute dest length, got {}",
        driver.portal.canonical_key(),
        out.len()
    );
    for (slot, item) in permute_marker_reds_slots(driver, marker).enumerate() {
        out[slot] = *item;
    }
}

/// Select and permute a marker-operand-order slice into rewritten merge-point
/// red order.
pub fn permute_marker_reds_on<T: Clone>(driver: &CompiledJitDriver, marker_order: &[T]) -> Vec<T> {
    permute_marker_reds_slots(driver, marker_order)
        .cloned()
        .collect()
}

/// Look up the compiled driver by portal key, then [`permute_marker_reds_on`].
pub fn permute_marker_reds<T: Clone>(key: &str, marker_order: &[T]) -> Vec<T> {
    let driver = compiled_jit_driver_for_key(key)
        .unwrap_or_else(|| panic!("missing compiled JIT driver `{key}`"));
    permute_marker_reds_on(driver, marker_order)
}

/// Inverse of [`permute_marker_reds_on`]: recorded-order values back into
/// marker-operand order. `red_marker_positions` is injective; an undetected
/// operand (dead across the merge point) is `None`.
pub fn marker_reds_from_recorded_on<T: Clone>(
    driver: &CompiledJitDriver,
    recorded: &[T],
) -> Vec<Option<T>> {
    let positions = red_marker_positions_of(driver);
    let n = positions.len();
    assert_eq!(
        recorded.len(),
        n,
        "compiled JIT driver `{}` recorded red count, got {}",
        driver.portal.canonical_key(),
        recorded.len()
    );
    let bound = positions.iter().map(|&k| k as usize + 1).max().unwrap_or(0);
    let mut out: Vec<Option<T>> = vec![None; bound];
    for (slot, &k) in positions.iter().enumerate() {
        let idx = k as usize;
        assert!(
            out[idx].is_none(),
            "compiled JIT driver `{}` red_marker_positions is not injective: {:?}",
            driver.portal.canonical_key(),
            positions
        );
        out[idx] = Some(recorded[slot].clone());
    }
    out
}

/// Inverse of [`permute_marker_reds`]: recorded-order values back into
/// marker-operand order. `red_marker_positions` is injective; an undetected
/// operand (dead across the merge point) is `None`.
pub fn marker_reds_from_recorded<T: Clone>(key: &str, recorded: &[T]) -> Vec<Option<T>> {
    let driver = compiled_jit_driver_for_key(key)
        .unwrap_or_else(|| panic!("missing compiled JIT driver `{key}`"));
    marker_reds_from_recorded_on(driver, recorded)
}

/// `unspecialize_value` word of one recorded red.
pub fn red_value_word(value: &Value) -> i64 {
    match value {
        Value::Int(v) => *v,
        Value::Ref(gc) => gc.0 as i64,
        Value::Float(f) => f.to_bits() as i64,
        Value::Void => 0,
    }
}

/// Generated `(name, type)` pairs in rewritten merge-point red order.
///
/// `marker_reds` is the state module's one declaration, in marker-operand
/// order; the helper permutes it through `red_marker_positions`.
pub fn compiled_reds(key: &str, marker_reds: &[(&'static str, Type)]) -> Vec<(&'static str, Type)> {
    let permuted = permute_marker_reds(key, marker_reds);
    let driver = compiled_jit_driver_for_key(key)
        .unwrap_or_else(|| panic!("missing compiled JIT driver `{key}`"));
    let types: Vec<Type> = permuted.iter().map(|(_, ty)| *ty).collect();
    assert_eq!(
        types, driver.red_args_types,
        "compiled JIT driver `{key}` marker red types after permute"
    );
    permuted
}

/// Rebuild red live values from I/R kind banks in rewritten list order.
///
/// `ContinueRunningNormally` carries I/R/F banks (`jitexc.py`); walking
/// `red_args_types` pulls each bank in the same order `make_args_specification`
/// flattened the marker list.
pub fn compiled_red_values_from_kind_banks_on(
    driver: &CompiledJitDriver,
    ints: &[i64],
    refs: &[i64],
) -> Vec<Value> {
    assert_eq!(
        red_marker_positions_of(driver).len(),
        driver.red_args_types.len()
    );
    let mut int_i = 0usize;
    let mut ref_i = 0usize;
    driver
        .red_args_types
        .iter()
        .map(|ty| match ty {
            Type::Int => {
                let value = ints.get(int_i).copied().unwrap_or(0);
                int_i += 1;
                Value::Int(value)
            }
            Type::Ref => {
                let value = refs.get(ref_i).copied().unwrap_or(0);
                ref_i += 1;
                Value::Ref(GcRef(value as usize))
            }
            Type::Float => panic!(
                "compiled JIT driver `{}` has a float red",
                driver.portal.canonical_key()
            ),
            Type::Void => Value::Void,
        })
        .collect()
}

/// Look up the compiled driver by portal key, then
/// [`compiled_red_values_from_kind_banks_on`].
pub fn compiled_red_values_from_kind_banks(key: &str, ints: &[i64], refs: &[i64]) -> Vec<Value> {
    let driver = compiled_jit_driver_for_key(key)
        .unwrap_or_else(|| panic!("missing compiled JIT driver `{key}`"));
    compiled_red_values_from_kind_banks_on(driver, ints, refs)
}

// Cached index of the charon-extracted `w_list_append` body within
// `ALL_JITCODES`.
//
// Unlike the portal (resolved by explicit `CompiledJitDriver` metadata),
// the list-op helper bodies carry no runtime marker — they are ordinary
// `make_jitcodes` function entries
// whose only stable handle is their `name`, which `get_jitcode` sets to
// the graph's last path segment (`CallControl::get_jitcode` in
// `codewriter/call.rs`). The positional index
// shifts whenever the jitcode set changes, so it must be resolved by
// name and never hardcoded.
//
// This by-name lookup is the foundation the list-append inline needs to descend
// the FBW walker into the orthodox charon list-append body (issue #62/#23): the
// dynamic `lst.append` recognition arm resolves the body here, then
// builds a by-index sub-walk from `get_jitcode_by_index`.
/// Cached `ALL_JITCODES` index of `w_list_append`, resolved by name because
/// jitcode indices are build-dependent.
static LIST_APPEND_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// Cached `ALL_JITCODES` index of `w_list_pop_end_inner`, resolved by name for
/// the same reason.
static LIST_POP_END_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// Cached `ALL_JITCODES` index of `write_cell` (`typeobject.py write_cell`).
static WRITE_CELL_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// Cached `ALL_JITCODES` index of `unwrap_cell` (`typeobject.py unwrap_cell`).
static UNWRAP_CELL_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// `intobject.py descr_str` / `descr_repr`.
static INT_DESCR_STR_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// `objspace.py StdObjSpace.newutf8` / `W_UnicodeObject.__init__`.
static NEWUTF8_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// Cached `ALL_JITCODES` index of the interpreter-source
/// `load_super_attr_value_w` body. The fused opcode reaches this ordinary
/// graph so `_super_check` and `W_Super.getattribute` are traced from their
/// generated JitCodes, as PyPy traces their RPython owners.
static LOAD_SUPER_ATTR_VALUE_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// Generated `bytecode_only_trace__AccessDirect_None` body. Leaf name is
/// unique (`FunctionDesc.cachedgraph` alt_name).
static BYTECODE_ONLY_TRACE_AD_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// Generated `error.py OperationError.get_w_value` landing conversion.
/// Leaf name is unique in the translated helper closure.
static EXC_CELL_W_VALUE_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
static FROM_EXC_OBJECT_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
static LOAD_FAST_FAILED_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();

static HANDLE_BYTECODE_EXCEPT_OPERATION_ERROR_AD_JITCODE_INDEX: OnceLock<Option<usize>> =
    OnceLock::new();
static OPERATION_ERROR_ATTACH_TB_AD_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
static ERROR_FROM_EXC_OBJECT_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
static OPERATION_ERROR_NORMALIZE_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();

/// `pyopcode.py PyFrame.handle_bytecode`'s `except OperationError` body on the
/// portal frame: the first `inline_call` of every generated catch preamble.
pub fn handle_bytecode_except_operation_error_access_directly_jitcode_index() -> Option<usize> {
    *HANDLE_BYTECODE_EXCEPT_OPERATION_ERROR_AD_JITCODE_INDEX.get_or_init(|| {
        compute_named_jitcode_index("handle_bytecode_except_operation_error__AccessDirect_None")
    })
}

/// The `if attach_tb:` block, nested in
/// [`handle_bytecode_except_operation_error_access_directly_jitcode_index`].
pub fn operation_error_attach_tb_access_directly_jitcode_index() -> Option<usize> {
    *OPERATION_ERROR_ATTACH_TB_AD_JITCODE_INDEX.get_or_init(|| {
        compute_named_jitcode_index("handle_operation_error_attach_tb__AccessDirect_None")
    })
}

/// Whether `index` is one of the exception-edge helpers specialized
/// AccessDirect on the live virtualizable frame. A plain `fnaddr` call cannot
/// pass or sync an unforced virtualizable, so a walk that declines one of
/// them propagates instead of residualizing the call.
pub fn is_operation_error_access_directly_jitcode(index: usize) -> bool {
    [
        handle_bytecode_except_operation_error_access_directly_jitcode_index(),
        operation_error_attach_tb_access_directly_jitcode_index(),
    ]
    .contains(&Some(index))
}

pub fn error_from_exc_object_jitcode_index() -> Option<usize> {
    *ERROR_FROM_EXC_OBJECT_JITCODE_INDEX
        .get_or_init(|| compute_named_jitcode_index("from_exc_object"))
}

pub fn operation_error_normalize_exception_jitcode_index() -> Option<usize> {
    *OPERATION_ERROR_NORMALIZE_JITCODE_INDEX
        .get_or_init(|| compute_named_jitcode_index("operation_error_normalize_exception"))
}
/// Generated Regular `executioncontext.py call_trace` graph.
static CALL_TRACE_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// Translated `gil_ready_word` body (`gil.py` `gil_ready?` quasi-immut).
static GIL_READY_WORD_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();
/// Translated `_get_adapted_tick_counter` body (`interp_jit.py`).
static ADAPTED_TICK_COUNTER_JITCODE_INDEX: OnceLock<Option<usize>> = OnceLock::new();

/// Resolve the unique build-time names-index entry equal to `name`.
///
/// Translation-time table (`codewriter.py make_jitcodes` / `warmspot.py`):
/// `JITCODE_NAME_INDEX` is sorted by name so this is a binary search.
/// Returns `None` when no entry matches (e.g. compact test inputs that
/// omit the helper). Panics on a duplicate leaf name — the by-name
/// resolution model assumes the charon helper's path-last-segment name
/// is unique within the pipeline, so a collision signals a structural
/// regression that must surface immediately rather than silently pick
/// the wrong body.
fn compute_named_jitcode_index(name: &str) -> Option<usize> {
    let Ok(i) = JITCODE_NAME_INDEX.binary_search_by(|&(k, _)| k.cmp(name)) else {
        return None;
    };
    let index = JITCODE_NAME_INDEX[i].1;
    if index == u32::MAX {
        panic!(
            "pyre-jit-trace: build-time pipeline has more than one jitcode \
             named `{name}`; the list-op by-name resolver assumes the \
             charon helper leaf name is unique"
        );
    }
    Some(index as usize)
}

/// Resolve a JitCode by `CallPath::canonical_key` — the `::`-joined
/// segments. Production `pathed_*` literals name Regular graphs
/// (`jtransform.py handle_regular_call` / `call.py CallControl.get_jitcode`
/// keys by graph). AccessDirect copies of the same segments live in a
/// sibling map, matching `description.py FunctionDesc.cachedgraph`
/// (`FunctionDesc._cache[key]`).
///
/// Portal `hint_access_directly` (`rlib/jit.py hint`) mints only the
/// `(AccessDirect, None)` copy for some frame methods, so Regular is
/// absent and this lookup takes that AccessDirect graph. When both exist
/// (`PyFrame.get_w_globals`), Regular wins.
///
/// `CallControl::get_jitcode` keys `self.jitcodes` by `CallPath`, mirroring
/// `call.py get_jitcode`'s graph-keyed dict, and takes the JitCode's `name`
/// from the path's last segment only so dumps stay readable. Two graphs may
/// therefore share a name — 238 groups do — and the by-name resolver has no
/// way to tell them apart, so it panics rather than pick a body. Resolving by
/// the allocation key has no such ambiguity: each specialization map is unique
/// by construction.
///
/// `None` when the pipeline holds no such graph, so a caller can decline
/// rather than assume the helper was compiled.
fn pathed_jitcode_table(spec: GraphSpecialization) -> &'static [(&'static str, u32)] {
    match spec {
        GraphSpecialization::Regular => PATHED_JITCODE_REGULAR,
        GraphSpecialization::AccessDirect => PATHED_JITCODE_ACCESS_DIRECT,
    }
}

fn lookup_pathed_jitcode_index(table: &[(&str, u32)], canonical_path: &str) -> Option<usize> {
    table
        .binary_search_by(|&(key, _)| key.cmp(canonical_path))
        .ok()
        .map(|i| table[i].1 as usize)
}

pub(crate) fn compute_pathed_jitcode_index(canonical_path: &str) -> Option<usize> {
    if canonical_path.is_empty() {
        return None;
    }
    [
        GraphSpecialization::Regular,
        GraphSpecialization::AccessDirect,
    ]
    .into_iter()
    .find_map(|spec| lookup_pathed_jitcode_index(pathed_jitcode_table(spec), canonical_path))
}

/// The JitCode allocated under `canonical_path`, or `None` when the build-time
/// pipeline does not contain that graph. See [`compute_pathed_jitcode_index`].
pub(crate) fn pathed_jitcode(canonical_path: &str) -> Option<Arc<JitCode>> {
    get_jitcode_by_index(compute_pathed_jitcode_index(canonical_path)?)
}

/// [`pathed_jitcode`] for a descent's fixed target.  The descents this
/// serves are rows of a table (`specialize.rs UnaryDescent`); the path
/// is a literal and `PATHED_JITCODE_REGULAR` is the process-wide dict.
pub(crate) fn pathed_jitcode_cached(canonical_path: &str) -> Option<Arc<JitCode>> {
    pathed_jitcode(canonical_path)
}

/// Runtime-wrapper sibling of [`pathed_jitcode_cached`], for a codewriter
/// `inline_call_*` operand.  RPython's JitCode is both the body and its
/// `AbstractDescr`; pyre keeps the serializable canonical body separate from
/// the runtime descr pool, so this is the single identity-preserving join.
pub fn pathed_runtime_jitcode_cached(
    canonical_path: &str,
) -> Option<Arc<majit_metainterp::jitcode::JitCode>> {
    get_runtime_jitcode_by_index(compute_pathed_jitcode_index(canonical_path)?)
}

/// Resolve an ordinary portal-closure JitCode by its unique graph leaf name.
/// Prefer stable graph paths at build time; this runtime helper exists for
/// diagnostics and tests whose serialized artifact stores names only.
#[cfg(test)]
pub(crate) fn named_jitcode(name: &str) -> Option<Arc<JitCode>> {
    get_jitcode_by_index(compute_named_jitcode_index(name)?)
}

/// The charon `w_list_append` body in `ALL_JITCODES`, resolved by name
/// and cached process-wide. `None` if the helper is absent from the
/// build-time pipeline. See `LIST_APPEND_JITCODE_INDEX`.
pub fn list_append_jitcode() -> Option<Arc<JitCode>> {
    let idx = (*LIST_APPEND_JITCODE_INDEX
        .get_or_init(|| compute_named_jitcode_index("w_list_append_inner")))?;
    get_jitcode_by_index(idx)
}

/// The generated `w_list_pop_end_inner` body in `ALL_JITCODES`, resolved by
/// name and cached process-wide. This is the storage leaf called by the
/// complete `listobject.py W_ListObject.descr_pop` gateway, whose empty-list
/// check and exception path remain part of the traced call.
pub fn list_pop_end_jitcode() -> Option<Arc<JitCode>> {
    let idx = (*LIST_POP_END_JITCODE_INDEX
        .get_or_init(|| compute_named_jitcode_index("w_list_pop_end_inner")))?;
    get_jitcode_by_index(idx)
}

/// Generated `typeobject.py write_cell` body.  Leaf name is unique in the
/// pipeline (one graph).  `None` when the helper is absent (compact tests).
pub fn write_cell_jitcode() -> Option<Arc<JitCode>> {
    let idx =
        (*WRITE_CELL_JITCODE_INDEX.get_or_init(|| compute_named_jitcode_index("write_cell")))?;
    get_jitcode_by_index(idx)
}

/// Generated `typeobject.py unwrap_cell` body.  Leaf name is unique.
pub fn unwrap_cell_jitcode() -> Option<Arc<JitCode>> {
    let idx =
        (*UNWRAP_CELL_JITCODE_INDEX.get_or_init(|| compute_named_jitcode_index("unwrap_cell")))?;
    get_jitcode_by_index(idx)
}

/// The wrapped-name interpreter-source value half of `LOAD_SUPER_ATTR`, resolved by the
/// graph key the codewriter allocated it under and cached process-wide.
pub fn load_super_attr_value_jitcode() -> Option<Arc<JitCode>> {
    let idx = (*LOAD_SUPER_ATTR_VALUE_JITCODE_INDEX.get_or_init(|| {
        compute_pathed_jitcode_index("pyre_interpreter::eval::load_super_attr_value_w")
    }))?;
    get_jitcode_by_index(idx)
}

/// `jtransform.py handle_regular_call` target for `dispatch_bytecode`'s
/// jitted arm: `ec.bytecode_only_trace(self)` on an AccessDirect frame.
pub fn bytecode_only_trace_access_directly_jitcode_index() -> Option<usize> {
    *BYTECODE_ONLY_TRACE_AD_JITCODE_INDEX
        .get_or_init(|| compute_named_jitcode_index("bytecode_only_trace__AccessDirect_None"))
}

/// `pyopcode.py handle_operation_error`'s `operr.normalize_exception(space)`
/// value half: turn the exception-cell `OperationError` into the application
/// exception pushed on the bytecode value stack.
pub fn exc_cell_w_value_jitcode_index() -> Option<usize> {
    *EXC_CELL_W_VALUE_JITCODE_INDEX.get_or_init(|| compute_named_jitcode_index("exc_cell_w_value"))
}

/// `error.py OperationError` catch landing: `from_exc_object(last_exc_value)`.
/// Identity for a non-prebuilt carrier; wraps a Python instance. `pyopcode.py
/// FOR_ITER` `e.match` reads `e.w_type` off this handle.
pub fn from_exc_object_jitcode_index() -> Option<usize> {
    *FROM_EXC_OBJECT_JITCODE_INDEX.get_or_init(|| {
        compute_pathed_jitcode_index("pyre_interpreter::error::pyerror_from_exc_object")
            .or_else(|| compute_named_jitcode_index("pyerror_from_exc_object"))
    })
}

/// `pyopcode.py _load_fast_failed`: look-inside UnboundLocalError constructor
/// for LOAD_FAST_CHECK / DELETE_FAST. Seeded in `prepass.rs` helper_graphs
/// because the portal never names it.
pub fn load_fast_failed_jitcode_index() -> Option<usize> {
    *LOAD_FAST_FAILED_JITCODE_INDEX
        .get_or_init(|| compute_pathed_jitcode_index("pyframe::PyFrame::_load_fast_failed"))
}

/// Regular `executioncontext.py call_trace` (`pyframe.py execute_frame`
/// after `enter`). Resolved by the graph key `CallPath::canonical_key()`
/// the codewriter allocated (`call.py get_jitcode`) and cached
/// process-wide. `None` if that graph is absent from the build-time
/// pipeline. The inline walker walks this body as a Converted helper
/// (`pyjitpl.py _opimpl_inline_call1`).
pub fn call_trace_jitcode_index() -> Option<usize> {
    *CALL_TRACE_JITCODE_INDEX.get_or_init(|| {
        compute_pathed_jitcode_index("executioncontext::ExecutionContext::call_trace")
    })
}

/// `gil_ready_word` jitcode the handwritten back-edge inline_calls.
pub fn gil_ready_word_jitcode_index() -> Option<usize> {
    *GIL_READY_WORD_JITCODE_INDEX
        .get_or_init(|| compute_pathed_jitcode_index("pyre_object::gil_ready::gil_ready_word"))
}

/// `_get_adapted_tick_counter` jitcode the handwritten back-edge inline_calls.
pub fn adapted_tick_counter_jitcode_index() -> Option<usize> {
    *ADAPTED_TICK_COUNTER_JITCODE_INDEX
        .get_or_init(|| compute_pathed_jitcode_index("pyre_jit::eval::_get_adapted_tick_counter"))
}

/// `intobject.py descr_str` / `descr_repr` (`ll_int2dec` + `newutf8`).
pub fn int_descr_str_jitcode() -> Option<Arc<JitCode>> {
    let idx = (*INT_DESCR_STR_JITCODE_INDEX
        .get_or_init(|| compute_pathed_jitcode_index("pyre_object::intobject::descr_str")))?;
    get_jitcode_by_index(idx)
}

/// `space.newutf8` — wrap a `STR` payload with an explicit code-point count.
pub fn newutf8_jitcode() -> Option<Arc<JitCode>> {
    let idx = (*NEWUTF8_JITCODE_INDEX.get_or_init(|| {
        compute_pathed_jitcode_index("pyre_object::unicodeobject::w_str_from_storage_and_length")
    }))?;
    get_jitcode_by_index(idx)
}

/// Deserialized `pipeline.insns` overlaid with `extension_insns()`
/// — the build-observed `Assembler::write_insn` emit set plus the
/// `_pyre/P` adapter keys that pyre's production blackhole builder
/// registers via `setup_insns(...)` at runtime.  Both sources must
/// contribute to this static map so that `decode_op_at`
/// (`opcode_byte → opname` lookup) and the production dispatch path
/// (`build_inline_call_only_bh_builder`) agree on which bytes are
/// known.
///
/// `Assembler::get_opnum` mirrors RPython
/// `assembler.py setdefault(key, len(self.insns))`: keys present
/// in `majit_jitcode::insns::{wellknown_bh_insns, extension_insns}`
/// reuse their reserved `BC_*` byte for build/runtime stability, and
/// translator-only keys outside the canonical universe get the lowest
/// available non-reserved dynamic byte.  Both kinds land here verbatim,
/// so a key in this map is NOT a guarantee of canonical pinning — only
/// the byte the build observed gets serialised.  `JitCode.code[i]`
/// bytes can be mapped back to opnames through the inverted view
/// exposed by `opname_for_byte`.  Matches RPython `setup_insns(insns)`
/// consumption at `pyjitpl.py`.
///
/// Static justification: this is not a process-global mutable cache.
/// `insns.bin` is a frozen build artifact emitted alongside the
/// jitcodes whose byte streams it decodes, so every runtime frame in this
/// binary must see the same immutable opname -> byte table.  RPython keeps
/// the equivalent `Assembler.insns` object on the translated staticdata /
/// blackhole-builder path; pyre's `LazyLock` is the binary-embedded form
/// of that same single translated table.
/// Build-time `pipeline.insns` exactly as the assembler serialised it —
/// the opnames `make_jitcodes` actually emitted into this binary's
/// jitcodes, with no canonical-universe overlay.
///
/// This is the direct analogue of upstream's `asm.insns`, which is what
/// `BlackholeInterpBuilder.__init__` hands to `setup_insns`
/// (`blackhole.py`): upstream registers exactly what was emitted,
/// so its dispatch table covers the whole reachable bytecode universe by
/// construction.  Any byte in this map that the production blackhole
/// builder leaves unregistered is a byte a real jitcode can carry and the
/// blackhole cannot execute — see
/// `production_bh_builder_covers_every_build_emitted_opname`.
static BUILD_EMITTED_INSNS: LazyLock<indexmap::IndexMap<String, u8>> = LazyLock::new(|| {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/insns.bin"));
    bincode::deserialize(BYTES).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize insns.bin ({} bytes): {e}",
            BYTES.len(),
        )
    })
});

/// The build-emitted opname → byte table (upstream `asm.insns`).
pub fn build_emitted_insns() -> &'static indexmap::IndexMap<String, u8> {
    &BUILD_EMITTED_INSNS
}

static INSNS_OPNAME_TO_BYTE: LazyLock<indexmap::IndexMap<String, u8>> = LazyLock::new(|| {
    let mut table = BUILD_EMITTED_INSNS.clone();
    // Overlay the canonical `wellknown_bh_insns` and pyre-only
    // `extension_insns` keys so the runtime table covers every
    // opname a `BlackholeInterpBuilder` could be asked to dispatch.
    //
    // RPython parity: `blackhole.py BlackholeInterpBuilder.__init__`
    // populates `self.insns = asm.insns` and then `wire_bhimpl_handlers`
    // (`:152-179`) iterates that map to bind every bhimpl handler.
    // Pyre's build-time `pipeline.insns` only records opnames the
    // assembler actually emitted during `make_jitcodes`; canonical
    // opnames the analyzed source set did not exercise (e.g.
    // `ref_guard_value/r`) are absent.  Overlaying
    // both `wellknown_bh_insns` and `extension_insns` restores
    // the closed key universe RPython's runtime sees, so callers
    // (`build_default_bh_builder_with_unwired_report`, dispatch
    // tests) treat opname coverage as a property of the codebase,
    // not of which paths the build observed.
    fn overlay_insns(
        table: &mut indexmap::IndexMap<String, u8>,
        source: &indexmap::IndexMap<&'static str, u8>,
    ) {
        for (key, byte) in source.iter() {
            let owned = (*key).to_string();
            if let Some(&prev) = table.get(&owned) {
                assert_eq!(
                    prev, *byte,
                    "insns overlay: opname {key:?} disagrees with build-time \
                         pipeline.insns (build={prev}, overlay={byte})",
                );
            } else {
                table.insert(owned, *byte);
            }
        }
    }
    overlay_insns(&mut table, &majit_jitcode::insns::wellknown_bh_insns());
    overlay_insns(&mut table, &majit_jitcode::insns::extension_insns());
    table
});

/// Inverted view: `u8` opcode byte → opname string.  Built lazily on
/// first access from `INSNS_OPNAME_TO_BYTE`.  Upstream `assembler.py:
/// 220` assigns a fresh byte to every distinct key (`setdefault(key,
/// len(self.insns))`), so the reverse map is one-to-one and panics on
/// any duplicate-byte collision.
static INSNS_BYTE_TO_OPNAME: LazyLock<HashMap<u8, String>> = LazyLock::new(|| {
    let mut map: HashMap<u8, String> = HashMap::with_capacity(INSNS_OPNAME_TO_BYTE.len());
    for (name, &byte) in INSNS_OPNAME_TO_BYTE.iter() {
        if let Some(existing) = map.insert(byte, name.clone()) {
            panic!(
                "INSNS_BYTE_TO_OPNAME: duplicate byte {byte} maps to both {existing:?} and \
                 {name:?} (upstream Assembler.insns is 1:1; if both spellings need to \
                 dispatch to the same handler, allocate distinct bytes per assembler.py:220)",
            );
        }
    }
    map
});

/// What a runtime-allocated opcode byte decodes to, if anything.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RuntimeInsn {
    /// Every publication of this byte named the same key.
    Unique(&'static str),
    /// Two `Assembler`s numbered the same byte differently, so the byte alone
    /// does not identify an instruction — see [`RUNTIME_INSNS_BYTE_TO_OPNAME`].
    Ambiguous,
}

/// Opcode bytes the runtime assembler allocated after `INSNS_BYTE_TO_OPNAME`
/// was fixed.
///
/// `assembler.py` grows `Assembler.insns` with `setdefault(key,
/// len(self.insns))`, so upstream's table is whatever the run has emitted so
/// far.  Pyre freezes the build-time half into `insns.bin` and lets
/// `record_insn_key` allocate the rest on demand — the `USE_C_FORM` shapes
/// (`int_sub/ci>i`, `goto_if_not_int_gt/icL`, ...) have no fixed `BC_*` byte
/// and only appear once a graph uses them.  Those bytes must reach
/// [`decode_op_at`] too: it resolves every opcode through the byte -> opname
/// map, and an unknown byte makes the whole body undecodable. Callers treat
/// that as an unreadable instruction.
///
/// **The numbering is per-`Assembler`, not global.** `record_insn_key` picks
/// the lowest unreserved byte this assembler has not used, so first-appearance
/// order decides, and two assemblers that met different shapes first disagree.
/// `codewriter.py:21-23` keeps ONE `Assembler` for the session and pyre's
/// `CodeWriter` mirrors that with a single `RefCell<Assembler>`, so the
/// production numbering is in fact global — but this table cannot assume it.
/// A byte published under two keys becomes [`RuntimeInsn::Ambiguous`] and the
/// decoder goes back to reporting it as undecodable, which is what it did for
/// every runtime byte before this table existed.  Guessing one of the two would
/// hand a caller the wrong instruction, which "assume the worst" never does.
///
/// Keys are leaked so the decoder can keep handing out `&'static str` exactly
/// as it does for the build-time table.  The set is small and bounded by the
/// unreserved opcode bytes.
static RUNTIME_INSNS_BYTE_TO_OPNAME: LazyLock<std::sync::RwLock<HashMap<u8, RuntimeInsn>>> =
    LazyLock::new(|| std::sync::RwLock::new(HashMap::new()));

/// Publish one runtime-allocated `(opname/argcodes, byte)` pair to the decoder.
///
/// Idempotent.  A byte that ends up naming two different keys — including one
/// the build-time table already owns — is recorded as ambiguous instead.
pub fn publish_runtime_insn(key: &str, byte: u8) {
    let build_time = INSNS_BYTE_TO_OPNAME.get(&byte).map(String::as_str);
    if build_time == Some(key) {
        // Already resolvable, and to this very key.
        return;
    }
    let mut table = RUNTIME_INSNS_BYTE_TO_OPNAME
        .write()
        .expect("runtime insn table poisoned");
    let changed = match table.entry(byte) {
        std::collections::hash_map::Entry::Vacant(vacant) => {
            let insn = match build_time {
                // The build-time table claims this byte for something else, so no
                // single key can answer for it.
                Some(_) => RuntimeInsn::Ambiguous,
                None => RuntimeInsn::Unique(Box::leak(key.to_string().into_boxed_str())),
            };
            vacant.insert(insn);
            true
        }
        std::collections::hash_map::Entry::Occupied(mut occupied) => match *occupied.get() {
            RuntimeInsn::Ambiguous => false,
            RuntimeInsn::Unique(recorded) if recorded == key => false,
            RuntimeInsn::Unique(_) => {
                *occupied.get_mut() = RuntimeInsn::Ambiguous;
                true
            }
        },
    };
    drop(table);
    if changed {
        rebuild_decode_snap();
    }
}

/// Compact enum of the hottest walker opcodes so `jitcode_dispatch::handle`
/// dispatches with a single jump table instead of linear `&str` compares.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum HotWalkOp {
    Other = 0,
    Live,
    GotoIfNotPtrIszero,
    GotoIfNotPtrNonzero,
    IntReturn,
    RefReturn,
    VoidReturn,
    InlineCallRR,
    InlineCallRI,
    InlineCallRV,
    InlineCallIrR,
    InlineCallIrI,
    InlineCallIrV,
    GotoIfNot,
    RefCopy,
    IntCopy,
    GuardClassI,
    GuardClassR,
    InstancePtrEq,
    RefGuardValue,
    IntGuardValue,
    Goto,
    GetfieldGcR,
    GetfieldGcI,
    GetfieldGcRPure,
    GetfieldGcIPure,
    SetfieldGcR,
    SetfieldGcI,
    SetfieldGcIC,
    CatchException,
    GetfieldVableR,
    GetfieldVableI,
    SetfieldVableI,
    SetfieldVableR,
    ResidualCallRI,
    ResidualCallRR,
    ResidualCallRV,
    Switch,
    SetarrayitemVableR,
}

pub(crate) const OP_FLAG_LIVE: u8 = 1 << 0;
pub(crate) const OP_FLAG_BRANCH: u8 = 1 << 1;
pub(crate) const OP_FLAG_RESIDUAL_CALL: u8 = 1 << 2;
pub(crate) const OP_FLAG_JIT_MERGE_POINT: u8 = 1 << 3;
/// Set only on ops verified never to call `run_sub_jitcode_walk*` or
/// `mark_residual_preamble_for_cut` (and never to set `residual_call_pc`).
pub(crate) const OP_FLAG_NO_SUSPEND: u8 = 1 << 4;
/// Set only on ops verified never to modify `FBW_EFFECT_COUNTERS`, allowing
/// `walk_inner` to skip the per-step TLS counter read on the following opcode.
pub(crate) const OP_FLAG_NO_EFFECT: u8 = 1 << 5;

/// Pre-split `opname/argcodes` for one opcode byte. `blackhole.py`
/// `setup_insns` builds the dispatch table once; the walker indexes it.
#[derive(Clone, Copy)]
struct DecodeInsn {
    key: &'static str,
    opname: &'static str,
    argcodes: &'static str,
    /// Extra bytes after the opcode when `argcodes` has no variable-length
    /// field (`I`/`R`/`F`/`P`). `None` means `decode_op_at` must walk
    /// `argcodes`. `live/` stores `OFFSET_SIZE` here (`bhimpl_live`).
    fixed_extra: Option<u8>,
    hot_op: HotWalkOp,
    flags: u8,
}

fn classify_walk_op(key: &'static str, opname: &'static str) -> (HotWalkOp, u8) {
    let hot_op = match key {
        "live/" => HotWalkOp::Live,
        "goto_if_not_ptr_iszero/rL" => HotWalkOp::GotoIfNotPtrIszero,
        "goto_if_not_ptr_nonzero/rL" => HotWalkOp::GotoIfNotPtrNonzero,
        "int_return/i" => HotWalkOp::IntReturn,
        "ref_return/r" => HotWalkOp::RefReturn,
        "void_return/" => HotWalkOp::VoidReturn,
        "inline_call_r_r/dR>r" => HotWalkOp::InlineCallRR,
        "inline_call_r_i/dR>i" => HotWalkOp::InlineCallRI,
        "inline_call_r_v/dR" => HotWalkOp::InlineCallRV,
        "inline_call_ir_r/dIR>r" => HotWalkOp::InlineCallIrR,
        "inline_call_ir_i/dIR>i" => HotWalkOp::InlineCallIrI,
        "inline_call_ir_v/dIR" => HotWalkOp::InlineCallIrV,
        "goto_if_not/iL" => HotWalkOp::GotoIfNot,
        "ref_copy/r>r" => HotWalkOp::RefCopy,
        "int_copy/i>i" => HotWalkOp::IntCopy,
        "guard_class/r>i" => HotWalkOp::GuardClassI,
        "guard_class/r>r" => HotWalkOp::GuardClassR,
        "instance_ptr_eq/rr>i" => HotWalkOp::InstancePtrEq,
        "ref_guard_value/r" => HotWalkOp::RefGuardValue,
        "int_guard_value/i" => HotWalkOp::IntGuardValue,
        "goto/L" => HotWalkOp::Goto,
        "getfield_gc_r/rd>r" => HotWalkOp::GetfieldGcR,
        "getfield_gc_i/rd>i" => HotWalkOp::GetfieldGcI,
        "getfield_gc_r_pure/rd>r" => HotWalkOp::GetfieldGcRPure,
        "getfield_gc_i_pure/rd>i" => HotWalkOp::GetfieldGcIPure,
        "setfield_gc_r/rrd" => HotWalkOp::SetfieldGcR,
        "setfield_gc_i/rid" => HotWalkOp::SetfieldGcI,
        "setfield_gc_i/rcd" => HotWalkOp::SetfieldGcIC,
        "catch_exception/L" => HotWalkOp::CatchException,
        "getfield_vable_r/rd>r" => HotWalkOp::GetfieldVableR,
        "getfield_vable_i/rd>i" => HotWalkOp::GetfieldVableI,
        "setfield_vable_i/rid" => HotWalkOp::SetfieldVableI,
        "setfield_vable_r/rrd" => HotWalkOp::SetfieldVableR,
        "residual_call_r_i/iRd>i" => HotWalkOp::ResidualCallRI,
        "residual_call_r_r/iRd>r" => HotWalkOp::ResidualCallRR,
        "residual_call_r_v/iRd" => HotWalkOp::ResidualCallRV,
        "switch/id" => HotWalkOp::Switch,
        "setarrayitem_vable_r/rirdd" => HotWalkOp::SetarrayitemVableR,
        _ => HotWalkOp::Other,
    };
    let mut flags = 0u8;
    if opname == "live" {
        flags |= OP_FLAG_LIVE;
    }
    if opname == "goto" || opname.starts_with("goto_if") || opname == "switch" {
        flags |= OP_FLAG_BRANCH;
    }
    if opname.starts_with("residual_call_") {
        flags |= OP_FLAG_RESIDUAL_CALL;
    }
    if key.starts_with("jit_merge_point") {
        flags |= OP_FLAG_JIT_MERGE_POINT;
    }
    // Strictly conservative pure/control/scalar subset verified not to push
    // sub-walks, cut residual preambles, or set `residual_call_pc`.
    let no_suspend = matches!(
        opname,
        "live"
            | "goto"
            | "goto_if_not"
            | "goto_if_not_ptr_iszero"
            | "goto_if_not_ptr_nonzero"
            | "int_copy"
            | "ref_copy"
            | "float_copy"
            | "int_return"
            | "ref_return"
            | "float_return"
            | "void_return"
            | "catch_exception"
            | "last_exc_value"
            | "last_exception"
            | "guard_class"
            | "int_guard_value"
            | "ref_guard_value"
            | "float_guard_value"
            | "guard_nonnull"
            | "guard_isnull"
            | "guard_true"
            | "guard_false"
            | "int_add"
            | "int_sub"
            | "int_mul"
            | "int_and"
            | "int_or"
            | "int_xor"
            | "int_lshift"
            | "int_rshift"
            | "int_signext"
            | "int_neg"
            | "int_invert"
            | "int_force_ge_zero"
            | "int_eq"
            | "int_ne"
            | "int_lt"
            | "int_le"
            | "int_gt"
            | "int_ge"
            | "uint_rshift"
            | "uint_mul_high"
            | "uint_lt"
            | "uint_le"
            | "uint_gt"
            | "uint_ge"
            | "float_add"
            | "float_sub"
            | "float_truediv"
            | "float_neg"
            | "cast_int_to_float"
            | "ptr_eq"
            | "ptr_ne"
            | "instance_ptr_eq"
            | "instance_ptr_ne"
            | "getfield_gc_i"
            | "getfield_gc_r"
            | "getfield_gc_f"
            | "getfield_gc_i_pure"
            | "getfield_gc_r_pure"
            | "getfield_gc_f_pure"
            | "getfield_vable_i"
            | "getfield_vable_r"
            | "getfield_vable_f"
            | "setfield_vable_i"
            | "setfield_vable_i_imm"
            | "setfield_vable_r"
            | "setfield_vable_f"
            | "setarrayitem_vable_i"
            | "setarrayitem_vable_r"
            | "setarrayitem_vable_f"
            | "setfield_gc_i"
            | "setfield_gc_r"
            | "setfield_gc_f"
            | "switch"
            | "loop_header"
    );
    if no_suspend {
        flags |= OP_FLAG_NO_SUSPEND;
    }
    let no_effect = no_suspend
        && !matches!(
            opname,
            "setfield_gc_i"
                | "setfield_gc_r"
                | "setfield_gc_f"
                | "setfield_vable_i"
                | "setfield_vable_i_imm"
                | "setfield_vable_r"
                | "setfield_vable_f"
                | "setarrayitem_vable_i"
                | "setarrayitem_vable_r"
                | "setarrayitem_vable_f"
                | "loop_header"
                | "catch_exception"
        );
    if no_effect {
        flags |= OP_FLAG_NO_EFFECT;
    }
    (hot_op, flags)
}

pub(crate) struct DecodeSnap {
    by_byte: [Option<DecodeInsn>; 256],
    /// Unique opcode byte for `live/` when unambiguous, enabling `walk_inner`
    /// to skip the `by_byte` lookup and `DecodedOp` materialization on the
    /// 30–35% of walked ops that are `live/`.
    live_opcode_byte: Option<u8>,
}

impl DecodeSnap {
    #[inline]
    pub(crate) fn live_opcode_byte(&self) -> Option<u8> {
        self.live_opcode_byte
    }
}

/// Snapshot of the byte → insn table. Rebuilt when `publish_runtime_insn`
/// grows `Assembler.insns`; the walker loads it with Acquire and never
/// takes the runtime `RwLock`.
static DECODE_SNAP: AtomicPtr<DecodeSnap> = AtomicPtr::new(std::ptr::null_mut());

fn fixed_argcodes_extra(argcodes: &str) -> Option<u8> {
    let mut extra = 0u8;
    let mut chars = argcodes.chars();
    while let Some(c) = chars.next() {
        extra = extra.checked_add(match c {
            'i' | 'c' | 'r' | 'f' => 1,
            'L' => majit_jitcode::jitcode::LABEL_OPERAND_SIZE as u8,
            'd' | 'j' => 2,
            'I' | 'R' | 'F' | 'P' => return None,
            '>' => {
                let rt = chars.next()?;
                if !matches!(rt, 'i' | 'r' | 'f') {
                    return None;
                }
                1
            }
            _ => return None,
        })?;
    }
    Some(extra)
}

fn decode_insn_from_key(key: &'static str) -> DecodeInsn {
    let (opname, argcodes) = split_key(key);
    let fixed_extra = if opname == "live" {
        Some(majit_jitcode::liveness::OFFSET_SIZE as u8)
    } else {
        fixed_argcodes_extra(argcodes)
    };
    let (hot_op, flags) = classify_walk_op(key, opname);
    DecodeInsn {
        key,
        opname,
        argcodes,
        fixed_extra,
        hot_op,
        flags,
    }
}

fn rebuild_decode_snap() {
    let runtime = RUNTIME_INSNS_BYTE_TO_OPNAME
        .read()
        .expect("runtime insn table poisoned");
    let mut by_byte = [None; 256];
    for (byte, key) in INSNS_BYTE_TO_OPNAME.iter() {
        by_byte[*byte as usize] = Some(decode_insn_from_key(key.as_str()));
    }
    for (byte, insn) in runtime.iter() {
        match insn {
            RuntimeInsn::Unique(key) => {
                by_byte[*byte as usize] = Some(decode_insn_from_key(key));
            }
            RuntimeInsn::Ambiguous => {
                by_byte[*byte as usize] = None;
            }
        }
    }
    let mut live_opcode_byte = None;
    let mut live_ambiguous = false;
    for (byte, insn) in by_byte.iter().enumerate() {
        if let Some(insn) = insn
            && insn.key == "live/"
        {
            if live_opcode_byte.is_none() {
                live_opcode_byte = Some(byte as u8);
            } else {
                live_ambiguous = true;
            }
        }
    }
    if live_ambiguous {
        live_opcode_byte = None;
    }
    let snap = Box::new(DecodeSnap {
        by_byte,
        live_opcode_byte,
    });
    // Walkers may still be reading the previous table; leak it. Rebuilds
    // happen only when `publish_runtime_insn` grows `Assembler.insns`.
    let _old = DECODE_SNAP.swap(Box::into_raw(snap), Ordering::Release);
}

fn insn_for_opcode_byte(byte: u8) -> Option<DecodeInsn> {
    current_decode_snap()?.by_byte[byte as usize]
}

#[inline]
pub(crate) fn current_decode_snap() -> Option<&'static DecodeSnap> {
    let mut ptr = DECODE_SNAP.load(Ordering::Acquire);
    if ptr.is_null() {
        rebuild_decode_snap();
        ptr = DECODE_SNAP.load(Ordering::Acquire);
        if ptr.is_null() {
            return None;
        }
    }
    Some(unsafe { &*ptr })
}

/// RPython `setup_insns(insns)` — full opname → opcode-byte table.
pub fn insns_opname_to_byte() -> &'static indexmap::IndexMap<String, u8> {
    &INSNS_OPNAME_TO_BYTE
}

/// Inverse lookup: `JitCode.code[i]` byte → opname. None for unknown
/// bytes (e.g. operand bytes, not opcode bytes).
pub fn opname_for_byte(byte: u8) -> Option<&'static str> {
    INSNS_BYTE_TO_OPNAME.get(&byte).map(String::as_str)
}

/// Indexed `pipeline.descrs` — RPython `Assembler.descrs`
/// (assembler.py:23). Handed to `BlackholeInterpBuilder.setup_descrs`
/// at builder construction (blackhole.py `self.setup_descrs(asm.descrs)`,
/// :102-103 `def setup_descrs(self, descrs): self.descrs = descrs`).
///
/// Each 'd'/'j' argcode in a `JitCode.code` byte stream is a 2-byte
/// little-endian index into this pool. The resolved `BhDescr` is what
/// every `bhimpl_*` handler reads for field offsets, call descriptors,
/// sub-JitCodes, and switch dicts.
struct DescrIndex {
    offsets: Box<[u32]>,
    /// `0` for descriptors owned by `GcCache`, `1` for Call/JitCode, and
    /// `2` for opcode-only descriptors such as `SwitchDictDescr`.
    /// Mirrors the groups consumed by `rehydrate_build_descr_raw_sets`.
    kinds: Box<[u8]>,
    /// Dense reference into `descr_layouts.bin`, or `u32::MAX` for a
    /// descriptor without a parent.  This is the frozen-image spelling of
    /// PyPy's `FieldDescr.parent_descr` reference to the one SizeDescr owned
    /// by `GcCache`; it is not a runtime semantic side table.
    parent_layouts: Box<[u32]>,
    /// `BhDescr::Size.type_id` for a parentless size slot, else 0.
    /// `descr.py` `get_size_descr` returns the cached row, so a size whose
    /// STRUCT the parent-layout walk already numbered is not parsed again.
    size_type_ids: Box<[u64]>,
}

fn load_descr_index() -> DescrIndex {
    const INDEX_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/descrs_index.bin"));
    const BODY_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/descrs.bin"));
    let (offsets, kinds, parent_layouts, size_type_ids): (Vec<u32>, Vec<u8>, Vec<u32>, Vec<u64>) =
        bincode::deserialize(INDEX_BYTES).unwrap_or_else(|e| {
            panic!(
                "pyre-jit-trace: failed to deserialize descrs_index.bin \
             ({} bytes): {e}",
                INDEX_BYTES.len(),
            )
        });
    assert!(!offsets.is_empty());
    assert_eq!(offsets.first().copied(), Some(0));
    assert_eq!(offsets.last().copied(), Some(BODY_BYTES.len() as u32));
    assert!(offsets.windows(2).all(|pair| pair[0] <= pair[1]));
    assert_eq!(kinds.len() + 1, offsets.len());
    assert_eq!(parent_layouts.len(), kinds.len());
    assert_eq!(size_type_ids.len(), kinds.len());
    assert!(kinds.iter().all(|kind| matches!(kind, 0 | 1 | 2)));
    DescrIndex {
        offsets: offsets.into_boxed_slice(),
        kinds: kinds.into_boxed_slice(),
        parent_layouts: parent_layouts.into_boxed_slice(),
        size_type_ids: size_type_ids.into_boxed_slice(),
    }
}

fn descrs_index() -> &'static DescrIndex {
    static INDEX: OnceLock<DescrIndex> = OnceLock::new();
    INDEX.get_or_init(load_descr_index)
}

fn descr_count() -> usize {
    descrs_index().kinds.len()
}

const DESCR_LAYOUTS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/descr_layouts.bin"));

fn descr_layout_offsets() -> &'static [u32] {
    static OFFSETS: OnceLock<Box<[u32]>> = OnceLock::new();
    OFFSETS.get_or_init(|| {
        const INDEX_BYTES: &[u8] =
            include_bytes!(concat!(env!("OUT_DIR"), "/descr_layouts_index.bin"));
        let offsets: Vec<u32> = bincode::deserialize(INDEX_BYTES).unwrap_or_else(|e| {
            panic!(
                "pyre-jit-trace: failed to deserialize descr_layouts_index.bin \
                 ({} bytes): {e}",
                INDEX_BYTES.len(),
            )
        });
        assert!(!offsets.is_empty());
        assert_eq!(offsets.first().copied(), Some(0));
        assert_eq!(offsets.last().copied(), Some(DESCR_LAYOUTS.len() as u32));
        assert!(offsets.windows(2).all(|pair| pair[0] <= pair[1]));
        offsets.into_boxed_slice()
    })
}

fn descr_layout_at(index: usize) -> std::sync::Arc<majit_jitcode::jitcode::BhSizeSpec> {
    let offsets = descr_layout_offsets();
    let start = offsets[index] as usize;
    let end = offsets[index + 1] as usize;
    // PyPy retains the canonical `SizeDescr` in `GcCache._cache_size`, not
    // the codewriter-to-runtime transport object that described it. Keep a
    // layout only when the lazy opcode `BhDescr::Field` itself keeps the Arc;
    // the eager GcCache replay drops this wire value after publication.
    //
    // Deliberately NOT interned behind a per-index `OnceLock`: two fields
    // naming one layout index do each decode their own copy, but those copies
    // are transport and die with the field that holds them.  A cache would
    // instead pin every layout it ever decoded for the life of the process,
    // trading a bounded transient for permanent retention — the opposite of
    // what the canonical-owner rule above is for, and against the startup-RSS
    // work that motivated it.  Share the canonical object through
    // `_cache_size`, not through this decoder.
    let (spec, consumed) =
        majit_jitcode::jitcode::BhSizeSpec::unpack_from(&DESCR_LAYOUTS[start..end]);
    assert_eq!(
        consumed,
        end - start,
        "descr_layouts.bin entry {index} did not fill {start}..{end}"
    );
    std::sync::Arc::new(spec)
}

/// Parent layouts translation already stored, in table order.
///
/// `warmspot.py` `WarmRunnerDesc.finish` calls `pyjitpl.py`
/// `finish_setup_descrs` on the rows it built. Walking this table publishes
/// those rows. [`descr_layout_at`] stays for a later Field slot that still
/// needs one parent; kind-0 startup does not call it.
#[cfg(test)]
fn for_each_packed_parent_layout(mut visit: impl FnMut(majit_jitcode::jitcode::BhSizeSpec)) {
    let mut rest = DESCR_LAYOUTS;
    while !rest.is_empty() {
        let (spec, consumed) = majit_jitcode::jitcode::BhSizeSpec::unpack_from(rest);
        rest = &rest[consumed..];
        visit(spec);
    }
}

/// The shipped STRUCT record `descr.py get_size_descr` would read
/// `heaptracker.all_fielddescrs` from, by cache key.
pub(crate) fn packed_parent_layout_for(type_id: u64) -> Option<majit_jitcode::jitcode::BhSizeSpec> {
    if type_id == 0 {
        return None;
    }
    static INDEX: OnceLock<Box<[(u64, u32)]>> = OnceLock::new();
    let index = INDEX.get_or_init(|| {
        let mut rows: Vec<(u64, u32)> = Vec::new();
        let mut offset = 0u32;
        let mut rest = DESCR_LAYOUTS;
        while !rest.is_empty() {
            let (id, _) = majit_jitcode::jitcode::BhSizeSpec::peek_header(rest);
            let len = majit_jitcode::jitcode::BhSizeSpec::skip_record(rest) as u32;
            if id != 0 {
                rows.push((id, offset));
            }
            offset += len;
            rest = &rest[len as usize..];
        }
        rows.sort_unstable();
        rows.dedup_by(|later, earlier| later.0 == earlier.0);
        rows.into_boxed_slice()
    });
    let pos = index.binary_search_by_key(&type_id, |row| row.0).ok()?;
    let byte_offset = index[pos].1 as usize;
    Some(majit_jitcode::jitcode::BhSizeSpec::unpack_from(&DESCR_LAYOUTS[byte_offset..]).0)
}

/// Publish each packed parent once.
///
/// `descr.py` `get_field_descr` already filled a declared STRUCT. When that
/// size lists the same fields, skip the name bytes (`pyjitpl.py`
/// `finish_setup_descrs` numbers stored rows; it does not rebuild them).
fn publish_packed_parent_layouts() {
    // `descr.py` `get_size_descr` sees groups translation already built.
    crate::descr::force_all_declared_groups();
    if std::env::var_os("PYRE_DECLARED_GROUP_CENSUS").is_some() {
        crate::descr::declared_group_census(DESCR_LAYOUTS);
    }
    // Rows `get_size_descr` already returned. Later records of the same
    // layout compare this table instead of locking `GcCache` again.
    let mut known = crate::descr::kind0_vtable_field_counts();
    // STRUCTs `GcCache` already holds, taken once instead of per record.
    // A publish below inserts the id so a later record of that STRUCT
    // takes `publish_kind0_parent_layout`, matching the cache after the mint.
    let mut present = crate::descr::kind0_present_struct_ids();
    let mut rest: &'static [u8] = DESCR_LAYOUTS;
    while !rest.is_empty() {
        let (type_id, nfields) = majit_jitcode::jitcode::BhSizeSpec::peek_header(rest);
        // `kind0_vtable_field_counts` is the one `get_size_descr` pass.
        // `finish_setup_descrs` does not lock again to rediscover a vtable
        // row. A packed record whose cached size has no vtable is not a hit:
        // `kind0_layout_already_published` returns false for `vtable == 0`.
        let known_hit = known
            .binary_search_by_key(&type_id, |row| row.0)
            .is_ok_and(|index| known[index].1 == nfields);
        if type_id == 0 || known_hit {
            let consumed = majit_jitcode::jitcode::BhSizeSpec::skip_record(rest);
            rest = &rest[consumed..];
            continue;
        }
        let gained_vtable = if present.binary_search(&type_id).is_err() {
            let (layout, consumed) = majit_jitcode::jitcode::BhSizeSpec::read_static(rest);
            rest = &rest[consumed..];
            let gained_vtable = layout.vtable != 0;
            crate::descr::publish_borrowed_parent_layout(layout);
            gained_vtable
        } else {
            let (spec, consumed) = majit_jitcode::jitcode::BhSizeSpec::unpack_from(rest);
            rest = &rest[consumed..];
            let gained_vtable = spec.vtable != 0;
            crate::descr::publish_kind0_parent_layout(spec);
            gained_vtable
        };
        if let Err(index) = present.binary_search(&type_id) {
            present.insert(index, type_id);
        }
        // A vtable-less publish cannot enter the skip table. Locking
        // `get_size_descr` to confirm that is the per-row cost this pass
        // already refused.
        if gained_vtable && crate::descr::kind0_layout_already_published(type_id, nfields) {
            match known.binary_search_by_key(&type_id, |row| row.0) {
                Ok(index) => known[index].1 = nfields,
                Err(index) => known.insert(index, (type_id, nfields)),
            }
        }
    }
}

fn load_descr_uncached(index: usize) -> BhDescr {
    let mut bh = load_descr_with_parent(index, descr_layout_at);
    if let BhDescr::Call { calldescr } = &mut bh {
        crate::runtime_fnaddr_patch::rewrite_fn_ptr_stub(calldescr);
    }
    bh
}

/// Read the serialized descriptor without resolving runtime addresses or
/// parent layouts. `pyjitpl.py MetaInterpStaticData.bytecode_for_address`
/// builds a function-address dictionary; scanning method
/// offsets for that dictionary must not materialize unrelated allocation
/// descriptors, including host-only types absent from a wasm guest.
fn load_wire_descr(index: usize) -> BhDescr {
    descr_from_indexed_bytes(wire_descr_bytes(index), descrs_index().size_type_ids[index])
}

/// The `descrs.bin` record of one descriptor.
fn wire_descr_bytes(index: usize) -> &'static [u8] {
    static BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/descrs.bin"));
    let offsets = &descrs_index().offsets;
    &BYTES[offsets[index] as usize..offsets[index + 1] as usize]
}

/// Decode one `descrs.bin` slot.
///
/// A parentless `BhDescr::Size` whose `type_id` is nonzero is the STRUCT row
/// `descr.py` `get_size_descr` returns. `finish_setup_descrs` already numbered
/// that row, so the bytes are a `BhSizeSpec` record (`pack_into`), not a
/// bincode enum. Every other slot stays a bincode `BhDescr`.
fn descr_from_indexed_bytes(bytes: &[u8], size_type_id: u64) -> BhDescr {
    if size_type_id != 0 {
        let (spec, consumed) = majit_jitcode::jitcode::BhSizeSpec::unpack_from(bytes);
        assert_eq!(
            consumed,
            bytes.len(),
            "packed size record did not fill its descrs.bin slot"
        );
        assert_eq!(spec.type_id, size_type_id);
        let owner = if spec.headerless && spec.owner.is_empty() {
            majit_jitcode::jitcode::HEADERLESS_SIZE_OWNER_MARKER.to_string()
        } else {
            spec.owner
        };
        return BhDescr::Size {
            size: spec.size,
            type_id: spec.type_id,
            vtable: spec.vtable,
            owner,
            all_fielddescrs: spec.all_fielddescrs,
            is_gc_managed: spec.is_gc_managed,
        };
    }
    bincode::deserialize(bytes).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize descrs.bin entry ({} bytes): {e}",
            bytes.len(),
        )
    })
}

/// Decode descriptor slot `index`, taking a Field's parent layout from
/// `parent_layout_at` instead of decoding it anew.
fn load_descr_with_parent(
    index: usize,
    parent_layout_at: impl FnOnce(usize) -> std::sync::Arc<majit_jitcode::jitcode::BhSizeSpec>,
) -> BhDescr {
    let mut descr = load_wire_descr(index);
    let parent_layout = descrs_index().parent_layouts[index];
    if parent_layout != u32::MAX {
        let BhDescr::Field { parent, .. } = &mut descr else {
            panic!("descriptor slot {index} carries a parent layout but is not a Field");
        };
        assert!(
            parent.is_none(),
            "wire Field unexpectedly embeds its parent layout"
        );
        *parent = Some(parent_layout_at(parent_layout as usize));
    }
    // A `new_with_vtable` size descr carries a type-static sentinel in
    // `vtable` and the static's name in `owner`. Every consumer of the
    // loaded descr — tracing `BC_NEW_WITH_VTABLE`, `bh_new_with_vtable` —
    // reads `get_vtable()`, so the runtime address has to be in place
    // before the cell is published.
    crate::runtime_fnaddr_patch::rebind_type_static_size_vtable(&mut descr);
    descr
}

fn descr_cells() -> &'static [OnceLock<&'static BhDescr>] {
    static CELLS: OnceLock<&'static [OnceLock<&'static BhDescr>]> = OnceLock::new();
    CELLS.get_or_init(|| {
        let cells: Vec<OnceLock<&'static BhDescr>> =
            (0..descr_count()).map(|_| OnceLock::new()).collect();
        let cells = Box::leak(cells.into_boxed_slice());
        assert_eq!(
            cells.len() + 1,
            descrs_index().offsets.len(),
            "pyre-jit-trace: descr cell count must match the indexed entry count",
        );
        cells
    })
}

pub fn get_descr_by_index(index: usize) -> Option<&'static BhDescr> {
    let cell = descr_cells().get(index)?;
    Some(*cell.get_or_init(|| Box::leak(Box::new(load_descr_uncached(index)))))
}

struct LazyDescrTable;

impl DescrTable for LazyDescrTable {
    fn get(&'static self, index: usize) -> Option<&'static BhDescr> {
        get_descr_by_index(index)
    }

    fn len(&self) -> usize {
        descr_count()
    }
}

static LAZY_DESCR_TABLE: LazyDescrTable = LazyDescrTable;

pub fn descr_table() -> &'static dyn DescrTable {
    &LAZY_DESCR_TABLE
}

/// RPython: `metainterp_sd.opcode_descrs` (`pyjitpl.py setup_descrs`) — the
/// bytecode constant pool, not `metainterp_sd.all_descrs`.
///
/// `all_descrs` upstream is `cpu.setup_descrs()` (`pyjitpl.py`), the full
/// gccache walk of `descr.py`; pyre's counterpart of *that* is
/// `MetaInterpStaticData::finish_setup_descrs`, which enumerates the live
/// `descr_registry`. The gap between the two tables is what
/// [`load_ei_descr_mints`] carries.
#[cfg(test)]
pub fn all_descrs() -> &'static [BhDescr] {
    static MATERIALIZED: OnceLock<&'static [BhDescr]> = OnceLock::new();
    MATERIALIZED.get_or_init(|| {
        Box::leak(
            (0..descr_count())
                .map(load_descr_uncached)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
    })
}

/// Canonical translated EffectInfo objects. RPython embeds each object once
/// and lets CallDescrs retain references to it; the indexed wire table carries
/// that identity across pyre's build-script/runtime process boundary.
fn effect_info_offsets() -> &'static [u32] {
    static OFFSETS: OnceLock<Box<[u32]>> = OnceLock::new();
    OFFSETS.get_or_init(|| {
        const INDEX_BYTES: &[u8] =
            include_bytes!(concat!(env!("OUT_DIR"), "/effect_infos_index.bin"));
        const BODY_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/effect_infos.bin"));
        let offsets: Vec<u32> = bincode::deserialize(INDEX_BYTES).unwrap_or_else(|e| {
            panic!(
                "pyre-jit-trace: failed to deserialize effect_infos_index.bin \
                 ({} bytes): {e}",
                INDEX_BYTES.len(),
            )
        });
        assert!(!offsets.is_empty());
        assert_eq!(offsets.first().copied(), Some(0));
        assert_eq!(offsets.last().copied(), Some(BODY_BYTES.len() as u32));
        assert!(offsets.windows(2).all(|pair| pair[0] <= pair[1]));
        offsets.into_boxed_slice()
    })
}

fn effect_info_count() -> usize {
    effect_info_offsets().len() - 1
}

fn load_effect_info(
    index: usize,
) -> (
    u32,
    majit_ir::EffectInfo,
    Option<majit_ir::effectinfo::DescrSetSlots>,
) {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/effect_infos.bin"));
    let offsets = effect_info_offsets();
    let start = offsets[index] as usize;
    let end = offsets[index + 1] as usize;
    bincode::deserialize(&BYTES[start..end]).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize effect_infos.bin entry {index} \
             ({start}..{end} of {} bytes): {e}",
            BYTES.len(),
        )
    })
}

/// Indexed `pipeline.ei_descr_mints` — gccache slots named only by an
/// EffectInfo raw set, paired with the arguments their mint took.
///
/// See `descr::publish_effect_info_descr_mint` for why the opcode table alone
/// leaves these slots empty on this side of the build/runtime split.  Entries
/// are decoded independently so setup never retains all 2,000+ string-heavy
/// mint specs at once.
fn ei_descr_mint_offsets() -> &'static [u32] {
    static OFFSETS: OnceLock<Box<[u32]>> = OnceLock::new();
    OFFSETS.get_or_init(|| {
        const INDEX_BYTES: &[u8] =
            include_bytes!(concat!(env!("OUT_DIR"), "/ei_descr_mints_index.bin"));
        const BODY_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ei_descr_mints.bin"));
        let offsets: Vec<u32> = bincode::deserialize(INDEX_BYTES).unwrap_or_else(|e| {
            panic!(
                "pyre-jit-trace: failed to deserialize ei_descr_mints_index.bin \
                 ({} bytes): {e}",
                INDEX_BYTES.len(),
            )
        });
        assert!(!offsets.is_empty());
        assert_eq!(offsets.first().copied(), Some(0));
        assert_eq!(offsets.last().copied(), Some(BODY_BYTES.len() as u32));
        assert!(offsets.windows(2).all(|pair| pair[0] <= pair[1]));
        offsets.into_boxed_slice()
    })
}

fn ei_descr_mint_count() -> usize {
    ei_descr_mint_offsets().len() - 1
}

fn load_ei_descr_mint(index: usize) -> majit_ir::effectinfo::DescrMintEntry {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ei_descr_mints.bin"));
    let offsets = ei_descr_mint_offsets();
    let start = offsets[index] as usize;
    let end = offsets[index + 1] as usize;
    bincode::deserialize(&BYTES[start..end]).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize ei_descr_mints.bin entry {index} \
             ({start}..{end} of {} bytes): {e}",
            BYTES.len(),
        )
    })
}

fn ei_descr_stamp_offsets() -> &'static [u32] {
    static OFFSETS: OnceLock<Box<[u32]>> = OnceLock::new();
    OFFSETS.get_or_init(|| {
        const INDEX_BYTES: &[u8] =
            include_bytes!(concat!(env!("OUT_DIR"), "/ei_descr_stamps_index.bin"));
        const BODY_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ei_descr_stamps.bin"));
        let offsets: Vec<u32> = bincode::deserialize(INDEX_BYTES).unwrap_or_else(|e| {
            panic!(
                "pyre-jit-trace: failed to deserialize ei_descr_stamps_index.bin \
                 ({} bytes): {e}",
                INDEX_BYTES.len(),
            )
        });
        assert!(!offsets.is_empty());
        assert_eq!(offsets.first().copied(), Some(0));
        assert_eq!(offsets.last().copied(), Some(BODY_BYTES.len() as u32));
        assert!(offsets.windows(2).all(|pair| pair[0] <= pair[1]));
        offsets.into_boxed_slice()
    })
}

fn ei_descr_stamp_count() -> usize {
    ei_descr_stamp_offsets().len() - 1
}

fn load_ei_descr_stamp(index: usize) -> (majit_ir::effectinfo::DescrSetMember, u32) {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ei_descr_stamps.bin"));
    let offsets = ei_descr_stamp_offsets();
    let start = offsets[index] as usize;
    let end = offsets[index + 1] as usize;
    bincode::deserialize(&BYTES[start..end]).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize ei_descr_stamps.bin entry {index} \
             ({start}..{end} of {} bytes): {e}",
            BYTES.len(),
        )
    })
}

/// Opcode-published raw-set members that have no mint-log row. The stamp/mint
/// tables already number `compute_bitstrings` / `GcCache.setup_descrs`; these
/// leftover spellings occupy the slots after that pair and are resolved once
/// gccache is populated.
fn load_ei_descr_lookups() -> Vec<majit_ir::effectinfo::DescrSetMember> {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ei_descr_lookups.bin"));
    if BYTES.is_empty() {
        return Vec::new();
    }
    bincode::deserialize(BYTES).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize ei_descr_lookups.bin \
             ({} bytes): {e}",
            BYTES.len(),
        )
    })
}

fn resolve_frozen_stamp(index: usize) -> Option<majit_ir::DescrRef> {
    let (member, ei_index) = load_ei_descr_stamp(index);
    let mut lookup = crate::descr::descr_from_set_member(&member);
    if matches!(lookup, crate::descr::SetMemberLookup::Ambiguous)
        && let majit_ir::effectinfo::DescrSetMember::Field {
            struct_id,
            field_name,
        } = &member
    {
        publish_kind0_field(*struct_id, field_name);
        lookup = crate::descr::descr_from_set_member(&member);
    }
    crate::descr::record_set_member_lookup(&member, &lookup);
    match lookup {
        crate::descr::SetMemberLookup::Resolved(descr) => {
            descr.set_ei_index(ei_index);
            Some(descr)
        }
        crate::descr::SetMemberLookup::AbsentContainer => {
            panic!("opcode-published EffectInfo member has no runtime container: {member:?}")
        }
        crate::descr::SetMemberLookup::Ambiguous => {
            panic!("opcode-published EffectInfo member is ambiguous at runtime: {member:?}")
        }
    }
}

fn resolve_frozen_mint(index: usize) -> Option<majit_ir::DescrRef> {
    let entry = load_ei_descr_mint(index);
    let lookup = match crate::descr::publish_effect_info_descr_mint(&entry) {
        Some(descr) => crate::descr::SetMemberLookup::Resolved(descr),
        None => crate::descr::SetMemberLookup::AbsentContainer,
    };
    crate::descr::record_set_member_lookup(&entry.member, &lookup);
    match lookup {
        crate::descr::SetMemberLookup::Resolved(descr) => Some(descr),
        _ => None,
    }
}

fn resolve_frozen_lookup(
    member: &majit_ir::effectinfo::DescrSetMember,
) -> Option<majit_ir::DescrRef> {
    let lookup = crate::descr::descr_from_set_member(member);
    crate::descr::record_set_member_lookup(member, &lookup);
    match lookup {
        crate::descr::SetMemberLookup::Resolved(descr) => Some(descr),
        _ => None,
    }
}

/// Analyzer-side release census captured at the end of the build-script
/// translation. The live process adds its own counters before formatting the
/// existing field-position stats line.
static BUILD_FIELD_MINT_CENSUS: LazyLock<majit_ir::descr::FieldMintCensus> = LazyLock::new(|| {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/field_mint_census.bin"));
    bincode::deserialize(BYTES).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize field_mint_census.bin \
                 ({} bytes): {e}",
            BYTES.len(),
        )
    })
});

/// Deserialized `pipeline.all_liveness` — RPython `Assembler.all_liveness`
/// (assembler.py), the target of `pyjitpl.py:2264 self.liveness_info =
/// "".join(asm.all_liveness)`.
///
/// The build-time codewriter dedups every `(live_i, live_r, live_f)` triple
/// into this single byte stream and bakes each `BC_LIVE` op's 2-byte offset
/// into `JitCode.code`.  A runtime consumer re-tracing a build-time jitcode
/// (jd1's `_unpackiterable_unknown_length` merge-point walk) resolves those
/// baked offsets by installing this table into `metainterp_sd.liveness_info`.
static ALL_LIVENESS: LazyLock<Vec<u8>> = LazyLock::new(|| {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/liveness.bin"));
    bincode::deserialize(BYTES).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize liveness.bin \
             ({} bytes): {e}",
            BYTES.len(),
        )
    })
});

/// RPython: `metainterp_sd.liveness_info` — full shared `all_liveness`
/// byte stream (see [`ALL_LIVENESS`]).
pub fn all_liveness() -> &'static [u8] {
    &ALL_LIVENESS
}

/// `export_callinfo_rows` snapshot: every
/// `CallInfoCollection.add` the codewriter recorded.
/// `pyjitpl.py MetaInterpStaticData.finish_setup` assigns
/// `codewriter.callcontrol.callinfocollection`; this is that table
/// frozen across the build/runtime split.
static ALL_CALLINFO_ROWS: LazyLock<Vec<majit_ir::effectinfo::CallInfoRow>> = LazyLock::new(|| {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/callinfo_rows.bin"));
    bincode::deserialize(BYTES).unwrap_or_else(|e| {
        panic!(
            "pyre-jit-trace: failed to deserialize callinfo_rows.bin \
                 ({} bytes): {e}",
            BYTES.len(),
        )
    })
});

/// Frozen `pipeline.callinfo_rows`.
pub fn callinfo_rows() -> &'static [majit_ir::effectinfo::CallInfoRow] {
    &ALL_CALLINFO_ROWS
}

fn rebound_codewriter_callinfo_row(
    row: &majit_ir::effectinfo::CallInfoRow,
) -> (majit_ir::OopSpecIndex, majit_ir::DescrRef, u64, String) {
    let descr = descr_ref_at(row.descr_index as usize).unwrap_or_else(|| {
        panic!(
            "callinfo_rows descr_index {} missing from descrs.bin",
            row.descr_index
        )
    });
    let func = crate::runtime_fnaddr_patch::rebind_callinfo_func(row.func) as u64;
    let name = crate::runtime_fnaddr_patch::path_for_build_fnaddr(row.func).unwrap_or_default();
    (row.oopspecindex, descr, func, name)
}

/// `pyjitpl.py` `MetaInterpStaticData.finish_setup` assignment of
/// `codewriter.callcontrol.callinfocollection`, rebuilt from frozen
/// rows. `CallInfoCollection.add` overwrites, so a codewriter row
/// replaces a walker seed for the same oopspec. Walker-only keys stay.
pub fn add_codewriter_callinfo_rows(meta: &majit_metainterp::MetaInterpShared) {
    for row in callinfo_rows() {
        let (oopspec, descr, func, name) = rebound_codewriter_callinfo_row(row);
        meta.add_oopspec_callinfo(oopspec, descr, func, &name);
    }
}

fn call_descr_arg_types(arg_classes: &str) -> Vec<majit_ir::Type> {
    arg_classes
        .chars()
        .filter_map(|c| match c {
            'i' | 'S' => Some(majit_ir::Type::Int),
            'r' => Some(majit_ir::Type::Ref),
            'f' | 'L' => Some(majit_ir::Type::Float),
            _ => None,
        })
        .collect()
}

fn call_descr_result_type(result_type: char) -> majit_ir::Type {
    match result_type {
        'i' | 'S' => majit_ir::Type::Int,
        'r' => majit_ir::Type::Ref,
        'f' | 'L' => majit_ir::Type::Float,
        _ => majit_ir::Type::Void,
    }
}

fn rehydrated_call_descr_ref(bh: majit_jitcode::jitcode::BhCallDescr) -> majit_ir::DescrRef {
    let arg_types = call_descr_arg_types(&bh.arg_classes);
    let result_type = call_descr_result_type(bh.result_type);
    // This BhCallDescr was decoded solely for setup.  Move its EffectInfo
    // into the canonical runtime CallDescr instead of cloning the complete
    // six-set serialization payload and then dropping the source copy.
    majit_metainterp::make_call_descr_sized_with_translated_effect(
        &bh.arg_classes,
        &arg_types,
        result_type,
        // `descr.py get_result_type()` keeps the raw char, so a
        // rehydrated descr reports `'S'`/`'L'` rather than the class its
        // normalised `result_type` derives.
        bh.result_type,
        bh.result_signed,
        bh.result_size,
        bh.result_erased,
        bh.translated_effect_info_id
            .expect("translated BhCallDescr is missing its EffectInfo identity"),
    )
}

/// Publish the GcCache-owned (non-call) opcode descrs and stamp synthetic
/// struct collector tids before a trace walk.
///
/// `GcLLDescr_framework.init_size_descr` asks `TypeLayoutBuilder.get_type_id`
/// for those ids during translation, against Size objects already in
/// `GcCache`. pyre cannot embed the collector ids in the executable.
/// `publish_kind0_descrs_before_trace` calls this before
/// `force_start_tracing` / `bound_reached`. Publishing from inside the
/// walk is too late: Windows `frame_chain` then allocates about 2.2 TiB
/// (exit 3221226505). A process that never traces never calls this.
/// Field minting publishes the parent Size `init_size_descr` reads.
/// `set_type_registry_close_hook` runs [`materialize_gccache_owned_descrs_before_freeze`]
/// before `freeze_types`, so the registry is still open when leftover tids
/// are drained. CallDescr restoration stays on the first slot lookup.
pub fn materialize_gccache_owned_descrs() {
    static DECODE: Once = Once::new();
    static STAMP: Once = Once::new();
    // The close hook and a trace that starts without `init_jit_hooks` can
    // already be inside recursive `CALL_ASSEMBLER`. That stack must not
    // run the bincode.
    // `heaptracker.setup_cache_gcstruct2vtable` before `get_size_descr`.
    // Kind-0 decode mints analyzer field descrs with `vtable=0`; the
    // table has to be populated first so those SizeDescrs are born
    // `is_object()`.
    crate::descr::publish_pyre_class_vtables();
    DECODE.call_once(|| {
        decode_kind0_descrs_off_caller_stack();
    });
    // Kind-0 decode is data only: the helper has no GIL, so
    // `register_struct_tid_now` / `register_array_tid_now` leave those
    // descrs unstamped. Upstream stamps at mint (`gc.py`
    // `GcLLDescr_framework.init_size_descr` / `init_array_descr` from
    // `descr.py` `get_size_descr` / `get_array_descr`) because
    // `gc_ll_descr` already exists; pyre defers that stamp until a
    // calling thread that holds the GIL drains unresolved entries.
    // Decode must stay in its own Once: a first call before the
    // collector exists must not skip stamping forever.
    if majit_gc::gc_sync::is_initialized() {
        STAMP.call_once(|| {
            crate::descr::force_declared_object_groups();
            drain_unresolved_gccache_tids();
            crate::descr::refresh_pyre_class_vtable_tids();
        });
    }
}

/// Mint every build-time descr that names a collector type, then drain the
/// unresolved tids.
///
/// `ensure_type_registry_closed` (`gctypelayout.py` `encode_type_shapes_now`)
/// runs this before `freeze_types`. EffectInfo members are minted here too:
/// upstream's `effectinfo.py` `effectinfo_from_writeanalyze` asks
/// `cpu.fielddescrof` / `cpu.arraydescrof` during translation, before
/// `framework.py` `finish_tables` closes the table. A trace runs the
/// rehydrate before it closes the registry, so this call is a `Once` hit
/// there; it does the work when something else closes the registry first.
/// The drain walks unresolved entries again so a mint that skipped
/// `init_size_descr` (no GIL, inside `gc_op`, or no collector) is stamped
/// before freeze.
pub fn materialize_gccache_owned_descrs_before_freeze() {
    rehydrate_build_descr_raw_sets();
    drain_unresolved_gccache_tids();
    crate::descr::refresh_pyre_class_vtable_tids();
}

/// Kind-0 bincode runs on a fresh 8 MiB stack.
///
/// `frame_chain` closes the type registry from inside a recursive
/// `CALL_ASSEMBLER` chain. Decoding the table on that stack makes Windows
/// exit `3221226505` (`STATUS_STACK_BUFFER_OVERRUN`). A spawned thread's
/// stack is empty, which is the same room a Linux main thread has at boot.
/// `clone` is refused after seccomp; that path decodes on the caller.
///
/// Collector tids stay on this thread. `gc_op` is the GIL-backed borrow
/// of `malloc_fast` (`framework.py`); the helper thread does not hold it.
fn decode_kind0_descrs_off_caller_stack() {
    let spawned = std::thread::Builder::new()
        .name("gccache-kind0".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(decode_kind0_descrs);
    match spawned {
        Ok(handle) => handle.join().expect("kind-0 descr decode"),
        Err(_) => decode_kind0_descrs(),
    }
}

fn decode_kind0_descrs() {
    let index = descrs_index();
    // `descr.py` `GcCache.setup_descrs` numbers rows already stored by
    // `get_field_descr`. `pyjitpl.py` `finish_setup_descrs` does that at
    // translation (`warmspot.py` `WarmRunnerDesc.finish`). The packed parent
    // table is those rows: publish each once, without `descr_layout_at`.
    // Size, Array, and InteriorField slots have no parent layout and still
    // decode.
    publish_packed_parent_layouts();
    // `descr.py` `get_size_descr` / `pyjitpl.py` `finish_setup_descrs`.
    // One snapshot, then a parentless size whose row is already numbered
    // is not locked or decoded again.
    let mut published = crate::descr::kind0_published_size_ids();
    for (i, kind) in index.kinds.iter().copied().enumerate() {
        if kind != 0 || index.parent_layouts[i] != u32::MAX {
            continue;
        }
        let type_id = index.size_type_ids[i];
        if type_id != 0 && published.binary_search(&type_id).is_ok() {
            continue;
        }
        let bh = load_descr_with_parent(i, descr_layout_at);
        debug_assert!(!matches!(
            bh,
            BhDescr::Call { .. } | BhDescr::JitCode { .. }
        ));
        crate::descr::make_descr_from_bh(&bh);
        if type_id != 0 && crate::descr::kind0_size_already_published(type_id) {
            if let Err(pos) = published.binary_search(&type_id) {
                published.insert(pos, type_id);
            }
        }
    }
}

/// `gc.py GcLLDescr_framework.init_size_descr` / `init_array_descr` at mint.
///
/// Upstream's `gc_ll_descr` exists before any descr is minted. The product
/// installs these callbacks when the collector is stored
/// (`init_gc_subsystem` / `store_singleton`); later `get_size_descr` /
/// `get_array_descr` stamp without a census. Idempotent.
pub fn install_collector_tid_register() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        majit_ir::descr::gc_cache()
            .lock()
            .set_collector_tid_register(
                Some(register_struct_tid_now),
                Some(register_array_tid_now),
            );
    });
}

fn register_struct_tid_now(size: usize, offsets: Vec<usize>) -> u32 {
    if !majit_gc::gc_sync::is_initialized()
        || majit_gc::gc_sync::in_gc_op()
        || !majit_gc::gc_sync::this_thread_is_running_mutator()
    {
        return 0;
    }
    majit_gc::gc_sync::gc_op(|gc| {
        if let Some(tid) = gc.types.find_fixed_type(size, &offsets) {
            return tid;
        }
        if gc.types.is_frozen() {
            return 0;
        }
        gc.register_type(majit_gc::trace::TypeInfo::with_gc_ptrs(size, offsets))
    })
}

fn register_array_tid_now(
    base_size: usize,
    item_size: usize,
    len_offset: usize,
    item_gc_offsets: Vec<usize>,
    is_ptr: bool,
) -> u32 {
    if !majit_gc::gc_sync::is_initialized()
        || majit_gc::gc_sync::in_gc_op()
        || !majit_gc::gc_sync::this_thread_is_running_mutator()
    {
        return majit_ir::descr::UNSET_GC_TYPE_ID;
    }
    majit_gc::gc_sync::gc_op(|gc| {
        register_array_layout(
            gc,
            base_size,
            item_size,
            len_offset,
            item_gc_offsets,
            is_ptr,
        )
    })
}

/// Stamp any Size/Array descr still carrying the unstamped placeholder.
///
/// Kind-0 decode runs this on the GIL thread immediately after the helper
/// returns. `ensure_type_registry_closed` runs it again before
/// `freeze_types` so an EffectInfo / rehydrate mint that skipped mint-time
/// `init_size_descr` is stamped while the registry is still open.
fn drain_unresolved_gccache_tids() {
    if !majit_gc::gc_sync::is_initialized() {
        return;
    }
    // Mint before `register_unresolved_struct_tids` so this STRUCT is in
    // GcCache even when no jitcode names it. The drain then stamps offsets
    // 0 and 8 as GC pointers (`init_size_descr`).
    let _ = pyre_object::lltype::view_as_kwargs_tuple_group();
    install_collector_tid_register();
    majit_gc::gc_sync::gc_op(|gc| {
        use majit_gc::GcAllocator;
        assert!(
            !gc.types_frozen(),
            "drain_unresolved_gccache_tids: synthetic struct tids must be \
             registered while the type registry is still open; \
             set_type_registry_close_hook runs this before freeze_types"
        );
        let mut cache = majit_ir::descr::gc_cache().lock();
        cache.register_unresolved_struct_tids(|size, offsets| {
            gc.register_type(majit_gc::trace::TypeInfo::with_gc_ptrs(size, offsets))
        });
        cache.register_unresolved_array_tids(|base, item, len, offs, is_ptr| {
            register_array_layout(gc, base, item, len, offs, is_ptr)
        });
    });
}

/// `TypeLayoutBuilder.get_type_id(A)` then `encode_type_shape`. Host
/// `register_dict_entries` / int/float item arrays already occupy a
/// `TypeInfo` with the same `ofstovar` / `varitemsize` / `ofstolength` /
/// `varofstoinnergcptrs`. Two distinct `LLType` keys that denote that
/// same lltype therefore reuse the existing tid via
/// `TypeRegistry::find_varsize_type` instead of appending a second one.
fn register_array_layout(
    gc: &mut majit_gc::collector::MiniMarkGC,
    base_size: usize,
    item_size: usize,
    len_offset: usize,
    item_gc_offsets: Vec<usize>,
    is_ptr: bool,
) -> u32 {
    let var_offsets = if !item_gc_offsets.is_empty() {
        item_gc_offsets
    } else if is_ptr {
        vec![0]
    } else {
        Vec::new()
    };
    if let Some(tid) = gc
        .types
        .find_varsize_type(base_size, item_size, len_offset, &var_offsets)
    {
        return tid;
    }
    gc.register_type(majit_gc::trace::TypeInfo::varsize_with_gc_ptr_offsets(
        base_size,
        item_size,
        len_offset,
        var_offsets,
        Vec::new(),
    ))
}

/// Rehydrate build-time EffectInfo raw descr sets before
/// `finish_setup_descrs`. `finish_setup_done` is per-thread, but the
/// rehydrated raw sets live in the process-global `GcCache`, so this guard is
/// process-global.
///
/// # Why this stays eager, and what is actually known about its cost
///
/// It is the obvious candidate for "make the first JIT stop rebuilding the
/// whole descriptor universe", and it decodes a lot: 2,364 non-call slots,
/// 6,884 mint specs, 185 EffectInfos and 2,534 call slots — 11,967 bincode
/// decodes off 2.6 MB of embedded records.  Two things to know before taking
/// that on.
///
/// **This rehydrate is a first-JIT cost, not a startup one.**  It is reachable
/// only through `ensure_finish_setup`, and every caller of that sits on a JIT
/// path — [`crate::state::intern_liveness`],
/// [`crate::state::liveness_info_snapshot`], [`crate::state::op_live`],
/// [`crate::state::blackhole_control_opcodes`],
/// [`crate::state::setup_indirectcalltargets`],
/// [`crate::state::bytecode_for_address`].  An interpreter that never traces
/// never runs it, unless it reads the type id table: the type-registry close
/// hook runs this pass as well.  Kind-0 minting is not in that set:
/// [`materialize_gccache_owned_descrs`] runs from
/// `publish_kind0_descrs_before_trace` before the portal walk. A process that
/// does neither does not decode the table. The call below is the `Once`
/// hitting an already-published table, then the EffectInfo and Call passes.
///
/// **Its size is not currently measured, and two obvious instruments cannot
/// measure it.**  Allocation here is mmap-backed, so `malloc_history` / `heap`
/// attribution does not see the object heap at all; and subtracting two peak
/// RSS readings does not isolate it either, because the JIT changes what the
/// workload itself allocates.  Measured on darwin arm64 against a 63.9 MB
/// never-traced baseline, a 200,000-iteration integer loop grows peak RSS by
/// 5.8 MB with the JIT on and 23.8 MB with `PYRE_JIT=off` — the JIT arm nets
/// activation against the boxing the interpreter avoided.  Sizing this needs
/// an instrument that attributes the arena.
///
/// What settles the question is soundness rather than size, and the dense-index
/// halves of the lazy plan already ship: `descrs_index.bin` /
/// `ei_descr_mints_index.bin` / `effect_infos_index.bin` give per-index
/// locatability, [`descr_cells`] / [`descr_ref_cells`] are the `OnceLock`
/// arrays, and `descr::force_declared_group` is the exact-key, on-demand
/// container-group publish.
///
/// What is left eager here is eager because it must be.
/// `descr::descr_from_set_member` is lookup-only by construction, and
/// `descr::prepare_frozen_effect_info_from_slots` indexes the stamp/mint
/// table those lookups fill. A member unresolvable at that moment degrades
/// the whole EffectInfo to `RandomEffects` — a container published afterwards
/// cannot repair it. Deferring pass 2 or pass 3 therefore buys an unmeasured
/// amount of memory against a silent optimizer downgrade that surfaces only
/// as `descr_set_absent` rising off zero.
/// Type id of the packed parent at `index` in `descr_layouts.bin`.
fn descr_layout_type_id(index: usize) -> u64 {
    let start = descr_layout_offsets()[index] as usize;
    majit_jitcode::jitcode::BhSizeSpec::peek_header(&DESCR_LAYOUTS[start..]).0
}

/// `descr.py` `get_field_descr`: mint the opcode Field into
/// `_cache_field[STRUCT][fieldname]` with `parent_descr = get_size_descr`.
/// Packed parent `all_fielddescrs` already holds `heaptracker.all_fielddescrs`.
fn publish_kind0_field(struct_id: u64, field_name: &str) {
    let index = descrs_index();
    for (slot, &layout_index) in index.parent_layouts.iter().enumerate() {
        if index.kinds[slot] != 0 || layout_index == u32::MAX {
            continue;
        }
        if descr_layout_type_id(layout_index as usize) != struct_id {
            continue;
        }
        let bh = load_descr_with_parent(slot, descr_layout_at);
        let field_key = match &bh {
            majit_jitcode::jitcode::BhDescr::Field { owner, name, .. } => {
                crate::descr::bh_field_cache_key(owner, name)
            }
            _ => continue,
        };
        if field_key != field_name {
            continue;
        }
        let _ = crate::descr::make_descr_from_bh(&bh);
    }
    intern_leftover_packed_field(struct_id, field_name);
}

/// Packed parent `all_fielddescrs` is `heaptracker.all_fielddescrs`. A
/// leftover field named only by EffectInfo still lives there when no
/// opcode Field slot carries it.
fn intern_leftover_packed_field(struct_id: u64, _field_name: &str) {
    let mut rest: &[u8] = DESCR_LAYOUTS;
    while !rest.is_empty() {
        let (type_id, _) = majit_jitcode::jitcode::BhSizeSpec::peek_header(rest);
        if type_id != struct_id {
            let consumed = majit_jitcode::jitcode::BhSizeSpec::skip_record(rest);
            rest = &rest[consumed..];
            continue;
        }
        let (spec, consumed) = majit_jitcode::jitcode::BhSizeSpec::unpack_from(rest);
        rest = &rest[consumed..];
        crate::descr::intern_packed_fields_into_gccache(&spec);
    }
}

pub fn rehydrate_build_descr_raw_sets() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // `descr.py::GcCache.setup_descrs` group order — every non-call slot
        // first. Each `Size` / `Field` entry publishes its parent's FULL
        // `heaptracker.all_fielddescrs(STRUCT)` list into the gccache, and
        // `descr_from_set_member` is lookup-only, so the raw-set members
        // below can only land on slots that already carry their complete
        // layout.  Resolving in the other order would leave every member
        // whose struct has not been published yet unresolvable.
        //
        // `materialize_gccache_owned_descrs` publishes the Size objects
        // `init_size_descr` walks and stamps their collector tids. EffectInfo
        // and Call restoration stay in this pass, off the startup path.
        materialize_gccache_owned_descrs();
        // Members already published by the opcode-descr pass need only the
        // `compute_bitstrings` partition stamp. PyPy mutates that one cached
        // descriptor object in place; replaying the complete mint spec would
        // re-run a cache-miss recipe against a slot that is already full.
        //
        // The stamp-then-mint-then-lookup order is the dense slot space the
        // frozen EffectInfo raw sets index into (`DescrSetKeys::to_slots`).
        // Resolve each distinct member once and keep the `DescrRef`; every
        // EffectInfo membership is then an index lookup.
        let leftover = load_ei_descr_lookups();
        let mut resolved: Vec<Option<majit_ir::DescrRef>> =
            Vec::with_capacity(ei_descr_stamp_count() + ei_descr_mint_count() + leftover.len());
        for i in 0..ei_descr_stamp_count() {
            resolved.push(resolve_frozen_stamp(i));
        }
        // Last, and only into what is still empty: the slots no opcode names,
        // which `descrs.bin` — RPython's `opcode_descrs`, not its `all_descrs`
        // — therefore does not carry.  Without them a raw-set member whose
        // container appears in no bytecode reads as `AbsentContainer` even
        // though the analyzer minted it.
        //
        // After the loop above rather than before it, because both are
        // build-time producers that disagree on `index_in_parent` for a shared
        // field, and going first would mean pre-filling a slot the loop then
        // asks for with its own numbering.  Publishing what the established
        // producers left over keeps their answers untouched.
        // These mint specs are a one-shot wire format, not runtime state.
        // Upstream's descriptors remain in GcCache; the temporary arguments
        // passed to get_*_descr do not.  Drop the decoded strings/specs as
        // soon as their canonical runtime descriptors have been published.
        for i in 0..ei_descr_mint_count() {
            resolved.push(resolve_frozen_mint(i));
        }
        for member in &leftover {
            resolved.push(resolve_frozen_lookup(member));
        }
        // `effectinfo.compute_bitstrings` has already run in the translator.
        // Each EffectInfo carries slot indices into `resolved` rather than
        // structural spellings; retain only its compact bitstrings and
        // single-write descriptor, and publish the object table before any
        // CallDescr asks for an id.
        for i in 0..effect_info_count() {
            let (translated_id, mut effect_info, slots) = load_effect_info(i);
            crate::runtime_fnaddr_patch::rewrite_call_release_gil_target(&mut effect_info);
            crate::descr::prepare_frozen_effect_info_from_slots(&mut effect_info, slots, &resolved);
            majit_ir::effectinfo::intern_translated_effect_info(translated_id, effect_info);
        }
        // Call/JitCode slots stay lazy across the Rust build/runtime-image
        // boundary. PyPy's `descr.py get_call_descr` caches these during
        // translation, and `GcCache.setup_descrs` only enumerates them.
        // [`descr_ref_at`] restores a requested slot through
        // `rehydrated_call_descr_ref` after this pass publishes its frozen
        // EffectInfo identity, preserving the canonical call-cache key.
        report_descr_spelling_gate();
        // EffectInfo mints can create size descriptors after the kind-0
        // decode `Once`. Mint-time `init_size_descr` stamps them when the
        // collector callbacks are installed; drain catches any that were
        // still unstamped (no GIL, inside `gc_op`, or no collector).
        drain_unresolved_gccache_tids();
    });
}

/// Name every member the ledger could not join, under
/// `PYRE_DESCR_SPELLING_GATE=1`.
///
/// The counts themselves ride the `[jit-stats]` line
/// ([`descr_set_jit_stats`]), which is what gates in CI. This is the detail
/// behind them — the counterpart of `effectinfo.py:474-499`, where
/// `compute_bitstrings` logs its per-key descr tallies through
/// `policy.log` while expressing the impossible cases as bare `assert`s.
///
/// The whole serialized raw-set universe is resolved inside the `Once` above
/// and nowhere else, so this runs exactly once with the ledger complete.
fn report_descr_spelling_gate() {
    if std::env::var_os("PYRE_DESCR_SPELLING_GATE").is_none() {
        return;
    }
    let ledger = crate::descr::set_member_ledger();
    for label in &ledger.ambiguous {
        eprintln!("[descr-spelling-gate] ambiguous {label}");
    }
    for label in &ledger.absent {
        eprintln!("[descr-spelling-gate] absent {label}");
    }
}

/// The descr-universe invariants, as `[jit-stats]` key/value tokens.
///
/// All three of `absent`, `ambiguous` and `stale_absent` are answers upstream
/// cannot reach — `effectinfo.py:492-494` builds its sets out of descr objects
/// `cpu.*descrof` just minted, so no member of a raw set can fail to resolve —
/// so `check.py` lists them in `JITSTATS_BADNESS_FIELDS` and fails the run if
/// any rises off zero. That is pyre's form of the bare `assert` upstream states
/// this class of condition with (`descr.py:47`, `effectinfo.py:486`, `:525`),
/// which the build-time/runtime split makes reachable and therefore
/// unassertable.
///
/// `resolved` is the denominator, and rides along so a run that resolves
/// nothing cannot look identical to one that resolves everything.
///
/// `stale_absent` re-asks the `AbsentContainer` question against the universe
/// as it stands now, so it must be read at process exit, after the run has
/// published everything it is going to.
pub fn descr_set_jit_stats() -> String {
    let DescrSetCounts {
        resolved,
        absent,
        ambiguous,
        stale_absent,
    } = descr_set_counts();
    format!(
        "descr_set_resolved={resolved} descr_set_absent={absent} \
         descr_set_ambiguous={ambiguous} descr_set_stale_absent={stale_absent}"
    )
}

/// The field-position census, as `[jit-stats]` key/value tokens.
///
/// This sits next to `descr_set_*` because it answers the question those
/// counters only appear to answer. `descr_set_absent` asks whether a raw-set
/// member resolved to SOME descr; it reads 0 while a field is bound under a
/// parent that numbers its `all_fielddescrs` by a different convention, because
/// resolving and resolving CORRECTLY are different questions. Upstream cannot
/// tell them apart either — but it does not have to, since `heaptracker.py
/// get_fielddescr_index_in` and `:96-112 all_fielddescrs` are one walker sharing
/// one skip set, so `all_fielddescrs(S)[i].get_index() == i` holds by
/// construction and there is nothing to count.
///
/// `attached_misplaced` and `spec_misplaced` are the two to watch. Both count a
/// producer-supplied `index_in_parent` that disagrees with where the field
/// actually sits, read before anything downstream can normalise it, and between
/// them they cover the two shapes a producer can emit: `spec_misplaced` a
/// parent's own positional list, `attached_misplaced` a standalone field descr
/// pointing into one. The second is not implied by the first — a producer builds
/// a list by enumerating what it just sorted, so the list is self-consistent by
/// construction while a descr minted against an earlier state of it is not.
///
/// `rederived` looks like it asks that question and does not. `derive_index_in_parent`
/// is the judge and the repairman: it replaces the caller's number with the
/// parent's in the same expression, so a nonzero reading is a log of repairs
/// already applied, never a defect still present. Worse, it counts only the
/// mints it reached — `parent_absent` is the ones where it never asked, and that
/// is the *majority* of them, because
/// `make_simple_descr_group_keyed_with_headerless` mints every field before
/// `register_keyed_size` publishes the parent those fields will be indexed
/// against. `field_pos_rederived=0` therefore states nothing about the
/// producers; it has to be read as a fraction of `parent_absent`, and a
/// producer defect can sit at zero forever. `spec_misplaced` is the same defect
/// measured where no reader has had the chance to repair it.
///
/// The defect being measured: `all_fielddescrs()[index_in_parent]` is a
/// load-bearing lookup (`optimizeopt/info.rs force_box`), so an index naming a
/// different slot than the field occupies either runs off the end or emits the
/// store against a DIFFERENT field.
///
/// `positional_misplaced` is the output-side companion — the same predicate on
/// the published list, after `get_field_descr` has reconciled it. The gap
/// between the two is exactly how much the reader is absorbing.
///
/// `size_shell_*` is the producer-side companion. `parent_empty` counts mint
/// attempts that found a fieldless parent, so one shell hit by many fields reads
/// as many; `size_shell_shadowing` counts the shells themselves, and only those
/// for which this same cache already holds fields under the key. That is the
/// state `descr.py` cannot reach: `get_size_descr` returns on cache hit, so a
/// shell published first outranks the real layout for the rest of the run.
pub fn field_position_jit_stats() -> String {
    // Through `field_position_counts` rather than the censuses directly, so
    // this line and the wasm exports cannot describe different populations.
    let FieldPositionCounts {
        parent_absent,
        parent_empty,
        rederived,
        unresolved,
        spec_checked,
        spec_misplaced,
        attached_checked,
        attached_misplaced,
    } = field_position_counts();
    let mint = *BUILD_FIELD_MINT_CENSUS + majit_ir::descr::field_mint_census_snapshot();
    let mint_fields = mint
        .fields()
        .into_iter()
        .map(|(name, value)| {
            let report_name = if let Some(suffix) = name.strip_prefix("cache_hit_") {
                format!("field_cache_hit_{suffix}")
            } else if let Some(suffix) = name.strip_prefix("offset_") {
                format!("field_offset_{suffix}")
            } else if let Some(suffix) = name.strip_prefix("struct_size_") {
                format!("compute_struct_size_{suffix}")
            } else if let Some(suffix) = name.strip_prefix("ei_") {
                format!("ei_descr_mint_{suffix}")
            } else if name == "owner_id_registry_miss" {
                "field_owner_id_registry_miss".to_owned()
            } else {
                name.to_owned()
            };
            format!("{report_name}={value}")
        })
        .collect::<Vec<_>>()
        .join(" ");
    let (
        [published, fieldless, shadowing, aliased, aliased_multi],
        [slots, misplaced],
        [key_compared, key_conflicting],
        sample,
    ) = {
        let gc = majit_ir::descr::gc_cache();
        let guard = gc.lock();
        let sample = if std::env::var_os("MAJIT_SIZE_SHELL_OWNERS").is_some() {
            let lines = guard.size_shell_owner_sample(24);
            format!("\n[jit-stats] {}", lines.join("\n[jit-stats] "))
        } else {
            String::new()
        };
        (
            guard.size_shell_census(),
            guard.positional_invariant_census(),
            guard.identity_collision_census(),
            sample,
        )
    };
    format!(
        "field_pos_parent_absent={parent_absent} field_pos_parent_empty={parent_empty} \
         field_pos_rederived={rederived} field_pos_unresolved={unresolved} \
         field_pos_spec_checked={spec_checked} field_pos_spec_misplaced={spec_misplaced} \
         field_pos_attached_checked={attached_checked} \
         field_pos_attached_misplaced={attached_misplaced} {mint_fields} \
         size_shell_published={published} size_shell_fieldless={fieldless} \
         size_shell_shadowing={shadowing} size_shell_aliased={aliased} \
         size_shell_aliased_multi={aliased_multi} \
         positional_slots={slots} positional_misplaced={misplaced} \
         key_compared={key_compared} key_conflicting={key_conflicting}{sample}",
    )
}

/// The same four numbers [`descr_set_jit_stats`] formats, as numbers.
///
/// Backends that cannot print a line reach the counters through here rather than
/// re-deriving them, so the gated values cannot drift from the printed ones. The
/// wasm guest has no stderr and exports these individually
/// (`pyre_jit_descr_set_*` in `pyre-wasm`), which the runner prints on its
/// behalf.
pub fn descr_set_counts() -> DescrSetCounts {
    let ledger = crate::descr::set_member_ledger();
    DescrSetCounts {
        resolved: ledger.resolved as u64,
        absent: ledger.absent.len() as u64,
        ambiguous: ledger.ambiguous.len() as u64,
        stale_absent: crate::descr::stale_absent_containers().len() as u64,
    }
}

/// The descr-universe invariants as counts. `resolved` is the denominator; the
/// other three are `JITSTATS_BADNESS_FIELDS` members and healthy only at zero.
pub struct DescrSetCounts {
    pub resolved: u64,
    pub absent: u64,
    pub ambiguous: u64,
    pub stale_absent: u64,
}

/// Name the `field_pos_unresolved` mints, under `MAJIT_FIELD_POS_UNRESOLVED=1`.
///
/// Same split as `report_descr_spelling_gate`: the count rides the gated
/// `[jit-stats]` line and this is the detail behind it. The count says the slot
/// hazard was reached; only the names say by whom, and that decides whether the
/// fix belongs at one producer or at the resolution layer.
///
/// `all_descrs` is the caller's — `metainterp_sd.all_descrs`, the table
/// `pyrex` already reads for its own diag line, not this module's
/// [`all_descrs`] opcode pool. It rides along as the denominator that says the
/// descr universe was loaded at all: an empty table under a nonzero
/// `all_descrs` is a clean tree, and an empty table under a zero one is a run
/// that never got far enough to have an answer.
///
/// Empty when the knob is unset — a bare zero is never printed for a census
/// that did not run. How many rows it prints is the knob's own value
/// (`MAJIT_FIELD_POS_UNRESOLVED=<n>`, `1` for all of them).
pub fn field_position_unresolved_report(all_descrs: usize) -> Vec<String> {
    if !majit_ir::descr::field_position_unresolved_naming_enabled() {
        return Vec::new();
    }
    majit_ir::descr::GcCache::field_position_unresolved_sample(all_descrs)
}

/// The two producer-side field-position invariants as numbers, for the same
/// reason [`descr_set_counts`] exists: the wasm guest has no stderr, so it
/// exports them individually (`pyre_jit_field_pos_*` in `pyre-wasm`) and the
/// runner prints the line.
///
/// This matters more on wasm than the name suggests. The invariant is stated in
/// terms of BYTE OFFSETS — `index_in_parent` must name the slot the field's
/// offset occupies — and wasm32's word is 4 bytes (`symbolic.py WORD =
/// sizeof(lltype.Signed)`), so every struct is laid out differently there. A
/// producer that ranks correctly on a 64-bit host is not thereby correct on
/// wasm, and without these exports a wasm-only rise reads as absent-and-
/// therefore-zero, i.e. healthy.
pub fn field_position_counts() -> FieldPositionCounts {
    let [parent_absent, parent_empty, rederived, unresolved] =
        majit_ir::descr::GcCache::field_position_census();
    let [spec_checked, spec_misplaced] = majit_ir::descr::GcCache::spec_position_census();
    let [attached_checked, attached_misplaced] =
        majit_ir::descr::GcCache::attached_position_census();
    FieldPositionCounts {
        parent_absent: parent_absent as u64,
        parent_empty: parent_empty as u64,
        rederived: rederived as u64,
        unresolved: unresolved as u64,
        spec_checked: spec_checked as u64,
        spec_misplaced: spec_misplaced as u64,
        attached_checked: attached_checked as u64,
        attached_misplaced: attached_misplaced as u64,
    }
}

/// `*_checked` are the denominators — reported so a run that checked nothing
/// cannot read the same as one that checked everything, but host-dependent and
/// therefore not in `JITSTATS_SNAPSHOT_FIELDS`. The two `*_misplaced` are
/// `JITSTATS_BADNESS_FIELDS` members and healthy only at zero.
///
/// The four census members are the `derive_index_in_parent` dispositions, and
/// they are here rather than in a second struct so that the printed line and
/// the wasm exports cannot describe different populations: `field_position_jit_stats`
/// now formats THIS value instead of re-reading the censuses itself. Two
/// independent readers of the same three counters could only ever agree by
/// convention, and the convention is what rots — the printed line is what a
/// human reads and the exports are what the gate reads, so a drift between them
/// is invisible from either side.
pub struct FieldPositionCounts {
    pub parent_absent: u64,
    pub parent_empty: u64,
    pub rederived: u64,
    pub unresolved: u64,
    pub spec_checked: u64,
    pub spec_misplaced: u64,
    pub attached_checked: u64,
    pub attached_misplaced: u64,
}

/// Name every member whose container has been registered since its raw set was
/// frozen, under `PYRE_DESCR_SPELLING_GATE=1`.
///
/// Each one is a live instance of the gap documented on
/// `SetMemberLookup::AbsentContainer`: an `EffectInfo` frozen while its
/// container was unregistered still claims the callee does not touch it. The
/// count is gated through [`descr_set_jit_stats`]; this is the detail.
pub fn descr_spelling_gate_recheck_now() {
    if std::env::var_os("PYRE_DESCR_SPELLING_GATE").is_none() {
        return;
    }
    for label in &crate::descr::stale_absent_containers() {
        eprintln!("[descr-spelling-gate] stale_absent {label}");
    }
}

/// Lazy pool of `DescrRef`s indexed alongside [`descr_table`] so the
/// trace-side jitcode walker
/// ([`crate::jitcode_dispatch::dispatch_via_miframe`]) can resolve each
/// `d`/`j` argcode operand to a real `Arc<dyn Descr>`. Every entry runs
/// through [`crate::descr::make_descr_from_bh`] — the per-variant
/// adapter that maps each `BhDescr` shape to its RPython-orthodox
/// counterpart on the metainterp side:
///
/// - `Field` → `make_field_descr` / immutable variants with full
///   offset, size, type, signedness, and purity flags.
/// - `Array` → `make_array_descr` with full base size, item size,
///   type id, item type, signedness, and struct-array classification.
/// - `Size` → `make_size_descr_with_type_and_vtable`.
/// - `Call` → `make_call_descr_with_effect` — `arg_classes` /
///   `result_type` are reshaped into typed inputs/output AND
///   `extra_info` is threaded through so RPython
///   `call.py:320 effectinfo_from_writeanalyze` parity is preserved
///   (descr cache key + can_raise / oopspec / read-write descrs all
///   match the codewriter's stamp).
/// - `JitCode` → `make_jitcode_descr` (the existing adapter the
///   walker's `inline_call_*` recursion exercises).
///
/// `Switch` / `VableField` / `VableArray` also get concrete trace-side
/// descriptor adapters so the pool shape stays equivalent to
/// `Assembler.descrs`.
///
/// Identity (`Arc::ptr_eq`) currently matches only for the `JitCode`
/// slot — content-derived adapters
/// for `Field` / `Array` / `Size` / `Call` produce fresh `Arc`s
/// per-resolution, so record sites that need the same
/// `Arc` instance still build their own at the call site
/// until the by-index identity factories land.
fn descr_ref_cells() -> &'static [OnceLock<DescrRef>] {
    static CELLS: OnceLock<&'static [OnceLock<DescrRef>]> = OnceLock::new();
    CELLS.get_or_init(|| {
        Box::leak(
            (0..descr_count())
                .map(|_| OnceLock::new())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
    })
}

/// Resolve one trace-side descriptor without forcing any other pool entry.
///
/// `rehydrate_build_descr_raw_sets` must remain first: its non-call pass
/// publishes every container group into the gccache and freezes EffectInfo
/// ids before a CallDescr can ask for one.  Once that ordering has
/// completed, Size/Field/Array reuse the cached `Arc` and Call/JitCode
/// mint on this first request (`descr.py get_call_descr`).
pub fn descr_ref_borrow(index: usize) -> Option<&'static DescrRef> {
    rehydrate_build_descr_raw_sets();
    let cell = descr_ref_cells().get(index)?;
    Some(cell.get_or_init(|| {
        let bh = load_descr_uncached(index);
        match bh {
            BhDescr::Call { calldescr } => rehydrated_call_descr_ref(calldescr),
            // RPython `Transformer.handle_regular_call` uses the
            // callee's JitCode itself as the inline_call descriptor,
            // not its residual-call signature. Preserve its body index.
            other => crate::descr::make_descr_from_bh(&other),
        }
    }))
}

pub fn descr_ref_at(index: usize) -> Option<DescrRef> {
    descr_ref_borrow(index).cloned()
}

struct LazyDescrRefTable;

impl crate::jitcode_dispatch::DescrRefTable for LazyDescrRefTable {
    fn get(&self, index: usize) -> Option<&DescrRef> {
        descr_ref_borrow(index)
    }

    fn len(&self) -> usize {
        descr_count()
    }
}

static LAZY_DESCR_REF_TABLE: LazyDescrRefTable = LazyDescrRefTable;

pub fn descr_ref_table() -> &'static dyn crate::jitcode_dispatch::DescrRefTable {
    &LAZY_DESCR_REF_TABLE
}

/// S4c prerequisite measurement — how many build-time `BhDescr::Field` slots
/// resolve to the SAME `Arc` the runtime `descr.py get_field_descr`
/// cache holds for their `(STRUCT, fieldname)` key.
///
/// `effectinfo.py compute_bitstrings` partitions descrs by object
/// identity, so an `EffectInfo` raw set rehydrated from `descrs.bin` is only
/// meaningful if each member lands on the descr the trace itself caches.  A
/// slot that mints a fresh `Arc` instead is a silent mis-partition, which is
/// strictly worse than the missing raw set it would replace — hence this runs
/// before the format change, not after.
pub fn field_descr_identity_census_now() {
    rehydrate_build_descr_raw_sets();
    field_descr_identity_census();
}

/// Same-Arc test for two `DescrRef`s.  `Arc::ptr_eq` on `Arc<dyn Descr>`
/// compares the fat pointer (data + vtable); two upcasts of the same
/// allocation through the same concrete type agree on both halves, and an
/// upcast of a *different* concrete type must not compare equal anyway.
fn same_arc(a: &DescrRef, b: &DescrRef) -> bool {
    std::sync::Arc::as_ptr(a) as *const () == std::sync::Arc::as_ptr(b) as *const ()
}

/// Why a build-time `Field` slot fails to land on the canonical
/// `_cache_field[STRUCT][fieldname]` Arc.  `descr.py get_field_descr`
/// admits exactly one outcome — cache hit or cache-miss mint — so every
/// class below except `Converged` marks a place where pyre mints a second
/// FieldDescr for a `(STRUCT, fieldname)` PyPy keeps single.
#[derive(PartialEq, Eq, Hash, Clone, Copy, PartialOrd, Ord)]
enum FieldIdentityClass {
    Converged,
    /// `_cache_size[STRUCT]` empty — the parent was never published, so
    /// `get_field_descr` could not have set `parent_descr` either.
    NoParentSlot,
    /// Parent published, but `_cache_field` has no inner map for it:
    /// `heaptracker.all_fielddescrs` never ran through `get_field_descr`.
    NoFieldMap,
    /// Inner map exists but not under this spelling — pyre's cache key and
    /// its lookup key disagree (PyPy keys on `fieldname`, displays
    /// `'%s.%s' % (STRUCT._name, fieldname)`; pyre conflates the two).
    NameMiss,
    /// Entry exists and is a different Arc: two mint points for one field.
    DoubleMint,
}

impl FieldIdentityClass {
    fn label(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::NoParentSlot => "no _cache_size[STRUCT]",
            Self::NoFieldMap => "no _cache_field[STRUCT]",
            Self::NameMiss => "name not in _cache_field[STRUCT]",
            Self::DoubleMint => "different Arc (double mint)",
        }
    }
}

fn field_descr_identity_census() {
    use std::collections::BTreeMap;

    let (mut fields, mut keyed, mut parentless) = (0usize, 0usize, 0usize);
    // Pool-side (`field_descr_from_bh_field`) vs `_cache_field`.
    let mut pool_classes: BTreeMap<FieldIdentityClass, usize> = BTreeMap::new();
    // Walker-side (`field_descr_ref_from_bh`, the Arc actually baked into
    // recorded getfield/setfield ops) vs `_cache_field`.
    let mut walker_classes: BTreeMap<FieldIdentityClass, usize> = BTreeMap::new();
    // Pool-side vs walker-side: the split that makes an `EffectInfo` raw set
    // rehydrated from `descrs.bin` unable to reach the recorded op's descr.
    let mut pool_vs_walker_same = 0usize;
    // How often the pool Arc is one of the parent SizeDescr's
    // `all_fielddescrs()` (the second mint point).
    let mut pool_from_all_fielddescrs = 0usize;
    let mut samples: Vec<String> = Vec::new();

    for i in 0..descr_count() {
        let bh = load_descr_uncached(i);
        let BhDescr::Field {
            parent,
            name,
            owner,
            index_in_parent,
            ..
        } = &bh
        else {
            continue;
        };
        fields += 1;
        let Some(parent) = parent.as_ref().filter(|p| p.type_id != 0) else {
            parentless += 1;
            continue;
        };
        keyed += 1;
        let key = majit_ir::descr::LLType::Struct(parent.type_id);
        let (parent_size, cached, field_keys) = {
            let gc = majit_ir::descr::gc_cache().lock();
            let inner = gc._cache_field.get(&key);
            (
                gc._cache_size.get(&key).cloned(),
                inner.and_then(|m| m.get(name.as_str())).cloned(),
                inner.map(|m| {
                    let mut ks: Vec<String> = m.keys().cloned().collect();
                    ks.sort();
                    ks
                }),
            )
        };
        let cached_ref: Option<DescrRef> = cached.map(|fd| fd as DescrRef);
        let classify = |candidate: &DescrRef| -> FieldIdentityClass {
            match (&parent_size, &cached_ref, &field_keys) {
                (None, _, _) => FieldIdentityClass::NoParentSlot,
                (_, Some(c), _) if same_arc(c, candidate) => FieldIdentityClass::Converged,
                (_, Some(_), _) => FieldIdentityClass::DoubleMint,
                (_, None, None) => FieldIdentityClass::NoFieldMap,
                (_, None, Some(_)) => FieldIdentityClass::NameMiss,
            }
        };

        let pool = crate::descr::make_descr_from_bh(&bh);
        let (_, walker) = majit_metainterp::field_descr_ref_from_bh(&bh);
        let pool_class = classify(&pool);
        let walker_class = classify(&walker);
        *pool_classes.entry(pool_class).or_default() += 1;
        *walker_classes.entry(walker_class).or_default() += 1;
        if same_arc(&pool, &walker) {
            pool_vs_walker_same += 1;
        }
        if let Some(sd) = parent_size.as_ref().and_then(|p| p.as_size_descr()) {
            if sd
                .all_fielddescrs()
                .iter()
                .any(|fd| same_arc(&(fd.clone() as DescrRef), &pool))
            {
                pool_from_all_fielddescrs += 1;
            }
        }

        if pool_class != FieldIdentityClass::Converged && samples.len() < 25 {
            let n_all = parent_size
                .as_ref()
                .and_then(|p| p.as_size_descr())
                .map(|sd| sd.all_fielddescrs().len());
            samples.push(format!(
                "{owner}.{name}[{index_in_parent:?}] T{:#x} pool={} walker={} \
                 all_fielddescrs={n_all:?} _cache_field keys={:?}",
                parent.type_id,
                pool_class.label(),
                walker_class.label(),
                field_keys.as_deref().unwrap_or(&[]),
            ));
        }
    }

    eprintln!("[field-identity] {fields} Field slots: {keyed} keyed, {parentless} parentless");
    for (label, classes) in [("pool", &pool_classes), ("walker", &walker_classes)] {
        let rendered: Vec<String> = classes
            .iter()
            .map(|(c, n)| format!("{}={n}", c.label()))
            .collect();
        eprintln!(
            "[field-identity] {label} vs _cache_field: {}",
            rendered.join(", ")
        );
    }
    eprintln!(
        "[field-identity] pool==walker: {pool_vs_walker_same}/{keyed}; \
         pool Arc came from parent.all_fielddescrs(): {pool_from_all_fielddescrs}/{keyed}"
    );
    for s in &samples {
        eprintln!("[field-identity]   {s}");
    }
}

/// Test-only materialized view for fixtures that inspect the complete pool.
#[cfg(test)]
pub fn all_descr_refs() -> &'static [DescrRef] {
    static MATERIALIZED: OnceLock<&'static [DescrRef]> = OnceLock::new();
    MATERIALIZED.get_or_init(|| {
        Box::leak(
            (0..descr_count())
                .map(|i| descr_ref_at(i).unwrap())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
    })
}

/// Distinct dense descriptor indices a run actually resolves, recorded when
/// `PYRE_DESCR_DEMAND` is set.
///
/// Entries materialize only when resolved. Gated behind a `OnceLock` env read
/// so the resolve path pays nothing when the probe is off.
static DESCR_DEMAND: LazyLock<Mutex<std::collections::HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(std::collections::HashSet::new()));

fn descr_demand_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PYRE_DESCR_DEMAND").is_some())
}

#[inline]
pub fn record_descr_demand(index: usize) {
    if descr_demand_enabled() {
        DESCR_DEMAND.lock().insert(index);
    }
}

/// `(distinct indices resolved, pool size)`; `(0, _)` when the probe is off.
pub fn descr_demand_summary() -> (usize, usize) {
    let touched = DESCR_DEMAND.lock().len();
    (touched, descr_count())
}

/// Byte offset the build-time descr pool records for `{owner}.{name}`, or
/// `None` when no `Field` slot names that field.
///
/// [`all_descrs`] is serialised by `build.rs` from `majit-translate`'s layout
/// model, whose word size and Charon-resolved field offsets both follow the
/// target being compiled. A consumer that resolves `d` operands through this
/// pool therefore reads the same bytes `offset_of!` names — the
/// `build_time_offset_matches_runtime_layout` test pins that agreement for the
/// structs the orthodox sub-walk reads.
pub fn build_time_field_offset(owner: &str, name: &str) -> Option<usize> {
    (0..descr_count()).find_map(|i| {
        let descr = load_descr_uncached(i);
        match descr {
            BhDescr::Field {
                owner: o,
                name: n,
                offset,
                ..
            } if o == owner && n == name => Some(offset),
            _ => None,
        }
    })
}

/// Install the metainterp-side lazy `RuntimeBhDescr` view over the shared
/// build-time descriptor table as the
/// process-global build-time descr pool (`JitCode::descr_at`'s fallback for
/// LLBC-extracted jitcodes, whose per-jitcode `exec.descrs` is empty).
/// Mirrors RPython's single shared `Assembler.descrs`: build-time jitcodes
/// resolve every `d`/`j` argcode through this one pool.
///
/// Each `BhDescr::JitCode { jitcode_index, .. }` becomes a
/// `RuntimeBhDescr::JitCode` wrapping `ALL_JITCODES[jitcode_index]` via
/// `from_canonical` — the callee itself carries an empty per-jitcode pool
/// and so resolves its own descrs through this same global pool (no
/// circularity: the wrapper embeds no descrs). Every other `BhDescr` variant
/// is carried verbatim as `RuntimeBhDescr::Descr`, which is exactly what the
/// residual-call / getfield / setfield / switch dispatch arms read back via
/// `as_bh_descr()`.
///
/// Idempotent: the metainterp `OnceLock` keeps the first table, so repeated
/// calls (harness + production init) are safe. Individual entries are decoded
/// and retained only when `JitCode::descr_at` names their index.
struct RuntimeDescrCells(&'static [OnceLock<majit_metainterp::RuntimeBhDescr>]);

// SAFETY: the cells are write-once and this table only constructs `Descr` and
// `JitCode` entries. It never constructs the raw-pointer-bearing `Call` or
// `AssemblerToken` variants; this is the same invariant the former frozen
// `GlobalDescrPool` wrapper enforced.
unsafe impl Send for RuntimeDescrCells {}
unsafe impl Sync for RuntimeDescrCells {}

fn runtime_descr_cells() -> &'static [OnceLock<majit_metainterp::RuntimeBhDescr>] {
    static CELLS: OnceLock<RuntimeDescrCells> = OnceLock::new();
    CELLS
        .get_or_init(|| {
            RuntimeDescrCells(Box::leak(
                (0..descr_count())
                    .map(|_| OnceLock::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ))
        })
        .0
}

/// Serialized `BhCallDescr.extra_info` is an inert `MOST_GENERAL`
/// placeholder (`prepass.rs` after `translated_effect_info_id` is
/// assigned). The real EffectInfo lives in the interned table — the
/// same join `descr_ref_at` / `rehydrated_call_descr_ref` already
/// performs for the FBW walker. Restore it so `JitCode::descr_at` →
/// `as_calldescr().extra_info` (the interpret residual path) sees the
/// extraeffect the assembler used when deciding whether to emit `-live-`.
fn restore_translated_call_extra_info(bh: &mut BhDescr) {
    let calldescr = match bh {
        BhDescr::Call { calldescr } | BhDescr::JitCode { calldescr, .. } => calldescr,
        _ => return,
    };
    let Some(id) = calldescr.translated_effect_info_id else {
        return;
    };
    let cell = majit_ir::effectinfo::translated_effect_info(id).unwrap_or_else(|| {
        panic!("translated EffectInfo {id} was not published before its CallDescr")
    });
    calldescr.extra_info = cell.get().clone();
}

/// [`fn_ptr_stub_of`] the global pool's entry at `index`: the memoized one,
/// which has the relocated address.
pub fn fn_ptr_stub_at(index: usize) -> Option<(i64, DescrRef)> {
    fn_ptr_stub_of(majit_metainterp::RuntimeDescrTable::get(
        &LAZY_RUNTIME_DESCR_TABLE,
        index,
    )?)
}

/// `descr.py CallDescr.create_call_stub`: the call stub of a calldescr and
/// the calldescr of `stub(func, args...)`. `None` when the recorded call is
/// the native call.
pub(crate) fn fn_ptr_stub_of(entry: &majit_metainterp::RuntimeBhDescr) -> Option<(i64, DescrRef)> {
    let BhDescr::Call { calldescr } = entry.as_bh_descr()? else {
        return None;
    };
    let through = calldescr.through_fn_ptr_stub()?;
    Some((
        calldescr.fn_ptr_stub,
        crate::descr::make_call_descr_from_bh(&through),
    ))
}

fn load_runtime_descr(index: usize) -> majit_metainterp::RuntimeBhDescr {
    use majit_metainterp::RuntimeBhDescr;
    // Same ordering as `descr_ref_at`: freeze EffectInfo identities
    // before a CallDescr can ask for one.
    rehydrate_build_descr_raw_sets();
    let mut bh = load_descr_uncached(index);
    restore_translated_call_extra_info(&mut bh);
    match bh {
        BhDescr::JitCode { jitcode_index, .. } => match get_runtime_jitcode_by_index(jitcode_index)
        {
            Some(runtime) => RuntimeBhDescr::JitCode(runtime),
            None => RuntimeBhDescr::Descr(Box::new(bh)),
        },
        other => RuntimeBhDescr::Descr(Box::new(other)),
    }
}

struct LazyRuntimeDescrTable;

impl majit_metainterp::RuntimeDescrTable for LazyRuntimeDescrTable {
    fn get(&self, index: usize) -> Option<&'static majit_metainterp::RuntimeBhDescr> {
        let cell = runtime_descr_cells().get(index)?;
        Some(cell.get_or_init(|| load_runtime_descr(index)))
    }

    fn len(&self) -> usize {
        descr_count()
    }

    fn jitcode_at(
        &self,
        index: usize,
    ) -> Option<std::sync::Arc<majit_metainterp::jitcode::JitCode>> {
        crate::state::ensure_build_time_jitcode_at(index)
            .map(|payload| std::sync::Arc::clone(&payload.jitcode))
    }

    fn bytecode_for_address(
        &self,
        fnaddress: usize,
    ) -> Option<std::sync::Arc<majit_metainterp::jitcode::JitCode>> {
        self.jitcode_at(indirectcalltarget_index_for_address(fnaddress)?)
    }
}

static LAZY_RUNTIME_DESCR_TABLE: LazyRuntimeDescrTable = LazyRuntimeDescrTable;

/// Process-global `Assembler.descrs` analog. Called only from
/// [`crate::state::ensure_finish_setup`] (`pyjitpl.py
/// MetaInterpStaticData.finish_setup`).
pub fn install_global_build_descr_pool() {
    majit_metainterp::init_global_build_descr_pool(&LAZY_RUNTIME_DESCR_TABLE);
}

/// Build a `BlackholeInterpBuilder` pre-configured for this binary's
/// jitcodes, paired with the list of `insns` opnames that
/// `wire_bhimpl_handlers` did not assign a handler to.
///
/// RPython parity: `BlackholeInterpBuilder.__init__` (blackhole.py)
/// runs `setup_insns(asm.insns)` + `setup_descrs(asm.descrs)` and
/// `setup_insns` (blackhole.py) resolves each opname via
/// `_get_method` eagerly, raising `AttributeError` if any `bhimpl_*`
/// is missing. The Rust port mirrors the `setup_insns` + `setup_descrs` + `wire_bhimpl_handlers` sequence, but surfaces the unwired list as
/// a return value instead of panicking.
///
/// TODO(diagnostic). RPython has no equivalent
/// of this Result-returning shape because upstream's `setup_insns`
/// has total opname coverage at startup. The strict variant
/// [`build_default_bh_builder`] is the production path; this helper is
/// retained for tests that need to inspect the coverage set directly.
pub fn build_default_bh_builder_with_unwired_report() -> (
    majit_metainterp::blackhole::BlackholeInterpBuilder,
    Vec<String>,
) {
    let mut builder = majit_metainterp::blackhole::BlackholeInterpBuilder::new();
    // blackhole.py order: setup_insns, then setup_descrs.
    builder.setup_insns(insns_opname_to_byte());
    builder.setup_descrs(descr_table());
    // Helper JitCodes (`from_canonical`) carry an empty `exec.descrs` and
    // resolve `d`/`j` through `JitCode::descr_at` →
    // `GLOBAL_BUILD_DESCR_POOL` (`assembler.py` `Assembler.descrs`).
    // Without the pool, `inline_call` panics on the first helper `j`
    // operand even though `setup_descrs` filled `bh.descrs`.
    install_global_build_descr_pool();
    majit_metainterp::blackhole::wire_bhimpl_handlers(&mut builder);
    let unwired: Vec<String> = builder
        .unwired_opnames()
        .into_iter()
        .map(|s| s.to_string())
        .collect();
    (builder, unwired)
}

/// Production-side strict blackhole builder for pyre's guard-failure
/// resume path.  It delegates to `build_inline_call_only_bh_builder`,
/// which installs the audited pyre dispatch surface: byte-identical
/// canonical keys, pyre-u16 register-width adapters, residual_call/vable
/// families, state-field adapters, and the pyre nested inline-call
/// handler.
///
/// Why not `build_default_bh_builder()`: pyre runtime bytecode still
/// contains helper-side layouts that are not canonical RPython argcodes.
/// This builder therefore registers only shapes with an explicit handler
/// contract.  Any emitted byte outside that setup surface now reaches
/// `dispatch_step`'s unwired-opcode panic; there is no legacy fallback.
/// Canonical `conditional_call_*` / `record_known_result_*` keys are
/// registered by `build_inline_call_only_bh_builder`.
pub fn build_pyre_production_bh_builder() -> majit_metainterp::blackhole::BlackholeInterpBuilder {
    install_py_container_ctors();
    // Same `JitCode::descr_at` pool helper jitcodes index through
    // `descr_at`. Guard-failure resume and FBW abort walk `inline_call`.
    install_global_build_descr_pool();
    // `setup_insns(asm.insns)`: keys the production builder already pins at
    // `BC_*` in `wellknown_bh_insns()` (`recursive_call_*`,
    // `record_quasiimmut_field/idd`, `getfield_raw_r/id>r`,
    // `current_trace_length/>i`) may still appear in this build's
    // `asm.insns`; overlaying the emitted byte is a no-op when it matches.
    // A mismatch is the overlay
    // assert in `INSNS_OPNAME_TO_BYTE`. `int_isvirtual/i>i` is already in
    // the curated list; keep it here so a build that emitted it before the
    // pin still binds.
    const DYNAMIC_INSN_KEYS: &[&str] = &[
        "recursive_call_i/iIRFIRF>i",
        "recursive_call_r/iIRFIRF>r",
        "recursive_call_f/iIRFIRF>f",
        "recursive_call_v/iIRFIRF",
        "int_isvirtual/i>i",
        "getfield_raw_r/id>r",
        "newstr/i>r",
        "newstr/c>r",
        "strsetitem/rii",
        "strsetitem/rci",
        "strsetitem/ric",
        "strsetitem/rcc",
        "copystrcontent/rriii",
        "copystrcontent/rrcii",
        "copystrcontent/rrici",
        "copystrcontent/rriic",
        "copystrcontent/rrcci",
        "copystrcontent/rrcic",
        "copystrcontent/rricc",
        "copystrcontent/rrccc",
    ];
    let dynamic: Vec<(&str, u8)> = DYNAMIC_INSN_KEYS
        .iter()
        .filter_map(|&key| {
            build_emitted_insns()
                .get(key)
                .copied()
                .map(|byte| (key, byte))
        })
        .collect();
    let mut builder = majit_metainterp::blackhole::build_inline_call_only_bh_builder(&dynamic);
    // Legacy `NewList` / `NewTuple` that the rtyper did not rewrite still
    // reach the assembler as `newlist/>r` and `newtuple/rr>r`. Their bytes
    // are assigned by `get_opnum` while emitting jitcodes, so the slot is
    // whatever this build recorded.
    for key in ["newlist/>r", "newtuple/rr>r"] {
        let Some(&byte) = build_emitted_insns().get(key) else {
            continue;
        };
        let slot = &mut builder._insns[byte as usize];
        if slot.is_empty() {
            *slot = key.to_string();
        }
        let handler: majit_metainterp::blackhole::BhOpcodeHandler = match key {
            "newlist/>r" => handler_newlist_refs,
            "newtuple/rr>r" => handler_newtuple_refs,
            _ => unreachable!(),
        };
        assert!(
            builder.wire_handler(key, handler),
            "emitted {key} at byte {byte} did not land in the blackhole table"
        );
    }
    assert_production_builder_spans_the_emitted_universe(&builder);
    builder
}

fn install_py_container_ctors() {
    let _ = PY_LIST_CTOR.set(py_list_from_words);
    let _ = PY_TUPLE_CTOR.set(py_tuple_from_words);
}

fn py_list_from_words(words: &[i64]) -> i64 {
    let items = words_as_refs(words);
    pyre_interpreter::runtime_ops::build_list_from_refs(&items) as usize as i64
}

fn py_tuple_from_words(words: &[i64]) -> i64 {
    let items = words_as_refs(words);
    pyre_interpreter::runtime_ops::build_tuple_from_refs(&items) as usize as i64
}

fn words_as_refs(words: &[i64]) -> Vec<pyre_object::PyObjectRef> {
    words
        .iter()
        .map(|word| *word as usize as pyre_object::PyObjectRef)
        .collect()
}

static PY_LIST_CTOR: std::sync::OnceLock<fn(&[i64]) -> i64> = std::sync::OnceLock::new();
static PY_TUPLE_CTOR: std::sync::OnceLock<fn(&[i64]) -> i64> = std::sync::OnceLock::new();

fn handler_newlist_refs(
    bh: &mut majit_metainterp::blackhole::BlackholeInterpreter,
    code: &[u8],
    p: usize,
) -> Result<usize, majit_metainterp::blackhole::DispatchError> {
    // `newlist/>r`: no item registers, one result register.
    let dst = code[p] as usize;
    let ctor = PY_LIST_CTOR.get().expect("list constructor");
    bh.registers_r[dst] = ctor(&[]);
    Ok(p + 1)
}

fn handler_newtuple_refs(
    bh: &mut majit_metainterp::blackhole::BlackholeInterpreter,
    code: &[u8],
    p: usize,
) -> Result<usize, majit_metainterp::blackhole::DispatchError> {
    // `newtuple/rr>r`: two ref inputs, then the result register.
    let a = bh.registers_r[code[p] as usize];
    let b = bh.registers_r[code[p + 1] as usize];
    let dst = code[p + 2] as usize;
    let ctor = PY_TUPLE_CTOR.get().expect("tuple constructor");
    bh.registers_r[dst] = ctor(&[a, b]);
    Ok(p + 3)
}

/// The two coverage properties `blackhole.py setup_insns` holds by
/// construction, checked here because pyre's production builder cannot get
/// them that way.
///
/// Upstream calls `setup_insns(asm.insns)`, so its dispatch table spans exactly
/// the opnames the assembler emitted, each resolved through `_get_method`.
/// `build_inline_call_only_bh_builder` instead hand-curates its registered set
/// family by family and spells each byte as a `BC_*` constant, which admits two
/// drifts upstream cannot have:
///
/// 1. an emitted opname it never registered — reached only when a forward
///    resume happens to land on that byte, as `dispatch_step`'s unwired-opcode
///    panic;
/// 2. a key bound to a byte the canonical table gives to a *different* opname,
///    which decodes every occurrence as the wrong instruction.  `setup_insns`
///    rejects two keys claiming one byte within this builder and nothing
///    checks the byte against the generated table, so (2) is silent.
///
/// Both were pinned by tests alone — `production_bh_builder_covers_every_build_emitted_opname`
/// and `production_bh_builder_bytes_match_canonical_table` —
/// which read the generated tables of whatever tree ran them; the failure they
/// describe belongs to the binary that dispatches, so it is raised where that
/// binary assembles its builder. `finish_setup` installs this constructor
/// once on `metainterp_sd.blackholeinterpbuilder`, so this walks a few
/// hundred keys at setup, not per resume.
///
/// The universe is `build_emitted_insns()` — pyre's `asm.insns`, the serialised
/// build-time `pipeline.insns` before the canonical overlay — and deliberately
/// not `insns_opname_to_byte()`, which also carries `wellknown_bh_insns` /
/// `extension_insns` keys this build never emitted.  Their bytes cannot appear
/// in any jitcode here, so leaving them unregistered is the state upstream is
/// in too.
fn assert_production_builder_spans_the_emitted_universe(
    builder: &majit_metainterp::blackhole::BlackholeInterpBuilder,
) {
    let mut unregistered: Vec<&str> = build_emitted_insns()
        .iter()
        .filter(|(_key, byte)| {
            builder
                ._insns
                .get(**byte as usize)
                .is_none_or(|name| name.is_empty())
        })
        .map(|(key, _)| key.as_str())
        .collect();
    unregistered.sort_unstable();
    assert!(
        unregistered.is_empty(),
        "the production blackhole cannot dispatch {} opname(s) this build's \
         jitcodes can carry: {unregistered:?} — register them in \
         `build_inline_call_only_bh_builder`, confirming the emit-side operand \
         shape matches the wired handler's decoder",
        unregistered.len(),
    );

    let mut mismatched: Vec<String> = Vec::new();
    for (byte, key) in builder._insns.iter().enumerate() {
        if key.is_empty() {
            continue;
        }
        match insns_opname_to_byte().get(key) {
            Some(&canonical) if canonical as usize == byte => {}
            Some(&canonical) => mismatched.push(format!(
                "{key:?} registered at byte {byte}, canonical byte is {canonical}"
            )),
            None => mismatched.push(format!(
                "{key:?} registered at byte {byte} but is not a canonical opname"
            )),
        }
    }
    mismatched.sort();
    assert!(
        mismatched.is_empty(),
        "the production blackhole's hand-spelled bytes disagree with the \
         canonical opname table, so each listed byte decodes as the wrong \
         instruction: {mismatched:?}",
    );
}

/// Strict-coverage variant of [`build_default_bh_builder_with_unwired_report`]
/// — panics when any `insns` opname lacks a `bhimpl_*` handler.
///
/// RPython parity: matches the `AttributeError` raised by upstream's
/// `setup_insns` (blackhole.py) when `_get_method(name, argcodes)`
/// fails. Use this in any code path that must run real production
/// jitcodes; tests that inspect the raw coverage list can use
/// [`build_default_bh_builder_with_unwired_report`].
pub fn build_default_bh_builder() -> majit_metainterp::blackhole::BlackholeInterpBuilder {
    let (builder, unwired) = build_default_bh_builder_with_unwired_report();
    if !unwired.is_empty() {
        panic!(
            "build_default_bh_builder: {} insns opnames have no bhimpl_* \
             handler (RPython blackhole.py:66 raises AttributeError here): \
             {:?}",
            unwired.len(),
            unwired,
        );
    }
    builder
}

/// Decoded one jitcode instruction. Mirrors the static slice that RPython
/// `BlackholeInterpBuilder._get_method` would walk over, without any
/// execution of `bhimpl_*`. Lifetime is tied to the `insns` table, so the
/// opname stays valid while the runtime is alive (`'static`).
///
/// RPython parity: `blackhole.py` `_get_method.handler` consumes
/// operand bytes per `argcodes` char; this struct captures the same byte
/// layout without executing.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct DecodedOp {
    /// The `opname/argcodes` key from the `insns` table.
    pub key: &'static str,
    /// `opname` part of `key` (before the `/`).
    pub opname: &'static str,
    /// `argcodes` part of `key` (after the `/`). Empty for `live/`.
    pub argcodes: &'static str,
    /// Position of the opcode byte in the jitcode.
    pub pc: usize,
    /// Position of the first byte *after* this instruction. `None` if the
    /// instruction reads a variable-length operand (`I`/`R`/`F`) that
    /// overflowed the code slice.
    pub next_pc: usize,
}

impl DecodedOp {
    /// `MIFrame._result_argcode` as `_get_opimpl_method` (`pyjitpl.py`) sets
    /// it: the argcode after a trailing `>`, or `'v'` when the key has none.
    pub fn result_argcode(&self) -> char {
        match self.argcodes.split_once('>') {
            Some((_, result)) => result.chars().next().unwrap_or('v'),
            None => 'v',
        }
    }
}

/// Decode the byte length of a `/P` adapter payload starting at
/// `cursor`.  Each `_pyre/P` opname has its own pyre helper-side flat
/// payload shape; the `P` pseudo-argcode is just an opt-out from the
/// canonical RPython argcode alphabet.  Producers and shapes:
///
/// | opname                              | producer (`assembler.rs`)             | payload bytes |
/// |-------------------------------------|---------------------------------------|---------------|
/// | `inline_call_nested_ext`           | `:nested_inline_call_*_typed_args`    | `4 + num_args*3 + 3`  (`sub_idx u16 + num_args u16 + num_args × (kind u8, caller_src u8, callee_dst u8) + return_i u8 + return_r u8 + return_f u8`) |
/// | `call_assembler_int_ext`           | `:3429 call_assembler_int_like`       | `5 + num_args*2`  (`target_idx u16 + dst u8 + num_args u16 + num_args × (kind u8, reg u8)`) |
/// | `call_assembler_ref_ext`           | `:3451 call_assembler_ref_like`       | same as int |
/// | `call_assembler_float_ext`         | `:3489 call_assembler_float_like`     | same as int |
/// | `call_assembler_void_ext`          | `:3370 call_assembler_void_like`      | `4 + num_args*2`  (omits `dst u8`) |
fn pyre_p_payload_len(opname: &str, code: &[u8], cursor: usize) -> Option<usize> {
    match opname {
        "inline_call_nested_ext" => {
            // sub_idx u16 + num_args u16 + num_args × (kind u8, caller_src
            // u8, callee_dst u8) + return_i u8 + return_r u8 + return_f u8
            let num_args =
                u16::from_le_bytes([*code.get(cursor + 2)?, *code.get(cursor + 3)?]) as usize;
            Some(4 + num_args * 3 + 3)
        }
        "call_assembler_int_ext" | "call_assembler_ref_ext" | "call_assembler_float_ext" => {
            // target_idx u16 + dst u8 + num_args u16 + num_args × (kind u8, reg u8)
            let num_args =
                u16::from_le_bytes([*code.get(cursor + 3)?, *code.get(cursor + 4)?]) as usize;
            Some(5 + num_args * 2)
        }
        "call_assembler_void_ext" => {
            // target_idx u16 + num_args u16 + num_args × (kind u8, reg u8)
            let num_args =
                u16::from_le_bytes([*code.get(cursor + 2)?, *code.get(cursor + 3)?]) as usize;
            Some(4 + num_args * 2)
        }
        _ => None,
    }
}

/// Statically walk one jitcode instruction starting at `pc`. Returns
/// `None` when `pc` is beyond `code.len()` or when the opcode byte at
/// `pc` is unknown to the `insns` table.
///
/// The `argcodes` char-byte mapping follows `blackhole.py:112-157`:
///
/// ```text
///   'i'|'c'|'r'|'f'  -> 1 byte (register index or signed const byte)
///   'L'              -> 2 bytes (unsigned label)
///   'd'|'j'          -> 2 bytes (descr index)
///   'I'|'R'|'F'      -> 1 + N bytes (N = first byte = list length)
///   '>' + ('i'|'r'|'f') -> 1 byte (result destination register)
/// ```
///
/// `live/` advances by `liveness::OFFSET_SIZE` (`bhimpl_live`).
#[inline]
pub fn decode_op_at(code: &[u8], pc: usize) -> Option<DecodedOp> {
    let snap = current_decode_snap()?;
    decode_op_at_with_snap(snap, code, pc)
}

#[inline]
pub(crate) fn decode_op_at_with_snap(
    snap: &DecodeSnap,
    code: &[u8],
    pc: usize,
) -> Option<DecodedOp> {
    decode_walk_op_at_with_snap(snap, code, pc).map(|(op, _, _)| op)
}

#[inline(always)]
pub(crate) fn decode_walk_op_at_with_snap(
    snap: &DecodeSnap,
    code: &[u8],
    pc: usize,
) -> Option<(DecodedOp, HotWalkOp, u8)> {
    let opcode_byte = *code.get(pc)?;
    let insn = snap.by_byte[opcode_byte as usize].as_ref()?;
    if let Some(extra) = insn.fixed_extra {
        let cursor = pc + 1 + extra as usize;
        if cursor > code.len() {
            return None;
        }
        return Some((
            DecodedOp {
                key: insn.key,
                opname: insn.opname,
                argcodes: insn.argcodes,
                pc,
                next_pc: cursor,
            },
            insn.hot_op,
            insn.flags,
        ));
    }
    decode_walk_op_varlist(insn, code, pc)
}

#[cold]
#[inline(never)]
fn decode_walk_op_varlist(
    insn: &DecodeInsn,
    code: &[u8],
    pc: usize,
) -> Option<(DecodedOp, HotWalkOp, u8)> {
    let key = insn.key;
    let opname = insn.opname;
    let argcodes = insn.argcodes;
    let mut cursor = pc + 1;
    let mut bytes = argcodes.as_bytes().iter().copied();
    while let Some(c) = bytes.next() {
        match c {
            b'i' | b'c' | b'r' | b'f' => cursor += 1,
            b'L' => cursor += majit_jitcode::jitcode::LABEL_OPERAND_SIZE,
            b'd' | b'j' => cursor += 2,
            b'I' | b'R' | b'F' => {
                // blackhole.py:139-143: varlist opens with a 1-byte length,
                // followed by that many 1-byte register indices.
                let list_len = *code.get(cursor)? as usize;
                cursor += 1 + list_len;
            }
            b'>' => {
                // blackhole.py:185-209: result destination is 1 byte,
                // following `>i`, `>r`, or `>f`.
                let rt = bytes.next()?;
                if !matches!(rt, b'i' | b'r' | b'f') {
                    return None;
                }
                cursor += 1;
            }
            // TODO: pseudo-argcode for pyre-only
            // helper-side opnames.  Each `*_pyre/P` opname carries its
            // own flat payload shape; see `pyre_p_payload_len` for the
            // table.
            b'P' => {
                cursor += pyre_p_payload_len(opname, code, cursor)?;
            }
            _ => return None,
        }
    }

    if cursor > code.len() {
        return None;
    }
    Some((
        DecodedOp {
            key,
            opname,
            argcodes,
            pc,
            next_pc: cursor,
        },
        insn.hot_op,
        insn.flags,
    ))
}

/// JitCode ops that pause a Python caller (`MIFrame.pc` immediately after
/// the call, `pyjitpl.py` `get_list_of_active_boxes` `in_a_call` /
/// `after_residual_call`). `cond_call` is not one: it is not a Python CALL.
pub fn is_python_call_jit_op(opname: &str) -> bool {
    opname.starts_with("residual_call")
        || opname.starts_with("inline_call")
        || opname.starts_with("call_assembler")
        || opname.starts_with("call_may_force")
        || opname.starts_with("recursive_call")
}

/// Iterator over every instruction in a jitcode `code` slice. Yields
/// `DecodedOp` in linear order (fallthrough layout — branch targets in
/// `L`-typed operands are not followed). Stops on the first decode
/// failure, which surfaces either end-of-code or an insns-table miss.
pub fn decoded_ops(code: &[u8]) -> impl Iterator<Item = DecodedOp> + '_ {
    let mut pc = 0;
    std::iter::from_fn(move || {
        let op = decode_op_at(code, pc)?;
        pc = op.next_pc;
        Some(op)
    })
}

/// Listed arm targets of a `switch` op, from the SwitchDescr
/// `bhimpl_switch` reads. `None` when the descr is missing or a listed
/// key does not resolve — dropping an arm would report the remaining
/// body clean.
fn switch_resume_arm_targets(code: &[u8], op: &DecodedOp) -> Option<Vec<usize>> {
    let descr = descr_ref_at(decoded_op_descr_index(code, op)? as usize)?;
    let switch = descr.as_switch_descr()?;
    switch
        .const_keys_in_order()
        .iter()
        .map(|&key| switch.lookup(key))
        .collect()
}

/// Instruction starts the blackhole can dispatch from `pc` on: the
/// fallthrough of every instruction that does not end its block, plus every
/// `L` label operand (`bhimpl_goto*` returns the label or the next
/// position). A `catch_exception` that `run()` reaches follows its `L` like
/// any other label. After `raise` / `reraise`, `handle_exception_in_frame`
/// queues that landing `L` target directly. A `switch` follows every listed
/// SwitchDescr arm (`bhimpl_switch`) and the fallthrough (`KeyError`).
/// `None` when a reached instruction cannot be decoded or a `switch` descr
/// cannot be resolved, so the caller reads the whole body.
pub fn reachable_starts_from(code: &[u8], pc: usize) -> Option<Vec<usize>> {
    reachable_starts_from_catch(code, pc, |_, _| true, |_| None)
}

/// `bhimpl_switch` successors of a `switch/id` whose `d` operand is
/// `descr_index` in `jitcode`: every `SwitchDictDescr.dict` target. The
/// fallthrough (`KeyError` path) is the instruction's own next pc. `None` when
/// the descr is not a switch table or a listed key does not resolve.
pub(crate) fn switch_arm_targets(
    jitcode: &majit_metainterp::jitcode::JitCode,
    descr_index: usize,
) -> Option<Vec<usize>> {
    match jitcode.descr_at(descr_index)?.as_bh_descr()? {
        BhDescr::Switch {
            dict,
            const_keys_in_order,
        } => const_keys_in_order
            .iter()
            .map(|key| dict.get(key).copied())
            .collect(),
        _ => None,
    }
}

/// [`reachable_starts_from`] with a catch-handler policy.
///
/// `bhimpl_catch_exception` is a no-op on `run()`; `handle_exception_in_frame`
/// takes the `L` target. `follow_catch(catch_pc, &landings)` is asked after the
/// `run()` successors from `pc` have been recorded, and again each time a
/// newly followed handler reaches another catch. `landings` is the set of
/// exception-landing positions of visited ops other than `live` and
/// `catch_exception` (each op's `next_pc`, advanced past one `live`). The
/// outer loop grows `seen` and `landings` together, so a catch skipped on an
/// earlier pass is re-checked once a later handler visits a predecessor.
/// Existing callers pass `|_, _| true` so every visited catch's `L` is still
/// followed. A `raise` / `reraise` queues the landing handler on its own:
/// `handle_exception_in_frame` sets `position` to the `L` target, and that
/// edge is taken unconditionally.
pub fn reachable_starts_from_catch(
    code: &[u8],
    pc: usize,
    follow_catch: impl Fn(usize, &std::collections::BTreeSet<usize>) -> bool,
    switch_targets: impl Fn(usize) -> Option<Vec<usize>>,
) -> Option<Vec<usize>> {
    reachable_starts_with_policy(code, pc, follow_catch, switch_targets, false)
}

fn reachable_starts_with_policy(
    code: &[u8],
    pc: usize,
    follow_catch: impl Fn(usize, &std::collections::BTreeSet<usize>) -> bool,
    switch_targets: impl Fn(usize) -> Option<Vec<usize>>,
    blackhole: bool,
) -> Option<Vec<usize>> {
    let mut seen = std::collections::BTreeSet::new();
    let mut landings = std::collections::BTreeSet::new();
    let mut work = vec![pc];
    let mut catch_handlers = Vec::new();
    loop {
        while let Some(pc) = work.pop() {
            if pc >= code.len() || !seen.insert(pc) {
                continue;
            }
            let op = decode_op_at(code, pc)?;
            // blackhole.py bhimpl_jit_merge_point leaves this level in
            // both cases: ContinueRunningNormally at the root, or a portal
            // call followed by a return in a recursive frame. Only the
            // tracing interpreter can fall through into the dispatch switch.
            if blackhole && op.opname == "jit_merge_point" {
                continue;
            }
            if op.opname != "live" && op.opname != "catch_exception" {
                // The catch itself is not recorded, so a later membership
                // test is always from a pc other than that catch.
                landings.insert(position_after_one_live(code, op.next_pc));
            }
            let mut cursor = pc + 1;
            if op.opname != "live" {
                let mut chars = op.argcodes.chars();
                while let Some(c) = chars.next() {
                    match c {
                        'L' => {
                            let target = label_operand_at(code, cursor)?;
                            cursor += majit_jitcode::jitcode::LABEL_OPERAND_SIZE;
                            if op.opname == "catch_exception" {
                                catch_handlers.push((pc, target));
                            } else {
                                work.push(target);
                            }
                        }
                        'i' | 'c' | 'r' | 'f' => cursor += 1,
                        'd' if op.opname == "switch" => {
                            // `bhimpl_switch` returns a `SwitchDictDescr.dict`
                            // target or falls through on `KeyError`.
                            let index = *code.get(cursor)? as usize
                                | ((*code.get(cursor + 1)? as usize) << 8);
                            work.extend(switch_targets(index)?);
                            cursor += 2;
                        }
                        'd' | 'j' => cursor += 2,
                        'I' | 'R' | 'F' => cursor += 1 + *code.get(cursor)? as usize,
                        '>' => {
                            chars.next();
                            cursor += 1;
                        }
                        _ => break,
                    }
                }
            }
            let ends_block = matches!(
                op.opname,
                "goto"
                    | "int_return"
                    | "ref_return"
                    | "float_return"
                    | "void_return"
                    | "raise"
                    | "reraise"
                    | "abort"
                    | "abort_permanent"
            );
            if !ends_block {
                work.push(op.next_pc);
            } else if matches!(op.opname, "raise" | "reraise") {
                // `handle_exception_in_frame` skips one `live` and, when the
                // landing opcode is `op_catch_exception`, sets `position` to
                // the `L` target. `run()` never dispatches that catch, so the
                // handler is queued directly and `follow_catch` stays out of
                // this edge.
                if let Some(handler) = landing_catch_handler_pc(code, op.next_pc)? {
                    work.push(handler);
                }
            }
        }
        let mut added = false;
        for &(catch_pc, handler) in &catch_handlers {
            if handler >= code.len() || seen.contains(&handler) {
                continue;
            }
            if follow_catch(catch_pc, &landings) {
                work.push(handler);
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    Some(seen.into_iter().collect())
}

/// Instruction starts `BlackholeInterpreter.run` can dispatch from `pc`.
///
/// A `catch_exception` handler is followed when a reachable instruction in
/// this frame is that catch's predecessor (`handle_exception_in_frame` skips
/// a leading `live`). When `in_flight_callee_may_raise`, `_run_forever` /
/// `_resume_mainloop` can also deliver the callee's exception to the catch
/// sitting at this resume pc, so that landing handler is followed too.
pub fn blackhole_resume_reachable_starts(
    code: &[u8],
    pc: usize,
    in_flight_callee_may_raise: bool,
    jitcode: Option<&majit_metainterp::jitcode::JitCode>,
) -> Option<Vec<usize>> {
    reachable_starts_with_policy(
        code,
        pc,
        |catch_pc, landings| {
            catch_predecessor_is_reachable(catch_pc, landings)
                || (in_flight_callee_may_raise && catch_at_landing_pc(code, pc, catch_pc))
        },
        |descr_index| jitcode.and_then(|jitcode| switch_arm_targets(jitcode, descr_index)),
        true,
    )
}

/// `handle_exception_in_frame` skips a leading `live` and then reads
/// `catch_exception`. The raising instruction is the CALL (or `raise`) in
/// front of that pair, not the `live` itself. `landings` is filled by
/// [`reachable_starts_from_catch`] with those exception-landing positions
/// from visited ops other than `live` and `catch_exception`, so a hit is
/// always from a pc other than `catch_pc`.
pub(crate) fn catch_predecessor_is_reachable(
    catch_pc: usize,
    landings: &std::collections::BTreeSet<usize>,
) -> bool {
    landings.contains(&catch_pc)
}

/// `handle_exception_in_frame` skips one `live` before reading the landing
/// opcode.
fn position_after_one_live(code: &[u8], pc: usize) -> usize {
    match decode_op_at(code, pc) {
        Some(op) if op.opname == "live" => op.next_pc,
        _ => pc,
    }
}

/// Three-byte `L` operand at `cursor`. `None` when the target is short,
/// the same bounds check the `'L'` arm of [`reachable_starts_from_catch`]
/// uses before [`majit_jitcode::jitcode::read_label_at`].
fn label_operand_at(code: &[u8], cursor: usize) -> Option<usize> {
    let _ = *code.get(cursor + majit_jitcode::jitcode::LABEL_OPERAND_SIZE - 1)?;
    Some(majit_jitcode::jitcode::read_label_at(code, cursor))
}

/// Handler pc `handle_exception_in_frame` assigns from `resume_pc`.
///
/// `Some(None)` when the landing opcode is not `catch_exception`. `None`
/// when that catch's `L` operand is short, so the scan fails closed the
/// way a reached instruction that cannot be decoded does.
fn landing_catch_handler_pc(code: &[u8], resume_pc: usize) -> Option<Option<usize>> {
    let landing = position_after_one_live(code, resume_pc);
    let Some(insn) = code.get(landing).copied().and_then(insn_for_opcode_byte) else {
        return Some(None);
    };
    if insn.opname != "catch_exception" {
        return Some(None);
    }
    Some(Some(label_operand_at(code, landing + 1)?))
}

/// Pc of the `catch_exception` `handle_exception_in_frame` would read after
/// skipping one `live` from `resume_pc`.
pub(crate) fn landing_catch_pc(code: &[u8], resume_pc: usize) -> Option<usize> {
    let landing = position_after_one_live(code, resume_pc);
    let op = decode_op_at(code, landing)?;
    (op.opname == "catch_exception").then_some(landing)
}

pub(crate) fn catch_at_landing_pc(code: &[u8], resume_pc: usize, catch_pc: usize) -> bool {
    landing_catch_pc(code, resume_pc) == Some(catch_pc)
}

/// Opnames whose `bhimpl_*` body cannot raise in `BlackholeInterpreter`.
/// Built from those bodies in `blackhole.py`; any other name is may-raise
/// (`bhimpl_raise`, `bhimpl_reraise`, `bhimpl_int_*_jump_if_ovf`,
/// `*_guard_value`, `abort*`). Call ops (`residual_call_*`, `inline_call_*`,
/// `conditional_call*`) are classified by [`blackhole_decoded_op_cannot_raise`]
/// from the descr's EffectInfo (`call.py CallControl.getcalldescr`,
/// `effectinfo.py EffectInfo.check_can_raise`), not from this list.
pub(crate) fn blackhole_op_cannot_raise(opname: &str) -> bool {
    matches!(
        opname,
        "live"
            | "catch_exception"
            | "goto"
            | "goto_if_not"
            | "goto_if_not_int_lt"
            | "goto_if_not_int_le"
            | "goto_if_not_int_eq"
            | "goto_if_not_int_ne"
            | "goto_if_not_int_gt"
            | "goto_if_not_int_ge"
            | "goto_if_not_int_is_zero"
            | "goto_if_not_ptr_eq"
            | "goto_if_not_ptr_ne"
            | "goto_if_not_ptr_iszero"
            | "goto_if_not_ptr_nonzero"
            | "goto_if_not_float_lt"
            | "goto_if_not_float_le"
            | "goto_if_not_float_eq"
            | "goto_if_not_float_ne"
            | "goto_if_not_float_gt"
            | "goto_if_not_float_ge"
            | "int_return"
            | "ref_return"
            | "float_return"
            | "void_return"
            | "int_copy"
            | "ref_copy"
            | "float_copy"
            | "int_push"
            | "ref_push"
            | "float_push"
            | "int_pop"
            | "ref_pop"
            | "float_pop"
            | "int_same_as"
            | "int_add"
            | "int_sub"
            | "int_mul"
            | "uint_mul_high"
            | "int_and"
            | "int_or"
            | "int_xor"
            | "int_neg"
            | "int_invert"
            | "int_lt"
            | "int_le"
            | "int_eq"
            | "int_ne"
            | "int_gt"
            | "int_ge"
            | "int_is_zero"
            | "int_is_true"
            | "int_between"
            | "int_force_ge_zero"
            | "uint_lt"
            | "uint_le"
            | "uint_gt"
            | "uint_ge"
            | "ptr_eq"
            | "ptr_ne"
            | "ptr_iszero"
            | "ptr_nonzero"
            | "instance_ptr_eq"
            | "instance_ptr_ne"
            | "record_exact_class"
            | "record_known_result_i_ir_v"
            | "record_known_result_r_ir_v"
            | "record_exact_value_r"
            | "record_exact_value_i"
            | "jit_debug"
            | "jit_enter_portal_frame"
            | "jit_leave_portal_frame"
            | "int_assert_green"
            | "ref_assert_green"
            | "float_assert_green"
            | "current_trace_length"
            | "int_isconstant"
            | "float_isconstant"
            | "ref_isconstant"
            | "ref_isvirtual"
            | "loop_header"
            | "virtual_ref"
            | "virtual_ref_finish"
            | "float_neg"
            | "float_abs"
            | "float_add"
            | "float_sub"
            | "float_mul"
            | "float_truediv"
            | "float_lt"
            | "float_le"
            | "float_eq"
            | "float_ne"
            | "float_gt"
            | "float_ge"
            | "cast_int_to_float"
            | "convert_float_bytes_to_longlong"
            | "convert_longlong_bytes_to_float"
    )
}

/// Ops whose `bhimpl_*` actually performs a call (`blackhole.py`
/// `bhimpl_residual_call_*` / `bhimpl_inline_call_*` /
/// `bhimpl_conditional_call*` / `bhimpl_call_assembler_*`).
pub(crate) fn blackhole_op_is_call(opname: &str) -> bool {
    opname.starts_with("residual_call")
        || opname.starts_with("inline_call")
        || opname.starts_with("conditional_call")
        || opname.starts_with("cond_call")
        || opname.starts_with("recursive_call")
        || opname.starts_with("call_assembler")
}

/// First `d`/`j` operand (`blackhole.py` argcodes). Call ops carry the
/// calldescr or callee JitCode there.
pub(crate) fn decoded_op_descr_index(code: &[u8], op: &DecodedOp) -> Option<u16> {
    let mut cursor = op.pc + 1;
    let mut chars = op.argcodes.chars();
    while let Some(c) = chars.next() {
        match c {
            'i' | 'c' | 'r' | 'f' => cursor += 1,
            'L' => cursor += 2,
            'd' | 'j' => {
                let lo = *code.get(cursor)?;
                let hi = *code.get(cursor + 1)?;
                return Some(u16::from_le_bytes([lo, hi]));
            }
            'I' | 'R' | 'F' => {
                let list_len = *code.get(cursor)? as usize;
                cursor += 1 + list_len;
            }
            '>' => break,
            _ => return None,
        }
    }
    None
}

/// `effectinfo.py EffectInfo.check_can_raise(False)`: `extraeffect >
/// EF_CANNOT_RAISE`. Missing info is may-raise.
pub(crate) fn extraeffect_cannot_raise(extraeffect: Option<ExtraEffect>) -> bool {
    extraeffect.is_some_and(|ee| ee <= ExtraEffect::CannotRaise)
}

fn extraeffect_from_bh(bh: &BhDescr) -> Option<ExtraEffect> {
    match bh {
        BhDescr::Call { calldescr } => Some(calldescr.extra_info.extraeffect),
        BhDescr::JitCode {
            calldescr,
            jitcode_index,
            ..
        } => Some(
            get_runtime_jitcode_by_index(*jitcode_index)
                .map(|callee| callee.calldescr().extra_info.extraeffect)
                .unwrap_or(calldescr.extra_info.extraeffect),
        ),
        _ => None,
    }
}

/// Extraeffect on a call op's descr.
///
/// Residual: `d` calldescr (`call.py CallControl.getcalldescr`, the
/// walker-side `descr_ref_table` / `as_call_descr` / `get_extra_info`
/// accessor). Inline: target `JitCode.calldescr` (`call.py
/// get_jitcode_calldescr` / `JitCode.calldescr`). Missing descr or
/// EffectInfo → `None` (may-raise). Lookup order matches
/// `JitCode::descr_at` and the blackhole's `read_descr` (`blackhole.py`
/// `_get_method` d-argument `self.descrs[index]`), so the scan reads
/// the descr the executing call reads.
pub(crate) fn call_op_extraeffect(
    code: &[u8],
    op: &DecodedOp,
    jitcode: Option<&majit_metainterp::jitcode::JitCode>,
) -> Option<ExtraEffect> {
    if !blackhole_op_is_call(op.opname) {
        return None;
    }
    let idx = decoded_op_descr_index(code, op)? as usize;
    if let Some(frame_jc) = jitcode {
        if let Some(descr) = frame_jc.descr_at(idx) {
            if let Some(call) = descr.as_call() {
                return Some(
                    majit_metainterp::effect_info_for_slot(call.effect_info_slot).extraeffect,
                );
            }
            if let Some(callee) = descr.as_jitcode_exec() {
                return Some(callee.calldescr().extra_info.extraeffect);
            }
            if let Some(ee) = descr.as_bh_descr().and_then(extraeffect_from_bh) {
                return Some(ee);
            }
            if let Some(opt) = descr.as_optimizer_descr() {
                if let Some(call) = opt.as_call_descr() {
                    return Some(call.get_extra_info().extraeffect);
                }
            }
        }
    }
    if let Some(descr) = descr_ref_table().at(idx) {
        if let Some(call) = descr.as_call_descr() {
            return Some(call.get_extra_info().extraeffect);
        }
        if let Some(jc) = descr.as_jitcode_descr() {
            if let Some(callee) = get_runtime_jitcode_by_index(jc.jitcode_index()) {
                return Some(callee.calldescr().extra_info.extraeffect);
            }
        }
    }
    get_descr_by_index(idx).and_then(extraeffect_from_bh)
}

fn call_op_callee_name(
    code: &[u8],
    op: &DecodedOp,
    jitcode: Option<&majit_metainterp::jitcode::JitCode>,
) -> Option<String> {
    let idx = decoded_op_descr_index(code, op)? as usize;
    if let Some(frame_jc) = jitcode {
        if let Some(descr) = frame_jc.descr_at(idx) {
            if let Some(callee) = descr.as_jitcode_exec() {
                return Some(callee.name().to_string());
            }
        }
    }
    if let Some(descr) = descr_ref_table().at(idx) {
        if let Some(jc) = descr.as_jitcode_descr() {
            if let Some(callee) = get_jitcode_by_index(jc.jitcode_index()) {
                return Some(callee.name.clone());
            }
        }
    }
    match get_descr_by_index(idx) {
        Some(BhDescr::JitCode { jitcode_index, .. }) => {
            get_jitcode_by_index(*jitcode_index).map(|callee| callee.name.clone())
        }
        _ => None,
    }
}

pub(crate) fn call_op_effect_debug(
    code: &[u8],
    op: &DecodedOp,
    jitcode: Option<&majit_metainterp::jitcode::JitCode>,
) -> String {
    let d = decoded_op_descr_index(code, op);
    let ee = call_op_extraeffect(code, op, jitcode);
    let callee = call_op_callee_name(code, op, jitcode);
    format!("d={d:?} extraeffect={ee:?} callee={callee:?}")
}

/// Call ops may raise unless the descr EffectInfo says they cannot
/// (`effectinfo.py EffectInfo.check_can_raise(False)`). Other ops use
/// [`blackhole_op_cannot_raise`].
pub(crate) fn blackhole_decoded_op_cannot_raise(
    code: &[u8],
    op: &DecodedOp,
    jitcode: Option<&majit_metainterp::jitcode::JitCode>,
) -> bool {
    if blackhole_op_is_call(op.opname) {
        extraeffect_cannot_raise(call_op_extraeffect(code, op, jitcode))
    } else if op.opname == "switch" {
        // `bhimpl_switch`'s missing-key path falls through. A descriptor
        // miss remains conservative, just like the reachability scan.
        decoded_op_descr_index(code, op).is_some_and(|index| {
            jitcode.map_or_else(
                || switch_resume_arm_targets(code, op).is_some(),
                |jc| switch_arm_targets(jc, index as usize).is_some(),
            )
        })
    } else {
        blackhole_op_cannot_raise(op.opname)
    }
}

/// Remaining-body first raising opname from `pc`, with injected call
/// extraeffect. Production uses [`blackhole_decoded_op_cannot_raise`].
#[cfg(test)]
pub(crate) fn blackhole_first_raising_opname_in(
    code: &[u8],
    pc: usize,
    in_flight_callee_may_raise: bool,
    call_extraeffect: impl Fn(&DecodedOp) -> Option<ExtraEffect>,
) -> Option<&'static str> {
    if in_flight_callee_may_raise && landing_catch_pc(code, pc).is_none() {
        return Some("<uncaught-callee>");
    }
    match blackhole_resume_reachable_starts(code, pc, in_flight_callee_may_raise, None) {
        None => Some("<switch-or-undecodable>"),
        Some(starts) => {
            for &start in &starts {
                match decode_op_at(code, start) {
                    None => return Some("<undecodable>"),
                    Some(op) => {
                        let cannot = if blackhole_op_is_call(op.opname) {
                            extraeffect_cannot_raise(call_extraeffect(&op))
                        } else {
                            blackhole_op_cannot_raise(op.opname)
                        };
                        if !cannot {
                            return Some(op.opname);
                        }
                    }
                }
            }
            None
        }
    }
}

fn split_key(key: &str) -> (&str, &str) {
    match key.split_once('/') {
        Some((name, codes)) => (name, codes),
        None => (key, ""),
    }
}

/// Where a resolved operand came from and the value read at that slot.
///
/// RPython `blackhole.py:112-157` argcodes consume a register index byte
/// or a small-constant byte and produce the value the `bhimpl_*` method
/// receives. This enum captures both the source byte(s) and the resolved
/// value, so diagnostics and shadow-execution paths can surface either
/// without re-walking the code.
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedOperand {
    /// `i`: `self.registers_i[code[pc]]` (blackhole.py:120).
    IntReg { reg: u8, value: i64 },
    /// `c`: signed byte treated as a small constant (blackhole.py:121-123,
    /// `signedord`).
    ConstByte { byte: i8 },
    /// `r`: `self.registers_r[code[pc]]` (blackhole.py:124-126).
    RefReg { reg: u8, value: i64 },
    /// `f`: `self.registers_f[code[pc]]` (blackhole.py:127-129).
    FloatReg { reg: u8, value: i64 },
    /// `L`: three-byte little-endian unsigned label (`assembler.py`
    /// `fix_labels` writes two; pyre writes three).
    Label { target: usize },
    /// `d`|`j`: 2-byte little-endian descr index into
    /// `metainterp_sd.descrs` (blackhole.py:150-157). `j` carries the
    /// additional RPython assertion `isinstance(value, JitCode)`; the
    /// resolver here records the index only.
    DescrIdx { index: u16, is_jitcode: bool },
    /// `I`: `[registers_i[idx] for idx in list]` (blackhole.py:139-143 via
    /// `_get_list_of_values`).
    IntList(Vec<(u8, i64)>),
    /// `R`: ref-list variant of the above.
    RefList(Vec<(u8, i64)>),
    /// `F`: float-list variant of the above.
    FloatList(Vec<(u8, i64)>),
}

/// Where a `bhimpl_*` result would be written back.
///
/// RPython `blackhole.py:185-223` handles `>i`, `>r`, `>f` result slots
/// (and the `iL` split for `goto_if_*` which the resolver treats as
/// `Int` here — the shadow layer can interpret the `L`-branch later).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedResult {
    Int { reg: u8 },
    Ref { reg: u8 },
    Float { reg: u8 },
}

/// One `DecodedOp` enriched with resolved operand values and the result
/// destination (if any). Construction is pure — walking the byte stream
/// with a read-only register file.
///
/// RPython parity: `_get_method.handler` up to the `unboundmethod(*args)`
/// call. The bhimpl dispatch itself is intentionally left out; this
/// struct is the data the shadow-record layer or a diff-only
/// analyzer can inspect without executing any side effect.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedOp {
    pub decoded: DecodedOp,
    pub operands: Vec<ResolvedOperand>,
    pub result: Option<ResolvedResult>,
}

/// Read-only view over the three register files a `bhimpl_*` would
/// consume. Empty slots read as 0 (RPython has no corresponding case —
/// in-range reads are a translation-time invariant). The resolver here
/// returns `None` for out-of-range indices so the caller can treat an
/// oversized jitcode as a decode failure rather than silently misread.
#[derive(Debug, Clone, Copy)]
pub struct RegisterFileView<'a> {
    pub registers_i: &'a [i64],
    pub registers_r: &'a [i64],
    pub registers_f: &'a [i64],
}

impl<'a> RegisterFileView<'a> {
    pub fn empty() -> Self {
        Self {
            registers_i: &[],
            registers_r: &[],
            registers_f: &[],
        }
    }
}

/// Port of `_get_method.handler` operand-resolution phase (everything up
/// to the `unboundmethod(*args)` call at blackhole.py).
///
/// Decodes the op at `pc`, then walks `argcodes` once more — this time
/// reading each operand byte *and* resolving it via the register files.
/// Returns `None` on any of:
///   - `pc` beyond `code.len()` or unknown opcode byte (same as
///     `decode_op_at`).
///   - register index out of range for the active file.
///   - unrecognized argcode char.
///
/// The function is intentionally stateless; the caller supplies a
/// `RegisterFileView` borrowing from whatever concrete register storage
/// the shadow layer uses.
pub fn resolve_op_at(code: &[u8], pc: usize, regs: RegisterFileView<'_>) -> Option<ResolvedOp> {
    let decoded = decode_op_at(code, pc)?;
    if decoded.opname == "live" {
        // bhimpl_live consumes OFFSET_SIZE operand bytes but produces no
        // resolved operands — decode_op_at already advanced past them.
        return Some(ResolvedOp {
            decoded,
            operands: Vec::new(),
            result: None,
        });
    }

    let mut cursor = pc + 1;
    let mut operands: Vec<ResolvedOperand> = Vec::new();
    let mut result: Option<ResolvedResult> = None;
    let mut chars = decoded.argcodes.chars();
    while let Some(c) = chars.next() {
        match c {
            'i' => {
                let reg = *code.get(cursor)?;
                cursor += 1;
                let value = *regs.registers_i.get(reg as usize)?;
                operands.push(ResolvedOperand::IntReg { reg, value });
            }
            'c' => {
                // blackhole.py `signedord`: signed byte constant.
                let byte = *code.get(cursor)? as i8;
                cursor += 1;
                operands.push(ResolvedOperand::ConstByte { byte });
            }
            'r' => {
                let reg = *code.get(cursor)?;
                cursor += 1;
                let value = *regs.registers_r.get(reg as usize)?;
                operands.push(ResolvedOperand::RefReg { reg, value });
            }
            'f' => {
                let reg = *code.get(cursor)?;
                cursor += 1;
                let value = *regs.registers_f.get(reg as usize)?;
                operands.push(ResolvedOperand::FloatReg { reg, value });
            }
            'L' => {
                let _ = *code.get(cursor + majit_jitcode::jitcode::LABEL_OPERAND_SIZE - 1)?;
                let target = majit_jitcode::jitcode::read_label_at(code, cursor);
                cursor += majit_jitcode::jitcode::LABEL_OPERAND_SIZE;
                operands.push(ResolvedOperand::Label { target });
            }
            'd' | 'j' => {
                let lo = *code.get(cursor)? as u16;
                let hi = *code.get(cursor + 1)? as u16;
                cursor += 2;
                operands.push(ResolvedOperand::DescrIdx {
                    index: lo | (hi << 8),
                    is_jitcode: c == 'j',
                });
            }
            'I' | 'R' | 'F' => {
                let list_len = *code.get(cursor)? as usize;
                cursor += 1;
                let mut entries = Vec::with_capacity(list_len);
                let file: &[i64] = match c {
                    'I' => regs.registers_i,
                    'R' => regs.registers_r,
                    'F' => regs.registers_f,
                    _ => unreachable!(),
                };
                for _ in 0..list_len {
                    let reg = *code.get(cursor)?;
                    cursor += 1;
                    let value = *file.get(reg as usize)?;
                    entries.push((reg, value));
                }
                operands.push(match c {
                    'I' => ResolvedOperand::IntList(entries),
                    'R' => ResolvedOperand::RefList(entries),
                    'F' => ResolvedOperand::FloatList(entries),
                    _ => unreachable!(),
                });
            }
            '>' => {
                let rt = chars.next()?;
                let reg = *code.get(cursor)?;
                cursor += 1;
                result = Some(match rt {
                    'i' => ResolvedResult::Int { reg },
                    'r' => ResolvedResult::Ref { reg },
                    'f' => ResolvedResult::Float { reg },
                    _ => return None,
                });
            }
            // TODO: pyre `*_pyre/P` payloads are
            // opaque to the canonical operand-resolver — no matching
            // `ResolvedOperand` variant exists.  Advance the cursor by
            // the per-opname computed length so the trailing
            // `cursor == decoded.next_pc` invariant holds; consumers
            // dispatch on `decoded.opname` for payload-aware handling.
            'P' => {
                cursor += pyre_p_payload_len(decoded.opname, code, cursor)?;
            }
            _ => return None,
        }
    }

    // Sanity: the walker here must land on the same next_pc decode_op_at
    // computed. If not, our argcodes handling disagrees with decode_op_at
    // and something silently miscounted operand bytes.
    debug_assert_eq!(
        cursor, decoded.next_pc,
        "resolve_op_at cursor {cursor} != decode_op_at next_pc {} for key {}",
        decoded.next_pc, decoded.key,
    );
    Some(ResolvedOp {
        decoded,
        operands,
        result,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operation_error_preamble_optional_indices_select_exact_artifacts() {
        assert_eq!(
            compute_named_jitcode_index("__missing_operation_error_preamble__"),
            None
        );
        let from = error_from_exc_object_jitcode_index().expect("from artifact");
        let attach =
            operation_error_attach_tb_access_directly_jitcode_index().expect("AD artifact");
        assert_eq!(Some(from), compute_named_jitcode_index("from_exc_object"));
        assert_eq!(
            Some(attach),
            compute_named_jitcode_index("handle_operation_error_attach_tb__AccessDirect_None",)
        );
        assert_ne!(
            Some(attach),
            compute_named_jitcode_index("handle_operation_error_attach_tb")
        );
        let except = handle_bytecode_except_operation_error_access_directly_jitcode_index()
            .expect("AD artifact");
        assert_eq!(
            Some(except),
            compute_named_jitcode_index(
                "handle_bytecode_except_operation_error__AccessDirect_None",
            )
        );
        assert_ne!(
            Some(except),
            compute_named_jitcode_index("handle_bytecode_except_operation_error")
        );
        assert!(is_operation_error_access_directly_jitcode(except));
        assert!(is_operation_error_access_directly_jitcode(attach));
        assert!(!is_operation_error_access_directly_jitcode(from));
    }

    #[test]
    fn fresh_gc_cache_stamps_at_mint_and_unresolved_drain_skips_stamped() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_gc::collector::MiniMarkGC;
        use majit_gc::trace::TypeInfo;

        fn occupy_typeid_zero(gc: &mut MiniMarkGC) {
            let _ = gc.register_type(TypeInfo::with_gc_ptrs(8, Vec::new()));
        }

        fn stamp_struct_a(_size: usize, _offsets: Vec<usize>) -> u32 {
            1000
        }
        fn stamp_struct_b(_size: usize, _offsets: Vec<usize>) -> u32 {
            2000
        }
        fn stamp_array(
            _base: usize,
            _item: usize,
            _len: usize,
            _offs: Vec<usize>,
            _is_ptr: bool,
        ) -> u32 {
            1001
        }

        fn ref_fields() -> Vec<std::sync::Arc<dyn majit_ir::descr::FieldDescr>> {
            [0usize]
                .into_iter()
                .enumerate()
                .map(|(index, offset)| {
                    std::sync::Arc::new(
                        majit_ir::descr::SimpleFieldDescr::new_with_name(
                            index as u32,
                            offset,
                            8,
                            majit_ir::value::Type::Ref,
                            false,
                            majit_ir::descr::ArrayFlag::Pointer,
                            format!("ref{index}"),
                            format!("ref{index}"),
                        )
                        .with_index_in_parent(index),
                    ) as std::sync::Arc<dyn majit_ir::descr::FieldDescr>
                })
                .collect()
        }

        let cache_key = 0x1234_5678_9abc_def2;
        let mut cache = majit_ir::descr::GcCache::new();
        cache.set_collector_tid_register(Some(stamp_struct_a), Some(stamp_array));
        let key = majit_ir::descr::LLType::Struct(cache_key);
        let descr = cache.get_size_descr_fieldless(
            key.clone(),
            8,
            0,
            false,
            majit_ir::descr::FieldlessShell::HostGroupPending,
        );
        assert_eq!(
            descr.as_size_descr().unwrap().type_id(),
            0,
            "fieldless get_size_descr shell waits for all_fielddescrs"
        );
        let populated: majit_ir::DescrRef = std::sync::Arc::new(
            majit_ir::descr::SimpleSizeDescr::new(u32::MAX, 8, 0)
                .with_all_fielddescrs(ref_fields()),
        );
        cache.register_keyed_size(key, populated);
        let tid1 = descr.as_size_descr().unwrap().type_id();
        assert_eq!(
            tid1, 1000,
            "descrs minted after decode carry collector tids"
        );

        let again = cache.register_unresolved_struct_tids(|_, _| 1);
        assert_eq!(again, 0, "already-stamped descr is not registered again");
        assert_eq!(descr.as_size_descr().unwrap().type_id(), tid1);

        let mut gc1 = MiniMarkGC::new();
        occupy_typeid_zero(&mut gc1);
        let drain_key = 0x1234_5678_9abc_def4;
        let mut drain_cache = majit_ir::descr::GcCache::new();
        let mut drain_sd = majit_ir::descr::SimpleSizeDescr::new(u32::MAX, 8, 0);
        drain_sd.set_cache_key(drain_key);
        let drain_descr: majit_ir::DescrRef =
            std::sync::Arc::new(drain_sd.with_all_fielddescrs(ref_fields()));
        drain_cache.register_keyed_size(
            majit_ir::descr::LLType::Struct(drain_key),
            drain_descr.clone(),
        );
        let drained = drain_cache.register_unresolved_struct_tids(|size, offsets| {
            gc1.register_type(TypeInfo::with_gc_ptrs(size, offsets))
        });
        assert_eq!(drained, 1);
        let drained_tid = drain_descr.as_size_descr().unwrap().type_id();
        assert_ne!(drained_tid, 0);

        let mut gc2 = MiniMarkGC::new();
        occupy_typeid_zero(&mut gc2);
        let mut cache2 = majit_ir::descr::GcCache::new();
        cache2.set_collector_tid_register(Some(stamp_struct_b), Some(stamp_array));
        let key2 = majit_ir::descr::LLType::Struct(0x1234_5678_9abc_def6);
        let descr2 = cache2.get_size_descr_fieldless(
            key2.clone(),
            8,
            0,
            false,
            majit_ir::descr::FieldlessShell::HostGroupPending,
        );
        let populated2: majit_ir::DescrRef = std::sync::Arc::new(
            majit_ir::descr::SimpleSizeDescr::new(u32::MAX, 8, 0)
                .with_all_fielddescrs(ref_fields()),
        );
        cache2.register_keyed_size(key2, populated2);
        assert_eq!(
            descr2.as_size_descr().unwrap().type_id(),
            2000,
            "a fresh cache under a new collector stamps at mint"
        );
        assert_eq!(descr.as_size_descr().unwrap().type_id(), tid1);

        let fresh_unresolved = cache2.register_unresolved_struct_tids(|size, offsets| {
            gc2.register_type(TypeInfo::with_gc_ptrs(size, offsets))
        });
        assert_eq!(fresh_unresolved, 0);
        assert_eq!(drain_descr.as_size_descr().unwrap().type_id(), drained_tid);
    }

    /// `descr.py` `get_size_descr` returns a STRUCT that already lists fields.
    /// The parentless size slot must not bincode that list again, even when
    /// the published vtable word is 0. An empty shell still decodes. A declared
    /// STRUCT's field stays the group's descr when kind-0 does not re-decode
    /// the slot.
    #[test]
    fn kind0_size_and_materialize() {
        let _test_gil = crate::TestGilGuard::acquire();
        {
            // kind0_size_with_fields_skips_the_parentless_slot
            let published = 0xF1E1_E201;
            assert!(!crate::descr::kind0_size_already_published(published));
            majit_ir::descr::publish_borrowed_struct_layout(
                u32::MAX,
                24,
                1,
                published,
                0,
                true,
                false,
                &[],
                vec![majit_ir::descr::BorrowedField {
                    index: 0,
                    name: std::borrow::Cow::Borrowed("Parentless.slot"),
                    field_key: "slot",
                    offset: 16,
                    field_size: 8,
                    field_type: majit_ir::value::Type::Int,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: 0,
                    is_class_word: Some(false),
                    load_is_acquire: false,
                    store_is_release: false,
                }],
            );
            assert!(crate::descr::kind0_size_already_published(published));
            assert!(
                crate::descr::kind0_published_size_ids()
                    .binary_search(&published)
                    .is_ok()
            );
            let shell = 0xF1E1_E202;
            majit_ir::descr::publish_borrowed_struct_layout(
                u32::MAX,
                16,
                1,
                shell,
                0,
                true,
                false,
                &[],
                Vec::new(),
            );
            assert!(!crate::descr::kind0_size_already_published(shell));
            assert!(
                crate::descr::kind0_published_size_ids()
                    .binary_search(&shell)
                    .is_err()
            );
            assert!(!crate::descr::kind0_size_already_published(0));
        }
        {
            // kind0_materialize_publishes_declared_int_field
            materialize_gccache_owned_descrs();
            let key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(
                "intobject::W_IntObject",
            ));
            let cached = majit_ir::descr::gc_cache()
                .lock()
                ._cache_field
                .get(&key)
                .and_then(|fields| fields.get("intval"))
                .cloned()
                .expect("W_IntObject.intval published before user code");
            let cached = cached as majit_ir::DescrRef;
            assert!(std::sync::Arc::ptr_eq(
                &cached,
                &crate::descr::int_intval_descr()
            ));
        }
    }

    #[test]
    fn packed_parent_layout_for_returns_the_first_record_of_a_key() {
        let mut first = None;
        let mut present = Vec::new();
        for_each_packed_parent_layout(|spec| {
            if spec.type_id != 0 {
                present.push(spec.type_id);
                if first.is_none() {
                    first = Some(spec);
                }
            }
        });
        let spec = first.expect("descr_layouts.bin has a nonzero type_id");
        let got = packed_parent_layout_for(spec.type_id).expect("indexed");
        assert_eq!(got.size, spec.size);
        assert_eq!(got.all_fielddescrs.len(), spec.all_fielddescrs.len());
        assert!(packed_parent_layout_for(0).is_none());
        present.sort_unstable();
        present.dedup();
        let missing = (1u64..)
            .find(|key| present.binary_search(key).is_err())
            .expect("a type_id absent from every record");
        assert!(packed_parent_layout_for(missing).is_none());
    }

    /// Kind-0 decode is its own `Once`. Collector tid stamping must run
    /// after a collector exists, so a first `materialize` with no collector
    /// does not skip stamping forever.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn materialize_stamps_descrs_minted_before_the_collector() {
        let _test_gil = crate::TestGilGuard::acquire();
        crate::run_in_child(materialize_stamps_descrs_minted_before_the_collector_body);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn materialize_stamps_descrs_minted_before_the_collector_body() {
        use majit_gc::collector::MiniMarkGC;
        use majit_ir::descr::{ArrayFlag, SimpleFieldDescr, SizeDescr};

        assert!(
            !majit_gc::gc_sync::is_initialized(),
            "child process must start without a collector"
        );
        let cache_key = 0xE287_0000_0000_0001_u64;
        let mut sd = majit_ir::descr::SimpleSizeDescr::new(u32::MAX, 16, 0);
        sd.set_cache_key(cache_key);
        sd.set_gc_managed(true);
        sd.set_headerless(false);
        let field: std::sync::Arc<dyn majit_ir::descr::FieldDescr> = std::sync::Arc::new(
            SimpleFieldDescr::new_with_name(
                0,
                0,
                8,
                majit_ir::value::Type::Int,
                false,
                ArrayFlag::Signed,
                "slot",
                "slot",
            )
            .with_index_in_parent(0),
        );
        let descr: majit_ir::DescrRef = std::sync::Arc::new(sd.with_all_fielddescrs(vec![field]));
        majit_ir::descr::gc_cache()
            .lock()
            .register_keyed_size(majit_ir::descr::LLType::Struct(cache_key), descr.clone());

        materialize_gccache_owned_descrs();
        assert_eq!(
            SizeDescr::type_id(descr.as_size_descr().unwrap()),
            0,
            "decode Once must not stamp without a collector"
        );
        majit_gc::gc_sync::store_singleton(Box::new(MiniMarkGC::new()));
        majit_gc::gc_sync::gc_op(|gc| {
            let _ = gc.register_type(majit_gc::trace::TypeInfo::with_gc_ptrs(8, Vec::new()));
        });
        materialize_gccache_owned_descrs();
        let tid = SizeDescr::type_id(descr.as_size_descr().unwrap());
        assert_ne!(
            tid, 0,
            "descrs minted by the first call must be stamped once a collector exists"
        );
    }

    /// `descr.py` `get_size_descr` reads the STRUCT row. A nonzero `type_id`
    /// slot is that packed row, not a bincode `BhDescr` enum.
    #[test]
    fn packed_size_slot_and_parent_layouts() {
        let _test_gil = crate::TestGilGuard::acquire();
        {
            // packed_size_slot_decodes_without_bincode
            use majit_jitcode::jitcode::{BhFieldSpec, BhSizeSpec};
            let mut spec = BhSizeSpec {
                size: 24,
                type_id: 0xA11C_E501,
                vtable: 0,
                owner: String::new(),
                is_gc_managed: true,
                headerless: false,
                is_immutable: false,
                all_fielddescrs: vec![BhFieldSpec {
                    index: 0,
                    field_key: "slot".to_string(),
                    declaring_struct_key: 0,
                    name: "Packed.slot".to_string(),
                    offset: 16,
                    field_size: 8,
                    field_type: majit_ir::value::Type::Int,
                    field_flag: majit_ir::descr::ArrayFlag::Signed,
                    is_field_signed: true,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: 0,
                    is_class_word: Some(false),
                    load_is_acquire: false,
                    store_is_release: false,
                }],
            };
            let mut bytes = Vec::new();
            spec.pack_into(&mut bytes);
            let BhDescr::Size {
                type_id,
                all_fielddescrs,
                owner,
                ..
            } = descr_from_indexed_bytes(&bytes, spec.type_id)
            else {
                panic!("packed size slot must be a Size");
            };
            assert_eq!(type_id, spec.type_id);
            assert!(owner.is_empty());
            assert_eq!(all_fielddescrs.len(), 1);
            assert_eq!(all_fielddescrs[0].field_key(), "slot");

            spec.owner = "INT_TYPE".into();
            spec.vtable = 0x7fff_ff00;
            let mut named = Vec::new();
            spec.pack_into(&mut named);
            let BhDescr::Size {
                owner: named_owner,
                vtable: named_vtable,
                ..
            } = descr_from_indexed_bytes(&named, spec.type_id)
            else {
                panic!("packed size slot must keep owner");
            };
            assert_eq!(named_owner, "INT_TYPE");
            assert_eq!(named_vtable, 0x7fff_ff00);

            let raw = bincode::serialize(&BhDescr::VableField { index: 3 }).unwrap();
            assert!(matches!(
                descr_from_indexed_bytes(&raw, 0),
                BhDescr::VableField { index: 3 }
            ));
        }
        {
            // packed_parent_layouts_match_descr_layout_at
            let mut count = 0usize;
            for_each_packed_parent_layout(|spec| {
                assert_eq!(*descr_layout_at(count), spec);
                count += 1;
            });
            assert_eq!(count, descr_layout_offsets().len() - 1);
            assert!(count > 0, "translation stored no parent layout");
        }
    }

    /// After kind-0 publication, listed `gc_fielddescrs` must skip the
    /// typeptr word. `heaptracker.py all_fielddescrs` drops
    /// `name == 'typeptr'` before building either list.
    /// `rewrite.py handle_malloc_operation` stamps `fielddescr_vtable` at
    /// offset 0 and then `clear_gc_fields` delayed-zeros every
    /// `gc_fielddescrs` offset; a Ref at 0 in that list wipes `ob_type`.
    /// PyFrame listed offsets vs host `offset_of!` live in
    /// `descr.rs pyframe_listed_descr_offsets_match_host_offset_of`.
    #[test]
    fn listed_object_descrs_match_rust_offsets_after_kind0() {
        let _test_gil = crate::TestGilGuard::acquire();
        materialize_gccache_owned_descrs();

        let check_size = |label: &str, descr: majit_ir::DescrRef| {
            let size = descr
                .as_size_descr()
                .unwrap_or_else(|| panic!("{label} SizeDescr"));
            let mut violations = Vec::new();
            if size.all_fielddescrs().iter().any(|fd| fd.is_typeptr()) {
                violations.push(format!("{label}: all_fielddescrs contains typeptr"));
            }
            if size
                .gc_fielddescrs()
                .iter()
                .any(|fd| fd.is_typeptr() || fd.offset() == 0)
            {
                violations.push(format!(
                    "{label}: gc_fielddescrs contains typeptr or offset 0"
                ));
            }
            if let Some(fd) = size.class_word_field() {
                if fd.offset() != pyre_object::pyobject::W_CLASS_OFFSET {
                    violations.push(format!(
                        "{label}: class_word_field offset {} want {}",
                        fd.offset(),
                        pyre_object::pyobject::W_CLASS_OFFSET
                    ));
                }
            } else {
                violations.push(format!("{label}: class_word_field is None"));
            }
            violations
        };

        let mut violations = Vec::new();
        violations.extend(check_size("W_IntObject", crate::descr::w_int_size_descr()));
        violations.extend(check_size(
            "W_ObjectObject",
            crate::descr::w_object_object_size_descr(),
        ));
        violations.extend(check_size(
            "W_ObjectObjectUser",
            crate::descr::w_object_object_user_size_descr(),
        ));
        violations.extend(check_size("PyFrame", crate::descr::pyframe_size_descr()));

        let intval_descr = crate::descr::int_intval_descr();
        let intval = intval_descr.as_field_descr().expect("intval FieldDescr");
        if intval.offset() != pyre_object::INT_INTVAL_OFFSET {
            violations.push(format!(
                "int_intval_descr offset {} want {}",
                intval.offset(),
                pyre_object::INT_INTVAL_OFFSET
            ));
        }
        let map_descr = crate::descr::object_map_descr();
        let map = map_descr.as_field_descr().expect("map FieldDescr");
        let map_offset = std::mem::offset_of!(pyre_object::W_ObjectObject, map);
        if map.offset() != map_offset {
            violations.push(format!(
                "object_map_descr offset {} want {}",
                map.offset(),
                map_offset
            ));
        }
        let storage_descr = crate::descr::object_storage_descr();
        let storage = storage_descr.as_field_descr().expect("storage FieldDescr");
        let storage_offset = std::mem::offset_of!(pyre_object::W_ObjectObject, storage);
        if storage.offset() != storage_offset {
            violations.push(format!(
                "object_storage_descr offset {} want {}",
                storage.offset(),
                storage_offset
            ));
        }

        let user_lazy = crate::descr::w_object_object_user_size_descr();
        let user_key = majit_ir::descr::LLType::Struct(majit_ir::descr::path_hash(
            "objectobject::W_ObjectObjectUser",
        ));
        let user_cached = majit_ir::descr::gc_cache()
            .lock()
            ._cache_size
            .get(&user_key)
            .cloned();
        match user_cached {
            None => violations.push("W_ObjectObjectUser missing from _cache_size".into()),
            Some(cached) => {
                if !std::sync::Arc::ptr_eq(&user_lazy, &cached) {
                    violations.extend(check_size("W_ObjectObjectUser-cache", cached));
                }
            }
        }

        assert!(
            violations.is_empty(),
            "listed descr offsets disagree with the Rust layout:\n  {}",
            violations.join("\n  "),
        );
    }

    /// Every exception realbase allocates its own STRUCT, so the size descr
    /// of its `new_with_vtable` stamps that realbase's type word
    /// (`descr.py get_size_descr`).
    #[test]
    fn each_exception_realbase_allocation_carries_its_own_type_word() {
        use majit_jitcode::jitcode::BhDescr;
        use pyre_object::interp_exceptions::{
            ExcKind, W_EXCEPTION_EXTENDED_SIZE, exc_realbase_pytype,
        };

        let _test_gil = crate::TestGilGuard::acquire();
        materialize_gccache_owned_descrs();
        let allocated: std::collections::HashSet<usize> = (0..descr_count())
            .filter(|&index| {
                matches!(
                    get_descr_by_index(index),
                    Some(BhDescr::Size { size, .. }) if *size == W_EXCEPTION_EXTENDED_SIZE
                )
            })
            .filter_map(|index| Some(descr_ref_at(index)?.as_size_descr()?.vtable()))
            .collect();
        for kind in [
            ExcKind::OSError,
            ExcKind::StopIteration,
            ExcKind::AttributeError,
            ExcKind::SyntaxError,
            ExcKind::SystemExit,
            ExcKind::UnicodeEncodeError,
            ExcKind::UnicodeDecodeError,
            ExcKind::UnicodeTranslateError,
            ExcKind::ImportError,
            ExcKind::NameError,
        ] {
            assert!(
                allocated.contains(&(exc_realbase_pytype(kind) as *const _ as usize)),
                "no size descr allocates {kind:?} with its own type word",
            );
        }
    }

    /// The allocators of the extra-field exceptions stamp the class they
    /// allocate. Asked per body: another body that allocates the right STRUCT
    /// must not hide one that still allocates `W_OSError`'s.
    #[test]
    fn each_exception_allocator_stamps_the_class_it_allocates() {
        use pyre_object::interp_exceptions::{ExcKind, exc_realbase_pytype};

        let _test_gil = crate::TestGilGuard::acquire();
        materialize_gccache_owned_descrs();
        for (name, kind) in [
            (
                "w_unicode_encode_error_allocate",
                ExcKind::UnicodeEncodeError,
            ),
            (
                "w_unicode_decode_error_allocate",
                ExcKind::UnicodeDecodeError,
            ),
            (
                "w_unicode_translate_error_allocate",
                ExcKind::UnicodeTranslateError,
            ),
            ("w_stop_iteration_setup_empty", ExcKind::StopIteration),
            ("w_attribute_error_setup_empty", ExcKind::AttributeError),
            ("w_syntax_error_setup_empty", ExcKind::SyntaxError),
            ("w_system_exit_setup_empty", ExcKind::SystemExit),
        ] {
            let jitcode = named_jitcode(name).unwrap_or_else(|| panic!("{name} has no jitcode"));
            let vtables: Vec<usize> = decoded_ops(&jitcode.code)
                .filter(|op| op.key == "new_with_vtable/d>r")
                .map(|op| {
                    let index =
                        u16::from_le_bytes([jitcode.code[op.pc + 1], jitcode.code[op.pc + 2]]);
                    descr_ref_at(index as usize)
                        .and_then(|descr| Some(descr.as_size_descr()?.vtable()))
                        .expect("new_with_vtable takes a size descr")
                })
                .collect();
            assert_eq!(
                vtables,
                [exc_realbase_pytype(kind) as *const _ as usize],
                "{name} must allocate {kind:?} with its own type word",
            );
        }
    }

    /// A `new_with_vtable` size descr resolves its runtime type word in
    /// one of two ways:
    /// - Spine B (`jtransform.py` `rewrite_op_malloc` -> `heaptracker.py`
    ///   `get_vtable_for_gcstruct` / `descr.py` `get_size_descr`) stores
    ///   `vtable == 0` in `descrs.bin` and resolves `BhDescr::get_vtable()`
    ///   through `GcCache::resolve_struct_vtable` once
    ///   `materialize_gccache_owned_descrs()` has published the declared groups.
    /// - Remaining sentinel-bearing `Size` descrs carry a type-static sentinel
    ///   in `descrs.bin`, which `rebind_type_static_size_vtable` rewrites to
    ///   the live runtime type address during descr-pool load.
    #[test]
    fn loaded_new_with_vtable_size_descr_carries_runtime_int_type() {
        use majit_jitcode::codewriter::assembler::is_type_static_const_sentinel;
        use majit_jitcode::jitcode::BhDescr;

        let _test_gil = crate::TestGilGuard::acquire();
        materialize_gccache_owned_descrs();
        let live_int = &pyre_object::INT_TYPE as *const _ as usize;
        let mut found_int = false;
        let mut found_rebound_vtable = false;
        for index in 0..descr_count() {
            let Some(descr) = get_descr_by_index(index) else {
                continue;
            };
            if let BhDescr::Size { vtable, .. } = descr {
                assert!(
                    !is_type_static_const_sentinel(*vtable),
                    "loaded Size descr {index} retained unrebound type-static sentinel {vtable:#x}",
                );
                if *vtable != 0 {
                    found_rebound_vtable = true;
                }
                if descr.get_vtable() == live_int {
                    found_int = true;
                }
            }
        }
        assert!(
            found_int,
            "a runtime-loaded new_with_vtable Size descr must resolve &INT_TYPE via get_vtable()"
        );
        assert!(
            found_rebound_vtable,
            "sentinel-bearing Size descrs must be rebound to runtime type addresses on load"
        );
    }

    /// `jtransform.py rewrite_op_malloc` emits `new_with_vtable` only for a
    /// STRUCT `heaptracker.py get_vtable_for_gcstruct` answers, and
    /// `rewrite_op_setfield` drops the `typeptr` store on that ground. A size
    /// descr that resolves to no vtable therefore allocates an object whose
    /// class word is never written.
    #[test]
    fn every_new_with_vtable_size_descr_resolves_a_vtable() {
        use majit_jitcode::jitcode::BhDescr;

        let _test_gil = crate::TestGilGuard::acquire();
        materialize_gccache_owned_descrs();
        let mut seen = 0usize;
        let mut missing = std::collections::BTreeSet::new();
        for jc in all_jitcodes() {
            for op in decoded_ops(&jc.code) {
                if op.opname != "new_with_vtable" {
                    continue;
                }
                let index =
                    usize::from(u16::from_le_bytes([jc.code[op.pc + 1], jc.code[op.pc + 2]]));
                let descr = get_descr_by_index(index).expect("new_with_vtable descr");
                assert!(
                    matches!(descr, BhDescr::Size { .. }),
                    "{}: {descr:?}",
                    jc.name
                );
                seen += 1;
                if descr.get_vtable() == 0 {
                    missing.insert(jc.name.clone());
                }
            }
        }
        assert!(seen > 0, "no new_with_vtable in the loaded jitcodes");
        assert!(
            missing.is_empty(),
            "new_with_vtable without a class word in: {missing:?}"
        );
    }

    #[test]
    fn descr_index_kind_matches_each_serialized_entry() {
        let _test_gil = crate::TestGilGuard::acquire();
        let index = descrs_index();
        assert_eq!(index.kinds.len(), descr_count());
        for (i, kind) in index.kinds.iter().copied().enumerate() {
            let expected = match load_descr_uncached(i) {
                BhDescr::Call { .. } | BhDescr::JitCode { .. } => 1,
                BhDescr::Field { .. }
                | BhDescr::Array { .. }
                | BhDescr::InteriorField { .. }
                | BhDescr::Size { .. } => 0,
                BhDescr::Switch { .. }
                | BhDescr::VableField { .. }
                | BhDescr::VableArray { .. } => 2,
            };
            assert_eq!(kind, expected, "descriptor index {i}");
        }
    }

    #[test]
    fn frozen_field_parents_decode_the_canonical_layout_value() {
        let _test_gil = crate::TestGilGuard::acquire();
        let index = descrs_index();
        let layout_count = descr_layout_offsets().len() - 1;
        assert_eq!(index.parent_layouts.len(), descr_count());

        let mut first_parent_by_layout: std::collections::BTreeMap<
            u32,
            std::sync::Arc<majit_jitcode::jitcode::BhSizeSpec>,
        > = std::collections::BTreeMap::new();
        let mut parent_references = 0usize;
        for (slot, &layout_index) in index.parent_layouts.iter().enumerate() {
            let descr = load_descr_uncached(slot);
            if layout_index == u32::MAX {
                if let BhDescr::Field { parent, .. } = descr {
                    assert!(parent.is_none(), "parentless Field slot {slot}");
                }
                continue;
            }

            assert!((layout_index as usize) < layout_count);
            let BhDescr::Field {
                parent: Some(parent),
                ..
            } = descr
            else {
                panic!("layout-bearing descriptor slot {slot} is not a parented Field");
            };
            parent_references += 1;
            if let Some(first) = first_parent_by_layout.get(&layout_index) {
                assert_eq!(
                    first.as_ref(),
                    parent.as_ref(),
                    "layout {layout_index} decoded to different transport values"
                );
            } else {
                first_parent_by_layout.insert(layout_index, parent);
            }
        }

        assert_eq!(first_parent_by_layout.len(), layout_count);
        assert!(
            parent_references > layout_count,
            "fixture must exercise shared parent layouts"
        );
    }

    #[test]
    fn effect_info_mint_index_bounds_each_serialized_entry() {
        let _test_gil = crate::TestGilGuard::acquire();
        let offsets = ei_descr_mint_offsets();
        assert_eq!(offsets.len(), ei_descr_mint_count() + 1);
        for i in 0..ei_descr_mint_count() {
            let entry = load_ei_descr_mint(i);
            assert_ne!(
                entry.ei_index,
                u32::MAX,
                "mint entry {i} is absent from every frozen raw set"
            );
            assert!(offsets[i] < offsets[i + 1], "mint entry {i} is empty");
        }
    }

    #[test]
    fn effect_info_stamp_index_bounds_each_serialized_entry() {
        let _test_gil = crate::TestGilGuard::acquire();
        let offsets = ei_descr_stamp_offsets();
        assert_eq!(offsets.len(), ei_descr_stamp_count() + 1);
        for i in 0..ei_descr_stamp_count() {
            let (_member, ei_index) = load_ei_descr_stamp(i);
            assert_ne!(ei_index, u32::MAX, "stamp entry {i} has no partition");
            assert!(offsets[i] < offsets[i + 1], "stamp entry {i} is empty");
        }
    }

    #[test]
    fn rehydrate_effect_info_consumes_serialized_set_keys() {
        let _test_gil = crate::TestGilGuard::acquire();
        let mut effect_info = majit_ir::EffectInfo::default();
        assert!(effect_info.descr_set_keys.is_some());

        crate::descr::rehydrate_effect_info(&mut effect_info);

        assert!(effect_info.descr_set_keys.is_none());
        assert!(
            effect_info
                ._readonly_descrs_fields
                .as_ref()
                .is_some_and(Vec::is_empty)
        );
        assert!(
            effect_info
                ._write_descrs_fields
                .as_ref()
                .is_some_and(Vec::is_empty)
        );
        assert!(
            effect_info
                ._readonly_descrs_arrays
                .as_ref()
                .is_some_and(Vec::is_empty)
        );
        assert!(
            effect_info
                ._write_descrs_arrays
                .as_ref()
                .is_some_and(Vec::is_empty)
        );
        assert!(
            effect_info
                ._readonly_descrs_interiorfields
                .as_ref()
                .is_some_and(Vec::is_empty)
        );
        assert!(
            effect_info
                ._write_descrs_interiorfields
                .as_ref()
                .is_some_and(Vec::is_empty)
        );
    }

    /// The wire `BhCallDescr.extra_info` is `MOST_GENERAL`; interpret
    /// reads that field after `descr_at`. The loader must join the
    /// interned EffectInfo so extraeffect matches the assembler.
    #[test]
    fn load_runtime_descr_joins_translated_effect_info() {
        let _test_gil = crate::TestGilGuard::acquire();
        rehydrate_build_descr_raw_sets();
        let mut joined = 0usize;
        let mut restored_non_random = 0usize;
        for i in 0..descr_count() {
            let descr = load_runtime_descr(i);
            let Some(bh) = descr.as_bh_descr() else {
                continue;
            };
            let calldescr = match bh {
                BhDescr::Call { calldescr } | BhDescr::JitCode { calldescr, .. } => calldescr,
                _ => continue,
            };
            let Some(id) = calldescr.translated_effect_info_id else {
                continue;
            };
            let expected = majit_ir::effectinfo::translated_effect_info(id)
                .unwrap_or_else(|| panic!("missing interned EffectInfo {id} for descr {i}"));
            assert_eq!(
                calldescr.extra_info.extraeffect,
                expected.get().extraeffect,
                "descr {i} extraeffect did not join translated EffectInfo {id}",
            );
            joined += 1;
            if calldescr.extra_info.extraeffect != majit_ir::descr::ExtraEffect::RandomEffects {
                restored_non_random += 1;
            }
        }
        assert!(joined > 0, "fixture must contain translated CallDescrs");
        assert!(
            restored_non_random > 0,
            "fixture must restore at least one non-RandomEffects extraeffect; \
             otherwise interpret would still treat every residual as may_force"
        );
    }

    /// The build-time descr pool must name the same bytes `offset_of!` does.
    ///
    /// The pool is serialised by `build.rs` from `majit-translate`'s layout
    /// model, which sizes a pointer from `CARGO_CFG_TARGET_POINTER_WIDTH` and
    /// takes exact offsets from the Charon layout Charon resolved for the
    /// build's `TARGET`.  Both used to be fixed to the extraction host's
    /// 64-bit layout, so on a 32-bit target every offset past the first
    /// pointer field named the wrong bytes: the orthodox `w_list_append`
    /// sub-walk, the one production consumer that resolves its `d` operands
    /// through this pool, folded its subclass test on garbage, walked the
    /// dead `switch_to_object_strategy` leg, executed that leg's residuals
    /// against the live list, and aborted — dropping the in-flight `FOR_ITER`
    /// item with it (`bench/synth/delete_negative_open_slice_hot.py` then
    /// ran one loop iteration short).
    ///
    /// These two fields are exactly the ones that sub-walk reads, and both
    /// sit past a pointer, so they move between 64- and 32-bit targets.
    ///
    /// The owners are spelled with their crate-stripped module path, which is
    /// how the mint records them: a field descriptor's owner goes through
    /// `canonical_struct_name`, so two structs sharing a leaf but declared in
    /// different modules stay apart in the pool. Passing the bare leaf here
    /// matches nothing at all rather than matching loosely.
    #[test]
    fn build_time_offset_matches_runtime_layout() {
        let _test_gil = crate::TestGilGuard::acquire();
        for (owner, name, runtime) in [
            (
                "pyobject::PyObject",
                "w_class",
                std::mem::offset_of!(pyre_object::pyobject::PyObject, w_class),
            ),
            (
                "pyobject::PyType",
                "instantiate",
                std::mem::offset_of!(pyre_object::pyobject::PyType, instantiate),
            ),
        ] {
            let Some(built) = build_time_field_offset(owner, name) else {
                panic!("build-time descr pool carries no `{owner}.{name}` field slot");
            };
            assert_eq!(
                built, runtime,
                "build-time descr pool places `{owner}.{name}` at {built}, \
                 but this target's layout puts it at {runtime}",
            );
        }
    }

    /// Every key in build-observed `pipeline.insns` that ALSO appears in
    /// the canonical universe (`majit_jitcode::insns::
    /// {wellknown_bh_insns, extension_insns}`) must carry the
    /// matching reserved byte.  Translator-only keys allocated by
    /// `Assembler::get_opnum`'s `setdefault` fallback (`assembler.py`
    /// parity) may live in any non-reserved byte, including gaps below
    /// the canonical high-water byte, and are permitted in
    /// pipeline.insns without a canonical entry.
    /// This regression test guards against build-time/runtime drift on
    /// the bytes the runtime walker actually dispatches (canonical
    /// keys), without locking out the upstream-shaped dynamic-byte
    /// allocator for transient codewriter helpers.
    #[test]
    fn pipeline_insns_canonical_keys_match_canonical_bytes() {
        let _test_gil = crate::TestGilGuard::acquire();
        let observed = insns_opname_to_byte();
        let mut canonical: HashMap<String, u8> = majit_jitcode::insns::wellknown_bh_insns()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        for (k, v) in majit_jitcode::insns::extension_insns() {
            assert!(
                canonical.insert(k.to_string(), v).is_none(),
                "duplicate opname {k:?} between wellknown_bh_insns() and \
                 extension_insns()",
            );
        }
        for (key, &observed_byte) in observed.iter() {
            if let Some(canonical_byte) = canonical.get(key).copied() {
                assert_eq!(
                    canonical_byte, observed_byte,
                    "pipeline.insns assigned byte {observed_byte} to \
                     canonical key {key:?} but the canonical table has \
                     byte {canonical_byte} — the build-time and runtime \
                     byte tables have drifted",
                );
            } else {
                assert!(
                    !majit_jitcode::insns::is_reserved_opcode_byte(observed_byte),
                    "pipeline.insns key {key:?} is absent from \
                     wellknown_bh_insns() ∪ extension_insns() but \
                     was assigned reserved byte {observed_byte}; \
                     translator-only dynamic bytes must not collide with \
                     canonical/extension opcodes",
                );
            }
        }
    }

    #[test]
    fn index_queries_do_not_decode_jitcode_bodies() {
        let _test_gil = crate::TestGilGuard::acquire();
        let count = jitcode_count();
        assert!(compute_named_jitcode_index("__missing_jitcode_name__").is_none());
        assert_eq!(jitcode_count(), count);
        assert!(get_jitcode_by_index(0).is_some());
        assert!(JITCODE_CELLS[0].get().is_some());
    }

    #[test]
    fn peek_jitcode_ref_does_not_decode_an_unpublished_cell() {
        let _test_gil = crate::TestGilGuard::acquire();
        crate::run_in_child(|| {
            let index = (0..jitcode_count())
                .rev()
                .find(|&i| peek_jitcode_ref_by_index(i).is_none())
                .expect("an unpublished cell");
            assert!(
                peek_jitcode_ref_by_index(index).is_none(),
                "peek must not publish cell {index}"
            );
        });
    }

    #[test]
    fn build_time_jitcode_identity_is_shared_across_threads() {
        let _test_gil = crate::TestGilGuard::acquire();
        let here = Arc::as_ptr(get_jitcode_ref_by_index(0).unwrap()) as usize;
        let blocked = majit_gc::gc_sync::before_external_block();
        let there = std::thread::spawn(|| {
            let _test_gil = crate::TestGilGuard::acquire();
            Arc::as_ptr(get_jitcode_ref_by_index(0).unwrap()) as usize
        })
        .join()
        .unwrap();
        drop(blocked);
        assert_eq!(there, here);
    }

    #[test]
    fn deserializes_jitcodes_without_error() {
        let _test_gil = crate::TestGilGuard::acquire();
        let jitcodes = all_jitcodes();
        assert!(!jitcodes.is_empty(), "expected at least one jitcode");
    }

    #[test]
    fn canonical_runtime_wrapper_identity_is_shared_across_threads() {
        let _test_gil = crate::TestGilGuard::acquire();
        let first = get_runtime_jitcode_by_index(0).expect("first canonical runtime JitCode");
        let blocked = majit_gc::gc_sync::before_external_block();
        let second = std::thread::spawn(|| {
            let _test_gil = crate::TestGilGuard::acquire();
            get_runtime_jitcode_by_index(0).expect("first canonical runtime JitCode on child")
        })
        .join()
        .unwrap();
        drop(blocked);
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn pathed_lookup_is_the_process_wide_callcontrol_dict() {
        let _test_gil = crate::TestGilGuard::acquire();
        let path = jitcode_index()
            .paths
            .iter()
            .find_map(|path| {
                let path = path.as_ref()?;
                (path.specialization == GraphSpecialization::Regular).then(|| path.canonical_key())
            })
            .expect("at least one Regular graph-backed JitCode");
        let first = pathed_runtime_jitcode_cached(&path).expect("canonical path");
        let again = pathed_runtime_jitcode_cached(&path).expect("same path again");
        let lookup = path.clone();
        let blocked = majit_gc::gc_sync::before_external_block();
        let other = std::thread::spawn(move || {
            let _test_gil = crate::TestGilGuard::acquire();
            pathed_runtime_jitcode_cached(&lookup).expect("canonical path on another thread")
        })
        .join()
        .unwrap();
        drop(blocked);
        assert!(Arc::ptr_eq(&first, &again));
        assert!(Arc::ptr_eq(&first, &other));
        assert_eq!(
            compute_pathed_jitcode_index(&path),
            jitcode_index().paths.iter().position(|candidate| {
                candidate.as_ref().is_some_and(|p| {
                    p.specialization == GraphSpecialization::Regular && p.canonical_key() == path
                })
            })
        );
        assert!(pathed_runtime_jitcode_cached("__missing_jitcode_path__").is_none());
        assert!(compute_pathed_jitcode_index("").is_none());
        // Portal `hint_access_directly` can mint only `(AccessDirect, None)`
        // (`description.py FunctionDesc.cachedgraph`). Regular-first lookup
        // still finds that graph.
        let ad_only = jitcode_index()
            .paths
            .iter()
            .enumerate()
            .find_map(|(i, path)| {
                let path = path.as_ref()?;
                if path.specialization != GraphSpecialization::AccessDirect {
                    return None;
                }
                let key = path.canonical_key();
                lookup_pathed_jitcode_index(PATHED_JITCODE_REGULAR, &key)
                    .is_none()
                    .then_some((key, i))
            });
        if let Some((key, idx)) = ad_only {
            assert_eq!(compute_pathed_jitcode_index(&key), Some(idx));
        }
    }

    #[test]
    fn pathed_tables_match_frozen_paths_and_aliases() {
        let _test_gil = crate::TestGilGuard::acquire();
        let index = jitcode_index();
        assert_eq!(JITCODE_ARCHIVE_OFFSETS, index.offsets.as_slice());
        assert_eq!(
            JITCODE_REACHABLE_SYMBOLIC_RESIDUALS,
            index.reachable_symbolic_residuals.as_slice()
        );
        assert_eq!(
            JITCODE_REACHABLE_SYMBOLIC_OFFSETS,
            index.reachable_symbolic_offsets.as_slice()
        );
        assert_eq!(
            JITCODE_REACHABLE_SYMBOLIC_VISITED,
            index.reachable_symbolic_visited.as_slice()
        );
        assert_eq!(JITCODE_PATH_DISPLAY_NAMES.len(), index.paths.len());
        for (i, path) in index.paths.iter().enumerate() {
            let expected = path.as_ref().map(|p| p.display_name()).unwrap_or_default();
            assert_eq!(JITCODE_PATH_DISPLAY_NAMES[i], expected, "{i}");
        }
        assert_eq!(
            JITCODE_INHERITED_TRAIT_DEFAULTS.len(),
            index.inherited_trait_defaults.len()
        );
        for (i, (a, b, c)) in index.inherited_trait_defaults.iter().enumerate() {
            assert_eq!(
                JITCODE_INHERITED_TRAIT_DEFAULTS[i],
                (a.as_str(), b.as_str(), c.as_str()),
                "{i}"
            );
        }
        assert_eq!(JITCODE_ALIAS_OFFSETS.len(), index.names.len() + 1);
        for i in 0..index.names.len() {
            let expected: Vec<String> = index
                .alias_groups
                .get(i)
                .map(|aliases| aliases.iter().map(|alias| alias.display_name()).collect())
                .unwrap_or_default();
            let start = JITCODE_ALIAS_OFFSETS[i] as usize;
            let end = JITCODE_ALIAS_OFFSETS[i + 1] as usize;
            let got = &JITCODE_ALIAS_DISPLAY_NAMES[start..end];
            assert_eq!(got.len(), expected.len(), "{i}");
            for (got_name, expected_name) in got.iter().zip(expected.iter()) {
                assert_eq!(*got_name, expected_name.as_str(), "{i}");
            }
        }
        for (i, path) in index.paths.iter().enumerate() {
            if let Some(path) = path {
                assert_eq!(
                    lookup_pathed_jitcode_index(
                        pathed_jitcode_table(path.specialization),
                        &path.canonical_key()
                    ),
                    Some(i),
                    "{}",
                    path.display_name()
                );
            }
            if let Some(aliases) = index.alias_groups.get(i) {
                for alias in aliases {
                    assert_eq!(
                        lookup_pathed_jitcode_index(
                            pathed_jitcode_table(alias.specialization),
                            &alias.canonical_key()
                        ),
                        Some(i),
                        "{}",
                        alias.display_name()
                    );
                }
            }
        }
    }

    #[test]
    fn named_index_matches_frozen_names() {
        let _test_gil = crate::TestGilGuard::acquire();
        let index = jitcode_index();
        let mut expected: std::collections::BTreeMap<&str, u32> = std::collections::BTreeMap::new();
        for (i, name) in index.names.iter().enumerate() {
            let i = u32::try_from(i).expect("jitcode index exceeds u32");
            expected
                .entry(name.as_str())
                .and_modify(|existing| *existing = u32::MAX)
                .or_insert(i);
        }
        assert_eq!(JITCODE_NAME_INDEX.len(), expected.len());
        for pair in JITCODE_NAME_INDEX.windows(2) {
            assert!(pair[0].0 < pair[1].0, "{} vs {}", pair[0].0, pair[1].0);
        }
        for &(name, value) in JITCODE_NAME_INDEX {
            assert_eq!(expected.get(name).copied(), Some(value), "{name}");
            if value == u32::MAX {
                continue;
            }
            assert_eq!(compute_named_jitcode_index(name), Some(value as usize));
        }
        for (name, value) in expected {
            let found = JITCODE_NAME_INDEX
                .binary_search_by(|&(k, _)| k.cmp(name))
                .ok()
                .map(|i| JITCODE_NAME_INDEX[i].1);
            assert_eq!(found, Some(value), "{name}");
        }
    }

    #[test]
    fn pathed_index_resolves_graphstore_aliases_to_one_jitcode() {
        let _test_gil = crate::TestGilGuard::acquire();
        let index = jitcode_index();
        let (i, harvest, alias) = index
            .paths
            .iter()
            .enumerate()
            .find_map(|(i, path)| {
                let harvest = path.as_ref()?;
                if harvest.specialization != GraphSpecialization::Regular {
                    return None;
                }
                let alias = index.alias_groups.get(i)?.iter().find(|alias| {
                    alias.specialization == GraphSpecialization::Regular
                        && alias.canonical_key() != harvest.canonical_key()
                })?;
                Some((i, harvest.canonical_key(), alias.canonical_key()))
            })
            .expect("at least one Regular graph with a distinct GraphStore alias");
        assert_eq!(compute_pathed_jitcode_index(&harvest), Some(i));
        assert_eq!(compute_pathed_jitcode_index(&alias), Some(i));
    }

    #[test]
    fn call_trace_index_is_the_regular_execute_frame_helper() {
        let _test_gil = crate::TestGilGuard::acquire();
        let idx = call_trace_jitcode_index()
            .expect("generated `call_trace` jitcode must be in the build-time table");
        let path = jitcode_index().paths[idx]
            .as_ref()
            .expect("call_trace is a Regular graph-backed JitCode");
        assert_eq!(
            path.canonical_key(),
            "executioncontext::ExecutionContext::call_trace"
        );
        assert_eq!(path.specialization, GraphSpecialization::Regular);
    }

    /// `eval_frame_plain_with_resume` is `pyframe.py execute_frame`. The
    /// outer-try IIFE body (`call_mut`) is an ordinary function graph
    /// (`rpbc.py` `FunctionReprBase.call`); the execute_frame jitcode
    /// Regular-`inline_call`s it, then `call_trace`, when
    /// `jtransform.py` `handle_regular_call` / `policy.py`
    /// `look_inside_graph` allow.
    #[test]
    fn eval_frame_plain_with_resume_regular_inline_calls_call_trace() {
        let _test_gil = crate::TestGilGuard::acquire();
        let call_trace_idx = call_trace_jitcode_index()
            .expect("generated `call_trace` jitcode must be in the build-time table");
        let roots: Vec<usize> = jitcode_index()
            .paths
            .iter()
            .enumerate()
            .filter_map(|(i, path)| {
                let path = path.as_ref()?;
                if path.specialization != GraphSpecialization::Regular {
                    return None;
                }
                matches!(
                    path.segments.last().map(String::as_str),
                    Some("eval_frame_plain_with_resume" | "execute_frame")
                )
                .then_some(i)
            })
            .collect();
        assert!(
            !roots.is_empty(),
            "expected a Regular execute_frame / eval_frame_plain_with_resume jitcode"
        );
        let mut seen = std::collections::BTreeSet::new();
        let mut work = roots;
        let mut found = false;
        while let Some(idx) = work.pop() {
            if !seen.insert(idx) {
                continue;
            }
            if idx == call_trace_idx {
                found = true;
                break;
            }
            let Some(jc) = get_jitcode_by_index(idx) else {
                continue;
            };
            let runtime = get_runtime_jitcode_by_index(idx);
            for op in decoded_ops(&jc.code) {
                if !op.opname.starts_with("inline_call") {
                    continue;
                }
                let Some(descr_idx) = decoded_op_descr_index(&jc.code, &op) else {
                    continue;
                };
                let descr_idx = descr_idx as usize;
                let callee = runtime
                    .as_ref()
                    .and_then(|frame| frame.descr_at(descr_idx))
                    .and_then(|descr| descr.as_jitcode_exec())
                    .map(|callee| callee.index())
                    .or_else(|| {
                        descr_ref_table()
                            .at(descr_idx)
                            .and_then(|descr| descr.as_jitcode_descr().map(|jc| jc.jitcode_index()))
                    })
                    .or_else(|| match get_descr_by_index(descr_idx) {
                        Some(BhDescr::JitCode { jitcode_index, .. }) => Some(*jitcode_index),
                        _ => None,
                    });
                if let Some(callee) = callee {
                    work.push(callee);
                }
            }
        }
        assert!(
            found,
            "execute_frame jitcode chain must Regular-inline_call \
             executioncontext::ExecutionContext::call_trace"
        );
    }

    /// `pyframe.py execute_frame` sets `got_exception = True`, clears it
    /// once `return_trace` has run, and `finally: leave(self, w_exitvalue,
    /// got_exception)`. The try body is inline in
    /// `eval_frame_plain_with_resume`, so `got_exception` is one int
    /// register: every `ExecutionContext::leave` call takes it. A path passes
    /// `0` if `err` is `None` after `return_trace`, and `1` otherwise; it is
    /// never `None` when `return_trace` raised. The test follows the jumps,
    /// because `constfold.py` puts the constants on the links and the order
    /// of the blocks says nothing. `err` is the error a path makes before
    /// `return_trace`, or else what it tests last there unless
    /// `return_trace` takes that value, and is followed from there to its
    /// next test.
    ///
    /// `ExecutionContext.leave` has no `@jit.dont_look_inside`;
    /// `policy.look_inside_graph` looks inside it, so the call is an
    /// `inline_call_*` of that jitcode. A residual `FnAddr` form is still
    /// accepted when the codewriter residualizes the same graph.
    #[test]
    fn eval_frame_plain_with_resume_leave_takes_cleared_got_exception() {
        let _test_gil = crate::TestGilGuard::acquire();
        use majit_jitcode::jitcode::ConstIRelocKind;
        let idx = jitcode_index()
            .paths
            .iter()
            .position(|path| {
                path.as_ref().is_some_and(|path| {
                    path.specialization == GraphSpecialization::Regular
                        && path.segments.last().map(String::as_str)
                            == Some("eval_frame_plain_with_resume")
                })
            })
            .expect("expected a Regular eval_frame_plain_with_resume jitcode");
        let jc = get_jitcode_by_index(idx).expect("eval_frame_plain_with_resume jitcode");
        let runtime = get_runtime_jitcode_by_index(idx);
        let fnaddr_consts: std::collections::HashMap<usize, String> = jc
            .reloc_consts_i
            .iter()
            .filter_map(|desc| match &desc.kind {
                ConstIRelocKind::FnAddr { path, .. } => {
                    Some((desc.constants_i_index, path.to_string()))
                }
                _ => None,
            })
            .collect();
        let inline_callee_index = |op: &DecodedOp| -> Option<usize> {
            let descr_idx = decoded_op_descr_index(&jc.code, op)? as usize;
            runtime
                .as_ref()
                .and_then(|frame| frame.descr_at(descr_idx))
                .and_then(|descr| descr.as_jitcode_exec())
                .map(|callee| callee.index())
                .or_else(|| {
                    descr_ref_table()
                        .at(descr_idx)
                        .and_then(|descr| descr.as_jitcode_descr().map(|jc| jc.jitcode_index()))
                })
                .or_else(|| match get_descr_by_index(descr_idx) {
                    Some(BhDescr::JitCode { jitcode_index, .. }) => Some(*jitcode_index),
                    _ => None,
                })
        };
        let inline_callee_path = |op: &DecodedOp| -> Option<String> {
            let callee = inline_callee_index(op)?;
            jitcode_index()
                .paths
                .get(callee)
                .and_then(|path| path.as_ref())
                .map(|path| path.display_name())
        };
        let regs_i = vec![0i64; 4096];
        let regs_r = vec![0i64; 4096];
        let regs_f = vec![0i64; 4096];
        let regs = RegisterFileView {
            registers_i: &regs_i,
            registers_r: &regs_r,
            registers_f: &regs_f,
        };
        let n_i = jc.c_num_regs_i;
        let ops: Vec<_> = decoded_ops(&jc.code)
            .filter_map(|decoded| resolve_op_at(&jc.code, decoded.pc, regs))
            .collect();
        let int_const = |operand: &ResolvedOperand| match operand {
            ResolvedOperand::ConstByte { byte } => Some(*byte as i64),
            ResolvedOperand::IntReg { reg, .. } if *reg >= n_i => {
                jc.constants_i.get((*reg - n_i) as usize).copied()
            }
            _ => None,
        };
        let take_got_exception = |op: &ResolvedOp| -> u8 {
            let Some(ResolvedOperand::IntList(ints)) = op
                .operands
                .iter()
                .find(|operand| matches!(operand, ResolvedOperand::IntList(_)))
            else {
                panic!("leave call must have an int-arg list; op={:?}", op.decoded);
            };
            assert_eq!(
                ints.len(),
                1,
                "leave call must pass got_exception as its one int arg; op={:?}",
                op.decoded
            );
            assert!(
                ints[0].0 < n_i,
                "leave got_exception must be a register, not a constant; op={:?}",
                op.decoded
            );
            ints[0].0
        };
        let callee_path = |i: usize| -> Option<String> {
            let op = &ops[i];
            if op.decoded.opname.starts_with("inline_call") {
                return inline_callee_path(&op.decoded);
            }
            if !op.decoded.opname.starts_with("residual_call") {
                return None;
            }
            let Some(ResolvedOperand::IntReg { reg: fnaddr, .. }) = op.operands.first() else {
                return None;
            };
            let constant = |reg: u8| {
                fnaddr_consts
                    .get(&(reg.checked_sub(n_i)? as usize))
                    .cloned()
            };
            if *fnaddr >= n_i {
                return constant(*fnaddr);
            }
            let copy = ops[..i].iter().rev().find(
                |prev| matches!(prev.result, Some(ResolvedResult::Int { reg }) if reg == *fnaddr),
            )?;
            match copy.operands.first() {
                Some(ResolvedOperand::IntReg { reg, .. }) if copy.decoded.opname == "int_copy" => {
                    constant(*reg)
                }
                _ => None,
            }
        };
        let mut got_exception_regs = std::collections::HashSet::new();
        let mut leave_sites: Vec<(usize, &'static str, String)> = Vec::new();
        let mut return_trace_sites = std::collections::HashSet::new();
        for (i, op) in ops.iter().enumerate() {
            let Some(path) = callee_path(i) else {
                continue;
            };
            if path.ends_with("ExecutionContext::return_trace") {
                return_trace_sites.insert(op.decoded.pc);
            } else if path.ends_with("ExecutionContext::leave") {
                got_exception_regs.insert(take_got_exception(op));
                leave_sites.push((op.decoded.pc, op.decoded.opname, path));
            }
        }
        if leave_sites.is_empty() {
            let inline_callees: Vec<(usize, &str, Option<String>)> = ops
                .iter()
                .filter(|op| op.decoded.opname.starts_with("inline_call"))
                .map(|op| {
                    (
                        op.decoded.pc,
                        op.decoded.opname,
                        inline_callee_path(&op.decoded),
                    )
                })
                .collect();
            let residual_ops: Vec<(usize, &str)> = ops
                .iter()
                .filter(|op| op.decoded.opname.starts_with("residual_call"))
                .map(|op| (op.decoded.pc, op.decoded.opname))
                .collect();
            let fnaddrs: Vec<_> = jc
                .reloc_consts_i
                .iter()
                .filter_map(|desc| match &desc.kind {
                    ConstIRelocKind::FnAddr { path, .. } => Some(path.as_str()),
                    _ => None,
                })
                .filter(|path| path.contains("leave"))
                .collect();
            panic!(
                "eval_frame_plain_with_resume must call ExecutionContext::leave \
                 (inline_call of that jitcode, or residual FnAddr); \
                 leave_fnaddrs={fnaddrs:?} inline_callees={inline_callees:?} \
                 residual_ops={residual_ops:?}"
            );
        }
        assert_eq!(
            got_exception_regs.len(),
            1,
            "every ExecutionContext::leave call must take the same got_exception \
             register, got {got_exception_regs:?} sites={leave_sites:?}"
        );
        let got_exception = *got_exception_regs.iter().next().unwrap();
        assert!(
            !return_trace_sites.is_empty(),
            "eval_frame_plain_with_resume must call ExecutionContext::return_trace"
        );
        let by_pc: std::collections::HashMap<usize, &ResolvedOp> =
            ops.iter().map(|op| (op.decoded.pc, op)).collect();
        let by_pc_callee = |pc: usize| {
            let i = ops.iter().position(|op| op.decoded.pc == pc)?;
            callee_path(i)
        };
        let n_r = jc.c_num_regs_r;
        // Whether a ref operand is null, as far as the path knows it.
        let is_null = |nulls: &std::collections::BTreeMap<u8, bool>, op: &ResolvedOp| {
            let Some(ResolvedOperand::RefReg { reg, .. }) = op.operands.first() else {
                return None;
            };
            match reg.checked_sub(n_r) {
                Some(slot) => jc
                    .constants_r
                    .get(slot as usize)
                    .map(|slot| slot.get() == 0),
                None => nulls.get(reg).copied(),
            }
        };
        #[derive(Clone, PartialEq, Eq, Hash)]
        struct State {
            // `None` is a value other than a constant.
            got_exception: Option<i64>,
            nulls: std::collections::BTreeMap<u8, bool>,
            returned: bool,
            return_trace_raised: bool,
            // Whether `err` is `None`, and the ref registers with it. Before
            // `return_trace` it is the value that was tested last.
            err_is_none: Option<bool>,
            err: std::collections::BTreeSet<u8>,
            // The fields `err` was stored into: a base register and a descr.
            err_fields: std::collections::BTreeSet<(u8, u16)>,
            // The int registers with the depth of the shadow stack and with
            // the slot of the root of `err`.
            stack_len: Option<u8>,
            err_slots: std::collections::BTreeSet<u8>,
            // The outcome of `err.is_none()` after `return_trace`.
            completed: Option<bool>,
        }
        let mut at_leave = std::collections::BTreeSet::new();
        let mut seen = std::collections::HashSet::new();
        let start = State {
            got_exception: None,
            nulls: Default::default(),
            returned: false,
            return_trace_raised: false,
            err_is_none: None,
            err: Default::default(),
            err_fields: Default::default(),
            stack_len: None,
            err_slots: Default::default(),
            completed: None,
        };
        let mut work = vec![(0usize, start)];
        while let Some((pc, state)) = work.pop() {
            if pc >= jc.code.len() || !seen.insert((pc, state.clone())) {
                continue;
            }
            if leave_sites.iter().any(|(site, ..)| *site == pc) {
                assert!(
                    !state.returned || state.completed.is_some(),
                    "a path from return_trace to leave at {pc} does not test err"
                );
                at_leave.insert((
                    state.return_trace_raised,
                    state.completed == Some(true),
                    state.got_exception,
                ));
                continue;
            }
            let op = by_pc[&pc];
            let opname = op.decoded.opname;
            let is_return_trace = return_trace_sites.contains(&pc);
            // `handle_exception_in_frame`: the result is not written.
            if !matches!(opname, "live" | "catch_exception" | "goto")
                && let Some(handler) = landing_catch_handler_pc(&jc.code, op.decoded.next_pc)
                    .expect("a whole catch_exception")
            {
                let mut raised = state.clone();
                if is_return_trace {
                    raised.returned = true;
                    raised.return_trace_raised = true;
                    // `err = Some(rt_err)`, once the handler has made it.
                    raised.err_is_none = Some(false);
                    raised.err.clear();
                    raised.err_fields.clear();
                    raised.err_slots.clear();
                }
                work.push((handler, raised));
            }
            let mut next = state;
            next.returned |= is_return_trace;
            // The value tested last was `w_exitvalue`, which `return_trace`
            // takes. A path with one has no error.
            if is_return_trace
                && op.operands.iter().any(|operand| {
                    matches!(operand, ResolvedOperand::RefList(refs)
                        if refs.iter().any(|(reg, _)| next.err.contains(reg)))
                })
            {
                next.err.clear();
                next.err_fields.clear();
                next.err_slots.clear();
                next.err_is_none = Some(true);
            }
            let callee = by_pc_callee(pc).unwrap_or_default();
            let int_arg = op.operands.iter().find_map(|operand| match operand {
                ResolvedOperand::IntList(ints) => Some(ints.first()?.0),
                _ => None,
            });
            let ref_arg = op.operands.iter().find_map(|operand| match operand {
                ResolvedOperand::RefList(refs) => Some(refs.first()?.0),
                _ => None,
            });
            let is_pin_of_err = callee.ends_with("gc_roots::pin_root")
                && ref_arg.is_some_and(|reg| next.err.contains(&reg));
            if callee.ends_with("gc_roots::pin_root") {
                let slot = next.stack_len.take();
                next.err_slots.extend(slot.filter(|_| is_pin_of_err));
            }
            if opname.contains("_call_") {
                next.err_fields.clear();
            }
            let field = op.operands.iter().find_map(|operand| match operand {
                ResolvedOperand::DescrIdx { index, .. } => Some(*index),
                _ => None,
            });
            match op.result {
                Some(ResolvedResult::Int { reg }) => {
                    next.err_slots.remove(&reg);
                    if callee.ends_with("gc_roots::shadow_stack_len") {
                        next.stack_len = Some(reg);
                    } else if next.stack_len == Some(reg) {
                        next.stack_len = None;
                    }
                    if reg == got_exception {
                        next.got_exception = (opname == "int_copy")
                            .then(|| op.operands.first().and_then(int_const))
                            .flatten();
                    }
                }
                Some(ResolvedResult::Ref { reg }) => {
                    // `PyError::raw` and `PyError::from_raw` hand the word on.
                    let is_rewrap =
                        callee.ends_with("PyError::raw") || callee.ends_with("PyError::from_raw");
                    let source = match op.operands.first() {
                        Some(ResolvedOperand::RefReg { reg, .. }) => Some(*reg),
                        _ if is_rewrap => ref_arg,
                        _ => None,
                    };
                    // It returns a `PyError`, not an `Option`.
                    let is_new_error = callee.ends_with("PyError::from_exc_object");
                    // The error of a handler in front of `return_trace`.
                    if is_new_error && !next.returned {
                        next.err.clear();
                        next.err_fields.clear();
                        next.err_slots.clear();
                        next.err_is_none = Some(false);
                    }
                    let is_err = match opname {
                        _ if is_rewrap => source.is_some_and(|reg| next.err.contains(&reg)),
                        "ref_copy" => {
                            // A folded `err` is the constant `None`.
                            let is_constant = source.is_some_and(|reg| reg >= n_r);
                            source.is_some_and(|reg| next.err.contains(&reg))
                                || is_constant
                                    && next.err_is_none == Some(true)
                                    && is_null(&next.nulls, op) == Some(true)
                        }
                        "getfield_gc_r" | "getfield_gc_r_pure" => source
                            .zip(field)
                            .is_some_and(|field| next.err_fields.contains(&field)),
                        _ if callee.ends_with("gc_roots::shadow_stack_get") => {
                            int_arg.is_some_and(|reg| next.err_slots.contains(&reg))
                        }
                        _ => {
                            is_pin_of_err
                                || is_new_error && (!next.returned || next.return_trace_raised)
                        }
                    };
                    let null = match opname {
                        _ if is_err => next.err_is_none,
                        _ if is_rewrap => source.and_then(|reg| next.nulls.get(&reg).copied()),
                        "ref_copy" => is_null(&next.nulls, op),
                        "new" => Some(false),
                        _ => is_new_error.then_some(false),
                    };
                    next.err_fields.retain(|(base, _)| *base != reg);
                    if is_err {
                        next.err.insert(reg);
                    } else {
                        next.err.remove(&reg);
                    }
                    match null {
                        Some(null) => next.nulls.insert(reg, null),
                        None => next.nulls.remove(&reg),
                    };
                }
                _ => {}
            }
            if let (
                "setfield_gc_r",
                [
                    ResolvedOperand::RefReg { reg: base, .. },
                    ResolvedOperand::RefReg { reg: value, .. },
                    ..,
                ],
            ) = (opname, &op.operands[..])
            {
                let field = field.expect("the descr of a setfield");
                // Another register may have the same object.
                next.err_fields.retain(|(_, other)| *other != field);
                if next.err.contains(value) {
                    next.err_fields.insert((*base, field));
                }
            }
            if let "goto_if_not_ptr_iszero" | "goto_if_not_ptr_nonzero" = opname {
                let [
                    ResolvedOperand::RefReg { reg, .. },
                    ResolvedOperand::Label { target },
                ] = op.operands[..]
                else {
                    panic!("operands of {:?}", op.decoded);
                };
                let known = is_null(&next.nulls, op);
                for null in [false, true] {
                    if known.is_some_and(|known| known != null) {
                        continue;
                    }
                    let mut branch = next.clone();
                    branch.nulls.insert(reg, null);
                    if !branch.returned {
                        branch.err_is_none = Some(null);
                        branch.err = [reg].into();
                        branch.err_fields.clear();
                        branch.err_slots.clear();
                    } else if branch.err.contains(&reg) && branch.completed.is_none() {
                        branch.completed = Some(null);
                    }
                    let falls_through = null == (opname == "goto_if_not_ptr_iszero");
                    let to = if falls_through {
                        op.decoded.next_pc
                    } else {
                        target
                    };
                    work.push((to, branch));
                }
                continue;
            }
            // `bhimpl_catch_exception` does nothing.
            if opname != "catch_exception" {
                for operand in &op.operands {
                    if let ResolvedOperand::Label { target } = operand {
                        work.push((*target, next.clone()));
                    }
                }
            }
            if opname == "switch" {
                let arms =
                    switch_resume_arm_targets(&jc.code, &op.decoded).expect("the arms of a switch");
                work.extend(arms.into_iter().map(|arm| (arm, next.clone())));
            }
            if !matches!(
                opname,
                "goto"
                    | "int_return"
                    | "ref_return"
                    | "float_return"
                    | "void_return"
                    | "raise"
                    | "reraise"
                    | "unreachable"
                    | "abort"
                    | "abort_permanent"
            ) {
                work.push((op.decoded.next_pc, next));
            }
        }
        assert_eq!(
            at_leave,
            [
                (false, false, Some(1)),
                (false, true, Some(0)),
                (true, false, Some(1)),
            ]
            .into(),
            "(return_trace raised, err is None after it, got_exception) at the leave calls; \
             sites={leave_sites:?}"
        );
    }

    #[test]
    fn match_signature_index_is_the_regular_binder_helper() {
        let idx = compute_pathed_jitcode_index("argument::Arguments::match_signature")
            .expect("generated `match_signature` jitcode must be in the build-time table");
        let path = jitcode_index().paths[idx]
            .as_ref()
            .expect("match_signature is a Regular graph-backed JitCode");
        assert_eq!(path.canonical_key(), "argument::Arguments::match_signature");
        assert_eq!(path.specialization, GraphSpecialization::Regular);
        let jc = get_jitcode_by_index(idx).expect("match_signature body");
        let classes = jc.calldescr().arg_classes.as_str();
        assert_eq!(
            classes, "rrrirri",
            "MATCH_SIGNATURE_DESCENT zip-splits mixed args by this ABI"
        );
    }

    /// `Arguments::from_lists` allocates the struct and stores its three
    /// lists with `setfield_gc_r` (`argument.py` `Arguments.__init__`);
    /// `Arguments::new` calls it. Neither holds an `abort/`.
    #[test]
    fn arguments_new_built_jitcode_has_no_abort_instruction() {
        for (name, builds) in [("new", false), ("from_lists", true)] {
            let index = compute_pathed_jitcode_index(&format!("argument::Arguments::{name}"))
                .unwrap_or_else(|| panic!("expected JitCode for argument::Arguments::{name}"));
            let jc = get_jitcode_by_index(index).expect("index resolves");
            let ops: Vec<_> = decoded_ops(&jc.code).collect();
            let keys: Vec<&str> = ops.iter().map(|op| op.key).collect();
            let starts = jc.startpoints.as_ref().expect("assembled JitCode");
            assert_eq!(ops.len(), starts.len(), "{name} decodes to its end");
            assert!(
                ops.iter().all(|op| op.opname != "abort"),
                "{name} ops={keys:?}"
            );
            if builds {
                assert!(
                    ops.iter().any(|op| op.key.starts_with("new/d>r")),
                    "{name} ops={keys:?}"
                );
                let ref_stores = ops.iter().filter(|op| op.opname == "setfield_gc_r").count();
                assert_eq!(ref_stores, 3, "{name} ops={keys:?}");
            }
        }
    }

    /// Binder `setarrayitem` of `scope_w` must rehydrate to the portal
    /// `pyobject_gcarray_descr` (`cpu.arraydescrof(ARRAY)` / `descr.py`
    /// `get_array_descr` one descr per ARRAY). Heapcache keys on
    /// `DescrRef::index()`, not the bytecode `d` operand.
    #[test]
    fn match_signature_setarrayitem_is_the_portal_object_gcarray_descr() {
        let _test_gil = crate::TestGilGuard::acquire();
        let idx = compute_pathed_jitcode_index("argument::Arguments::match_signature")
            .expect("generated `match_signature` jitcode must be in the build-time table");
        let jc = get_jitcode_by_index(idx).expect("match_signature body");
        let portal = crate::state::pyobject_gcarray_descr();
        let interned = majit_ir::descr::interned_array_gccache_key(
            majit_jitcode::codewriter::jtransform::OBJECT_REF_GCARRAY_TYPE_ID,
        );
        let mut dumps = Vec::new();
        let mut saw = 0usize;
        let mut mismatched = Vec::new();
        for op in decoded_ops(&jc.code) {
            if !op.opname.starts_with("setarrayitem_gc")
                && !op.opname.starts_with("getarrayitem_gc")
                && op.opname != "arraylen_gc"
                && !op.opname.starts_with("new_array")
            {
                continue;
            }
            let Some(d_index) = decoded_op_descr_index(&jc.code, &op) else {
                dumps.push(format!("pc={} {} no d operand", op.pc, op.opname));
                continue;
            };
            let bh = get_descr_by_index(d_index as usize);
            let resolved = descr_ref_at(d_index as usize);
            let dump = match bh {
                Some(BhDescr::Array {
                    base_size,
                    itemsize,
                    len_offset,
                    type_id,
                    array_type_id,
                    item_type,
                    is_gc_managed,
                    ..
                }) => format!(
                    "pc={} {} d={d_index} atid={array_type_id:?} packed={type_id:#x} \
                     interned={interned:#x} base={base_size} item={itemsize} \
                     len={len_offset:?} item_type={item_type:?} gc={is_gc_managed} \
                     resolved_index={} portal_index={} ptr_eq={}",
                    op.pc,
                    op.opname,
                    resolved.as_ref().map(|d| d.index()).unwrap_or(u32::MAX),
                    portal.index(),
                    resolved
                        .as_ref()
                        .map(|d| std::sync::Arc::ptr_eq(d, &portal))
                        .unwrap_or(false),
                ),
                other => format!(
                    "pc={} {} d={d_index} bh={other:?} resolved_index={}",
                    op.pc,
                    op.opname,
                    resolved.as_ref().map(|d| d.index()).unwrap_or(u32::MAX),
                ),
            };
            dumps.push(dump);
            if op.opname.starts_with("setarrayitem_gc_r") {
                saw += 1;
                let same = resolved
                    .as_ref()
                    .map(|d| std::sync::Arc::ptr_eq(d, &portal))
                    .unwrap_or(false);
                if !same {
                    mismatched.push(dumps.last().cloned().unwrap());
                }
            }
        }
        assert!(
            saw > 0,
            "match_signature has no setarrayitem_gc_r; dumps:\n{}",
            dumps.join("\n")
        );
        assert!(
            mismatched.is_empty(),
            "match_signature setarrayitem_gc_r must rehydrate to \
             pyobject_gcarray_descr(); mismatched:\n{}\nall:\n{}",
            mismatched.join("\n"),
            dumps.join("\n")
        );
    }

    #[test]
    fn pathed_tables_are_sorted_with_unique_keys() {
        for table in [PATHED_JITCODE_REGULAR, PATHED_JITCODE_ACCESS_DIRECT] {
            for pair in table.windows(2) {
                assert!(pair[0].0 < pair[1].0, "{} vs {}", pair[0].0, pair[1].0);
            }
        }
    }

    #[test]
    fn pre_jit_inlining_removes_the_load_global_value_jitcode_boundary() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `PyFrame._load_global` is always_inline: the minimal pre-JIT pass
        // splices its translated callers. The split opcode codewriter still
        // requests its bound entry after the translation prepass.
        let path = "pyframe::PyFrame::<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>::load_global_value";
        let index = compute_pathed_jitcode_index(path)
            .expect("bound entry remains callable from the split opcode codewriter");
        let caller = named_jitcode("load_name_value__AccessDirect_None")
            .expect("LOAD_NAME remains a separate unmarked graph");
        crate::state::ensure_finish_setup();
        let entry = get_runtime_jitcode_by_index(index).expect("runtime entry");
        assert!(entry.startpoints.is_some());
        assert!(entry.reachable_symbolic_residuals().targets.is_empty());
        assert!(majit_jitcode::codewriter::call::is_callable_fnaddr(
            entry.fnaddr
        ));
        let callees: Vec<_> = decoded_ops(&caller.code)
            .filter(|op| op.opname.starts_with("inline_call"))
            .filter_map(|op| call_op_callee_name(&caller.code, &op, None))
            .collect();
        assert!(!callees.is_empty());
        for inlined in ["load_global_value", "get_w_globals"] {
            assert!(
                callees.iter().all(|name| !name.starts_with(inlined)),
                "{inlined} stayed a call: {callees:?}"
            );
        }
    }

    #[test]
    fn pathed_index_keeps_a_regular_access_direct_suffix_name_apart_from_the_access_direct_copy() {
        let _test_gil = crate::TestGilGuard::acquire();
        assert!(!PATHED_JITCODE_ACCESS_DIRECT.is_empty());
        for &(key, access_i) in PATHED_JITCODE_ACCESS_DIRECT {
            if let Some(regular_i) = lookup_pathed_jitcode_index(PATHED_JITCODE_REGULAR, key) {
                assert_ne!(regular_i, access_i as usize, "{key}");
                assert_eq!(compute_pathed_jitcode_index(key), Some(regular_i));
            } else {
                assert_eq!(compute_pathed_jitcode_index(key), Some(access_i as usize));
            }
            let suffix = format!("{key}{}", majit_jitcode::parse::ACCESS_DIRECT_ALT_SUFFIX);
            if let Some(suffix_i) = lookup_pathed_jitcode_index(PATHED_JITCODE_REGULAR, &suffix) {
                assert_ne!(suffix_i, access_i as usize, "{suffix}");
            }
        }
    }

    #[test]
    fn indirect_target_lookup_decodes_only_the_matched_jitcode() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `codewriter.py setup_indirectcalltargets` / `pyjitpl.py
        // bytecode_for_address` key one address per jitcode (`jitcode.fnaddr`).
        // The runtime map also binds alias / vtable addresses
        // (`runtime_fnaddr`, `runtime_fnaddr_by_path`, the rustc vtable slot)
        // and may `shift_remove` a canonical address on an identical-code-
        // folding collision, so the first surviving key is not always
        // `runtime_fnaddr(jitcode.fnaddr)`.
        const JITCODES_BIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/jitcodes.bin"));
        let mut saw_canonical = false;
        for (index, build_fnaddr) in decode_indirectcalltargets_bin() {
            // `load_jitcode` rewrites `fnaddr` through `fnaddr_reloc`; the
            // serialized shell still carries the build-time word stored in
            // the bin (`setup_indirectcalltargets`).
            let shell = jitcode_index()
                .load(JITCODES_BIN, index)
                .unwrap_or_else(|e| panic!("jitcodes.bin entry {index}: {e}"));
            assert_eq!(
                shell.fnaddr, build_fnaddr,
                "indirectcalltargets.bin index {index} build_fnaddr \
                 {build_fnaddr:#x} mismatches jitcode.fnaddr {:#x}",
                shell.fnaddr,
            );
            let runtime = crate::runtime_fnaddr_patch::runtime_fnaddr(build_fnaddr) as usize;
            if INDIRECTCALLTARGET_BY_FNADDR.contains_key(&runtime) {
                assert_eq!(indirectcalltarget_index_for_address(runtime), Some(index));
                indirectcalltarget_by_index(index)
                    .expect("frozen indirect-call target index must resolve");
                assert!(JITCODE_CELLS[index].get().is_some());
                saw_canonical = true;
            }
        }
        assert!(
            saw_canonical,
            "INDIRECTCALLTARGET_BY_FNADDR has no canonical jitcode.fnaddr key"
        );
    }

    /// The address a `MethodOwner` stores reaches the jitcode of its layout
    /// test, whichever native copy of an `#[inline]` function it is.
    #[test]
    fn method_owner_layout_tests_resolve_to_their_jitcode() {
        let _test_gil = crate::TestGilGuard::acquire();
        let rows = pyre_interpreter::typedef::method_owner_fnaddrs();
        for path in [
            "pyre_object::typeobject::is_type",
            "pyre_object::interp_exceptions::is_exception",
        ] {
            let &(_, addr) = rows
                .iter()
                .find(|(published, _)| *published == path)
                .unwrap_or_else(|| panic!("{path} is not a method owner's layout test"));
            let index = indirectcalltarget_index_for_address(addr as usize)
                .unwrap_or_else(|| panic!("{path} has no jitcode at {addr:#x}"));
            assert!(
                JITCODE_PATH_DISPLAY_NAMES[index].ends_with(path.rsplit_once("::").unwrap().1),
                "{path} resolves to {}",
                JITCODE_PATH_DISPLAY_NAMES[index]
            );
        }
    }

    #[test]
    fn ict_fnaddr_path_matches_crate_prefix() {
        assert!(ict_fnaddr_path_matches("mod::f", "mod::f"));
        assert!(ict_fnaddr_path_matches("crate::mod::f", "mod::f"));
        assert!(ict_fnaddr_path_matches("mod::f", "crate::mod::f"));
        assert!(!ict_fnaddr_path_matches("mod::f", "mod::g"));
        assert!(!ict_fnaddr_path_matches("call::f", "other_call::f"));
        assert!(!ict_fnaddr_path_matches("mod::f", "mod::fg"));
    }

    #[test]
    fn ict_insert_generated_adapter_addrs_keys_adapter_and_real_fn() {
        let paths = ["mod::f"];
        let rows = [("mod::f", 0xA000i64, 0xB000i64)];
        let adapter_by_path = ict_adapter_addrs_by_path(&rows);
        let mut by_fnaddr = indexmap::IndexMap::new();
        let mut declined = Vec::new();
        ict_insert_generated_adapter_addrs(
            &mut by_fnaddr,
            &mut declined,
            "mod::f",
            &adapter_by_path,
            0,
            "f",
            &paths,
            0x10,
        );
        assert_eq!(by_fnaddr.get(&0xA000), Some(&0));
        assert_eq!(by_fnaddr.get(&0xB000), Some(&0));
        assert!(declined.is_empty());

        let paths = ["mod::f"];
        let rows = [("crate::mod::f", 0xC000i64, 0xD000i64)];
        let adapter_by_path = ict_adapter_addrs_by_path(&rows);
        let mut by_fnaddr = indexmap::IndexMap::new();
        let mut declined = Vec::new();
        ict_insert_generated_adapter_addrs(
            &mut by_fnaddr,
            &mut declined,
            "mod::f",
            &adapter_by_path,
            0,
            "f",
            &paths,
            0x10,
        );
        assert_eq!(by_fnaddr.get(&0xC000), Some(&0));
        assert_eq!(by_fnaddr.get(&0xD000), Some(&0));
    }

    #[test]
    fn ict_adapter_addrs_leaves_a_shared_remainder_unindexed() {
        let rows = [
            ("a::m::f", 0xA0i64, 0xA1i64),
            ("b::m::f", 0xB0i64, 0xB1i64),
            ("m::g", 0xC0i64, 0xC1i64),
            ("a::m::g", 0xD0i64, 0xD1i64),
        ];
        let by_path = ict_adapter_addrs_by_path(&rows);
        assert_eq!(by_path.get("a::m::f"), Some(&("a::m::f", 0xA0, 0xA1)));
        assert_eq!(by_path.get("b::m::f"), Some(&("b::m::f", 0xB0, 0xB1)));
        assert_eq!(by_path.get("m::f"), None);
        assert_eq!(by_path.get("m::g"), Some(&("m::g", 0xC0, 0xC1)));
    }

    /// Only a crate prefix the published path lacks may be dropped from the
    /// asked path; another crate's function with the same remainder is not it.
    #[test]
    fn ict_lookup_generated_adapter_addrs_keeps_the_crate() {
        let rows = [("b::m::f", 0xB0i64, 0xB1i64), ("m::g", 0xC0i64, 0xC1i64)];
        let by_path = ict_adapter_addrs_by_path(&rows);
        let lookup = |asked| ict_lookup_generated_adapter_addrs(asked, &by_path);
        assert_eq!(lookup("b::m::f"), Some((0xB0, 0xB1)));
        assert_eq!(lookup("m::f"), Some((0xB0, 0xB1)));
        assert_eq!(lookup("a::m::f"), None);
        assert_eq!(lookup("a::m::g"), Some((0xC0, 0xC1)));
    }

    #[test]
    fn ict_insert_fnaddr_declines_every_colliding_address() {
        let _test_gil = crate::TestGilGuard::acquire();
        let paths = [
            "crate::IntDictStrategy::length",
            "crate::UnicodeDictStrategy::length",
            "crate::BytesDictStrategy::getitem",
        ];
        let mut by_fnaddr = indexmap::IndexMap::new();
        let mut declined = Vec::new();
        ict_insert_fnaddr(
            &mut by_fnaddr,
            &mut declined,
            0x1000,
            0,
            "length",
            &paths,
            0x10,
        );
        ict_insert_fnaddr(
            &mut by_fnaddr,
            &mut declined,
            0x1000,
            1,
            "length",
            &paths,
            0x20,
        );
        assert_eq!(
            by_fnaddr.get(&0x1000),
            Some(&0),
            "same method name on two impls keeps the first target: {by_fnaddr:?}"
        );
        assert!(declined.is_empty());

        let mut by_fnaddr = indexmap::IndexMap::new();
        let mut declined = Vec::new();
        ict_insert_fnaddr(
            &mut by_fnaddr,
            &mut declined,
            0x2000,
            0,
            "length",
            &paths,
            0x10,
        );
        ict_insert_fnaddr(
            &mut by_fnaddr,
            &mut declined,
            0x2000,
            2,
            "getitem",
            &paths,
            0x30,
        );
        assert!(by_fnaddr.is_empty(), "distinct names still decline");
        assert_eq!(declined, vec![0x2000]);

        let mut by_fnaddr = indexmap::IndexMap::new();
        let mut declined = Vec::new();
        ict_insert_fnaddr(
            &mut by_fnaddr,
            &mut declined,
            0x3000,
            0,
            "length",
            &paths,
            0x10,
        );
        ict_insert_fnaddr(
            &mut by_fnaddr,
            &mut declined,
            0x4000,
            1,
            "length",
            &paths,
            0x20,
        );
        assert_eq!(by_fnaddr.get(&0x3000), Some(&0));
        assert_eq!(by_fnaddr.get(&0x4000), Some(&1));
        assert!(declined.is_empty());

        let mut by_fnaddr = indexmap::IndexMap::new();
        let mut declined = Vec::new();
        ict_insert_fnaddr(
            &mut by_fnaddr,
            &mut declined,
            0x5000,
            0,
            "length",
            &paths,
            0x10,
        );
        ict_insert_fnaddr(
            &mut by_fnaddr,
            &mut declined,
            0x5000,
            0,
            "length",
            &paths,
            0x10,
        );
        assert_eq!(
            by_fnaddr.get(&0x5000),
            Some(&0),
            "patched fnaddr / path / vtable slot of one graph is one jitcode: {by_fnaddr:?}"
        );
        assert!(declined.is_empty());
    }

    #[test]
    fn ict_split_impl_identity_parses_plain_and_identity_paths() {
        let _test_gil = crate::TestGilGuard::acquire();
        assert_eq!(
            ict_split_impl_identity("crate::IntDictStrategy"),
            ("crate::IntDictStrategy", None)
        );
        assert_eq!(
            ict_split_impl_identity(
                "pyre_object::dictmultiobject::IntDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods>"
            ),
            (
                "pyre_object::dictmultiobject::IntDictStrategy",
                Some("DictStrategyMethods")
            )
        );
        assert_eq!(
            ict_split_impl_identity("<impl a::b::Store<x::Owner>>"),
            ("", Some("Store"))
        );
    }

    #[test]
    fn ict_map_keys_typed_int_dict_length() {
        let _test_gil = crate::TestGilGuard::acquire();
        let slot = pyre_object::dictmultiobject::int_dict_class::VTABLE.method_length as usize;
        assert!(indirectcalltarget_index_for_address(slot).is_some());
    }

    #[test]
    fn typed_dict_slots_do_not_use_dyn_trait_default_metadata() {
        let inherited = &jitcode_index().inherited_trait_defaults;
        assert!(
            inherited
                .iter()
                .all(|(_, trait_leaf, _)| trait_leaf != "DictStrategyMethods"),
            "MethodsPBCRepr.redispatch_call uses typed dict slots: {inherited:?}"
        );
    }

    #[test]
    fn ict_trait_default_method_accepts_trait_path_without_impl_segment() {
        let impls = [pyre_interpreter::DynImplVtable {
            impl_key: "fixture::Impl",
            trait_leaf: "Provider",
            vtable: std::ptr::null(),
        }];
        assert_eq!(
            ict_trait_default_method("fixture::Provider::value", &impls),
            Some("value")
        );
        assert_eq!(
            ict_trait_default_method("fixture::Impl::<impl fixture::Provider>::value", &impls),
            None
        );
    }

    #[test]
    fn ict_map_keys_rustc_vtable_slot_for_module_dict_getitem_str_hashed() {
        let slot =
            pyre_object::celldict::module_dict_class::VTABLE.method_getitem_str_hashed as usize;
        assert_ne!(
            slot, 0,
            "rustc vtable slot for getitem_str_hashed must be non-null"
        );
        let index = indirectcalltarget_index_for_address(slot).unwrap_or_else(|| {
            panic!(
                "ICT map must key the rustc vtable slot {slot:#x} for \
                 ModuleDictStrategy::getitem_str_hashed"
            )
        });
        let path = jitcode_index()
            .paths
            .get(index)
            .and_then(|p| p.as_ref())
            .map(|p| p.display_name())
            .unwrap_or_default();
        assert!(
            path.ends_with("module_dict_class::getitem_str_hashed"),
            "inherited slot must bind the trait-default jitcode, got {path}"
        );
    }

    #[test]
    fn ict_map_keeps_unicode_dict_getitem_str_hashed_override() {
        let slot = pyre_object::dictmultiobject::unicode_dict_class::VTABLE
            .method_getitem_str_hashed as usize;
        assert_ne!(
            slot, 0,
            "rustc vtable slot for getitem_str_hashed must be non-null"
        );
        let index = indirectcalltarget_index_for_address(slot).unwrap_or_else(|| {
            panic!(
                "ICT map must key the rustc vtable slot {slot:#x} for \
                 UnicodeDictStrategy::getitem_str_hashed"
            )
        });
        let path = jitcode_index()
            .paths
            .get(index)
            .and_then(|p| p.as_ref())
            .map(|p| p.display_name())
            .unwrap_or_default();
        assert!(
            path.ends_with("unicode_dict_class::getitem_str_hashed"),
            "override slot must keep the impl jitcode, got {path}"
        );
    }

    /// `DictStrategy::getitem_str_hashed` dispatches to the override of the
    /// same method name. `perform_call` declines a callee folded onto the
    /// current helper's address, and the override is not one.
    #[test]
    fn a_strategy_dispatcher_does_not_share_its_overrides_address() {
        let _test_gil = crate::TestGilGuard::acquire();
        let dispatcher =
            compute_pathed_jitcode_index("dictstrategy::DictStrategy::getitem_str_hashed")
                .expect("the dispatcher has a jitcode");
        let slot = pyre_object::dictmultiobject::unicode_dict_class::VTABLE
            .method_getitem_str_hashed as usize;
        let target = indirectcalltarget_index_for_address(slot).expect("the override is a target");
        assert_ne!(dispatcher, target);
        assert_eq!(
            get_jitcode_by_index(dispatcher).expect("dispatcher").name,
            get_jitcode_by_index(target).expect("override").name,
        );
        assert!(!jitcodes_share_fnaddr(dispatcher, target));
        assert!(jitcodes_share_fnaddr(target, target));
    }

    #[test]
    fn ict_map_keys_every_concrete_strategy_getitem() {
        let _test_gil = crate::TestGilGuard::acquire();
        let classes = [
            &pyre_object::dictmultiobject::empty_dict_class::VTABLE,
            &pyre_object::dictmultiobject::empty_kwargs_dict_class::VTABLE,
            &pyre_object::dictmultiobject::object_dict_class::VTABLE,
            &pyre_object::dictmultiobject::bytes_dict_class::VTABLE,
            &pyre_object::dictmultiobject::unicode_dict_class::VTABLE,
            &pyre_object::dictmultiobject::int_dict_class::VTABLE,
            &pyre_object::identitydict::identity_dict_class::VTABLE,
            &pyre_object::kwargsdict::kwargs_dict_class::VTABLE,
            &pyre_object::celldict::module_dict_class::VTABLE,
            &pyre_interpreter::objspace::std::mapdict::map_dict_class::VTABLE,
            &pyre_interpreter::objspace::std::classdict::class_dict_class::VTABLE,
        ];
        for class in classes {
            let slot = class.method_getitem as usize;
            assert!(
                indirectcalltarget_index_for_address(slot).is_some(),
                "typed getitem slot {slot:#x}"
            );
            assert!(crate::state::bytecode_for_address(slot).is_some());
        }
    }

    #[test]
    fn bytecode_for_address_skips_class_dict_inherent_getitem_wtf8_symbolic_fnaddr() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Inherent `ClassDictStrategy::getitem_wtf8` has no rustc vtable slot, so
        // `Assembler.indirectcalltargets` never names it.
        // `pyjitpl.py bytecode_for_address` is `indirectcall_dict.get`;
        // the Const funcbox stays a residual (`do_residual_call`).
        let path = "objspace::std::classdict::ClassDictStrategy::getitem_wtf8";
        let index = compute_pathed_jitcode_index(path)
            .expect("ClassDictStrategy::getitem_wtf8 must have a compiled jitcode");
        let jitcode = get_jitcode_by_index(index).expect("index resolves");
        let addr = crate::runtime_fnaddr_patch::runtime_fnaddr(jitcode.fnaddr) as usize;
        assert_ne!(addr, 0);
        assert!(
            indirectcalltarget_index_for_address(addr).is_none(),
            "ClassDictStrategy::getitem_wtf8 must stay off the ICT map"
        );
        assert!(
            crate::state::bytecode_for_address(addr).is_none(),
            "bytecode_for_address must miss a non-ICT ClassDictStrategy::getitem_wtf8 hash"
        );
    }

    #[test]
    fn portal_jitcode_resolves_to_unique_jitdriver_entry() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Verify the portal accessor returns the build-time JitCode for the
        // unique driver carrying JitDriverStaticData index 0 (RPython
        // call.py `jd.mainjitcode = self.get_jitcode(jd.portal_graph)`).
        let portal = portal_jitcode().expect("build-time pipeline must register a portal jitcode");
        assert_eq!(portal.jitdriver_sd(), Some(0));
        let main_drivers = COMPILED_JIT_DRIVERS
            .iter()
            .filter(|driver| {
                get_jitcode_ref_by_index(driver.main_jitcode_index)
                    .is_some_and(|jitcode| jitcode.jitdriver_sd() == Some(0))
            })
            .collect::<Vec<_>>();
        assert_eq!(
            main_drivers.len(),
            1,
            "JitDriverStaticData index 0 must resolve to exactly one compiled JIT driver"
        );
        assert_eq!(portal.index(), main_drivers[0].main_jitcode_index);
    }

    #[test]
    fn named_jitcode_resolves_charon_body() {
        let _test_gil = crate::TestGilGuard::acquire();
        let cases = [
            ("list_append", list_append_jitcode(), "w_list_append_inner"),
            (
                "list_pop_end",
                list_pop_end_jitcode(),
                "w_list_pop_end_inner",
            ),
            ("write_cell", write_cell_jitcode(), "write_cell"),
            ("unwrap_cell", unwrap_cell_jitcode(), "unwrap_cell"),
        ];
        for (name, jc, expect) in cases {
            let jc = jc.unwrap_or_else(|| panic!("case {name}"));
            assert_eq!(jc.name, expect, "case {name}");
            assert!(!jc.code.is_empty(), "case {name}");
        }
    }

    #[test]
    fn empty_list_jitcode_stores_nullptr_as_a_ref_constant() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `EmptyListStrategy` erases `None`: `w_list_make_empty` stores a null
        // `items`. `lltype.py cast_int_to_ptr` of 0 is `nullptr`, so the store
        // takes a null ref constant. `blackhole.py bhimpl_cast_int_to_ptr`
        // asserts an odd int, and a TraceTooLong abort can resume inside this
        // helper.
        let path = "listobject::w_list_make_empty";
        let jc = pathed_jitcode(path).unwrap_or_else(|| panic!("{path} jitcode"));
        let ops: Vec<_> = decoded_ops(&jc.code).collect();
        assert!(!ops.is_empty(), "{path} jitcode is empty");
        let casts: Vec<_> = ops
            .iter()
            .filter(|op| op.opname == "cast_int_to_ptr")
            .map(|op| op.key)
            .collect();
        assert!(
            casts.is_empty(),
            "{path} must store nullptr as a ref constant, not cast_int_to_ptr; ops={casts:?}"
        );
    }

    #[test]
    fn gil_ready_and_adapted_tick_helpers_are_in_the_production_prepass() {
        let _test_gil = crate::TestGilGuard::acquire();
        let ready_idx =
            gil_ready_word_jitcode_index().expect("production prepass must include gil_ready_word");
        let adapted_idx = adapted_tick_counter_jitcode_index()
            .expect("production prepass must include _get_adapted_tick_counter");
        let ready = get_jitcode_by_index(ready_idx).expect("gil_ready_word jitcode");
        let adapted = get_jitcode_by_index(adapted_idx).expect("_get_adapted_tick_counter jitcode");
        assert!(
            ready.name.ends_with("gil_ready_word"),
            "gil_ready_word jitcode name, got {:?}",
            ready.name
        );
        assert!(
            adapted.name.ends_with("_get_adapted_tick_counter"),
            "_get_adapted_tick_counter jitcode name, got {:?}",
            adapted.name
        );
        assert!(!ready.code.is_empty());
        assert!(!adapted.code.is_empty());
    }

    #[test]
    fn opname_round_trips_through_byte() {
        let _test_gil = crate::TestGilGuard::acquire();
        // RPython assembler.py keys are `opname/argcode` (the argcode is
        // appended during `write_insn`). `live/` — the canonical BC_LIVE
        // marker emitted by liveness insertion — is the stablest key to
        // assert on, since every flattened graph touches it at least
        // once. If this test fails the assembler stopped emitting BC_LIVE,
        // which is a bigger parity break.
        let byte = *insns_opname_to_byte()
            .get("live/")
            .expect("`live/` opcode must be in the insns table");
        assert_eq!(opname_for_byte(byte), Some("live/"));
    }

    #[test]
    fn decode_live_skips_offset_size() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `live/` is special-cased: empty argcodes but +OFFSET_SIZE (2)
        // bytes per blackhole.py:1603-1605.
        let live_byte = *insns_opname_to_byte()
            .get("live/")
            .expect("`live/` must be in insns table");
        let code = [live_byte, 0x00, 0x00];
        let op = decode_op_at(&code, 0).expect("live/ must decode");
        assert_eq!(op.opname, "live");
        assert_eq!(op.argcodes, "");
        assert_eq!(op.pc, 0);
        assert_eq!(
            op.next_pc,
            1 + majit_jitcode::liveness::OFFSET_SIZE,
            "live/ must advance by OFFSET_SIZE past the opcode byte",
        );
    }

    #[test]
    fn decode_int_add_reads_ii_operands_and_one_result_byte() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `int_add/ii>i` — 1+1 operand bytes + 1 result byte = 3 bytes
        // after the opcode.
        let op_byte = *insns_opname_to_byte()
            .get("int_add/ii>i")
            .expect("int_add/ii>i must be in insns table");
        let code = [op_byte, 0x01, 0x02, 0x03];
        let op = decode_op_at(&code, 0).expect("int_add must decode");
        assert_eq!(op.opname, "int_add");
        assert_eq!(op.argcodes, "ii>i");
        assert_eq!(op.next_pc, 4);
    }

    #[test]
    fn reachable_starts_follow_labels_and_stop_at_block_ends() {
        let _test_gil = crate::TestGilGuard::acquire();
        let byte = |key: &str| {
            *insns_opname_to_byte()
                .get(key)
                .unwrap_or_else(|| panic!("{key} must be in insns table"))
        };
        // 0: goto 8 | 4: int_add (skipped) | 8: goto_if_not r0, 15
        // | 13: void_return | 14: ... | 15: void_return
        let code = [
            byte("goto/L"),
            8,
            0,
            0,
            byte("int_add/ii>i"),
            1,
            2,
            3,
            byte("goto_if_not/iL"),
            0,
            15,
            0,
            0,
            byte("void_return/"),
            byte("void_return/"),
            byte("void_return/"),
            byte("void_return/"),
        ];
        assert_eq!(reachable_starts_from(&code, 0), Some(vec![0, 8, 13, 15]));
        assert_eq!(reachable_starts_from(&code, 4), Some(vec![4, 8, 13, 15]));
    }

    fn catch_scan_fixture() -> Vec<u8> {
        let byte = |key: &str| {
            *insns_opname_to_byte()
                .get(key)
                .unwrap_or_else(|| panic!("{key} must be in insns table"))
        };
        // 0: raise (unreachable from 11)
        // 2: live / 5: catch L=22 / 9: void_return
        // 11: live (resume) / 14: catch L=22 / 18: void_return
        // 22: int_add (handler)
        vec![
            byte("raise/r"),
            0,
            byte("live/"),
            0,
            0,
            byte("catch_exception/L"),
            22,
            0,
            0,
            byte("void_return/"),
            byte("void_return/"),
            byte("live/"),
            0,
            0,
            byte("catch_exception/L"),
            22,
            0,
            0,
            byte("void_return/"),
            byte("void_return/"),
            byte("void_return/"),
            byte("void_return/"),
            byte("int_add/ii>i"),
            0,
            0,
            0,
        ]
    }

    /// `bhimpl_switch` returns a `SwitchDictDescr.dict` target or the
    /// fallthrough pc, so the scan follows every arm plus the next
    /// instruction; an unresolved table still answers `None`.
    #[test]
    fn reachable_starts_follow_switch_arms() {
        let byte = |key: &str| {
            *insns_opname_to_byte()
                .get(key)
                .unwrap_or_else(|| panic!("{key} must be in insns table"))
        };
        // 0: switch/id i0 d=7 / 4: void_return / 5: void_return
        // 6: void_return / 7: int_add (arm)
        let code = vec![
            byte("switch/id"),
            0,
            7,
            0,
            byte("void_return/"),
            byte("void_return/"),
            byte("void_return/"),
            byte("int_add/ii>i"),
            0,
            0,
            0,
        ];
        let arms = |index: usize| (index == 7).then(|| vec![7]);
        assert_eq!(
            reachable_starts_from_catch(&code, 0, |_, _| true, arms),
            Some(vec![0, 4, 7]),
        );
        assert_eq!(
            reachable_starts_from_catch(&code, 0, |_, _| true, |_| None),
            None
        );
    }

    #[test]
    fn reachable_starts_from_follows_every_catch_label() {
        let _test_gil = crate::TestGilGuard::acquire();
        let code = catch_scan_fixture();
        assert_eq!(reachable_starts_from(&code, 11), Some(vec![11, 14, 18, 22]),);
        // `handle_exception_in_frame` sets `position` to the catch's `L`
        // target. The catch instruction and the continuation after it are
        // not starts.
        assert_eq!(reachable_starts_from(&code, 0), Some(vec![0, 22]));
    }

    #[test]
    fn reachable_starts_from_raise_skips_undecodable_catch_continuation() {
        let byte = |key: &str| {
            *insns_opname_to_byte()
                .get(key)
                .unwrap_or_else(|| panic!("{key} must be in insns table"))
        };
        // 0: raise/r / 2: live / 5: catch L=10 / 9: undecodable
        // continuation / 10: void_return handler.
        let handler = 10;
        let continuation = 9;
        let code = vec![
            byte("raise/r"),
            0,
            byte("live/"),
            0,
            0,
            byte("catch_exception/L"),
            handler as u8,
            0,
            0,
            0xFF,
            byte("void_return/"),
        ];
        assert!(
            decode_op_at(&code, continuation).is_none(),
            "the catch continuation must be undecodable so visiting it fails the scan"
        );
        assert_eq!(reachable_starts_from(&code, 0), Some(vec![0, handler]));
    }

    #[test]
    fn reachable_starts_from_reraise_jumps_to_handler() {
        let byte = |key: &str| {
            *insns_opname_to_byte()
                .get(key)
                .unwrap_or_else(|| panic!("{key} must be in insns table"))
        };
        assert!(
            insns_opname_to_byte().contains_key("reraise/"),
            "reraise/ must be the opcode key"
        );
        // 0: reraise/ / 1: live / 4: catch L=9 / 8: undecodable
        // continuation / 9: void_return handler.
        let handler = 9;
        let code = vec![
            byte("reraise/"),
            byte("live/"),
            0,
            0,
            byte("catch_exception/L"),
            handler as u8,
            0,
            0,
            0xFF,
            byte("void_return/"),
        ];
        assert!(decode_op_at(&code, 8).is_none());
        assert_eq!(reachable_starts_from(&code, 0), Some(vec![0, handler]));
    }

    #[test]
    fn reachable_starts_from_raise_short_catch_label_is_none() {
        let byte = |key: &str| {
            *insns_opname_to_byte()
                .get(key)
                .unwrap_or_else(|| panic!("{key} must be in insns table"))
        };
        // raise/r, one live, then catch_exception/L with a one-byte label.
        let code = vec![
            byte("raise/r"),
            0,
            byte("live/"),
            0,
            0,
            byte("catch_exception/L"),
            0,
        ];
        assert_eq!(reachable_starts_from(&code, 0), None);
    }

    #[test]
    fn blackhole_resume_innermost_does_not_follow_unreachable_catch() {
        let _test_gil = crate::TestGilGuard::acquire();
        let code = catch_scan_fixture();
        assert_eq!(
            blackhole_resume_reachable_starts(&code, 11, false, None),
            Some(vec![11, 14, 18]),
        );
    }

    #[test]
    fn blackhole_resume_non_innermost_follows_landing_catch_when_callee_may_raise() {
        let _test_gil = crate::TestGilGuard::acquire();
        let code = catch_scan_fixture();
        assert_eq!(
            blackhole_resume_reachable_starts(&code, 11, true, None),
            Some(vec![11, 14, 18, 22]),
        );
    }

    #[test]
    fn bytecode_for_address_skips_getitem_slot_symbolic_fnaddr() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `getitem_slot` is a direct residual (`baseobjspace.py` slot body),
        // not an `Assembler.indirectcalltargets` graph. A translator
        // symbolic hash must not `perform_call` it; `do_residual_call`
        // runs the linked address (`pyjitpl.py bytecode_for_address` miss).
        let jc = named_jitcode("getitem_slot").expect("getitem_slot jitcode");
        let addr = crate::runtime_fnaddr_patch::runtime_fnaddr(jc.fnaddr) as usize;
        assert_ne!(addr, 0);
        assert!(
            indirectcalltarget_index_for_address(addr).is_none(),
            "getitem_slot must stay off the ICT map"
        );
        assert!(
            crate::state::bytecode_for_address(addr).is_none(),
            "bytecode_for_address must miss a non-ICT getitem_slot hash"
        );
    }

    #[test]
    fn reachable_starts_returns_none_on_unresolved_switch() {
        let byte = |key: &str| {
            *insns_opname_to_byte()
                .get(key)
                .unwrap_or_else(|| panic!("{key} must be in insns table"))
        };
        // 0: switch/id  then void_return. No descr resolver, so the
        // code-only scan still reads the whole body.
        let code = [byte("switch/id"), 0, 0, 0, byte("void_return/")];
        assert_eq!(reachable_starts_from(&code, 0), None);
        assert_eq!(
            blackhole_resume_reachable_starts(&code, 0, false, None),
            None
        );
    }

    #[test]
    fn blackhole_resume_from_getitem_slot_lookup_follows_switch_arms() {
        // After `w_dict_lookup_checked` the remaining body is a `switch/id`
        // on the lookup tag (`bhimpl_switch`). The dict-hit arm returns; the
        // miss arm raises. Neither is a later type-dispatch residual, so the
        // remaining-body scan must not inherit the whole-body
        // `blackhole_may_reject_unresolved_call`.
        install_global_build_descr_pool();
        let index = compute_named_jitcode_index("getitem_slot").expect("getitem_slot index");
        let jc = get_runtime_jitcode_by_index(index).expect("runtime getitem_slot");
        let mut pc = 0;
        let mut switch_pc = None;
        let mut descr_index = None;
        while let Some(op) = decode_op_at(&jc.code, pc) {
            if op.opname == "switch" {
                switch_pc = Some(op.pc);
                descr_index = decoded_op_descr_index(&jc.code, &op).map(usize::from);
                break;
            }
            if op.next_pc <= pc {
                break;
            }
            pc = op.next_pc;
        }
        let switch_pc = switch_pc.expect("getitem_slot has a switch/id");
        let descr_index = descr_index.expect("switch/id d-operand");
        let arms =
            switch_arm_targets(&jc, descr_index).expect("getitem_slot switch descr resolves");
        assert!(!arms.is_empty(), "switch descr must list at least one arm");
        let resume_pc = {
            // The live immediately in front of the switch is where FBW
            // resumes after `w_dict_lookup_checked` returns.
            let mut prev = 0;
            let mut cur = 0;
            while cur < switch_pc {
                let op = decode_op_at(&jc.code, cur).expect("decode to switch");
                prev = cur;
                cur = op.next_pc;
            }
            prev
        };
        let starts = blackhole_resume_reachable_starts(
            jc.code.as_slice(),
            resume_pc,
            false,
            Some(jc.as_ref()),
        )
        .unwrap_or_else(|| panic!("switch arms of getitem_slot@{resume_pc}"));
        assert!(starts.contains(&resume_pc), "resume: {starts:?}");
        assert!(starts.contains(&switch_pc), "switch: {starts:?}");
        for arm in &arms {
            assert!(
                starts.contains(arm),
                "arm {arm} missing from remaining starts {starts:?}"
            );
        }
        assert!(
            !starts.contains(&0),
            "list arm must stay unreachable from the dict switch: {starts:?}"
        );
        assert!(
            !jc.blackhole_may_reject_unresolved_call_at(&starts),
            "dict-arm remaining body must not reject unresolved calls"
        );
    }

    #[test]
    fn blackhole_resume_non_innermost_skips_landing_catch_when_callee_cannot_raise() {
        let _test_gil = crate::TestGilGuard::acquire();
        let code = catch_scan_fixture();
        assert_eq!(
            blackhole_resume_reachable_starts(&code, 11, false, None),
            Some(vec![11, 14, 18]),
        );
    }

    #[test]
    fn blackhole_resume_non_innermost_skips_landing_catch_when_callee_call_cannot_raise() {
        let _test_gil = crate::TestGilGuard::acquire();
        let byte = |key: &str| {
            *insns_opname_to_byte()
                .get(key)
                .unwrap_or_else(|| panic!("{key} must be in insns table"))
        };
        // Callee remaining body: a residual_call whose descr is
        // EF_CANNOT_RAISE (`effectinfo.py EffectInfo.check_can_raise`),
        // then void_return.
        let callee = [
            byte("residual_call_r_v/iRd"),
            0,
            0,
            1,
            0,
            byte("void_return/"),
        ];
        let callee_may_raise = blackhole_first_raising_opname_in(&callee, 0, false, |_| {
            Some(ExtraEffect::CannotRaise)
        })
        .is_some();
        assert!(
            !callee_may_raise,
            "a call whose descr is EF_CANNOT_RAISE must not be treated as may-raise"
        );
        let parent = catch_scan_fixture();
        assert_eq!(
            blackhole_resume_reachable_starts(&parent, 11, callee_may_raise, None),
            Some(vec![11, 14, 18]),
        );
    }

    #[test]
    fn call_op_extraeffect_reads_frame_jitcode_descr_before_global_table() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Global `descr_ref_table` and a runtime `exec.descrs` slot share a
        // numeric index but name different descrs (`JitCode::descr_at`).
        let idx = (0..descr_count())
            .find(|&i| {
                match get_descr_by_index(i) {
                    Some(BhDescr::Call { calldescr })
                        if calldescr.translated_effect_info_id.is_some() => {}
                    _ => return false,
                }
                let Some(descr) = descr_ref_table().at(i) else {
                    return false;
                };
                descr.as_call_descr().is_some_and(|call| {
                    call.get_extra_info().extraeffect == ExtraEffect::CannotRaise
                })
            })
            .expect(
                "descr_ref_table must hold a CannotRaise CallDescr so the old \
                 global-first lookup would hide the frame CanRaise",
            );
        assert!(
            idx <= u16::MAX as usize,
            "call-op d operand is two bytes; CannotRaise slot {idx} does not fit"
        );
        let global = descr_ref_table()
            .at(idx)
            .expect("precondition: global slot exists");
        let global_call = global
            .as_call_descr()
            .expect("precondition: global slot is a CallDescr");
        assert_eq!(
            global_call.get_extra_info().extraeffect,
            ExtraEffect::CannotRaise
        );

        let byte = |key: &str| {
            *insns_opname_to_byte()
                .get(key)
                .unwrap_or_else(|| panic!("{key} must be in insns table"))
        };
        let idx_bytes = (idx as u16).to_le_bytes();
        let code = vec![
            byte("residual_call_r_v/iRd"),
            0,
            0,
            idx_bytes[0],
            idx_bytes[1],
            byte("void_return/"),
        ];

        let raise_descr = majit_metainterp::jitcode::RuntimeBhDescr::Call(Box::new(
            majit_metainterp::jitcode::JitCallTarget::new(std::ptr::null(), std::ptr::null()),
        ));
        let mut descrs = vec![raise_descr.clone(); idx];
        descrs.push(raise_descr);
        let mut jitcode = majit_metainterp::jitcode::JitCode::new("frame_can_raise_call");
        jitcode.set_body(majit_jitcode::jitcode::JitCodeBody {
            code: code.clone(),
            ..Default::default()
        });
        jitcode.exec.descrs = descrs;

        let op = decode_op_at(&code, 0).expect("residual_call_r_v must decode");
        assert_eq!(op.opname, "residual_call_r_v");
        assert_eq!(
            call_op_extraeffect(&code, &op, Some(&jitcode)),
            Some(ExtraEffect::CanRaise),
        );
        assert!(!blackhole_decoded_op_cannot_raise(
            &code,
            &op,
            Some(&jitcode)
        ));
    }

    #[test]
    fn decode_portal_jitcode_walks_to_end() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Walking the configured portal with `decoded_ops`
        // must reach exactly code.len() if every byte decodes cleanly.
        let jc = portal_jitcode().expect("configured portal must resolve to a jitcode");
        let mut last_next = 0;
        let mut step_count = 0;
        for op in decoded_ops(&jc.code) {
            last_next = op.next_pc;
            step_count += 1;
        }
        assert!(step_count > 0, "should decode at least one op");
        assert_eq!(
            last_next,
            jc.code.len(),
            "decoded stream must end exactly at code.len() for the portal \
             (stopped at {last_next} after {step_count} ops, code.len()={})",
            jc.code.len(),
        );
    }

    #[test]
    fn decode_varlist_reads_length_byte_plus_items() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Synthetic: inline_call_ir_r/dIR>r — d(2) + I(1+N) + R(1+M) + r(1).
        let op_byte = *insns_opname_to_byte()
            .get("inline_call_ir_r/dIR>r")
            .expect("inline_call_ir_r/dIR>r must be in insns table");
        // opcode, d=0x0001, I-list len=2 + 2 regs, R-list len=1 + 1 reg, dst
        // = 1 + 2 + (1+2) + (1+1) + 1 = 9 bytes
        let code = [
            op_byte, 0x01, 0x00, // d
            0x02, 0x00, 0x01, // I: len=2, [0,1]
            0x01, 0x00, // R: len=1, [0]
            0x03, // >r: dst=3
        ];
        let op = decode_op_at(&code, 0).expect("inline_call_ir_r must decode");
        assert_eq!(op.opname, "inline_call_ir_r");
        assert_eq!(op.next_pc, 9);
    }

    #[test]
    fn decode_unknown_opcode_returns_none() {
        let _test_gil = crate::TestGilGuard::acquire();
        let unknown = (0..=u8::MAX)
            .rev()
            .find(|byte| opname_for_byte(*byte).is_none())
            .expect("a byte that names no opcode");
        // The operands are there, so only the opcode can be the reason.
        let mut code = [0; 17];
        code[0] = unknown;
        assert!(
            decode_op_at(&code, 0).is_none(),
            "unknown opcode byte must yield None",
        );
    }

    #[test]
    fn resolve_int_add_reads_both_register_values() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `int_add/ii>i`: canonical — both operands read from int-regs,
        // result written to int-reg. RPython
        // `blackhole.py:@arguments("i", "i", returns="i")`.
        let op_byte = *insns_opname_to_byte()
            .get("int_add/ii>i")
            .expect("int_add/ii>i must be in insns table");
        // code: [opcode, i_idx=2, i_idx=1, dst=0]
        let code = [op_byte, 0x02, 0x01, 0x00];
        let regs = RegisterFileView {
            registers_i: &[0, 7, 42, 0],
            registers_r: &[],
            registers_f: &[],
        };
        let op = resolve_op_at(&code, 0, regs).expect("int_add must resolve");
        assert_eq!(op.decoded.opname, "int_add");
        assert_eq!(op.operands.len(), 2);
        assert_eq!(
            op.operands[0],
            ResolvedOperand::IntReg { reg: 2, value: 42 }
        );
        assert_eq!(op.operands[1], ResolvedOperand::IntReg { reg: 1, value: 7 });
        assert_eq!(op.result, Some(ResolvedResult::Int { reg: 0 }));
    }

    #[test]
    fn resolve_live_yields_no_operands() {
        let _test_gil = crate::TestGilGuard::acquire();
        // `live/`: empty argcodes, OFFSET_SIZE skipped; no operands, no
        // result.
        let live_byte = *insns_opname_to_byte()
            .get("live/")
            .expect("live/ must be in insns table");
        let code = [live_byte, 0x00, 0x00];
        let op = resolve_op_at(&code, 0, RegisterFileView::empty()).expect("live/ must resolve");
        assert!(op.operands.is_empty());
        assert!(op.result.is_none());
        assert_eq!(op.decoded.opname, "live");
    }

    #[test]
    fn resolve_out_of_range_int_reg_returns_none() {
        let _test_gil = crate::TestGilGuard::acquire();
        // int_add/ii>i: opcode reads registers_i[5], but registers_i is
        // only 2 wide. Must surface as decode failure, not a silent 0.
        let op_byte = *insns_opname_to_byte()
            .get("int_add/ii>i")
            .expect("int_add/ii>i must be in insns table");
        let code = [op_byte, 0x00, 0x05, 0x00];
        let regs = RegisterFileView {
            registers_i: &[10, 20],
            registers_r: &[],
            registers_f: &[],
        };
        assert!(resolve_op_at(&code, 0, regs).is_none());
    }

    #[test]
    fn resolve_varlist_reads_each_member() {
        let _test_gil = crate::TestGilGuard::acquire();
        // inline_call_ir_r/dIR>r: d(2) + I(len+items) + R(len+items) + >r(1).
        let op_byte = *insns_opname_to_byte()
            .get("inline_call_ir_r/dIR>r")
            .expect("inline_call_ir_r/dIR>r must be in insns table");
        // descr=0x0102, I=[reg1, reg2], R=[reg0], dst=4
        let code = [
            op_byte, 0x02, 0x01, //
            0x02, 0x01, 0x02, //
            0x01, 0x00, //
            0x04,
        ];
        let regs = RegisterFileView {
            registers_i: &[0, 111, 222],
            registers_r: &[333],
            registers_f: &[],
        };
        let op = resolve_op_at(&code, 0, regs).expect("inline_call_ir_r must resolve");
        assert_eq!(op.operands.len(), 3);
        assert_eq!(
            op.operands[0],
            ResolvedOperand::DescrIdx {
                index: 0x0102,
                is_jitcode: false,
            },
        );
        assert_eq!(
            op.operands[1],
            ResolvedOperand::IntList(vec![(1, 111), (2, 222)]),
        );
        assert_eq!(op.operands[2], ResolvedOperand::RefList(vec![(0, 333)]));
        assert_eq!(op.result, Some(ResolvedResult::Ref { reg: 4 }));
    }

    // Closure check: the strict builder covers every opname in
    // the generated insns table.  Earlier revisions kept this ignored
    // while kind-flow bugs emitted pyre-only mixed signatures such as
    // `int_ge/ir>i` and a late `int_mod/ii>i` leak; those are now fixed
    // at source typing / jtransform emission rather than by adding
    // blackhole aliases.
    #[test]
    fn build_default_bh_builder_matches_insns_table() {
        let _test_gil = crate::TestGilGuard::acquire();
        // The runtime-side `BlackholeInterpBuilder` is reachable
        // from pyre-jit-trace. After `setup_insns + wire_bhimpl_handlers`
        // it must carry the same byte<->opname mapping as the build-time
        // insns bincode, and it must resolve the three well-known
        // opcodes (`live/`, `catch_exception/L`, `rvmprof_code/ii`) when
        // they appear in the table.
        let (builder, _unwired) = build_default_bh_builder_with_unwired_report();
        let expected_live = insns_opname_to_byte().get("live/").copied();
        assert_eq!(Some(builder.op_live), expected_live);
        // Reverse mapping parity: for every opname in the build-time
        // forward table, `builder._insns[byte]` must hold an opname
        // that round-trips to the same byte.  RPython
        // `assembler.py:220` allocates a fresh byte per distinct key
        // (`setdefault(key, len(self.insns))`), so the forward map is
        // injective and the reverse map is naturally 1:1.  Python
        // class-attribute aliases on `BlackholeInterpreter`
        // (`blackhole.py bhimpl_goto_if_not_int_is_true =
        // bhimpl_goto_if_not`) share the handler function under two
        // attribute names but never register two opnames at the same
        // byte in `Assembler.insns`.
        for (key, &byte) in insns_opname_to_byte() {
            let inverse = &builder._insns[byte as usize];
            let inverse_byte = insns_opname_to_byte()
                .get(inverse)
                .copied()
                .unwrap_or_else(|| {
                    panic!(
                        "builder._insns[{byte}] = {inverse:?} but that opname is not in the \
                     forward table"
                    )
                });
            assert_eq!(
                inverse_byte, byte,
                "builder._insns[{byte}] = {inverse:?} maps to byte {inverse_byte}, expected {byte} \
                 (for forward key {key:?})",
            );
        }
    }

    #[test]
    fn build_default_bh_builder_shares_descr_table() {
        let _test_gil = crate::TestGilGuard::acquire();
        let (mut builder, _) = build_default_bh_builder_with_unwired_report();
        assert!(!builder.descrs.is_empty(), "shared table must not be empty");
        assert_eq!(builder.descrs.len(), descr_table().len());
        assert!(
            std::ptr::eq(
                std::ptr::from_ref(builder.descrs).cast::<()>(),
                std::ptr::from_ref(descr_table()).cast::<()>(),
            ),
            "builder must ALIAS the process table, not copy it"
        );
        let bh = builder.acquire_interp();
        assert!(
            std::ptr::eq(
                std::ptr::from_ref(bh.descrs).cast::<()>(),
                std::ptr::from_ref(descr_table()).cast::<()>(),
            ),
            "acquire_interp must alias, not copy (blackhole.py:288)"
        );
    }

    /// Coverage of the *production* builder, which is not the default one.
    ///
    /// `build_pyre_production_bh_builder` delegates to
    /// `build_inline_call_only_bh_builder`, which hand-curates its registered
    /// set family by family, so an emitted byte outside that surface reaches
    /// `dispatch_step`'s unwired-opcode panic — and only once a forward resume
    /// happens to land on it.  Upstream cannot have this failure mode:
    /// `setup_insns(asm.insns)` (`blackhole.py`, :66) resolves every
    /// opname the assembler emitted, so its dispatch table spans the reachable
    /// bytecode universe by construction.
    ///
    /// This is the structural form of that guarantee: `build_emitted_insns()`
    /// IS pyre's `asm.insns` — the serialised build-time `pipeline.insns`,
    /// before the canonical-universe overlay — so every key in it names a byte
    /// a real jitcode in this binary can carry.  Each must be dispatchable.
    ///
    /// Deliberately NOT asserted over `insns_opname_to_byte()`: that map
    /// additionally carries the `wellknown_bh_insns` / `extension_insns`
    /// overlay, i.e. canonical opnames this build never emitted. Their bytes
    /// cannot appear in any jitcode here, so leaving them unregistered is the
    /// same state upstream is in — its `asm.insns` would not list them either.
    #[test]
    fn production_bh_builder_covers_every_build_emitted_opname() {
        let _test_gil = crate::TestGilGuard::acquire();
        let builder = build_pyre_production_bh_builder();
        let mut unregistered: Vec<String> = build_emitted_insns()
            .iter()
            .filter(|(_key, byte)| {
                builder
                    ._insns
                    .get(**byte as usize)
                    .is_none_or(|name| name.is_empty())
            })
            .map(|(key, _)| key.clone())
            .collect();
        unregistered.sort();
        assert_eq!(
            unregistered,
            Vec::<String>::new(),
            "the production blackhole cannot dispatch an opname this build's \
             jitcodes actually contain; register it in \
             `build_inline_call_only_bh_builder` (and confirm the emit-side \
             operand shape matches the wired handler's decoder) rather than \
             widening this assertion",
        );
        let mut unwired: Vec<String> = builder
            .unwired_opnames()
            .into_iter()
            .map(|s| s.to_string())
            .collect();
        unwired.sort();
        assert_eq!(
            unwired,
            Vec::<String>::new(),
            "production builder registered an opname without a handler",
        );
        // The curated list spells each byte as a `BC_*` constant by hand, so it
        // can also drift the other way: a key bound to a byte the canonical
        // table gives to a different opname would decode every occurrence as
        // the wrong instruction.  `setup_insns` only rejects two keys claiming
        // one byte *within* this builder, so nothing else catches it.
        let mut mismatched: Vec<String> = Vec::new();
        for (byte, key) in builder._insns.iter().enumerate() {
            if key.is_empty() {
                continue;
            }
            match insns_opname_to_byte().get(key) {
                Some(&canonical) if canonical as usize == byte => {}
                Some(&canonical) => mismatched.push(format!(
                    "{key:?} registered at byte {byte}, canonical byte is {canonical}"
                )),
                None => mismatched.push(format!(
                    "{key:?} registered at byte {byte} but is not a canonical opname"
                )),
            }
        }
        mismatched.sort();
        assert_eq!(
            mismatched,
            Vec::<String>::new(),
            "production builder's hand-spelled bytes disagree with the canonical \
             opname table",
        );
    }

    /// The overlay-only remainder: canonical opnames that exist in the
    /// blackhole's key universe but that this build never emitted.
    ///
    /// Every entry has a `bhimpl_*` handler — `build_default_bh_builder` wires
    /// all of them and its unwired set is empty (see the snapshot test below)
    /// — so this is a registration gap, not an implementation gap, and it is
    /// unreachable: no jitcode in this binary carries these bytes.  It is
    /// pinned so that an opname MOVING out of this list (because the codewriter
    /// started emitting it) shows up as a test failure to be classified,
    /// instead of silently becoming a live `dispatch_step` panic.
    ///
    /// `new/d>r` left it the same way: lowering a rebuilt `Result` shell as an
    /// allocation, and a `#[jit_interp]` frontend's declared `struct_allocs`
    /// literal, each make `OpKind::New` reachable from the codewriter. Its
    /// operand shape is `new_with_vtable/d>r`'s — a 2-byte little-endian descr
    /// index then a 1-byte ref register — and `handler_new` decodes exactly
    /// that.
    ///
    /// `new_array/id>r` left with it: the builder reached both with a wired
    /// handler but no opname→byte entry, so the blackhole took
    /// `dispatch_step: unwired opcode=0xd9` on the abort path.  Both are now
    /// registered.
    ///
    /// The two float<->int bitcasts, `convert_float_bytes_to_longlong/f>i`
    /// and `convert_longlong_bytes_to_float/i>f`, left the same way: a
    /// `#[jit_interp]` arm that carries a float across a branch as its bits
    /// emits them, so `build_inline_call_only_bh_builder` registers both and a
    /// resume through such an arm dispatches them instead of panicking
    /// `unwired opcode`.
    ///
    /// `cast_int_to_ptr/i>r` left with them: `rewrite_op_cast_int_to_ptr`
    /// keeps the unary llop, so assembled JitCodes carry the key and the
    /// production overlay registers it next to `cast_ptr_to_int/r>i`.
    ///
    /// `assert_not_none/r` left with them: `jtransform.py
    /// rewrite_op_debug_assert_not_none` emits it for the instance-raise
    /// `ll_assert_not_none`, so the production overlay registers it.
    ///
    /// The three `getinteriorfield_gc_*` loads left without the emitted set
    /// growing: they are registered pre-emptively, not in response to an
    /// observed panic naming one of them.  Their
    /// `bhimpl_getinteriorfield_gc_*` handlers already existed and only the
    /// opname→byte entry was missing — the same shape `new_array/id>r` was in
    /// when it did panic, and the shape that surfaces as `dispatch_step:
    /// unwired opcode` rather than a decode.  `BUILD_EMITTED_INSNS` records
    /// only what the assembler emitted while analyzing this build's source
    /// set, so absence from it is not by itself proof that no jitcode carries
    /// the byte.
    ///
    /// `record_quasiimmut_field/rdd` is emitted for a GC owner
    /// (`jtransform.py rewrite_op_getfield`). `/idd` left this list when
    /// jitcode `gil_ready_word` assembled the raw `GilReadyState.gil_ready`
    /// read (`history.py getkind` of a non-GC ptr is int;
    /// `bhimpl_record_quasiimmut_field` is the same no-op skip).
    #[test]
    fn production_bh_builder_overlay_only_gap_snapshot() {
        let _test_gil = crate::TestGilGuard::acquire();
        let builder = build_pyre_production_bh_builder();
        let mut gap: Vec<String> = insns_opname_to_byte()
            .iter()
            .filter(|(key, byte)| {
                !build_emitted_insns().contains_key(*key)
                    && builder
                        ._insns
                        .get(**byte as usize)
                        .is_none_or(|name| name.is_empty())
            })
            .map(|(key, _)| key.clone())
            .collect();
        gap.sort();
        // blackhole.py has no `bhimpl_call_assembler`. Those
        // `extension_insns()` bytes stay reserved for tracing
        // `opimpl_call_assembler_*`.
        let expected = [
            "call_assembler_float_ext/P",
            "call_assembler_int_ext/P",
            "call_assembler_ref_ext/P",
            "call_assembler_void_ext/P",
            "check_neg_index/rid>i",
            "gc_load_indexed_f/riiii>f",
            "getlistitem_gc_f/ridd>f",
            "getlistitem_gc_i/ridd>i",
            "getlistitem_gc_r/ridd>r",
            "newlist/idddd>r",
            "newlist_clear/idddd>r",
            "newlist_hint/idddd>r",
            "record_exact_class/ri",
            "rvmprof_code/ii",
        ];
        assert_eq!(
            gap, expected,
            "the unreachable production-blackhole registration gap drifted; if \
             an opname LEFT this list the codewriter now emits it, so it must \
             be registered in `build_inline_call_only_bh_builder`",
        );
    }

    #[test]
    fn default_bh_builder_unwired_set_matches_task_85_snapshot() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Lock-in: every generated opname must be wired by
        // `wire_bhimpl_handlers`.  Any entry here means codewriter /
        // regalloc emitted a kind shape that no RPython blackhole handler
        // has — fix at upstream emission, do NOT add a `*_r>i` /
        // `*_ir>i` alias.
        let (_builder, mut unwired) = build_default_bh_builder_with_unwired_report();
        unwired.sort();
        // blackhole.py has no `bhimpl_call_assembler`. Those
        // `extension_insns()` bytes stay reserved for tracing
        // `opimpl_call_assembler_*`.
        let expected = [
            "call_assembler_float_ext/P",
            "call_assembler_int_ext/P",
            "call_assembler_ref_ext/P",
            "call_assembler_void_ext/P",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
        assert_eq!(
            unwired, expected,
            "Unwired-opname snapshot drifted. If a new entry \
             appeared, find the new kind-flow bug upstream instead of \
             adding a bhhandler alias.  Existing entries document a \
             pending upstream rewrite — see the `expected` literal.",
        );
    }

    #[test]
    fn default_bh_builder_handler_coverage_report() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Diagnostic: surface the opnames in the real insns table that
        // `wire_bhimpl_handlers` did NOT override.  These fall back to
        // the `setup_insns` placeholder and would panic on dispatch.
        //
        // `BlackholeInterpBuilder::unwired_opnames()` is the accessor
        // that returns the gap.  The current expected unwired set is
        // documented in
        // `default_bh_builder_unwired_set_matches_task_85_snapshot`.
        //
        // The test does NOT fail on unwired opnames — it just reports
        // them.  Gating turns on later once the documented unwired
        // entries are closed at upstream emission.
        let (builder, _) = build_default_bh_builder_with_unwired_report();
        let total = insns_opname_to_byte().len();
        let mut unwired: Vec<&str> = builder.unwired_opnames();
        unwired.sort_unstable();
        let wired = total - unwired.len();
        eprintln!(
            "[jitcode_runtime] coverage: {wired}/{total} opnames wired; \
             {} unwired: {:?}",
            unwired.len(),
            unwired,
        );
        // Sanity: `live/` must be present in the insns table and wired.
        // Any binary that lacks it is structurally broken.
        assert!(
            insns_opname_to_byte().contains_key("live/"),
            "live/ missing from real insns table — broken build",
        );
        assert!(
            !unwired.iter().any(|k| *k == "live/"),
            "live/ must be wired by wire_bhimpl_handlers",
        );
    }

    #[test]
    fn portal_jitcode_is_complete_in_canonical_store() {
        let _test_gil = crate::TestGilGuard::acquire();
        // RPython parity target: the deserialized `ALL_JITCODES` entries
        // are themselves the canonical objects produced by
        // `CodeWriter.make_jitcodes()`. Avoid the transitional
        // build→runtime `From` adapter here and assert directly on the
        // canonical object that build.rs persisted.
        let bt_jc = portal_jitcode().expect("configured portal must resolve to a jitcode");
        assert!(!bt_jc.code.is_empty());
        // `warmspot.py split_graph_and_record_jitdriver` registers the copy
        // cut at `jit_merge_point`.
        let eval_driver = COMPILED_JIT_DRIVERS
            .iter()
            .find(|driver| driver.portal.canonical_key() == "eval::eval_loop_jit_portal")
            .expect("compiled drivers must contain the split eval portal");
        assert_eq!(eval_driver.main_jitcode_index, bt_jc.index());
        assert_eq!(
            bt_jc.num_regs_and_consts_i(),
            bt_jc.num_regs_i() + bt_jc.constants_i.len()
        );
        assert_eq!(
            bt_jc.num_regs_and_consts_r(),
            bt_jc.num_regs_r() + bt_jc.constants_r.len()
        );
        assert_eq!(
            bt_jc.num_regs_and_consts_f(),
            bt_jc.num_regs_f() + bt_jc.constants_f.len()
        );
    }

    #[test]
    fn dispatch_loop_executes_int_add_via_real_insns_table() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Confirm the build-time `pipeline.insns` byte
        // assignments resolve to the real `wire_bhimpl_handlers`
        // dispatch entries — a hand-assembled bytecode using those
        // bytes runs end-to-end through
        // `BlackholeInterpBuilder::dispatch_loop` and lands the
        // expected `bhimpl_int_add` result.
        //
        // RPython parity: same shape as `setup_insns + dispatch_loop +
        // bhimpl_int_add` (blackhole.py + 452-460), but driven
        // by the artifact this binary actually loads — not a synthetic
        // 3-entry insns dict like the analogous test inside
        // majit-metainterp. Closes the build-artifact → runtime →
        // BlackholeInterpBuilder round trip end-to-end.
        //
        // Use the reporting helper here because this test inspects a tiny
        // synthetic bytecode slice and does not need the strict coverage
        // assertion exercised by `build_default_bh_builder()`.
        let (mut builder, _unwired) = build_default_bh_builder_with_unwired_report();

        let table = insns_opname_to_byte();
        let live_byte = *table.get("live/").expect("`live/` must be in insns");
        let int_add_byte = *table
            .get("int_add/ii>i")
            .expect("`int_add/ii>i` must be in insns");
        let int_return_byte = *table
            .get("int_return/i")
            .expect("`int_return/i` must be in insns");

        // live + int_add(r0, r1) → r2 + int_return(r2). The two zero
        // bytes after `live/` are the OFFSET_SIZE liveness offset that
        // `bhimpl_live` skips (blackhole.py).
        let code: Vec<u8> = vec![
            live_byte,
            0x00,
            0x00, //
            int_add_byte,
            0x00,
            0x01,
            0x02, //
            int_return_byte,
            0x02,
        ];

        let mut bh = builder.acquire_interp();
        bh.registers_i = vec![0i64; 3];
        bh.registers_i[0] = 10;
        bh.registers_i[1] = 32;

        let result = builder.dispatch_loop(&mut bh, &code, 0);
        assert!(
            matches!(
                result,
                Err(majit_metainterp::blackhole::DispatchError::LeaveFrame)
            ),
            "dispatch_loop must terminate with LeaveFrame after \
             int_return; got {result:?}",
        );
        assert_eq!(bh.tmpreg_i, 42, "int_add(10, 32) must produce 42");
    }

    #[test]
    fn dispatch_loop_chains_int_add_then_int_sub_via_real_insns_table() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Chain two binops + a label-free linear control
        // flow through `dispatch_loop`. Validates that the second
        // binop reads the register the first wrote (multi-step value
        // flow through the register file) and that two distinct wired
        // bhimpl handlers (`bhimpl_int_add`, `bhimpl_int_sub`) advance
        // `position` correctly back to back.
        //
        // RPython parity: blackhole.py `bhimpl_int_add` +
        // :462-464 `bhimpl_int_sub` chained with the same register
        // file, identical to RPython's per-op `_get_method.handler`
        // dispatch.
        let (mut builder, _unwired) = build_default_bh_builder_with_unwired_report();

        let table = insns_opname_to_byte();
        let live_byte = *table.get("live/").expect("`live/` must be in insns");
        let int_add_byte = *table
            .get("int_add/ii>i")
            .expect("`int_add/ii>i` must be in insns");
        let int_sub_byte = *table
            .get("int_sub/ii>i")
            .expect("`int_sub/ii>i` must be in insns");
        let int_return_byte = *table
            .get("int_return/i")
            .expect("`int_return/i` must be in insns");

        // live + int_add(r0=10, r1=32) → r2 (=42)
        //      + int_sub(r2, r0)        → r3 (=32)
        //      + int_return(r3)
        let code: Vec<u8> = vec![
            live_byte,
            0x00,
            0x00, //
            int_add_byte,
            0x00,
            0x01,
            0x02, //
            int_sub_byte,
            0x02,
            0x00,
            0x03, //
            int_return_byte,
            0x03,
        ];

        let mut bh = builder.acquire_interp();
        bh.registers_i = vec![0i64; 4];
        bh.registers_i[0] = 10;
        bh.registers_i[1] = 32;

        let result = builder.dispatch_loop(&mut bh, &code, 0);
        assert!(
            matches!(
                result,
                Err(majit_metainterp::blackhole::DispatchError::LeaveFrame)
            ),
            "dispatch_loop must terminate with LeaveFrame after \
             int_return; got {result:?}",
        );
        assert_eq!(bh.registers_i[2], 42, "first int_add must store 42 into r2",);
        assert_eq!(
            bh.registers_i[3], 32,
            "second int_sub must store (42-10)=32 into r3",
        );
        assert_eq!(bh.tmpreg_i, 32, "int_return must place r3 into tmpreg_i",);
    }

    #[test]
    fn dispatch_loop_executes_count_up_loop_via_real_insns_table() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Closed loop via `int_lt/ii>i` + `goto_if_not/iL`
        // + `goto/L` — exercises the dispatch_loop's absolute-target
        // label semantics on both backward and forward jumps.
        //
        // pyre's build-time assembler does not currently emit the
        // fused `goto_if_not_int_*` family; the orthodox unfused
        // shape (`int_lt` produces a 0/1 register, `goto_if_not`
        // dispatches on it) is what `pipeline.insns` actually
        // contains, so the loop is wired against the unfused pair.
        //
        // Loop body (count r0 from 0 up to r1=5, step r2=1):
        //
        //   PC=0:  live/
        //   PC=3:  LOOP: int_lt r0, r1 → r3
        //   PC=7:        goto_if_not r3, END   (forward jump)
        //   PC=12:       int_add r0, r2 → r0
        //   PC=16:       goto LOOP=3            (backward jump)
        //   PC=20: END:  int_return r0
        //
        // RPython parity: blackhole.py `bhimpl_goto_if_not`
        // — target is an absolute byte offset into the jitcode
        // `code` array.
        let (mut builder, _unwired) = build_default_bh_builder_with_unwired_report();

        let table = insns_opname_to_byte();
        let live_byte = *table.get("live/").expect("`live/` must be in insns");
        let int_lt_byte = *table
            .get("int_lt/ii>i")
            .expect("`int_lt/ii>i` must be in insns");
        let goto_if_not_byte = *table
            .get("goto_if_not/iL")
            .expect("`goto_if_not/iL` must be in insns");
        let int_add_byte = *table
            .get("int_add/ii>i")
            .expect("`int_add/ii>i` must be in insns");
        let goto_byte = *table.get("goto/L").expect("`goto/L` must be in insns");
        let int_return_byte = *table
            .get("int_return/i")
            .expect("`int_return/i` must be in insns");

        // PC offsets (must match the layout above): LOOP_HEAD = 3, END = 20.
        const LOOP_HEAD: u8 = 3;
        const END: u8 = 20;
        let code: Vec<u8> = vec![
            // PC=0:  live/  (1 + OFFSET_SIZE = 3 bytes)
            live_byte,
            0x00,
            0x00, //
            // PC=3:  int_lt r0, r1 → r3  (1 + 3 = 4 bytes)
            int_lt_byte,
            0x00,
            0x01,
            0x03, //
            // PC=7:  goto_if_not r3, END  (1 + 1 + 3 = 5 bytes)
            goto_if_not_byte,
            0x03,
            END,
            0x00,
            0x00, //
            // PC=12: int_add r0, r2 → r0  (1 + 3 = 4 bytes)
            int_add_byte,
            0x00,
            0x02,
            0x00, //
            // PC=16: goto LOOP_HEAD  (1 + 3 = 4 bytes)
            goto_byte,
            LOOP_HEAD,
            0x00,
            0x00, //
            // PC=20: int_return r0  (1 + 1 = 2 bytes)
            int_return_byte,
            0x00,
        ];
        assert_eq!(code.len(), 22, "loop bytecode must be exactly 22 bytes");

        let mut bh = builder.acquire_interp();
        bh.registers_i = vec![0i64; 4];
        bh.registers_i[0] = 0; // counter
        bh.registers_i[1] = 5; // limit
        bh.registers_i[2] = 1; // step
        // r3 is the int_lt result slot — left zero, written each loop iter.

        let result = builder.dispatch_loop(&mut bh, &code, 0);
        assert!(
            matches!(
                result,
                Err(majit_metainterp::blackhole::DispatchError::LeaveFrame)
            ),
            "dispatch_loop must terminate with LeaveFrame after the \
             loop's int_return; got {result:?}",
        );
        assert_eq!(
            bh.registers_i[0], 5,
            "counter r0 must reach the limit (5) before the loop \
             exits via int_lt(5,5)=0 → goto_if_not jumps to END",
        );
        assert_eq!(bh.tmpreg_i, 5, "int_return must place r0 into tmpreg_i");
    }

    #[test]
    fn dispatch_loop_executes_float_add_via_real_insns_table() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Float register file + ff>f decode/encode +
        // void_return termination.
        //
        //   PC=0:  live/
        //   PC=3:  float_add r0, r1 → r2
        //   PC=7:  void_return
        //
        // RPython parity: blackhole.py `bhimpl_float_add` +
        // :859-862 `bhimpl_void_return`. Pyre's `registers_f` stores
        // `f64::to_bits() as i64`; the `bhhandler_ff_f!` macro decodes
        // via `f64::from_bits` on read and `to_bits()` on write, so
        // the test setup mirrors that encoding.
        //
        // `float_return/f` is wired in `wire_bhimpl_handlers` but is
        // NOT in the build-time `pipeline.insns` (no jitcode emitted
        // by the production assembler currently returns a float — all
        // float ops feed back into either box_float or another float
        // op). The test validates the float register file + binop
        // decode end-to-end and inspects `registers_f[2]` directly.
        let (mut builder, _unwired) = build_default_bh_builder_with_unwired_report();

        let table = insns_opname_to_byte();
        let live_byte = *table.get("live/").expect("`live/` must be in insns");
        let float_add_byte = *table
            .get("float_add/ff>f")
            .expect("`float_add/ff>f` must be in insns");
        let void_return_byte = *table
            .get("void_return/")
            .expect("`void_return/` must be in insns");

        let code: Vec<u8> = vec![
            live_byte,
            0x00,
            0x00, //
            float_add_byte,
            0x00,
            0x01,
            0x02, //
            void_return_byte,
        ];

        let mut bh = builder.acquire_interp();
        bh.registers_f = vec![0i64; 3];
        bh.registers_f[0] = (1.5_f64).to_bits() as i64;
        bh.registers_f[1] = (2.5_f64).to_bits() as i64;

        let result = builder.dispatch_loop(&mut bh, &code, 0);
        assert!(
            matches!(
                result,
                Err(majit_metainterp::blackhole::DispatchError::LeaveFrame)
            ),
            "dispatch_loop must terminate with LeaveFrame after \
             void_return; got {result:?}",
        );
        assert_eq!(
            f64::from_bits(bh.registers_f[2] as u64),
            4.0,
            "float_add(1.5, 2.5) must store 4.0 (bits) into r2",
        );
        assert_eq!(
            bh.return_type,
            majit_metainterp::blackhole::BhReturnType::Void,
            "void_return must set return_type = Void",
        );
    }

    #[test]
    fn dispatch_loop_loads_constant_via_setposition_lifecycle() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Full RPython-shape lifecycle —
        // `acquire_interp` + `setposition` + `dispatch_loop`. Earlier
        // dispatch_loop tests bypassed `setposition` by hand-setting
        // `bh.registers_i = vec![...]`; here we construct a real
        // runtime `JitCode` with `c_num_regs_i = 1` and
        // `constants_i = [42]` so `setposition` allocates a register
        // file of `num_regs_and_consts_i() = 2` slots and copies the
        // constant into slot 1 (RPython
        // `blackhole.py setposition` parity).
        //
        //   slot 0 = scratch dst
        //   slot 1 = constant 42 (preloaded by setposition)
        //
        //   PC=0:  live/
        //   PC=3:  int_copy r1 → r0    (r0 := constant)
        //   PC=6:  int_return r0
        //
        // RPython parity: `bhimpl_int_copy` (blackhole.py)
        // reads from `registers_i[code[pc]]` and writes
        // `registers_i[code[pc+1]]`, which validates that the
        // constants area is reachable through the same register-index
        // protocol the bhimpl handlers consume.
        let (mut builder, _unwired) = build_default_bh_builder_with_unwired_report();

        let table = insns_opname_to_byte();
        let live_byte = *table.get("live/").expect("`live/` must be in insns");
        let int_copy_byte = *table
            .get("int_copy/i>i")
            .expect("`int_copy/i>i` must be in insns");
        let int_return_byte = *table
            .get("int_return/i")
            .expect("`int_return/i` must be in insns");

        let code: Vec<u8> = vec![
            live_byte,
            0x00,
            0x00, //
            int_copy_byte,
            0x01,
            0x00, //   r1 (= constant) → r0
            int_return_byte,
            0x00,
        ];

        let jc = {
            let inner = majit_metainterp::jitcode::JitCode::new("test_setposition");
            inner.set_body(majit_jitcode::jitcode::JitCodeBody {
                c_num_regs_i: 1,
                constants_i: vec![42],
                code: code.clone(),
                ..Default::default()
            });
            std::sync::Arc::new(inner)
        };

        let mut bh = builder.acquire_interp();
        bh.setposition(jc.clone(), 0);

        // setposition must have allocated num_regs_i + constants_i.len() slots
        // and copied the constant into the upper half.
        assert_eq!(
            bh.registers_i.len(),
            2,
            "setposition must size registers_i to num_regs_and_consts_i = 2",
        );
        assert_eq!(
            bh.registers_i[1], 42,
            "setposition must copy constants_i[0]=42 into slot num_regs_i = 1",
        );

        let result = builder.dispatch_loop(&mut bh, &jc.code, 0);
        assert!(
            matches!(
                result,
                Err(majit_metainterp::blackhole::DispatchError::LeaveFrame)
            ),
            "dispatch_loop must terminate with LeaveFrame after \
             int_return; got {result:?}",
        );
        assert_eq!(
            bh.registers_i[0], 42,
            "int_copy r1→r0 must move the preloaded constant 42 into r0",
        );
        assert_eq!(bh.tmpreg_i, 42, "int_return must surface 42 via tmpreg_i");
    }

    #[test]
    fn dispatch_loop_executes_ref_return_via_real_insns_table() {
        let _test_gil = crate::TestGilGuard::acquire();
        // Ref register file + ref_return r-typed
        // termination — fills the third register-file dimension that
        // the earlier dispatch_loop tests did not touch.
        //
        // The build-time insns table has only `ref_return/r` from the
        // `ref_*` family (no `ref_copy/r>r`, no `ref_push/r`, no
        // `ref_pop/>r`) — pyre's production assembler does not emit
        // those today. So the smallest ref-typed round-trip uses
        // `ref_return/r` as the sole ref-side opcode and validates
        // that `registers_r[k]` is reachable through the standard
        // `r`-argcode protocol that `bhhandler_*` macros consume.
        //
        //   PC=0: live/
        //   PC=3: ref_return r0
        //
        // RPython parity: blackhole.py `bhimpl_ref_return`.
        // `registers_r` and `tmpreg_r` store ref pointers as raw `i64`
        // bits; the test uses an arbitrary nonzero pattern to verify
        // the read is byte-for-byte without dereferencing.
        let (mut builder, _unwired) = build_default_bh_builder_with_unwired_report();

        let table = insns_opname_to_byte();
        let live_byte = *table.get("live/").expect("`live/` must be in insns");
        let ref_return_byte = *table
            .get("ref_return/r")
            .expect("`ref_return/r` must be in insns");

        let code: Vec<u8> = vec![
            live_byte,
            0x00,
            0x00, //
            ref_return_byte,
            0x00,
        ];

        let mut bh = builder.acquire_interp();
        bh.registers_r = vec![0i64; 1];
        // Arbitrary nonzero pattern. Treated as a raw ref pointer; the
        // test does not dereference it.
        let probe: i64 = 0x1234_5678_9abc_def0_u64 as i64;
        bh.registers_r[0] = probe;

        let result = builder.dispatch_loop(&mut bh, &code, 0);
        assert!(
            matches!(
                result,
                Err(majit_metainterp::blackhole::DispatchError::LeaveFrame)
            ),
            "dispatch_loop must terminate with LeaveFrame after \
             ref_return; got {result:?}",
        );
        assert_eq!(
            bh.tmpreg_r, probe,
            "ref_return must place r0's bits into tmpreg_r byte-for-byte",
        );
        assert_eq!(
            bh.return_type,
            majit_metainterp::blackhole::BhReturnType::Ref,
            "ref_return must set return_type = Ref",
        );
    }

    /// Split-portal graph after `warmspot.py` `split_graph_and_record_jitdriver`.
    const PYPYJIT_PORTAL_KEY: &str = "eval::eval_loop_jit_portal";

    /// Portal rewrite is the only red ABI: `jtransform.py`
    /// `autodetect_jit_markers_redvars` produces the list, `warmspot.py`
    /// `make_args_specification` / `split_graph_and_record_jitdriver`
    /// consume it. The marker's explicit red operands declare which live
    /// variable is which; `red_marker_positions` is `Some` injective map
    /// detected-slot → marker-operand index when every detected red is a
    /// marker operand, and `None` when at least one detected red is not.
    #[test]
    fn compiled_driver_red_layout_matches_portal_banks_and_runtime_seeders() {
        use crate::extend_state::{
            LIST_EXTEND_MARKER_REDS, LIST_EXTEND_PORTAL_KEY, list_extend_live_values,
        };
        use crate::filter_state::{FILTER_MARKER_REDS, FILTER_PORTAL_KEY, filter_live_values};
        use crate::genentry_state::GENENTRY_PORTAL_KEY;
        use crate::sortkey_state::{
            SORTKEY_MARKER_REDS, SORTKEY_PORTAL_KEY, SortkeyJitState, sortkey_live_values,
        };
        use crate::state::PyreJitState;
        use crate::tuplehash_state::{
            TUPLEHASH_MARKER_REDS, TUPLEHASH_PORTAL_KEY, TupleHashJitState, tuple_hash_live_values,
        };
        use crate::unpack_into_state::{
            UNPACK_INTO_MARKER_REDS, UNPACK_INTO_PORTAL_KEY, unpack_into_live_values,
        };
        use crate::unpack_state::{
            UNPACKITERABLE_MARKER_REDS, UNPACKITERABLE_PORTAL_KEY, UnpackJitState,
            unpackiterable_live_values,
        };
        use crate::update_set_state::{
            UPDATE_SET_MARKER_REDS, UPDATE_SET_PORTAL_KEY, update_set_live_values,
        };
        use majit_ir::{GcRef, Type, Value};
        use majit_metainterp::decode_jit_merge_point_banks;
        use pyre_object::PyObjectRef;

        let keys: Vec<String> = COMPILED_JIT_DRIVERS
            .iter()
            .map(|driver| driver.portal.canonical_key())
            .collect();
        assert_eq!(
            keys.len(),
            9,
            "nine configured drivers (jd0-jd8), got {keys:?}"
        );

        for driver in COMPILED_JIT_DRIVERS.iter() {
            let key = driver.portal.canonical_key();
            let portal = portal_jitcode_for_key(&key)
                .unwrap_or_else(|| panic!("portal jitcode for `{key}`"));
            let merge_points: Vec<_> = decoded_ops(&portal.code)
                .filter(|op| op.opname == "jit_merge_point")
                .collect();
            assert_eq!(
                merge_points.len(),
                1,
                "`{key}` portal must have one jit_merge_point"
            );
            let banks = decode_jit_merge_point_banks(&portal.code, merge_points[0].pc);
            let kinds = [
                vec![Type::Int; banks.red_i.len()],
                vec![Type::Ref; banks.red_r.len()],
                vec![Type::Float; banks.red_f.len()],
            ]
            .concat();
            assert_eq!(
                kinds, driver.red_args_types,
                "`{key}` merge-point I/R/F kinds vs red_args_types"
            );

            let descriptor = match key.as_str() {
                k if k == PYPYJIT_PORTAL_KEY => PyreJitState::pypyjit_driver_descriptor(),
                k if k == UNPACKITERABLE_PORTAL_KEY => {
                    UnpackJitState::unpackiterable_driver_descriptor()
                }
                k if k == GENENTRY_PORTAL_KEY => PyreJitState::generatorentry_driver_descriptor(),
                k if k == TUPLEHASH_PORTAL_KEY => TupleHashJitState::tuple_hash_driver_descriptor(),
                k if k == LIST_EXTEND_PORTAL_KEY => {
                    crate::extend_state::ExtendJitState::list_extend_driver_descriptor()
                }
                k if k == FILTER_PORTAL_KEY => {
                    crate::filter_state::FilterJitState::filter_driver_descriptor()
                }
                k if k == UNPACK_INTO_PORTAL_KEY => {
                    crate::unpack_into_state::UnpackIntoJitState::unpack_into_driver_descriptor()
                }
                k if k == SORTKEY_PORTAL_KEY => SortkeyJitState::sortkey_driver_descriptor(),
                k if k == crate::update_set_state::UPDATE_SET_PORTAL_KEY => {
                    crate::update_set_state::UpdateSetJitState::update_set_driver_descriptor()
                }
                other => panic!("unexpected compiled driver `{other}`"),
            };
            let runtime_types: Vec<Type> = descriptor.reds().iter().map(|var| var.tp).collect();
            assert_eq!(
                runtime_types, driver.red_args_types,
                "`{key}` descriptor.reds() types vs recorded"
            );

            let positions = driver.red_marker_positions.as_deref();
            let positions =
                positions.unwrap_or_else(|| panic!("`{key}` detected reds are marker operands"));
            // Marker operands and the values the runtime seeds, both in their
            // own order; `positions` maps a seeded slot to its operand.
            let obj = 0x44 as PyObjectRef;
            let list_w = 0x100 as PyObjectRef;
            let w_item = 0x180 as PyObjectRef;
            let word = |obj: PyObjectRef| Value::Ref(GcRef(obj as usize));
            let (declared, marker, live) = match key.as_str() {
                k if k == TUPLEHASH_PORTAL_KEY => (
                    TUPLEHASH_MARKER_REDS.as_slice(),
                    vec![word(obj), Value::Int(11), Value::Int(22), Value::Int(33)],
                    tuple_hash_live_values(11, 22, 33, obj).to_vec(),
                ),
                k if k == SORTKEY_PORTAL_KEY => (
                    SORTKEY_MARKER_REDS.as_slice(),
                    vec![Value::Int(0), word(list_w), word(obj)],
                    sortkey_live_values(0, list_w, obj).to_vec(),
                ),
                k if k == UPDATE_SET_PORTAL_KEY => (
                    UPDATE_SET_MARKER_REDS.as_slice(),
                    vec![word(obj), word(list_w), word(w_item), Value::Int(1)],
                    update_set_live_values(obj, list_w, w_item, 1).to_vec(),
                ),
                k if k == UNPACKITERABLE_PORTAL_KEY => (
                    UNPACKITERABLE_MARKER_REDS.as_slice(),
                    vec![word(obj), word(list_w)],
                    unpackiterable_live_values(obj, list_w).to_vec(),
                ),
                k if k == FILTER_PORTAL_KEY => (
                    FILTER_MARKER_REDS.as_slice(),
                    vec![word(obj), word(list_w)],
                    filter_live_values(obj, list_w).to_vec(),
                ),
                k if k == UNPACK_INTO_PORTAL_KEY => (
                    UNPACK_INTO_MARKER_REDS.as_slice(),
                    vec![word(obj), word(list_w)],
                    unpack_into_live_values(obj, list_w).to_vec(),
                ),
                k if k == LIST_EXTEND_PORTAL_KEY => (
                    LIST_EXTEND_MARKER_REDS.as_slice(),
                    vec![word(obj), word(list_w), Value::Int(3)],
                    list_extend_live_values(obj, list_w, 3).to_vec(),
                ),
                _ => {
                    let identity: Vec<u32> = (0..driver.red_args_types.len() as u32).collect();
                    assert_eq!(positions, identity, "`{key}` explicit reds in order");
                    continue;
                }
            };
            let mut sorted = positions.to_vec();
            sorted.sort_unstable();
            let all: Vec<u32> = (0..declared.len() as u32).collect();
            assert_eq!(sorted, all, "`{key}` maps onto every marker operand");
            let operands = positions.iter().map(|&pos| pos as usize);
            let types: Vec<Type> = operands.clone().map(|pos| declared[pos].1).collect();
            assert_eq!(types, driver.red_args_types, "`{key}` operand kinds");
            let seeded: Vec<Value> = operands.map(|pos| marker[pos]).collect();
            assert_eq!(live, seeded, "`{key}` runtime seeder order");
        }
    }

    /// A codewritten `__run_*` graph is keyed by the live
    /// `BuiltinActivation.run` word (`pyjitpl.py`
    /// `MetaInterpStaticData.bytecode_for_address`; the heap function
    /// pointer is `jitcode.fnaddr`).
    #[test]
    fn builtin_activation_run_words_are_jitcode_addresses() {
        let _test_gil = crate::TestGilGuard::acquire();
        let index = jitcode_index();
        let mut harvest_keys = std::collections::BTreeSet::new();
        for path in &index.paths {
            if let Some(p) = path {
                harvest_keys.insert(p.canonical_key());
                harvest_keys.insert(p.display_name());
            }
        }
        for group in &index.alias_groups {
            for p in group {
                harvest_keys.insert(p.canonical_key());
                harvest_keys.insert(p.display_name());
            }
        }

        let mut misses = Vec::new();
        let mut encode_hit = false;
        let mut put_seen = false;
        let mut put_hit = false;
        pyre_interpreter::gateway::for_each_builtin_activation_descriptor(|activation| {
            let addr = activation.run as *const () as usize;
            let stripped = activation
                .path
                .split_once("::")
                .map(|(_, rest)| rest)
                .unwrap_or(activation.path);
            let jitcode_present =
                harvest_keys.contains(activation.path) || harvest_keys.contains(stripped);
            let ict = crate::state::bytecode_for_address(addr);
            if activation.path.contains("_codecs::__run_readbuffer_encode") {
                encode_hit = ict.is_some();
            }
            if activation
                .path
                .contains("_queue::simplequeue_methods::__run_put")
            {
                put_seen = true;
                put_hit = ict.is_some();
            }
            if jitcode_present && ict.is_none() {
                misses.push(activation.path);
            }
        });
        assert!(
            misses.is_empty(),
            "codewritten __run_* must be keyed by the live run word: {misses:?}"
        );
        assert!(
            encode_hit,
            "_codecs::__run_readbuffer_encode must be bytecode_for_address HIT"
        );
        if put_seen {
            assert!(
                put_hit,
                "_queue::simplequeue_methods::__run_put must be bytecode_for_address HIT"
            );
        }
    }

    /// CALL_KW wrap-permute misses descend `gateway.py BuiltinCode.funcrun_obj`
    /// through the same seeded helpers the positional bind path uses.
    #[test]
    fn call_kw_miss_funcrun_obj_helpers_are_seeded() {
        let run = pathed_jitcode_cached("gateway::builtin_code_run_scope")
            .expect("seeded gateway::builtin_code_run_scope");
        assert_eq!(
            run.calldescr().arg_classes.as_str(),
            "rr",
            "funcrun_obj zip-splits mixed args by this ABI"
        );
        let bind = pathed_jitcode_cached("argument::Arguments::match_signature")
            .expect("seeded argument::Arguments::match_signature");
        assert!(
            !bind.calldescr().arg_classes.is_empty(),
            "match_signature binder must have an ABI"
        );
        let combine = pathed_jitcode_cached("argument::call_function_ex_arguments_w")
            .expect("seeded argument::call_function_ex_arguments_w");
        assert_eq!(
            combine.calldescr().arg_classes.as_str(),
            "rrr",
            "call_function_ex_arguments_w zip-splits mixed args by this ABI"
        );
        let starstar = pathed_jitcode_cached("argument::combine_starstarargs_wrapped")
            .expect("seeded argument::combine_starstarargs_wrapped");
        assert_eq!(
            starstar.calldescr().arg_classes.as_str(),
            "rrrr",
            "combine_starstarargs_wrapped zip-splits mixed args by this ABI"
        );
        let dispatcher = pathed_jitcode_cached("dictstrategy::DictStrategy::view_as_kwargs")
            .expect("seeded dictstrategy::DictStrategy::view_as_kwargs");
        assert!(
            !dispatcher.calldescr().arg_classes.is_empty(),
            "DictStrategy::view_as_kwargs redispatch must have an ABI"
        );
        let unicode =
            pathed_jitcode_cached("dictmultiobject::w_dict_view_as_kwargs_unicode_strategy")
                .or_else(|| {
                    pathed_jitcode_cached(
                        "dictmultiobject::w_dict_view_as_kwargs_unicode_strategy_look_inside_iff",
                    )
                })
                .expect("seeded UnicodeDictStrategy.view_as_kwargs look_inside_iff body");
        assert!(
            !unicode.calldescr().arg_classes.is_empty(),
            "unicode view_as_kwargs look_inside_iff must have an ABI"
        );
    }

    /// Word-ABI `view_as_kwargs` tuple: MiniMark traces `__pos_0` / `__pos_1`
    /// after a minor and a major when only that tuple is rooted.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn view_as_kwargs_tuple_survives_minor_and_major() {
        let _test_gil = crate::TestGilGuard::acquire();
        crate::run_in_child(view_as_kwargs_tuple_survives_minor_and_major_body);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn view_as_kwargs_tuple_survives_minor_and_major_body() {
        use majit_gc::GcAllocator;
        use majit_gc::collector::MiniMarkGC;
        use majit_gc::trace::TypeInfo;
        use majit_ir::descr::{FieldDescr, SizeDescr};

        let _hook_lock = pyre_object::gc_hook::hook_test_guard();
        assert!(
            !majit_gc::gc_sync::is_initialized(),
            "child process must start without a collector"
        );
        majit_gc::gc_sync::store_singleton(Box::new(MiniMarkGC::new()));
        majit_gc::gc_sync::gc_op(|gc| {
            let object_size = std::mem::size_of::<pyre_object::PyObject>();
            while gc.types.len() < pyre_object::PY_OBJECT_ARRAY_GC_TYPE_ID as usize {
                let _ = gc.register_type(TypeInfo::object(object_size));
            }
            let token = pyre_object::object_array::ITEMS_BLOCK_TOKEN;
            let tid = gc.register_type(TypeInfo::varsize(
                token.base_size,
                token.item_size,
                token.len_offset,
                true,
                Vec::new(),
            ));
            assert_eq!(tid, pyre_object::PY_OBJECT_ARRAY_GC_TYPE_ID);
        });
        materialize_gccache_owned_descrs();

        fn collecting(type_id: u32, size: usize) -> pyre_object::gc_hook::GCREF {
            majit_gc::gc_sync::gc_op(|gc| gc.alloc_with_type(type_id, size).0 as _)
        }
        fn young_nonmoving(type_id: u32, size: usize) -> pyre_object::gc_hook::GCREF {
            majit_gc::gc_sync::gc_op(|gc| {
                gc.alloc_young_nonmoving_typed_no_collect(type_id, size).0 as _
            })
        }
        pyre_object::gc_hook::register_gc_alloc_collecting_hook(collecting);
        pyre_object::gc_hook::register_gc_alloc_young_nonmoving_no_collect_hook(young_nonmoving);

        let (ka, kb, va, vb, unicode) = unsafe {
            let ka = pyre_object::w_str_new("a");
            let kb = pyre_object::w_str_new("b");
            let va = pyre_object::w_int_new(1);
            let vb = pyre_object::w_int_new(2);
            let unicode = pyre_object::w_dict_new();
            pyre_object::w_dict_store(unicode, ka, va);
            pyre_object::w_dict_store(unicode, kb, vb);
            (ka, kb, va, vb, unicode)
        };
        let mut word_addr = None;
        pyre_object::lltype::for_each_fnptr_field_function(|path, function| {
            if path.ends_with("::unicode_dict_class::view_as_kwargs") {
                word_addr = Some(function.addr);
            }
        });
        let word: unsafe extern "C" fn(i64, i64) -> i64 = unsafe {
            std::mem::transmute(word_addr.expect("unicode_dict_class::view_as_kwargs word"))
        };
        let strategy = unsafe { pyre_object::w_dict_get_strategy(unicode) };
        let tuple_word = unsafe {
            word(
                strategy as *const _ as usize as i64,
                unicode as usize as i64,
            )
        };
        assert_ne!(tuple_word, 0, "tuple GCREF");

        let mut tuple = GcRef(tuple_word as usize);
        majit_gc::gc_sync::gc_op(|gc| unsafe {
            gc.roots.add(&mut tuple);
            gc.do_collect_nursery();
            gc.do_collect_full();
        });

        let group = pyre_object::lltype::view_as_kwargs_tuple_group();
        let offset_of = |name: &str| {
            group
                .field_descrs
                .iter()
                .find(|field| field.field_key() == name)
                .unwrap_or_else(|| panic!("{name}"))
                .offset()
        };
        let off0 = offset_of("__pos_0");
        let off1 = offset_of("__pos_1");
        let cache_key = group.size_descr.cache_key();
        let tid = group.size_descr.type_id();
        assert!(
            majit_ir::descr::is_collector_size_tid(cache_key, tid),
            "tuple tid {tid} must be a collector id"
        );
        let (names, values) = unsafe {
            let base = tuple.0 as *mut u8;
            (
                base.add(off0)
                    .cast::<*mut pyre_object::FixedObjectArray>()
                    .read(),
                base.add(off1)
                    .cast::<*mut pyre_object::FixedObjectArray>()
                    .read(),
            )
        };
        unsafe {
            assert!(!names.is_null());
            assert!(!values.is_null());
            assert_eq!((*names).len(), 2);
            assert_eq!((*values).len(), 2);
            assert_eq!((*names).as_slice(), &[ka, kb]);
            assert_eq!((*values).as_slice(), &[va, vb]);
        }
    }

    /// Adapter group and the `new` SizeDescr in a dict-strategy
    /// `view_as_kwargs` jitcode share cache_key, size, and field offsets.
    ///
    /// ICT of `unicode_dict_class::VTABLE.method_view_as_kwargs` hits the
    /// class wrapper / dispatcher (`news=[]`). The pair `newtuple` lives in
    /// the orig body (`_orig_w_dict_view_as_kwargs_unicode_strategy`) and
    /// the `look_inside_iff` trampoline (`w_dict_view_as_kwargs_unicode_strategy`).
    #[test]
    fn view_as_kwargs_jitcode_tuple_matches_adapter_group() {
        use majit_ir::descr::{FieldDescr, SizeDescr};

        let _test_gil = crate::TestGilGuard::acquire();
        let group = pyre_object::lltype::view_as_kwargs_tuple_group();
        let expected_key = group.size_descr.cache_key();
        let expected_size = group.size_descr.size();
        let expected_offs: Vec<(String, usize)> = group
            .field_descrs
            .iter()
            .map(|field| (field.field_key().to_string(), field.offset()))
            .collect();
        let news_of = |code: &[u8]| -> Vec<(u64, usize, Vec<(String, usize)>)> {
            let mut seen = Vec::new();
            for op in decoded_ops(code) {
                if !op.key.starts_with("new/d>r") {
                    continue;
                }
                let Some(d_index) = decoded_op_descr_index(code, &op) else {
                    continue;
                };
                let Some(descr) = descr_ref_at(d_index as usize) else {
                    continue;
                };
                let Some(sd) = descr.as_size_descr() else {
                    continue;
                };
                let fields: Vec<(String, usize)> = sd
                    .all_fielddescrs()
                    .iter()
                    .map(|field| (field.field_key().to_string(), field.offset()))
                    .collect();
                seen.push((sd.cache_key(), sd.size(), fields));
            }
            seen
        };
        let slot =
            pyre_object::dictmultiobject::unicode_dict_class::VTABLE.method_view_as_kwargs as usize;
        let mut word_addr = None;
        pyre_object::lltype::for_each_fnptr_field_function(|path, function| {
            if path.ends_with("::unicode_dict_class::view_as_kwargs") {
                word_addr = Some(function.addr);
            }
        });
        let mut candidates: Vec<(&str, Option<usize>)> = vec![
            (
                "dictmultiobject::_orig_w_dict_view_as_kwargs_unicode_strategy",
                compute_pathed_jitcode_index(
                    "dictmultiobject::_orig_w_dict_view_as_kwargs_unicode_strategy",
                ),
            ),
            (
                "dictmultiobject::w_dict_view_as_kwargs_unicode_strategy",
                compute_pathed_jitcode_index(
                    "dictmultiobject::w_dict_view_as_kwargs_unicode_strategy",
                ),
            ),
            (
                "dictmultiobject::UnicodeDictStrategy::view_as_kwargs",
                compute_pathed_jitcode_index(
                    "dictmultiobject::UnicodeDictStrategy::view_as_kwargs",
                ),
            ),
            (
                "dictmultiobject::unicode_dict_class::view_as_kwargs",
                compute_pathed_jitcode_index("dictmultiobject::unicode_dict_class::view_as_kwargs"),
            ),
            (
                "dictstrategy::DictStrategy::view_as_kwargs",
                compute_pathed_jitcode_index("dictstrategy::DictStrategy::view_as_kwargs"),
            ),
            (
                "baseobjspace::view_as_kwargs",
                compute_pathed_jitcode_index("baseobjspace::view_as_kwargs"),
            ),
            (
                "argument::combine_starstarargs_wrapped",
                compute_pathed_jitcode_index("argument::combine_starstarargs_wrapped"),
            ),
            ("ict-native", indirectcalltarget_index_for_address(slot)),
            (
                "ict-word",
                word_addr.and_then(indirectcalltarget_index_for_address),
            ),
        ];
        let mut seen_indices = std::collections::HashSet::new();
        let mut dumps = Vec::new();
        let mut matched = false;
        for (label, index) in candidates.drain(..) {
            let Some(index) = index else {
                dumps.push(format!("{label}: missing"));
                continue;
            };
            if !seen_indices.insert(index) {
                dumps.push(format!("{label}#{index}: duplicate"));
                continue;
            }
            let Some(jc) = get_jitcode_by_index(index) else {
                dumps.push(format!("{label}#{index}: no jitcode"));
                continue;
            };
            let news = news_of(&jc.code);
            dumps.push(format!(
                "{}#{} name={} news={:?}",
                label, index, jc.name, news
            ));
            for (key, size, fields) in &news {
                let is_pair = *size == expected_size
                    && expected_offs
                        .iter()
                        .all(|(name, offset)| fields.iter().any(|(n, o)| n == name && o == offset));
                if *key == expected_key {
                    assert_eq!(*size, expected_size, "view_as_kwargs new size");
                    for (name, offset) in &expected_offs {
                        assert!(
                            fields
                                .iter()
                                .any(|(got_name, got_off)| got_name == name && got_off == offset),
                            "view_as_kwargs new missing {name}@{offset}, got {fields:?}"
                        );
                    }
                    matched = true;
                    break;
                }
                if is_pair {
                    panic!(
                        "view_as_kwargs jitcode {} ({label}) pair new SizeDescr cache_key {key:#x} \
                         size {size} fields {fields:?}; adapter cache_key {expected_key:#x} \
                         size {expected_size}",
                        jc.name
                    );
                }
            }
            if matched {
                break;
            }
        }
        assert!(
            matched,
            "view_as_kwargs jitcode has no new SizeDescr with adapter cache_key {expected_key:#x} \
             size {expected_size}; candidates:\n{}",
            dumps.join("\n")
        );
    }
}
