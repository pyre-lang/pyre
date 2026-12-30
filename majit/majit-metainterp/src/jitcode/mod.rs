mod assembler;
mod embedded;
mod frozen_effects;
pub mod support;

pub(crate) use assembler::scalar_size;
pub use assembler::{JitCodeBuilder, JitCodeIntOperand, live_slots_for_state_field_jit};
pub use embedded::EmbeddedJitCodeTable;
pub use majit_jitcode::jitcode::{
    BhCallDescr as CanonicalBhCallDescr, BhDescr as CanonicalBhDescr, BhInteriorFieldSpec,
    JitCode as CanonicalJitCode,
};

// `BC_*` constants and `MAX_HOST_CALL_ARITY` live in
// `majit_jitcode::insns` (, slice #86c). The module is
// re-exported here as the canonical access path; in-crate and external
// consumers reach `BC_*` / `MAX_HOST_CALL_ARITY` via
// `jitcode::insns::BC_*`.
pub use majit_jitcode::insns;

/// Alias for `BC_JUMP`; used in dispatch JitCode loop-close tests
/// (7) and `jitcode_lower::lower_dispatch_body` jump emission.
pub const BC_GOTO: u8 = insns::BC_JUMP;

// `insn_byte` and `wellknown_bh_insns` were moved to
// `majit_jitcode::insns` in slice #86d. Re-exports keep
// internal callers (`jitcode::assembler::JitCodeBuilder`) and external
// callers (`pyre/pyre-jit/src/jit/assembler.rs`) resolving unchanged
// — the import-path sweep is slice #86e.
pub(crate) use majit_jitcode::insns::insn_byte;

pub use majit_jitcode::insns::{extension_insns, wellknown_bh_insns};

/// Re-export of the canonical `enumerate_vars` function so existing
/// metainterp callers can keep using `crate::jitcode::enumerate_vars`.
///
/// RPython places this function in `rpython/jit/codewriter/jitcode.py`,
/// not in metainterp. majit follows the same module placement: the
/// definition lives in `majit_jitcode::jitcode::enumerate_vars`.
pub use majit_jitcode::jitcode::enumerate_vars;

// Runtime descr pool types — RPython
// `BlackholeInterpBuilder.descrs` / `BlackholeInterpreter.descrs`
// (`blackhole.py`, `blackhole.py`).
//
// RPython keeps the descr pool on the blackhole interpreter, NOT on
// the JitCode object.  In majit the canonical
// `majit_jitcode::jitcode::JitCode` mirrors that — it is a
// source-only RPython parity type with no descrs field.  The runtime
// adapter state (descrs pool + call/assembler targets) lives here
// alongside the wrapper `JitCode` defined below, which carries
// `pub exec: JitCodeExecState` as a sibling of the canonical core.
//
// These types are runtime-only — they reference raw `*const ()`
// trampoline addresses and live `Arc<JitCode>` callee handles, neither
// of which has a representation in the codewriter source layer.

/// Trace-side function target descriptor for `BC_CALL_*` /
/// `BC_RESIDUAL_CALL_*`.  RPython `blackhole.py bhimpl_residual_call_r_i` reads the
/// callee function address from an int register (`i` argcode) and the
/// calling convention from a descr (`d` argcode); pyre bundles the
/// trace-side and concrete (non-JIT) function pointers into a single
/// descriptor slot because the runtime emitter wires both pointers
/// through one indirection.
///
/// `effect_info_slot` is the per-target analyzer-result classification
/// (`call.py getcalldescr`'s `extraeffect` selection without
/// the graph-based analyzer chain — see
/// [`crate::call_descr::EffectInfoSlot`]).  Callers that have a
/// resolved `JitCallTarget` thread the slot through
/// `make_call_descr_from_target_slot` so the recorded descr carries
/// the right `EffectInfo` instead of the `default_effect_info()`
/// fallback.  The default ([`crate::call_descr::EffectInfoSlot::CanRaise`]) preserves the
/// pre-G-2 behaviour for every existing construction site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitCallTarget {
    pub trace_ptr: *const (),
    pub concrete_ptr: *const (),
    pub effect_info_slot: crate::call_descr::EffectInfoSlot,
    /// Per-callee `save_err` decoration mirroring upstream
    /// `rffi.py call_external_function._call_aroundstate_target_ =
    /// (funcptr, save_err)`.  Read at descr-build time by
    /// `codewriter/call.py getcalldescr` to populate
    /// `EffectInfo.call_release_gil_target = (realfuncaddr, tgt_saveerr)`
    /// (`effectinfo.py, 197`).  `RFFI_ERR_NONE = 0` matches the
    /// `llexternal` default (`rffi.py`); release-gil callees that
    /// preserve `errno`, `winerror`, etc. carry one of the
    /// `RFFI_ERR_*` flags (`rffi.py`).
    pub save_err: i32,
    /// Funcaddr before it is narrowed to `*const ()`. A symbolic hash
    /// carries bits above a wasm32 pointer, so the later
    /// `is_symbolic_fnaddr` check reads this word. Zero means the
    /// pointer itself is the address.
    pub fnaddr_word: i64,
}

impl JitCallTarget {
    pub fn new(trace_ptr: *const (), concrete_ptr: *const ()) -> Self {
        Self {
            trace_ptr,
            concrete_ptr,
            effect_info_slot: crate::call_descr::EffectInfoSlot::CanRaise,
            save_err: 0,
            fnaddr_word: 0,
        }
    }

    /// Pair both pointers with the full funcaddr word. The pointer
    /// narrowing drops bits above `usize` on wasm32; `fnaddr_word`
    /// keeps the symbolic-hash tag for `is_symbolic_fnaddr`. A word read
    /// from a function-pointer field names its call entry here
    /// (`majit_ir::helper_fnaddr::word_entry`).
    pub fn from_fnaddr(funcptr: i64) -> Self {
        let funcptr = majit_ir::helper_fnaddr::word_entry(funcptr);
        let ptr = funcptr as *const ();
        Self {
            trace_ptr: ptr,
            concrete_ptr: ptr,
            effect_info_slot: crate::call_descr::EffectInfoSlot::CanRaise,
            save_err: 0,
            fnaddr_word: funcptr,
        }
    }

    /// Word `is_symbolic_fnaddr` must see. A recorded funcaddr wins
    /// over the narrowed pointer.
    pub fn fnaddr_for_symbolic_check(self, concrete_ptr: *const ()) -> i64 {
        if self.fnaddr_word != 0 {
            self.fnaddr_word
        } else {
            concrete_ptr as i64
        }
    }

    /// Construct a target with an explicit
    /// [`crate::call_descr::EffectInfoSlot`] classification.  Used by
    /// the macro-time helper registration paths that statically know
    /// the callee's `_canraise` / `_elidable_function_` /
    /// `_jit_loop_invariant_` flags.
    pub fn with_effect_info_slot(
        trace_ptr: *const (),
        concrete_ptr: *const (),
        effect_info_slot: crate::call_descr::EffectInfoSlot,
    ) -> Self {
        Self {
            trace_ptr,
            concrete_ptr,
            effect_info_slot,
            save_err: 0,
            fnaddr_word: 0,
        }
    }

    /// Construct a release-gil target carrying the wrapper callable's
    /// `_call_aroundstate_target_ = (funcptr, save_err)` decoration
    /// (`rffi.py`).  `effect_info_slot` is unused by release-gil
    /// dispatchers but kept for the dedup key triple.
    pub fn with_save_err(
        trace_ptr: *const (),
        concrete_ptr: *const (),
        effect_info_slot: crate::call_descr::EffectInfoSlot,
        save_err: i32,
    ) -> Self {
        Self {
            trace_ptr,
            concrete_ptr,
            effect_info_slot,
            save_err,
            fnaddr_word: 0,
        }
    }
}

/// Compiled-loop target for `BC_CALL_ASSEMBLER_*`.
///
/// Upstream `op.getdescr()` IS the `JitCellToken`. The tracer upgrades
/// this Weak and records the same Arc on the CALL_ASSEMBLER descr.
/// `concrete_ptr` is the pointer the blackhole interpreter calls when
/// the trace bails out before the loop is compiled.
#[derive(Clone, Debug)]
pub struct JitCallAssemblerTarget {
    pub token: std::sync::Weak<majit_backend::JitCellToken>,
    pub concrete_ptr: *const (),
}

impl PartialEq for JitCallAssemblerTarget {
    fn eq(&self, other: &Self) -> bool {
        self.token.ptr_eq(&other.token) && self.concrete_ptr == other.concrete_ptr
    }
}

impl Eq for JitCallAssemblerTarget {}

impl JitCallAssemblerTarget {
    pub fn new(
        token: &std::sync::Arc<majit_backend::JitCellToken>,
        concrete_ptr: *const (),
    ) -> Self {
        Self {
            token: std::sync::Arc::downgrade(token),
            concrete_ptr,
        }
    }

    pub fn unresolved(concrete_ptr: *const ()) -> Self {
        Self {
            token: std::sync::Weak::new(),
            concrete_ptr,
        }
    }
}

/// Per-arg kind tag for typed call argument streams.  Mirrors the
/// `i`/`r`/`f` register-bank chars RPython carries in
/// `BlackholeInterpBuilder.descrs` argcode bytes (`blackhole.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitArgKind {
    Int = 0,
    Ref = 1,
    Float = 2,
}

impl JitArgKind {
    pub fn encode(self) -> u8 {
        self as u8
    }

    pub fn decode(byte: u8) -> Self {
        match byte {
            0 => Self::Int,
            1 => Self::Ref,
            2 => Self::Float,
            other => panic!("unknown jitcode arg kind {other}"),
        }
    }

    /// Map a [`majit_ir::Type`] to its `JitArgKind`.  RPython encodes
    /// the same mapping inline in `_build_allboxes` per
    /// `pyjitpl.py` (`history.INT`/`history.REF`/`history.FLOAT`
    /// chars + `'S'` single-float / `'L'` long-long aliases).  Pyre's
    /// `Type::Void` has no JitArgKind because void calls carry no
    /// argbox.
    pub fn from_type(ty: majit_ir::Type) -> Option<Self> {
        match ty {
            majit_ir::Type::Int => Some(Self::Int),
            majit_ir::Type::Ref => Some(Self::Ref),
            majit_ir::Type::Float => Some(Self::Float),
            majit_ir::Type::Void => None,
        }
    }
}

/// Typed call argument: a register index plus its kind tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitCallArg {
    pub kind: JitArgKind,
    pub reg: u16,
}

impl JitCallArg {
    pub fn int(reg: u16) -> Self {
        Self {
            kind: JitArgKind::Int,
            reg,
        }
    }

    pub fn reference(reg: u16) -> Self {
        Self {
            kind: JitArgKind::Ref,
            reg,
        }
    }

    pub fn float(reg: u16) -> Self {
        Self {
            kind: JitArgKind::Float,
            reg,
        }
    }
}

/// Runtime descriptor entry — heterogeneous pool element indexed by
/// `j` / `d` argcodes at dispatch time.  Equivalent of RPython
/// `self.descrs[idx]` where each entry is an instance of one of the
/// `AbstractDescr` subclasses (`FieldDescr`, `ArrayDescr`, `JitCode`,
/// ...).  RPython uses `isinstance(value, JitCode)` to discriminate at
/// runtime; pyre encodes the same discrimination in the enum tag.
#[derive(Clone, Debug)]
pub enum RuntimeBhDescr {
    /// Ordinary blackhole descriptor for a `d` argcode (`FieldDescr`,
    /// `ArrayDescr`, virtualizable descriptors, ...).  RPython keeps all
    /// of these in `BlackholeInterpBuilder.descrs`; pyre's runtime
    /// `JitCodeBuilder` uses the per-JitCode pool described below.
    Descr(Box<CanonicalBhDescr>),
    /// Ordinary blackhole descriptor paired with the optimizer descriptor
    /// that the same `d` operand denotes while tracing.  RPython stores the
    /// descriptor object itself in `Assembler.descrs`; its blackhole and
    /// metainterp consumers therefore reuse one object.  Pyre's serialized
    /// [`CanonicalBhDescr`] is the blackhole-facing half, so resolve the
    /// optimizer-facing object once when the runtime pool is finalized and
    /// keep it on that same pool entry.
    ResolvedDescr {
        canonical: Box<CanonicalBhDescr>,
        optimizer: std::sync::OnceLock<majit_ir::DescrRef>,
    },
    /// Target JitCode for a `j` argcode (`BC_INLINE_CALL`).  RPython:
    /// `blackhole.py:150-157` — `argtype == 'j' → descrs[idx]` asserted
    /// `isinstance(value, JitCode)`.
    JitCode(std::sync::Arc<JitCode>),
    /// The same `j` edge, non-owning: the back edge of a self- or mutually
    /// recursive `#[jit_inline]` helper, pointing at a jitcode that is still
    /// being assembled when the edge is recorded.
    ///
    /// `CallControl.get_jitcode` hands a recursive graph the shell it is
    /// already registered under, and CPython's collector reclaims the resulting
    /// cycle.  `Arc` has no collector, so the ownership classification stands in
    /// for one: the owning edge keeps the callee alive, the back edge does not,
    /// and a helper that names itself does not pin itself forever.
    ///
    /// Both variants name the same allocation, so everything downstream reads
    /// identically through [`Self::as_jitcode_owned`].
    JitCodeBackEdge(std::sync::Weak<JitCode>),
    /// Target function for `BC_CALL_*` / `BC_RESIDUAL_CALL_*`.
    /// RPython `blackhole.py bhimpl_residual_call_r_i` reads the function address
    /// from an int register (`i` argcode) and the calling convention
    /// from a descr (`d` argcode); pyre keeps the two together in
    /// `JitCallTarget` because the runtime emitter wires trace-side
    /// and blackhole-side function pointers in a single indirection
    /// slot.  Once pyre emits the function address via an int register
    /// this variant can split into the RPython-shaped pair.
    Call(Box<JitCallTarget>),
    /// Compiled-assembler target for `BC_CALL_ASSEMBLER_*`.
    /// Carries a Weak to the callee `JitCellToken` (`compile.py`
    /// `isinstance(descr, JitCellToken)`).
    AssemblerToken(JitCallAssemblerTarget),
}

impl RuntimeBhDescr {
    /// Extract an ordinary blackhole descriptor for `d` argcodes.
    pub fn as_bh_descr(&self) -> Option<&CanonicalBhDescr> {
        match self {
            Self::Descr(descr) => Some(descr.as_ref()),
            Self::ResolvedDescr { canonical, .. } => Some(canonical.as_ref()),
            _ => None,
        }
    }

    /// Optimizer-facing identity carried by this descriptor-pool entry.
    pub fn as_optimizer_descr(&self) -> Option<&majit_ir::DescrRef> {
        match self {
            Self::ResolvedDescr {
                canonical,
                optimizer,
            } => Some(optimizer.get_or_init(|| match canonical.as_ref() {
                CanonicalBhDescr::Call { calldescr } => {
                    crate::call_descr::call_descr_from_bh(calldescr)
                }
                CanonicalBhDescr::InteriorField { .. } => {
                    crate::pyjitpl::dispatch::interiorfield_descr_ref_from_bh(canonical)
                }
                _ => crate::pyjitpl::dispatch::field_descr_ref_from_bh(canonical).1,
            })),
            _ => None,
        }
    }

    /// Finalize a descriptor entry after its canonical parent layout has been
    /// patched.  Mirrors `Assembler.descrs` in RPython: resolution happens
    /// once per descriptor object, not once per executed field opcode.
    ///
    /// Takes the entry by value so the canonical box moves straight into the
    /// resolved variant. Rewriting it through `&mut self` would need a stand-in
    /// entry to hold the slot while the box moves out, and any stand-in is
    /// both an allocation and a descriptor the pool never meant to contain.
    pub fn into_resolved(self) -> Self {
        match self {
            Self::Descr(canonical)
                if matches!(
                    canonical.as_ref(),
                    CanonicalBhDescr::Field { .. }
                        | CanonicalBhDescr::Call { .. }
                        | CanonicalBhDescr::InteriorField { .. }
                ) =>
            {
                Self::ResolvedDescr {
                    canonical,
                    optimizer: std::sync::OnceLock::new(),
                }
            }
            other => other,
        }
    }

    /// RPython parity: `isinstance(value, JitCode)` assertion at
    /// `blackhole.py:156`.  Returns the callee JitCode for `BC_INLINE_CALL`.
    ///
    /// **Owning edges only.**  A back edge answers `None` here, and callers
    /// that walk the pool to number or publish sub-jitcodes rely on that:
    /// `build_jitcode_registry` asserts each sub-jitcode it reaches is unnumbered,
    /// and a recursive helper's back edge names a jitcode that walk has already
    /// numbered.  Use [`Self::as_jitcode_owned`] where the question is "what
    /// does this `j` operand execute".
    ///
    /// The native `INLINE_CALL` path borrows here (`fnaddr` / `calldescr`)
    /// and does not clone the `Arc`.
    pub fn as_jitcode(&self) -> Option<&std::sync::Arc<JitCode>> {
        match self {
            Self::JitCode(arc) => Some(arc),
            _ => None,
        }
    }

    /// The callee a `j` operand names, whichever kind of edge recorded it.
    ///
    /// `None` for a back edge whose callee is still under construction — the
    /// `Weak` cannot be upgraded from inside `Arc::new_cyclic`.  Every caller
    /// must treat that as "not answerable yet" and decline, never unwrap: it is
    /// a build-time window, not a missing target, and by the time anything
    /// executes the `j` operand the upgrade succeeds.
    pub fn as_jitcode_owned(&self) -> Option<std::sync::Arc<JitCode>> {
        match self {
            Self::JitCode(arc) => Some(std::sync::Arc::clone(arc)),
            Self::JitCodeBackEdge(weak) => weak.upgrade(),
            _ => None,
        }
    }

    /// The callee a `j` operand executes, including a live back edge.
    ///
    /// Does not clone the `Arc`. Recursive `#[jit_inline]` helpers record
    /// the self-call as [`Self::JitCodeBackEdge`]; the native `INLINE_CALL`
    /// path only needs `fnaddr` / `calldescr` off that allocation.
    pub fn as_jitcode_exec(&self) -> Option<&JitCode> {
        match self {
            Self::JitCode(arc) => Some(arc.as_ref()),
            Self::JitCodeBackEdge(weak) => {
                if weak.strong_count() == 0 {
                    return None;
                }
                // SAFETY: a strong ref still owns this allocation (the
                // owning edge in the jitcode table), and that edge is not
                // dropped while a blackhole runs.
                Some(unsafe { &*weak.as_ptr() })
            }
            _ => None,
        }
    }

    /// Extract the `Call` target for `BC_CALL_*` / `BC_RESIDUAL_CALL_*`.
    pub fn as_call(&self) -> Option<&JitCallTarget> {
        match self {
            Self::Call(target) => Some(target),
            _ => None,
        }
    }

    /// Extract the assembler-call target for `BC_CALL_ASSEMBLER_*`.
    pub fn as_assembler_token(&self) -> Option<&JitCallAssemblerTarget> {
        match self {
            Self::AssemblerToken(target) => Some(target),
            _ => None,
        }
    }
}

/// What the `Assembler`'s helper cache holds for one `#[jit_inline]` helper.
///
/// Two states because a recursive helper is reachable while it is still being
/// assembled, and the answer differs: mid-assembly there is no `Arc` to hand
/// out yet, only the `Weak` that `Arc::new_cyclic` supplies.
pub enum InlineJitCodeSlot {
    /// The body is being assembled right now.  Anything that reaches the helper
    /// from inside its own assembly gets this.
    UnderConstruction(std::sync::Weak<JitCode>),
    /// Assembly finished; later callers link to the finished jitcode directly.
    Finished(std::sync::Arc<JitCode>),
}

/// The edge an inline call site should record for a helper.
pub enum InlineJitCodeRef {
    /// A normal call: the caller owns a reference to its callee.
    Strong(std::sync::Arc<JitCode>),
    /// A recursive call: the callee is (transitively) the caller, so an owning
    /// edge would be a cycle of `Arc`s that never drops.
    BackEdge(std::sync::Weak<JitCode>),
}

/// `call.py CallControl.get_jitcode`'s cache probe.
///
/// `None` means this helper has not been entered, and the caller must assemble
/// it — registering the shell with [`begin_inline_jitcode`] BEFORE the body, so
/// that a self-call arriving during assembly finds this probe answering.
pub fn lookup_inline_jitcode(asm: &crate::Assembler, key: usize) -> Option<InlineJitCodeRef> {
    let slot = asm.inline_jitcode_slot(key)?;
    match (**slot).downcast_ref::<InlineJitCodeSlot>()? {
        InlineJitCodeSlot::UnderConstruction(weak) => {
            Some(InlineJitCodeRef::BackEdge(weak.clone()))
        }
        InlineJitCodeSlot::Finished(arc) => {
            Some(InlineJitCodeRef::Strong(std::sync::Arc::clone(arc)))
        }
    }
}

/// Register the helper's identity before its body exists.
///
/// This is the whole mechanism: `make_jitcodes` mints one JitCode per graph up
/// front and fills bodies afterwards, so the identity a recursive call links to
/// is available before there is anything to link.
pub fn begin_inline_jitcode(
    asm: &mut crate::Assembler,
    key: usize,
    weak: std::sync::Weak<JitCode>,
) {
    asm.inline_jitcode_insert(
        key,
        std::sync::Arc::new(InlineJitCodeSlot::UnderConstruction(weak)),
    );
}

/// Publish the finished jitcode, so later call sites take an owning edge.
pub fn finish_inline_jitcode(asm: &mut crate::Assembler, key: usize, arc: std::sync::Arc<JitCode>) {
    asm.inline_jitcode_insert(key, std::sync::Arc::new(InlineJitCodeSlot::Finished(arc)));
}

/// Runtime view of the process-global build-time descriptor pool.
pub trait RuntimeDescrTable: Sync {
    fn get(&self, index: usize) -> Option<&'static RuntimeBhDescr>;
    fn len(&self) -> usize;

    /// The build-time `all_jitcodes` list this pool's `j` operands index
    /// (`codewriter.py make_jitcodes`), positioned by `jitcode.index`.
    ///
    /// Empty by default: a host that decodes its jitcodes on demand has no
    /// such list to hand over, and nothing here requires one. A host that
    /// does return it is stating that those indices are already assigned, so
    /// a second numbering must continue above them rather than restart —
    /// `resume.py:1338-1340` indexes one list by a frame's `jitcode_pos`, and
    /// two numberings over the same slots make that lookup ambiguous.
    ///
    /// The default is therefore only sound while no `JitCode` this table hands
    /// out can reach a dispatch registry's numbering walk. Two properties keep
    /// a lazily-decoded table on that side of the line, and **both** are load
    /// bearing: a walk reads a jitcode's own `exec.descrs`, never this pool
    /// (which is consulted only through [`JitCode::descr_at`]'s fallback), and
    /// a build-time shell's `exec.descrs` is empty. A host that grows an
    /// inline-call policy puts `JitCode` entries into a *runtime-emitted*
    /// `exec.descrs`, where the walk does see them — such a host must
    /// implement this method, and one that does not is caught by the assert in
    /// `build_jitcode_registry` rather than silently misnumbered. Doing so also
    /// requires one `Arc` per jitcode index shared by every descr naming it:
    /// minting a fresh shell per descr breaks the identity
    /// `codewriter.py all_jitcodes[jitcode.index] is jitcode` asserts.
    fn jitcodes(&self) -> &'static [std::sync::Arc<JitCode>] {
        &[]
    }

    /// `resume.py rebuild_from_resumedata` `jitcodes[jitcode_pos]`.
    ///
    /// The default reads [`Self::jitcodes`]. A host whose runtime PyCode
    /// entries live in the same index space above the build-time reservation
    /// (`reserve_build_time_index_space`) overrides this so a snapshot that
    /// names a per-function body resolves that body rather than missing the
    /// slot on the frozen build-time prefix.
    fn jitcode_at(&self, index: usize) -> Option<std::sync::Arc<JitCode>> {
        self.jitcodes().get(index).cloned()
    }

    /// `pyjitpl.py MetaInterpStaticData.bytecode_for_address` over the
    /// build's `Assembler.indirectcalltargets`.
    ///
    /// A table that carries no such set answers `None`: every indirect call
    /// is then a residual one.
    fn bytecode_for_address(&self, _fnaddress: usize) -> Option<std::sync::Arc<JitCode>> {
        None
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Process-global build-time descr pool — RPython's single shared
/// `Assembler.descrs` (`assembler.py`).  Runtime-emitted jitcodes keep a
/// per-`JitCode` `exec.descrs` pool (the lazy-emit adaptation described on
/// [`JitCodeExecState`]); build-time (LLBC-extracted) jitcodes instead carry
/// an empty per-jitcode pool and resolve their `d`/`j` argcodes through this
/// shared pool via [`JitCode::descr_at`].  Installed once by the embedding
/// crate (`pyre-jit-trace`) from its build-time `ALL_DESCRS` / `ALL_JITCODES`
/// tables; `majit-metainterp` cannot build it because those tables live above
/// it.
static GLOBAL_BUILD_DESCR_POOL: std::sync::OnceLock<&'static dyn RuntimeDescrTable> =
    std::sync::OnceLock::new();

/// Install the process-global build-time descr pool.  Idempotent: the first
/// call wins and later calls are ignored (the pool is a frozen build artifact,
/// identical across callers).  See `GLOBAL_BUILD_DESCR_POOL`.
///
pub fn init_global_build_descr_pool(table: &'static dyn RuntimeDescrTable) {
    let _ = GLOBAL_BUILD_DESCR_POOL.set(table);
}

/// The installed global build-time descr pool, or `None` if the embedding
/// crate has not installed one (e.g. a standalone metainterp unit test that
/// only exercises runtime-built jitcodes).
pub(crate) fn global_build_descr_pool() -> Option<&'static dyn RuntimeDescrTable> {
    GLOBAL_BUILD_DESCR_POOL.get().copied()
}

/// The build-time `all_jitcodes` the installed pool numbers against, or empty.
///
/// See [`RuntimeDescrTable::jitcodes`]: this is the prefix of the flat registry
/// that is already assigned, so any numbering done at run time starts above it.
pub(crate) fn global_build_jitcodes() -> &'static [std::sync::Arc<JitCode>] {
    global_build_descr_pool().map_or(&[], |pool| pool.jitcodes())
}

/// Per-`JitCode` descrs.  Pyre's analog of
/// `BlackholeInterpBuilder.descrs` (`blackhole.py`) /
/// `BlackholeInterpreter.descrs` (`blackhole.py`).  RPython has a
/// single shared global pool because translation-time JitCodes are
/// produced eagerly; pyre's runtime jitcodes are emitted on demand
/// per-Python-frame and lack a global allocation index, so the pool
/// is per-`JitCode` here as a sibling of the canonical `core`.
#[derive(Clone, Debug)]
pub struct JitCodeExecState {
    /// Descriptor pool — indexed by the 2-byte `j`/`d` argcode operand.
    pub descrs: Vec<RuntimeBhDescr>,
    /// Bytecode offset of the `BC_JIT_MERGE_POINT(_C)` opcode byte for
    /// the dispatch JitCode emitted by `lower_dispatch_body`.  `None`
    /// for non-dispatch JitCodes (helpers, sub-arms). The LLBC route
    /// permits one marker per dispatch body; `JitCodeBuilder` tolerates
    /// additional markers and retains the first marker's offset.
    ///
    /// Captured by `JitCodeBuilder::jit_merge_point` at the
    /// `self.code.len()` immediately before the opcode byte is pushed,
    /// so consumers reading `jit_merge_point_offset` land on the
    /// opcode byte itself (decoded the same way as `frame.next_u8()`
    /// would deliver it).  `register_dispatch_jitcode` reads this
    /// field to validate the green/red list counts against the
    /// declared `JitDriverDescriptor` schema without re-scanning the
    /// bytecode — RPython `blackhole.py handler` argcode-based decode
    /// parity, no payload-byte collision risk.
    pub jit_merge_point_offset: Option<usize>,
    /// The body addresses portal identity slots through
    /// `load_state_field` / `store_state_field` (and the ref and float
    /// forms). Set by `JitCodeBuilder` when it emits one of those ops.
    /// An ordinary inline JitCode leaves this false; `add_sub_jitcode`
    /// refuses a callee that latched it.
    pub reads_identity_slots: bool,
    /// Post-regalloc Ref-bank color of the portal jitdriver's first red
    /// (`frame`; `interp_jit.py` `reds = ['frame', 'ec']`). Unique-walk
    /// analog of `PyJitCodeMetadata.portal_frame_reg`:
    /// `record_inline_application_traceback` reads
    /// `registers_r[portal_frame_reg]`. `u16::MAX` when the body has no
    /// portal frame red (skeletons, helpers). 0 is a valid color.
    pub portal_frame_reg: u16,
}

impl Default for JitCodeExecState {
    fn default() -> Self {
        Self {
            descrs: Vec::new(),
            jit_merge_point_offset: None,
            reads_identity_slots: false,
            portal_frame_reg: u16::MAX,
        }
    }
}

// Wrapper `JitCode` — runtime jitcode = canonical core + descr pool.
//
// RPython parity:
//   * `core` is the source-only `rpython/jit/codewriter/jitcode.py`
//     `JitCode` analog (`majit_jitcode::jitcode::JitCode`).  It
//     holds `name`, `fnaddr`, `jitdriver_sd`, `index`, body
//     (`code`, `constants_*`, `c_num_regs_*`, ...) — exactly the
//     fields RPython's `JitCode` carries.
//   * `exec` mirrors the descr pool RPython keeps on the
//     `BlackholeInterpBuilder` (`blackhole.py`).  In RPython the
//     pool is shared globally; pyre keeps it per-jitcode for the lazy
//     emit reasons described above on `JitCodeExecState`.
//
// Existing `jitcode.code`, `jitcode.set_body(...)`, `jitcode.body()`,
// `jitcode.fnaddr` etc. continue to work via `Deref<Target=core>` —
// the wrapper is transparent to read-side callers.  Only writers
// that require `&mut core` need `DerefMut`.
//
// Serde: the wrapper itself is intentionally NOT
// `Serialize`/`Deserialize`.  The build-time bincode embed in
// `pyre-jit-trace::jitcode_runtime` serializes
// `Vec<Arc<majit_jitcode::jitcode::JitCode>>` (canonical core)
// because build-time jitcodes never carry descrs.  Wrappers are
// constructed at the runtime ingress (where the canonical Arc enters
// dispatch) via `JitCode::from_canonical`.  Per-CodeObject runtime
// jitcodes are produced directly as wrappers by
// `JitCodeBuilder::finish()`.

/// Runtime JitCode = canonical RPython parity core + descr pool.
#[derive(Debug)]
pub struct JitCode {
    /// Canonical source-only `JitCode` (RPython
    /// `rpython/jit/codewriter/jitcode.py class JitCode`).
    core: majit_jitcode::jitcode::JitCode,
    /// Per-jitcode descr pool — pyre's analog of
    /// `BlackholeInterpBuilder.descrs` (RPython
    /// `blackhole.py`).  Empty for build-time canonical jitcodes
    /// (descrs resolved through the global `ALL_DESCRS` table); the
    /// `JitCodeBuilder` populates this during runtime per-CodeObject
    /// emission.
    pub exec: JitCodeExecState,
    /// Which descriptor namespace bytecode `d`/`j` operands address.
    /// `from_canonical` wraps a source-translator JitCode whose operands use
    /// the process-wide codewriter table; `JitCodeBuilder` creates a runtime
    /// Python-code body whose operands use `exec.descrs`.
    uses_global_descr_pool: bool,
    /// Reachable symbolic residual targets, computed after the runtime wrapper
    /// has received its final function-address bindings and descriptor pool.
    ///
    /// This belongs to the JitCode it describes rather than to a side table.
    /// `jitcode_runtime::load_jitcode` runs `patch_constants_i_fnaddrs` on the
    /// canonical JitCode before any wrapper exists. Likewise,
    /// `EmbeddedJitCodeTable::materialize_with_replacements` applies
    /// replacements to a cloned canonical core before `JitCode::from_canonical`
    /// constructs a fresh wrapper. No production path can therefore observe a
    /// memo computed before a binding change. The only in-place mutations of a
    /// wrapper's `constants_i` are five `#[test]` sites in `resume`, `frame`, and
    /// `pyre-jit-trace::state`; a future non-test mutator would require an
    /// invalidation hook here.
    /// `with_reachable_symbolic_residuals` may fill the memo before the first
    /// read. An empty memo still scans, which is the path `JitCodeBuilder`
    /// bodies take.
    reachable_symbolic_residuals: std::sync::OnceLock<ReachableSymbolicResiduals>,
    /// [`JitCode::blackhole_may_reject_unresolved_call`], memoized on the
    /// JitCode it describes for the reason `reachable_symbolic_residuals` is.
    blackhole_may_reject_unresolved_call: std::sync::OnceLock<bool>,
    /// [`JitCode::must_be_called_by_tracer`], memoized likewise.
    must_be_called_by_tracer: std::sync::OnceLock<bool>,
}

/// The static residual-call refusal facts reachable from one JitCode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReachableSymbolicResiduals {
    /// Distinct unbound symbolic function addresses, in numeric order.
    pub targets: Vec<i64>,
    /// Number of distinct JitCode objects visited through `inline_call*`.
    pub visited_jitcodes: usize,
}

// SAFETY: `JitCallTarget` / `JitCallAssemblerTarget` carry `*const ()`
// JIT-emitted code addresses; `RuntimeBhDescr::JitCode` carries
// `Arc<JitCode>` which is itself Send+Sync.  The pool is mutated only
// during `JitCodeBuilder::finish()`, before the jitcode is shared, and read
// thereafter; matches RPython's translation-time blackhole-builder
// publication flow.
unsafe impl Send for JitCode {}
unsafe impl Sync for JitCode {}

impl JitCode {
    /// Construct a fresh runtime jitcode wrapping a canonical
    /// `majit_jitcode::jitcode::JitCode::new(name)` core with an
    /// empty descr pool.  RPython `jitcode.py`
    /// `JitCode.__init__(name, fnaddr=None, calldescr=None, called_from=None)`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            core: majit_jitcode::jitcode::JitCode::new(name),
            exec: JitCodeExecState::default(),
            uses_global_descr_pool: false,
            reachable_symbolic_residuals: std::sync::OnceLock::new(),
            blackhole_may_reject_unresolved_call: std::sync::OnceLock::new(),
            must_be_called_by_tracer: std::sync::OnceLock::new(),
        }
    }

    /// `jitcode.py JitCode.name` accessor — proxies to the canonical
    /// source-only core for diagnostic / parity-validator messages.
    pub fn name(&self) -> &str {
        &self.core.name
    }

    /// Wrap a pre-built canonical `JitCode` (e.g. one produced by
    /// `CodeWriter::make_jitcodes()` at build time) with an empty
    /// descr pool.  Build-time jitcodes resolve their `'d'`/`'j'`
    /// argcodes through the global `ALL_DESCRS` table and never
    /// populate `exec.descrs`.
    pub fn from_canonical(core: majit_jitcode::jitcode::JitCode) -> Self {
        // The offset comes across because the two routes record it at the
        // same point and a consumer cannot recover it afterwards: an operand
        // byte may equal the opcode byte, so only the encoder knows which
        // position is an instruction start. Without this, a body assembled by
        // `majit-translate` reaches `register_dispatch_jitcode` looking like
        // one that has no marker at all.
        let jit_merge_point_offset = core.body().jit_merge_point_offset;
        Self {
            core,
            exec: JitCodeExecState {
                jit_merge_point_offset,
                ..JitCodeExecState::default()
            },
            uses_global_descr_pool: true,
            reachable_symbolic_residuals: std::sync::OnceLock::new(),
            blackhole_may_reject_unresolved_call: std::sync::OnceLock::new(),
            must_be_called_by_tracer: std::sync::OnceLock::new(),
        }
    }

    pub fn uses_global_descr_pool(&self) -> bool {
        self.uses_global_descr_pool
    }

    /// Whether this body's register file reserves portal identity slots.
    ///
    /// True only when the lowering emitted `load_state_field` /
    /// `store_state_field` (or the ref or float form). Those ops
    /// address `int_identity_slots_base + field`. Only the portal JitCode
    /// emits them; `JitCodeBuilder::add_sub_jitcode` refuses a callee that
    /// latched this flag.
    pub fn reads_identity_slots(&self) -> bool {
        self.exec.reads_identity_slots
    }

    /// Merge-point green register bytes, declaration order per bank.
    ///
    /// `blackhole.py bhimpl_jit_merge_point` reads the same lists off the
    /// opcode and raises `jitexc.ContinueRunningNormally` with those
    /// values, not with the raw register file. `None` when this body has
    /// no portal marker (a helper or a test loop). The slices are into
    /// `self.code`; `assembler.py` encodes the same shape
    /// `bhimpl_jit_merge_point` decodes.
    pub fn merge_point_green_regs(&self) -> Option<(&[u8], &[u8], &[u8])> {
        let offset = self.exec.jit_merge_point_offset?;
        Some(decode_merge_point_green_regs(&self.code, offset))
    }

    /// Borrow the canonical core (e.g. for serialization that
    /// re-serializes only the canonical fields).
    pub fn core(&self) -> &majit_jitcode::jitcode::JitCode {
        &self.core
    }

    /// Mutable canonical core access for in-place mutation (used by
    /// post-`set_body` `body_mut()` etc.).  RPython mutates `JitCode`
    /// fields directly post-`setup()`; pyre routes the mutation
    /// through this accessor so the wrapper stays transparent.
    pub fn core_mut(&mut self) -> &mut majit_jitcode::jitcode::JitCode {
        &mut self.core
    }
}

impl Default for JitCode {
    fn default() -> Self {
        let mut jitcode = Self::from_canonical(majit_jitcode::jitcode::JitCode::default());
        jitcode.uses_global_descr_pool = false;
        jitcode
    }
}

impl Clone for JitCode {
    fn clone(&self) -> Self {
        Self {
            core: self.core.clone(),
            exec: self.exec.clone(),
            uses_global_descr_pool: self.uses_global_descr_pool,
            reachable_symbolic_residuals: self.reachable_symbolic_residuals.clone(),
            blackhole_may_reject_unresolved_call: self.blackhole_may_reject_unresolved_call.clone(),
            must_be_called_by_tracer: self.must_be_called_by_tracer.clone(),
        }
    }
}

impl JitCode {
    /// Decode this body and every JitCode named by an `inline_call*`, and
    /// return the residual-call targets that are still symbolic addresses.
    ///
    /// A residual call whose funcptr operand names a runtime Int register is
    /// deliberately absent: its target is not a static property of the body,
    /// so the per-instruction refusal in `report_symbolic_residual_call_target`
    /// remains its backstop. Assembled bodies carry `startpoints`, which lets
    /// this scan distinguish opcode bytes from identical bytes in operands
    /// without maintaining a second opcode table.
    pub fn reachable_symbolic_residuals(&self) -> &ReachableSymbolicResiduals {
        self.reachable_symbolic_residuals
            .get_or_init(|| compute_reachable_symbolic_residuals(self))
    }

    /// Install the reachable-residual answer so the first read does not walk.
    ///
    /// Build-time jitcodes carry this from the serialized table, after symbolic
    /// constants this process has already bound are removed. Hand-built bodies
    /// leave the memo empty and scan on first read.
    pub fn with_reachable_symbolic_residuals(self, residuals: ReachableSymbolicResiduals) -> Self {
        self.reachable_symbolic_residuals
            .set(residuals)
            .unwrap_or_else(|_| panic!("reachable symbolic residuals already installed"));
        self
    }

    /// Whether a blackhole running this body can stop on a residual call it
    /// cannot make (`reject_unresolved_call`).
    ///
    /// `blackhole.py bhimpl_inline_call_*` calls `jitcode.fnaddr`, and only a
    /// callee without a callable address is byte-interpreted instead
    /// (`interpret_unresolved_inline_call`), so this follows exactly those
    /// `inline_call*` edges. Unlike [`Self::reachable_symbolic_residuals`] it
    /// also reads a funcptr held in a working register, through the constants
    /// the body moves into that register
    /// (`int_register_constant_sources`). A scanned `residual_call_*` or
    /// `inline_call_*` that passes a symbolic fnaddr as an int argument
    /// (not the residual funcptr) is the same kind of stop: the callee
    /// receives that word in a parameter register
    /// (`pyjitpl.py` `setup_call` / `fill_registers`). That read is
    /// flow-insensitive, so the answer may be `true` for a body that cannot
    /// stop, never `false` for one that can through a constant funcptr.
    /// A callee without a callable address whose body contains `abort` also
    /// answers true: the blackhole byte-interprets that body and cannot
    /// finish it.
    pub fn blackhole_may_reject_unresolved_call(&self) -> bool {
        *self
            .blackhole_may_reject_unresolved_call
            .get_or_init(|| compute_blackhole_may_reject_unresolved_call(self, None))
    }

    /// [`Self::blackhole_may_reject_unresolved_call`] for a frame that resumes
    /// inside this body: only the instruction starts in `starts`, the ones
    /// reachable from the resume position, are read here. Callees are entered
    /// at their start, so they keep the whole-body answer.
    pub fn blackhole_may_reject_unresolved_call_at(&self, starts: &[usize]) -> bool {
        compute_blackhole_may_reject_unresolved_call(self, Some(starts))
    }

    /// Whether the tracer calls this callee instead of entering it, because
    /// the blackhole could not finish a frame of it.
    ///
    /// The effects of a trace have run, so the blackhole resumes every frame
    /// of an aborted one. It cannot get past a call it has no address for
    /// ([`Self::blackhole_may_reject_unresolved_call`]) nor an `abort` marker.
    /// Its own `bhimpl_inline_call_*` calls `jitcode.fnaddr`, and so can the
    /// tracer. A callee without a callable address has to be entered; it
    /// makes its caller answer true instead. Callees with an address are
    /// asked when the trace reaches them.
    pub fn must_be_called_by_tracer(&self) -> bool {
        *self.must_be_called_by_tracer.get_or_init(|| {
            majit_jitcode::codewriter::call::is_callable_fnaddr(self.fnaddr)
                && (self.blackhole_may_reject_unresolved_call()
                    || self.startpoints.as_ref().is_some_and(|starts| {
                        starts
                            .iter()
                            .any(|&pc| self.code.get(pc) == Some(&insns::BC_ABORT))
                    }))
        })
    }
}

/// Uncached form of [`JitCode::reachable_symbolic_residuals`].
///
/// Hand-built bodies leave the memo empty and reach this scan on first read.
/// A build-time jitcode may install the same answer with
/// [`JitCode::with_reachable_symbolic_residuals`] before the first read; this
/// function still walks the body, so a test can compare the installed answer
/// with a fresh scan.
fn is_residual_call(opcode: u8) -> bool {
    matches!(
        opcode,
        insns::BC_RESIDUAL_CALL_R_V
            | insns::BC_RESIDUAL_CALL_IR_V
            | insns::BC_RESIDUAL_CALL_IRF_V
            | insns::BC_RESIDUAL_CALL_R_I
            | insns::BC_RESIDUAL_CALL_IR_I
            | insns::BC_RESIDUAL_CALL_IRF_I
            | insns::BC_RESIDUAL_CALL_R_R
            | insns::BC_RESIDUAL_CALL_IR_R
            | insns::BC_RESIDUAL_CALL_IRF_R
            | insns::BC_RESIDUAL_CALL_IRF_F
    )
}

fn is_conditional_call(opcode: u8) -> bool {
    matches!(
        opcode,
        insns::BC_CONDITIONAL_CALL_IR_V
            | insns::BC_CONDITIONAL_CALL_VALUE_IR_I
            | insns::BC_CONDITIONAL_CALL_VALUE_IR_R
    )
}

/// `BhCallDescr.fn_ptr_stub` of the residual or conditional call at `pc`: the function
/// `bhimpl_residual_call_*` runs in place of the funcptr, or `0`.
fn residual_call_fn_ptr_stub(jitcode: &JitCode, pc: usize, opcode: u8) -> i64 {
    let (start, lists) = match opcode {
        insns::BC_RESIDUAL_CALL_R_V | insns::BC_RESIDUAL_CALL_R_I | insns::BC_RESIDUAL_CALL_R_R => {
            (2, 1)
        }
        insns::BC_RESIDUAL_CALL_IR_V
        | insns::BC_RESIDUAL_CALL_IR_I
        | insns::BC_RESIDUAL_CALL_IR_R => (2, 2),
        _ if is_conditional_call(opcode) => (3, 2),
        _ => (2, 3),
    };
    // `iIRFd`: funcptr, then one counted register list per bank, then descr.
    let mut at = pc + start;
    for _ in 0..lists {
        let Some(&count) = jitcode.code.get(at) else {
            return 0;
        };
        at += 1 + count as usize;
    }
    let Some((&lo, &hi)) = jitcode.code.get(at).zip(jitcode.code.get(at + 1)) else {
        return 0;
    };
    match jitcode
        .descr_at(u16::from_le_bytes([lo, hi]) as usize)
        .and_then(RuntimeBhDescr::as_bh_descr)
    {
        Some(CanonicalBhDescr::Call { calldescr }) => calldescr.fn_ptr_stub,
        _ => 0,
    }
}

fn is_inline_call(opcode: u8) -> bool {
    matches!(
        opcode,
        insns::BC_INLINE_CALL
            | insns::BC_INLINE_CALL_R_I
            | insns::BC_INLINE_CALL_R_R
            | insns::BC_INLINE_CALL_R_V
            | insns::BC_INLINE_CALL_IR_I
            | insns::BC_INLINE_CALL_IR_R
            | insns::BC_INLINE_CALL_IR_V
            | insns::BC_INLINE_CALL_IRF_I
            | insns::BC_INLINE_CALL_IRF_R
            | insns::BC_INLINE_CALL_IRF_F
            | insns::BC_INLINE_CALL_IRF_V
    )
}

pub fn compute_reachable_symbolic_residuals(root: &JitCode) -> ReachableSymbolicResiduals {
    fn visit(
        jitcode: &JitCode,
        visited: &mut std::collections::BTreeSet<usize>,
        targets: &mut std::collections::BTreeSet<i64>,
    ) {
        if !visited.insert(jitcode as *const JitCode as usize) {
            return;
        }
        let Some(starts) = jitcode.startpoints.as_ref() else {
            // Hand-built bodies that bypass the assembler do not identify
            // instruction boundaries. Their runtime residuals remain guarded
            // by the site-level refusal rather than guessing that an operand
            // byte is an opcode.
            return;
        };
        for &pc in starts {
            let Some(&opcode) = jitcode.code.get(pc) else {
                continue;
            };
            if is_residual_call(opcode) {
                let Some(&funcptr_reg) = jitcode.code.get(pc + 1) else {
                    continue;
                };
                let funcptr_reg = funcptr_reg as usize;
                if funcptr_reg < jitcode.num_regs_i() {
                    continue;
                }
                let Some(&target) = jitcode.constants_i.get(funcptr_reg - jitcode.num_regs_i())
                else {
                    continue;
                };
                if crate::pyjitpl::resolve_symbolic_fnaddr_path(target).is_some()
                    || majit_jitcode::codewriter::call::is_symbolic_fnaddr(target)
                {
                    targets.insert(target);
                }
                continue;
            }
            if !is_inline_call(opcode) {
                continue;
            }
            let Some((&lo, &hi)) = jitcode.code.get(pc + 1).zip(jitcode.code.get(pc + 2)) else {
                continue;
            };
            let descr_index = u16::from_le_bytes([lo, hi]) as usize;
            if let Some(callee) = jitcode
                .descr_at(descr_index)
                .and_then(RuntimeBhDescr::as_jitcode_owned)
            {
                visit(callee.as_ref(), visited, targets);
            }
        }
    }

    let mut visited = std::collections::BTreeSet::new();
    let mut targets = std::collections::BTreeSet::new();
    visit(root, &mut visited, &mut targets);
    ReachableSymbolicResiduals {
        targets: targets.into_iter().collect(),
        visited_jitcodes: visited.len(),
    }
}

/// Uncached form of [`JitCode::blackhole_may_reject_unresolved_call`]. With
/// `root_starts`, only those instruction starts of `root` are read. A non-root
/// body whose read starts include `abort` answers true: that callee is
/// byte-interpreted and cannot be finished.
pub fn compute_blackhole_may_reject_unresolved_call(
    root: &JitCode,
    root_starts: Option<&[usize]>,
) -> bool {
    use majit_jitcode::codewriter::call::{
        int_register_constant_sources, is_callable_fnaddr, is_symbolic_fnaddr,
    };

    let mut visited = std::collections::BTreeSet::new();
    let mut stack: Vec<std::sync::Arc<JitCode>> = Vec::new();
    let mut current: Option<&JitCode> = Some(root);
    // A partial root is entered again from its start if it calls itself.
    if root_starts.is_none() {
        visited.insert(root as *const JitCode as usize);
    }
    let mut first = true;
    loop {
        let owned;
        let jitcode = match current.take() {
            Some(jitcode) => jitcode,
            None => match stack.pop() {
                Some(next) => {
                    owned = next;
                    owned.as_ref()
                }
                None => return false,
            },
        };
        // A body without instruction starts cannot be decoded safely; its
        // residuals keep the per-instruction refusal as their backstop.
        let Some(starts) = jitcode.startpoints.as_ref() else {
            continue;
        };
        let read: Vec<usize> = match root_starts {
            Some(root_starts) if first => root_starts.to_vec(),
            _ => starts.iter().copied().collect(),
        };
        let is_root = first;
        first = false;
        let num_regs_i = jitcode.num_regs_i();
        let register_sources = int_register_constant_sources(
            &jitcode.code,
            starts.iter().copied(),
            num_regs_i,
            &jitcode.constants_i,
        );
        for &pc in &read {
            let Some(&opcode) = jitcode.code.get(pc) else {
                continue;
            };
            if !is_root && opcode == insns::BC_ABORT {
                return true;
            }
            if is_residual_call(opcode) || is_conditional_call(opcode) {
                let funcptr_at = if is_conditional_call(opcode) { 2 } else { 1 };
                let Some(&funcptr_reg) = jitcode.code.get(pc + funcptr_at) else {
                    continue;
                };
                let funcptr_reg = funcptr_reg as usize;
                let unresolved = if funcptr_reg < num_regs_i {
                    // CodeWriter loads a residual call's constant fnaddr via an
                    // immediately preceding `int_copy(const_src, funcptr_reg)`.
                    // When `pc` is not a jump/catch target (`alllabels`), that
                    // single constant is the only value reaching `funcptr_reg`
                    // at `pc`, avoiding false positives from symbolic constants
                    // copied into the same register on unrelated branches.
                    let immediate_const = jitcode
                        .alllabels
                        .as_ref()
                        .is_some_and(|labels| !labels.contains(&pc))
                        .then(|| pc.checked_sub(3))
                        .flatten()
                        .filter(|prev| starts.contains(prev))
                        .and_then(|prev| {
                            if jitcode.code.get(prev) == Some(&insns::BC_MOVE_I)
                                && jitcode.code.get(prev + 2).copied().map(usize::from)
                                    == Some(funcptr_reg)
                            {
                                let src = *jitcode.code.get(prev + 1)? as usize;
                                src.checked_sub(num_regs_i)
                                    .and_then(|ci| jitcode.constants_i.get(ci).copied())
                            } else {
                                None
                            }
                        });
                    match immediate_const {
                        Some(target) => is_symbolic_fnaddr(target),
                        None => register_sources[funcptr_reg]
                            .iter()
                            .any(|&target| is_symbolic_fnaddr(target)),
                    }
                } else {
                    jitcode
                        .constants_i
                        .get(funcptr_reg - num_regs_i)
                        .is_some_and(|&target| is_symbolic_fnaddr(target))
                };
                if unresolved || is_symbolic_fnaddr(residual_call_fn_ptr_stub(jitcode, pc, opcode))
                {
                    return true;
                }
                if call_int_args_are_symbolic(
                    &jitcode.code,
                    pc,
                    num_regs_i,
                    &register_sources,
                    &jitcode.constants_i,
                ) {
                    return true;
                }
                continue;
            }
            if !is_inline_call(opcode) {
                continue;
            }
            if call_int_args_are_symbolic(
                &jitcode.code,
                pc,
                num_regs_i,
                &register_sources,
                &jitcode.constants_i,
            ) {
                return true;
            }
            let Some((&lo, &hi)) = jitcode.code.get(pc + 1).zip(jitcode.code.get(pc + 2)) else {
                continue;
            };
            let descr_index = u16::from_le_bytes([lo, hi]) as usize;
            let Some(callee) = jitcode
                .descr_at(descr_index)
                .and_then(RuntimeBhDescr::as_jitcode_owned)
            else {
                // `interpret_unresolved_inline_call` refuses a callee it cannot
                // resolve (`reject_unresolved_inline_call`).
                return true;
            };
            if is_callable_fnaddr(callee.fnaddr) {
                continue;
            }
            if visited.insert(callee.as_ref() as *const JitCode as usize) {
                stack.push(callee);
            }
        }
    }
}

/// Whether an int argument of the call at `pc` is a recorded symbolic
/// fnaddr (a function pointer the callee would branch to).
///
/// An argument is an ordinary integer as often as it is an address, so only
/// membership in the recorded paths counts. The bit test of
/// `is_symbolic_fnaddr` also holds for plain values such as `i64::MAX`.
fn call_int_args_are_symbolic(
    code: &[u8],
    pc: usize,
    num_regs_i: usize,
    register_sources: &[Vec<i64>],
    constants_i: &[i64],
) -> bool {
    use majit_jitcode::codewriter::call::call_int_argument_regs;
    let Some(args) = call_int_argument_regs(code, pc) else {
        return false;
    };
    let is_symbolic_fnaddr =
        |target: i64| crate::pyjitpl::resolve_symbolic_fnaddr_path(target).is_some();
    args.iter().any(|&reg| {
        if reg < num_regs_i {
            register_sources[reg]
                .iter()
                .any(|&target| is_symbolic_fnaddr(target))
        } else {
            constants_i
                .get(reg - num_regs_i)
                .is_some_and(|&target| is_symbolic_fnaddr(target))
        }
    })
}

/// Green register bytes of `BC_JIT_MERGE_POINT(_C)`, in declaration order.
///
/// The payload is `jdindex` then six `[len][reg…]` lists; only the three
/// green lists are returned, as slices of `code`. `assembler.py` encodes
/// the same shape `bhimpl_jit_merge_point` decodes.
fn decode_merge_point_green_regs(code: &[u8], merge_offset: usize) -> (&[u8], &[u8], &[u8]) {
    use majit_jitcode::insns::{BC_JIT_MERGE_POINT, BC_JIT_MERGE_POINT_C};
    let opcode = *code.get(merge_offset).unwrap_or_else(|| {
        panic!("jit_merge_point_offset {merge_offset} is outside the JitCode body")
    });
    assert!(
        opcode == BC_JIT_MERGE_POINT || opcode == BC_JIT_MERGE_POINT_C,
        "jit_merge_point_offset {merge_offset} is not BC_JIT_MERGE_POINT(_C)"
    );
    let mut q = merge_offset + 2;
    let read_list = |q: &mut usize| -> &[u8] {
        let offset = *q;
        let n = *code.get(offset).unwrap_or_else(|| {
            panic!("BC_JIT_MERGE_POINT green list length is truncated at {offset}")
        }) as usize;
        *q = offset + 1;
        let end = *q + n;
        assert!(
            end <= code.len(),
            "BC_JIT_MERGE_POINT green list is truncated at {offset}+{n}"
        );
        let regs = &code[*q..end];
        *q = end;
        regs
    };
    let gi = read_list(&mut q);
    let gr = read_list(&mut q);
    let gf = read_list(&mut q);
    (gi, gr, gf)
}

impl std::ops::Deref for JitCode {
    type Target = majit_jitcode::jitcode::JitCode;
    fn deref(&self) -> &majit_jitcode::jitcode::JitCode {
        &self.core
    }
}

impl std::ops::DerefMut for JitCode {
    fn deref_mut(&mut self) -> &mut majit_jitcode::jitcode::JitCode {
        &mut self.core
    }
}

impl std::fmt::Display for JitCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.core, f)
    }
}

/// Helper preserved from the runtime jitcode era so callers that
/// expected the runtime `JitCode` body fields at the top level keep
/// working through `Deref<Target=JitCodeBody>`.
///
/// `trailing_return_info` is wired here because it depends on the
/// runtime BC_* opcode bytes (`BC_VOID_RETURN`, `BC_INT_RETURN`,
/// `BC_REF_RETURN`, `BC_FLOAT_RETURN`) which are runtime-defined; the
/// canonical jitcode crate does not import them. Provided as a free
/// function so the call sites can keep `jitcode.trailing_return_info()`
/// syntax via the existing trait impl below.
pub trait JitCodeRuntimeExt {
    /// Inspect the trailing typed return opcode of a helper jitcode.
    fn trailing_return_info(&self) -> Option<(JitArgKind, u16)>;
}

impl JitCode {
    /// Resolve `BC_CALL_*` / `BC_RESIDUAL_CALL_*` function-target
    /// descr.  Mirrors RPython `blackhole.py bhimpl_residual_call_r_i` where the
    /// calling-convention descr travels through `descrs[idx]`; pyre
    /// additionally bundles the trace and concrete fn pointers in
    /// the `Call` variant because the call encoding pre-dates the
    /// RPython-orthodox register-fed function address.
    pub fn call_target(&self, index: usize) -> &JitCallTarget {
        match self.descr_at(index) {
            Some(RuntimeBhDescr::Call(target)) => target,
            other => {
                panic!("BC_CALL_*/RESIDUAL_CALL_*: descrs[{index}] is not a Call entry: {other:?}",)
            }
        }
    }

    /// Transitional CALL_ASSEMBLER target lookup for the hardcoded
    /// JitCodeBuilder bytecode.  RPython stores the callee loop token
    /// in descriptor data threaded through the shared `descrs` pool;
    /// pyre mirrors the shape via the `AssemblerToken` variant.
    pub fn call_assembler_target(&self, index: usize) -> &JitCallAssemblerTarget {
        self.descr_at(index)
            .and_then(RuntimeBhDescr::as_assembler_token)
            .unwrap_or_else(|| {
                panic!("BC_CALL_ASSEMBLER_*: descrs[{index}] is not an AssemblerToken entry",)
            })
    }

    /// Resolve a `d`/`j` argcode descr for this jitcode.  Runtime-emitted
    /// jitcodes answer from their per-jitcode `exec.descrs` pool; build-time
    /// (LLBC-extracted) jitcodes carry an empty pool and fall through to the
    /// process-global `GLOBAL_BUILD_DESCR_POOL` (RPython's single shared
    /// `Assembler.descrs`).  A populated per-jitcode slot always wins, so the
    /// runtime path stays byte-identical to a direct `exec.descrs` read.
    #[inline]
    pub fn descr_at(&self, index: usize) -> Option<&RuntimeBhDescr> {
        if let Some(entry) = self.exec.descrs.get(index) {
            return Some(entry);
        }
        global_build_descr_pool().and_then(|pool| pool.get(index))
    }

    /// The `BC_INLINE_CALL` whose encoding ends exactly at `end_pc`.
    ///
    /// A caller frame suspended in an inline call carries two things its own
    /// resume section does not: which callee it is waiting on, and which of
    /// its registers the result lands in.  Neither is in the stream by design
    /// — `opencoder.py _ensure_parent_resumedata` reads a parent frame's
    /// liveness with `in_a_call=True`, which blanks the result register first,
    /// because nothing has written it yet.  `pyjitpl.py
    /// MIFrame.make_result_of_lastop` recovers it from the bytecode instead,
    /// taking the register from `ord(self.bytecode[self.pc - 1])` and its kind
    /// from `self.jitcode._resulttypes[self.pc]`.  This is that read, for the
    /// grouped encoding `inline_call_typed` (`jitcode/assembler.rs`) emits.
    ///
    /// `JitCodeBuilder` emits the canonical `inline_call_{r,ir,irf}_*`
    /// family (`dR` / `dIR` / `dIRF`). Leftover `BC_INLINE_CALL`
    /// nested payloads still decode so a frozen body can resume.
    pub fn inline_call_ending_at(&self, end_pc: usize) -> Option<InlineCallSite> {
        let body = self.try_body()?;
        let code = &body.code;
        if end_pc > code.len() {
            return None;
        }
        if let Some(starts) = self.startpoints.as_ref() {
            for &start in starts {
                if start >= end_pc {
                    continue;
                }
                if let Some((site, end)) = decode_typed_inline_call(code, start)
                    && end == end_pc
                {
                    return Some(site);
                }
            }
        }
        let mut found: Option<InlineCallSite> = None;
        for num_args in 0.. {
            let Some(start) = end_pc.checked_sub(INLINE_CALL_FIXED_WIDTH + 3 * num_args) else {
                break;
            };
            if code.get(start).copied() != Some(insns::BC_INLINE_CALL) {
                continue;
            }
            let mut cursor = start + 1;
            let sub_idx = read_u16(code, &mut cursor) as usize;
            if read_u16(code, &mut cursor) as usize != num_args {
                continue;
            }
            cursor += 3 * num_args;
            let dest = match read_reg(code, &mut cursor) {
                NO_RETURN_REG => None,
                reg => Some(reg as usize),
            };
            if cursor != end_pc {
                continue;
            }
            let kind = body
                .resulttypes
                .as_ref()
                .and_then(|types| types.get(&end_pc).copied());
            let site = match (kind, dest) {
                (Some('i'), dest) => InlineCallSite {
                    sub_idx,
                    return_i: dest,
                    return_r: None,
                    return_f: None,
                },
                (Some('r'), dest) => InlineCallSite {
                    sub_idx,
                    return_i: None,
                    return_r: dest,
                    return_f: None,
                },
                (Some('f'), dest) => InlineCallSite {
                    sub_idx,
                    return_i: None,
                    return_r: None,
                    return_f: dest,
                },
                (None, None) => InlineCallSite {
                    sub_idx,
                    return_i: None,
                    return_r: None,
                    return_f: None,
                },
                _ => continue,
            };
            if found.replace(site).is_some() {
                return None;
            }
        }
        let site = found?;
        debug_assert!(site.filled_return_slots() <= 1);
        if body
            .resulttypes
            .as_ref()
            .and_then(|types| types.get(&end_pc).copied())
            != site.recorded_resulttype()
        {
            return None;
        }
        Some(site)
    }

    /// Caller frame suspended in `BC_INLINE_CALL` or `BC_RECURSIVE_CALL_*`
    /// at `end_pc`, checked against the stacked callee.
    ///
    /// `resume.py rebuild_from_resumedata` seats each section with
    /// `newframe` + `setup_resume_at_op`; `pyjitpl.py
    /// MIFrame.make_result_of_lastop` recovers the result register from
    /// the bytecode. The resume stream does not carry either
    /// (`opencoder.py _ensure_parent_resumedata` blanks the result
    /// register).
    ///
    /// A `BC_RECURSIVE_CALL_*` is the same suspended-call shape:
    /// `pyjitpl.py _opimpl_recursive_call` `perform_call(portal_code)`
    /// inlines the portal, and `make_result_of_lastop` still reads
    /// `ord(self.bytecode[self.pc-1])`. The portal is not in the
    /// caller's descrs pool; `sub_idx` is the jitdriver index and the
    /// stacked callee must carry that `jitdriver_sd`.
    pub fn inline_resume_site_for(
        &self,
        end_pc: usize,
        callee: &JitCode,
    ) -> Result<InlineCallSite, InlineResumeSiteError> {
        if let Some(site) = self.inline_call_ending_at(end_pc) {
            let named = self
                .descr_at(site.sub_idx)
                .and_then(RuntimeBhDescr::as_jitcode_owned)
                .ok_or(InlineResumeSiteError::CallSiteNotAJitcode)?;
            if named.try_index() != callee.try_index() {
                return Err(InlineResumeSiteError::CallSiteCalleeMismatch);
            }
            return check_callee_return_slot(site, callee);
        }
        if let Some(site) = self.recursive_call_ending_at(end_pc) {
            if callee.jitdriver_sd() != Some(site.sub_idx) {
                return Err(InlineResumeSiteError::CallSiteCalleeMismatch);
            }
            return check_callee_return_slot(site, callee);
        }
        Err(InlineResumeSiteError::NoInlineCallSite)
    }

    /// `pyjitpl.py MIFrame.make_result_of_lastop`: the dest register is
    /// `ord(self.bytecode[self.pc-1])` and the bank is
    /// `self.jitcode._resulttypes[self.pc]`.
    ///
    /// A caller suspended in a residual `CALL` (not `BC_INLINE_CALL`) still
    /// records that pair. Resume uses it to wire the callee's return when
    /// `inline_call_ending_at` cannot see an inline-call encoding.
    pub fn result_slot_at_pc(&self, pc: usize) -> Option<(JitArgKind, usize)> {
        let body = self.try_body()?;
        let kind = body
            .resulttypes
            .as_ref()
            .and_then(|types| types.get(&pc).copied())?;
        let dest = *body.code.get(pc.checked_sub(1)?)?;
        if dest == NO_RETURN_REG {
            return None;
        }
        let kind = match kind {
            'i' => JitArgKind::Int,
            'r' => JitArgKind::Ref,
            'f' => JitArgKind::Float,
            _ => return None,
        };
        Some((kind, dest as usize))
    }

    /// Caller frame suspended in `BC_RECURSIVE_CALL_*` at `end_pc`.
    ///
    /// `jtransform.py handle_recursive_call` encodes
    /// `recursive_call_{kind}(jd_index, G_I, G_R, G_F, R_I, R_R, R_F)`
    /// then the dest byte. Resume `pc` is the far side, the same
    /// post-call `-live-` `make_result_of_lastop` keys. `sub_idx` is
    /// the jitdriver index resolved from the const-pool `i` operand
    /// (`blackhole.py bhimpl_recursive_call_*` `@arguments("i")`).
    pub fn recursive_call_ending_at(&self, end_pc: usize) -> Option<InlineCallSite> {
        let body = self.try_body()?;
        let code = &body.code;
        if end_pc > code.len() {
            return None;
        }
        let starts = self.startpoints.as_ref()?;
        for &start in starts {
            if start >= end_pc {
                continue;
            }
            let Some((mut site, end, jd_reg)) = decode_recursive_call(code, start) else {
                continue;
            };
            if end != end_pc {
                continue;
            }
            let n = self.num_regs_i();
            if jd_reg < n {
                continue;
            }
            let jd_index = usize::try_from(*body.constants_i.get(jd_reg - n)?).ok()?;
            site.sub_idx = jd_index;
            return Some(site);
        }
        None
    }

    /// Caller frame suspended in `BC_RESIDUAL_CALL_*` at `end_pc`.
    ///
    /// `sub_idx` holds the funcptr register; the caller replaces it by
    /// the callee's index. A typed result uses the dest byte; a void
    /// call has no dest and no `resulttypes` entry.
    pub fn residual_call_ending_at(&self, end_pc: usize) -> Option<InlineCallSite> {
        let body = self.try_body()?;
        let code = &body.code;
        if end_pc > code.len() {
            return None;
        }
        let starts = self.startpoints.as_ref()?;
        for &start in starts {
            if start >= end_pc {
                continue;
            }
            let Some((site, end)) = decode_residual_call(code, start) else {
                continue;
            };
            if end != end_pc {
                continue;
            }
            return Some(site);
        }
        None
    }
}

fn check_callee_return_slot(
    site: InlineCallSite,
    callee: &JitCode,
) -> Result<InlineCallSite, InlineResumeSiteError> {
    let returns = callee.trailing_return_info().map(|(kind, _)| kind);
    if returns.is_some() && site.result_slot().map(|(kind, _)| kind) != returns {
        return Err(InlineResumeSiteError::CalleeReturnSlotMismatch);
    }
    Ok(site)
}

/// Why [`JitCode::inline_resume_site_for`] declined a caller/callee pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineResumeSiteError {
    /// The caller pc is not the far side of a `BC_INLINE_CALL` or
    /// `BC_RECURSIVE_CALL_*`.
    NoInlineCallSite,
    /// The call site's `j` operand does not resolve to a JitCode.
    CallSiteNotAJitcode,
    /// The call site names a different callee than the stacked section.
    CallSiteCalleeMismatch,
    /// The callee ends in a typed return but the call has no matching slot.
    CalleeReturnSlotMismatch,
}

/// The encoded width of a leftover `BC_INLINE_CALL` that passes no
/// arguments: opcode, `u16` sub-JitCode index, `u16` argument count,
/// and the result-register byte. Each leftover argument adds a
/// `(kind, caller_src, callee_dst)` triple.
const INLINE_CALL_FIXED_WIDTH: usize = 1 + 2 + 2 + 1;

/// Opcode bytes `JitCodeBuilder` emits for `inline_call_*`, plus leftover
/// `BC_INLINE_CALL`.
pub fn is_inline_call_opcode(opcode: u8) -> bool {
    matches!(
        opcode,
        insns::BC_INLINE_CALL
            | insns::BC_INLINE_CALL_R_I
            | insns::BC_INLINE_CALL_R_R
            | insns::BC_INLINE_CALL_R_V
            | insns::BC_INLINE_CALL_IR_I
            | insns::BC_INLINE_CALL_IR_R
            | insns::BC_INLINE_CALL_IR_V
            | insns::BC_INLINE_CALL_IRF_I
            | insns::BC_INLINE_CALL_IRF_R
            | insns::BC_INLINE_CALL_IRF_F
            | insns::BC_INLINE_CALL_IRF_V
    )
}

fn decode_typed_inline_call(code: &[u8], start: usize) -> Option<(InlineCallSite, usize)> {
    let opcode = *code.get(start)?;
    let (has_i, has_f, return_kind) = match opcode {
        insns::BC_INLINE_CALL_R_I => (false, false, Some(JitArgKind::Int)),
        insns::BC_INLINE_CALL_R_R => (false, false, Some(JitArgKind::Ref)),
        insns::BC_INLINE_CALL_R_V => (false, false, None),
        insns::BC_INLINE_CALL_IR_I => (true, false, Some(JitArgKind::Int)),
        insns::BC_INLINE_CALL_IR_R => (true, false, Some(JitArgKind::Ref)),
        insns::BC_INLINE_CALL_IR_V => (true, false, None),
        insns::BC_INLINE_CALL_IRF_I => (true, true, Some(JitArgKind::Int)),
        insns::BC_INLINE_CALL_IRF_R => (true, true, Some(JitArgKind::Ref)),
        insns::BC_INLINE_CALL_IRF_F => (true, true, Some(JitArgKind::Float)),
        insns::BC_INLINE_CALL_IRF_V => (true, true, None),
        _ => return None,
    };
    let mut cursor = start + 1;
    let sub_idx = read_u16(code, &mut cursor) as usize;
    let mut skip_list = || {
        let count = *code.get(cursor)? as usize;
        cursor = cursor.checked_add(1 + count)?;
        if cursor > code.len() {
            return None;
        }
        Some(())
    };
    if has_i {
        skip_list()?;
    }
    skip_list()?;
    if has_f {
        skip_list()?;
    }
    let dest = if return_kind.is_some() {
        let reg = *code.get(cursor)? as usize;
        cursor += 1;
        Some(reg)
    } else {
        None
    };
    let site = match (return_kind, dest) {
        (Some(JitArgKind::Int), dest) => InlineCallSite {
            sub_idx,
            return_i: dest,
            return_r: None,
            return_f: None,
        },
        (Some(JitArgKind::Ref), dest) => InlineCallSite {
            sub_idx,
            return_i: None,
            return_r: dest,
            return_f: None,
        },
        (Some(JitArgKind::Float), dest) => InlineCallSite {
            sub_idx,
            return_i: None,
            return_r: None,
            return_f: dest,
        },
        (None, None) => InlineCallSite {
            sub_idx,
            return_i: None,
            return_r: None,
            return_f: None,
        },
        _ => return None,
    };
    Some((site, cursor))
}

fn decode_recursive_call(code: &[u8], start: usize) -> Option<(InlineCallSite, usize, usize)> {
    let opcode = *code.get(start)?;
    let return_kind = match opcode {
        insns::BC_RECURSIVE_CALL_INT => Some(JitArgKind::Int),
        insns::BC_RECURSIVE_CALL_REF => Some(JitArgKind::Ref),
        insns::BC_RECURSIVE_CALL_FLOAT => Some(JitArgKind::Float),
        insns::BC_RECURSIVE_CALL_VOID => None,
        _ => return None,
    };
    let mut cursor = start + 1;
    let jd_reg = *code.get(cursor)? as usize;
    cursor += 1;
    let mut skip_list = || {
        let count = *code.get(cursor)? as usize;
        cursor = cursor.checked_add(1 + count)?;
        if cursor > code.len() {
            return None;
        }
        Some(())
    };
    skip_list()?;
    skip_list()?;
    skip_list()?;
    skip_list()?;
    skip_list()?;
    skip_list()?;
    let dest = if return_kind.is_some() {
        let reg = *code.get(cursor)? as usize;
        cursor += 1;
        if reg == NO_RETURN_REG as usize {
            None
        } else {
            Some(reg)
        }
    } else {
        None
    };
    let site = match (return_kind, dest) {
        (Some(JitArgKind::Int), dest) => InlineCallSite {
            sub_idx: jd_reg,
            return_i: dest,
            return_r: None,
            return_f: None,
        },
        (Some(JitArgKind::Ref), dest) => InlineCallSite {
            sub_idx: jd_reg,
            return_i: None,
            return_r: dest,
            return_f: None,
        },
        (Some(JitArgKind::Float), dest) => InlineCallSite {
            sub_idx: jd_reg,
            return_i: None,
            return_r: None,
            return_f: dest,
        },
        (None, None) => InlineCallSite {
            sub_idx: jd_reg,
            return_i: None,
            return_r: None,
            return_f: None,
        },
        _ => return None,
    };
    Some((site, cursor, jd_reg))
}

/// Operand layout of every opcode [`is_residual_call`] accepts: funcptr
/// register byte, the arg lists of that opcode (count byte + that many
/// bytes), the 2-byte descr index, then the dest byte for a non-void
/// result. `sub_idx` holds the funcptr register; the caller replaces
/// it by the callee's index.
///
/// `pyjitpl.py do_residual_or_indirect_call` -> `perform_call` enters
/// the callee as an inline frame; `make_result_of_lastop` reads
/// `self.bytecode[self.pc-1]`.
fn decode_residual_call(code: &[u8], start: usize) -> Option<(InlineCallSite, usize)> {
    let opcode = *code.get(start)?;
    let (has_i, has_f, return_kind) = match opcode {
        insns::BC_RESIDUAL_CALL_R_V => (false, false, None),
        insns::BC_RESIDUAL_CALL_IR_V => (true, false, None),
        insns::BC_RESIDUAL_CALL_IRF_V => (true, true, None),
        insns::BC_RESIDUAL_CALL_R_I => (false, false, Some(JitArgKind::Int)),
        insns::BC_RESIDUAL_CALL_IR_I => (true, false, Some(JitArgKind::Int)),
        insns::BC_RESIDUAL_CALL_IRF_I => (true, true, Some(JitArgKind::Int)),
        insns::BC_RESIDUAL_CALL_R_R => (false, false, Some(JitArgKind::Ref)),
        insns::BC_RESIDUAL_CALL_IR_R => (true, false, Some(JitArgKind::Ref)),
        insns::BC_RESIDUAL_CALL_IRF_R => (true, true, Some(JitArgKind::Ref)),
        insns::BC_RESIDUAL_CALL_IRF_F => (true, true, Some(JitArgKind::Float)),
        _ => return None,
    };
    let mut cursor = start + 1;
    let funcptr_reg = *code.get(cursor)? as usize;
    cursor += 1;
    let mut skip_list = || {
        let count = *code.get(cursor)? as usize;
        cursor = cursor.checked_add(1 + count)?;
        if cursor > code.len() {
            return None;
        }
        Some(())
    };
    if has_i {
        skip_list()?;
    }
    skip_list()?;
    if has_f {
        skip_list()?;
    }
    let _ = *code.get(cursor)?;
    let _ = *code.get(cursor + 1)?;
    cursor += 2;
    let dest = if return_kind.is_some() {
        let reg = *code.get(cursor)? as usize;
        cursor += 1;
        if reg == NO_RETURN_REG as usize {
            None
        } else {
            Some(reg)
        }
    } else {
        None
    };
    let site = match (return_kind, dest) {
        (Some(JitArgKind::Int), dest) => InlineCallSite {
            sub_idx: funcptr_reg,
            return_i: dest,
            return_r: None,
            return_f: None,
        },
        (Some(JitArgKind::Ref), dest) => InlineCallSite {
            sub_idx: funcptr_reg,
            return_i: None,
            return_r: dest,
            return_f: None,
        },
        (Some(JitArgKind::Float), dest) => InlineCallSite {
            sub_idx: funcptr_reg,
            return_i: None,
            return_r: None,
            return_f: dest,
        },
        (None, None) => InlineCallSite {
            sub_idx: funcptr_reg,
            return_i: None,
            return_r: None,
            return_f: None,
        },
        _ => return None,
    };
    Some((site, cursor))
}

/// The operands of one `BC_INLINE_CALL`, as [`JitCode::inline_call_ending_at`]
/// recovers them from the instruction's far side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InlineCallSite {
    /// The caller `descrs` slot holding the callee JitCode — the `j` argcode
    /// `blackhole.py` resolves through `self.descrs[idx]`. For a
    /// `BC_RECURSIVE_CALL_*` recovered by
    /// [`JitCode::recursive_call_ending_at`], the jitdriver index
    /// (`pyjitpl.py _opimpl_recursive_call` `jdindex`) instead: the
    /// portal is not in the descrs pool.
    pub sub_idx: usize,
    /// The caller register the callee's int result lands in, if it returns one.
    pub return_i: Option<usize>,
    /// The caller register the callee's ref result lands in, if it returns one.
    pub return_r: Option<usize>,
    /// The caller register the callee's float result lands in, if it returns one.
    pub return_f: Option<usize>,
}

impl InlineCallSite {
    /// The caller-side result register and the bank it lands in.
    ///
    /// `None` for a call whose result is discarded, which is the `_v` shape:
    /// the dest operand is [`NO_RETURN_REG`].
    pub fn result_slot(&self) -> Option<(JitArgKind, usize)> {
        match (self.return_i, self.return_r, self.return_f) {
            (Some(dst), None, None) => Some((JitArgKind::Int, dst)),
            (None, Some(dst), None) => Some((JitArgKind::Ref, dst)),
            (None, None, Some(dst)) => Some((JitArgKind::Float, dst)),
            _ => None,
        }
    }

    /// How many of the typed return banks name a register.  A real
    /// `BC_INLINE_CALL` has at most one.
    fn filled_return_slots(&self) -> usize {
        [self.return_i, self.return_r, self.return_f]
            .iter()
            .filter(|slot| slot.is_some())
            .count()
    }

    /// The `_resulttypes` entry these return slots imply, in the writer's own
    /// spelling (`record_resulttype`, `jitcode/assembler.rs`).
    fn recorded_resulttype(&self) -> Option<char> {
        match self.result_slot()? {
            (JitArgKind::Int, _) => Some('i'),
            (JitArgKind::Ref, _) => Some('r'),
            (JitArgKind::Float, _) => Some('f'),
        }
    }
}

impl JitCodeRuntimeExt for JitCode {
    fn trailing_return_info(&self) -> Option<(JitArgKind, u16)> {
        let body = self.try_body()?;
        let code = &body.code;
        if code.last().copied() == Some(insns::BC_VOID_RETURN) || code.len() < 2 {
            return None;
        }
        // Typed-return opcodes carry a 1-byte
        // register source operand (`int_return/i`, `ref_return/r`,
        // `float_return/f` per RPython argcode contract).
        let opcode_pos = code.len() - 2;
        let opcode = code[opcode_pos];
        let src = code[opcode_pos + 1] as u16;
        match opcode {
            insns::BC_INT_RETURN => Some((JitArgKind::Int, src)),
            insns::BC_REF_RETURN => Some((JitArgKind::Ref, src)),
            insns::BC_FLOAT_RETURN => Some((JitArgKind::Float, src)),
            _ => None,
        }
    }
}

/// The encoded width of a jitcode **register operand**: exactly one byte.
///
/// A register operand occupies a single byte in the jitcode stream — the
/// canonical encoding (`chr(reg.index)` when assembling, `ord(code[position])`
/// when decoding). The 256-per-kind register limit, the `num_regs < 256`
/// assemble-time decline, and every register decode site all rest on this
/// width. Encode register operands with `JitCodeBuilder::push_reg_u8` and
/// decode them with `read_reg` / `next_reg`, so the width lives in one place.
///
/// This MUST remain `u8`. Do NOT widen it to `u16` (or any wider type):
/// doing so silently desyncs the encoder from the 1-byte register decoders and
/// reintroduces exactly the register-width divergence this alias exists to
/// prevent. Non-register operands (descr / field / array indexes) are `u16`
/// and are deliberately NOT covered by this alias.
pub type JitcodeReg = u8;

/// The register-operand value that encodes "no register" / "no return slot"
/// (e.g. a `recursive_call_void` result slot, or an `inline_call` with no
/// caller destination). It is [`JitcodeReg::MAX`], safe as a sentinel because
/// `try_finish` declines any JitCode with `num_regs >= 256`, so every real
/// register index is `<= 254`. Encode and decode both reference this constant
/// so the sentinel never drifts.
pub const NO_RETURN_REG: JitcodeReg = JitcodeReg::MAX;

pub(crate) fn read_u8(code: &[u8], cursor: &mut usize) -> u8 {
    let value = *code.get(*cursor).expect("truncated jitcode");
    *cursor += 1;
    value
}

/// Read one register operand ([`JitcodeReg`]) from `code` at `*cursor`,
/// advancing past it. Use this — never a bare `read_u8` — wherever the byte
/// is a register index, so the 1-byte register width stays enforced in one
/// place. See [`JitcodeReg`].
pub(crate) fn read_reg(code: &[u8], cursor: &mut usize) -> JitcodeReg {
    read_u8(code, cursor)
}

pub(crate) fn read_u16(code: &[u8], cursor: &mut usize) -> u16 {
    let lo = *code.get(*cursor).expect("truncated jitcode");
    let hi = *code.get(*cursor + 1).expect("truncated jitcode");
    *cursor += 2;
    u16::from_le_bytes([lo, hi])
}

pub(crate) fn read_label(code: &[u8], cursor: &mut usize) -> usize {
    let value = majit_jitcode::jitcode::read_label_at(code, *cursor);
    *cursor += majit_jitcode::jitcode::LABEL_OPERAND_SIZE;
    value
}

#[cfg(test)]
impl JitCode {
    /// Name `stub` on every calldescr of a hand-built body.
    pub(crate) fn with_fn_ptr_stub_for_tests(mut self, stub: i64) -> Self {
        for entry in &mut self.exec.descrs {
            let (RuntimeBhDescr::Descr(canonical)
            | RuntimeBhDescr::ResolvedDescr { canonical, .. }) = entry
            else {
                continue;
            };
            if let CanonicalBhDescr::Call { calldescr } = canonical.as_mut() {
                calldescr.fn_ptr_stub = stub;
            }
        }
        self.blackhole_may_reject_unresolved_call = std::sync::OnceLock::new();
        self.must_be_called_by_tracer = std::sync::OnceLock::new();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use majit_jitcode::jitcode::{JitCode as BuildJitCode, JitCodeBody as BuildJitCodeBody};

    #[test]
    fn resolved_call_entry_reuses_its_descriptor_and_preserves_result_abi() {
        let _test_gil = crate::test_gil();
        for result_class in ['i', 'r', 'f', 'S', 'L', 'v'] {
            let bh = CanonicalBhCallDescr::from_arg_classes(
                "ir".to_owned(),
                result_class,
                crate::call_descr::default_effect_info(),
            );
            let signed = bh.result_signed;
            let size = bh.result_size;
            let entry = RuntimeBhDescr::Descr(Box::new(CanonicalBhDescr::Call { calldescr: bh }))
                .into_resolved();
            let first = entry
                .as_optimizer_descr()
                .expect("call pool entry must be resolved");
            let again = entry.as_optimizer_descr().unwrap();
            assert!(std::sync::Arc::ptr_eq(first, again));
            let cd = first.as_call_descr().unwrap();
            assert_eq!(cd.arg_classes(), "ir");
            assert_eq!(cd.result_class(), result_class);
            assert_eq!(
                cd.result_type(),
                match result_class {
                    'i' | 'S' => majit_ir::Type::Int,
                    'r' => majit_ir::Type::Ref,
                    'f' | 'L' => majit_ir::Type::Float,
                    'v' => majit_ir::Type::Void,
                    _ => unreachable!(),
                }
            );
            assert_eq!(cd.is_result_signed(), signed);
            assert_eq!(cd.result_size(), size);
        }
    }

    /// `descr.py get_interiorfield_descr` keys on `(ARRAY, name)`: two pool
    /// entries naming one field are one descr, and `get_array_descr` has
    /// already listed it on the array.
    #[test]
    fn interior_field_entry_resolves_to_the_listed_interior_descr() {
        use majit_ir::descr::ArrayFlag;
        use majit_jitcode::jitcode::{BhFieldSpec, BhInteriorFieldSpec, BhSizeSpec};

        let _test_gil = crate::test_gil();
        const ITEM: &str = "majit::interior_field_entry::Item";
        const ARRAY: &str = "GcArray<majit::interior_field_entry::Item>";
        let row = |name: &str, offset: usize, slot: usize, ty, flag| BhFieldSpec {
            index: u32::MAX,
            field_key: name.to_owned(),
            declaring_struct_key: 0,
            name: name.to_owned(),
            offset,
            field_size: 8,
            field_type: ty,
            field_flag: flag,
            is_field_signed: flag == ArrayFlag::Signed,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: slot,
            is_class_word: None,
            load_is_acquire: false,
            store_is_release: false,
        };
        let rows = [
            row("hash", 0, 0, majit_ir::Type::Int, ArrayFlag::Signed),
            row("value", 8, 1, majit_ir::Type::Ref, ArrayFlag::Pointer),
        ];
        let owner = BhSizeSpec {
            size: 16,
            type_id: majit_ir::descr::path_hash(ITEM),
            vtable: 0,
            owner: ITEM.to_owned(),
            is_gc_managed: false,
            headerless: true,
            is_immutable: false,
            all_fielddescrs: rows.to_vec(),
        };
        let entry = |slot: usize| {
            let field = &rows[slot];
            RuntimeBhDescr::Descr(Box::new(CanonicalBhDescr::InteriorField {
                array: Box::new(CanonicalBhDescr::Array {
                    base_size: 16,
                    itemsize: 16,
                    len_offset: Some(8),
                    type_id: majit_ir::descr::path_hash(ARRAY),
                    gc_type_id: 0,
                    item_type: majit_ir::Type::Void,
                    is_array_of_pointers: false,
                    is_array_of_structs: true,
                    is_item_signed: false,
                    ei_index: u32::MAX,
                    array_type_id: Some(ARRAY.to_owned()),
                    interior_fields: rows
                        .iter()
                        .map(|field| BhInteriorFieldSpec {
                            index: u32::MAX,
                            field: field.clone(),
                            owner: owner.clone(),
                        })
                        .collect(),
                    is_gc_managed: true,
                    load_is_acquire: false,
                }),
                field: Box::new(CanonicalBhDescr::Field {
                    offset: field.offset,
                    field_size: field.field_size,
                    field_type: field.field_type,
                    field_flag: field.field_flag,
                    is_field_signed: field.is_field_signed,
                    is_immutable: false,
                    is_quasi_immutable: false,
                    index_in_parent: Some(field.index_in_parent),
                    parent: None,
                    name: field.name.clone(),
                    owner: String::new(),
                    load_is_acquire: false,
                    store_is_release: false,
                }),
            }))
            .into_resolved()
        };
        let resolve = |slot| entry(slot).as_optimizer_descr().unwrap().clone();
        let value = resolve(1);
        let interior = value.as_interior_field_descr().expect("InteriorFieldDescr");
        assert_eq!(interior.field_descr().offset(), 8);
        assert_eq!(interior.field_descr().index_in_parent(), 1);
        assert_eq!(interior.array_descr().item_size(), 16);
        assert!(std::sync::Arc::ptr_eq(&value, &resolve(1)));
        assert_ne!(value.index(), resolve(0).index());
        let listed = interior
            .array_descr()
            .get_all_interiorfielddescrs()
            .expect("get_array_descr lists the item STRUCT's fields");
        assert_eq!(listed.len(), 2);
        assert!(std::sync::Arc::ptr_eq(&listed[1], &value));
    }

    #[test]
    fn singlefloat_argument_uses_the_integer_bank() {
        let _test_gil = crate::test_gil();
        let bh = CanonicalBhCallDescr::from_arg_classes(
            "S".to_owned(),
            'v',
            crate::call_descr::default_effect_info(),
        );
        let entry = RuntimeBhDescr::Descr(Box::new(CanonicalBhDescr::Call { calldescr: bh }))
            .into_resolved();
        let descr = entry
            .as_optimizer_descr()
            .expect("call pool entry must be resolved");
        assert_eq!(
            descr.as_call_descr().unwrap().arg_types(),
            &[majit_ir::Type::Int]
        );
    }

    #[test]
    fn resolved_void_call_keeps_the_ignored_word_return_abi() {
        let _test_gil = crate::test_gil();
        let mut bh = CanonicalBhCallDescr::from_arg_classes(
            "i".to_owned(),
            'v',
            crate::call_descr::default_effect_info(),
        );
        bh.void_word_abi = true;
        let entry = RuntimeBhDescr::Descr(Box::new(CanonicalBhDescr::Call { calldescr: bh }))
            .into_resolved();
        let cd = entry.as_optimizer_descr().unwrap().as_call_descr().unwrap();
        assert_eq!(cd.result_class(), 'v');
        assert_eq!(cd.result_size(), 8);
    }

    /// `register_dispatch_jitcode` refuses a portal whose `exec` does not say
    /// where its marker is, and only the encoder can say: an operand byte may
    /// equal the opcode byte, so the offset cannot be recovered by scanning.
    /// Both routes into a body now record it, and this is the crossing where a
    /// body assembled by `majit-translate` would otherwise arrive looking like
    /// one that has no marker at all.
    #[test]
    fn as_jitcode_does_not_clone_the_arc() {
        let _test_gil = crate::test_gil();
        let core = BuildJitCode::new("callee");
        core.set_body(BuildJitCodeBody::default());
        let jitcode = std::sync::Arc::new(JitCode::from_canonical(core));
        let before = std::sync::Arc::strong_count(&jitcode);
        let descr = RuntimeBhDescr::JitCode(std::sync::Arc::clone(&jitcode));
        assert_eq!(std::sync::Arc::strong_count(&jitcode), before + 1);
        let borrowed = descr.as_jitcode().expect("JitCode variant");
        assert!(std::sync::Arc::ptr_eq(borrowed, &jitcode));
        assert_eq!(std::sync::Arc::strong_count(&jitcode), before + 1);
        assert!(std::ptr::eq(
            descr.as_jitcode_exec().expect("exec borrow"),
            jitcode.as_ref()
        ));
        assert_eq!(std::sync::Arc::strong_count(&jitcode), before + 1);
        let owned = descr.as_jitcode_owned().expect("owned clone");
        assert!(std::sync::Arc::ptr_eq(&owned, &jitcode));
        assert_eq!(std::sync::Arc::strong_count(&jitcode), before + 2);
    }

    #[test]
    fn as_jitcode_exec_reads_a_live_back_edge_without_cloning() {
        let _test_gil = crate::test_gil();
        let core = BuildJitCode::new("callee");
        core.set_body(BuildJitCodeBody::default());
        let jitcode = std::sync::Arc::new(JitCode::from_canonical(core));
        let before = std::sync::Arc::strong_count(&jitcode);
        let descr = RuntimeBhDescr::JitCodeBackEdge(std::sync::Arc::downgrade(&jitcode));
        assert_eq!(std::sync::Arc::strong_count(&jitcode), before);
        assert!(descr.as_jitcode().is_none());
        assert!(std::ptr::eq(
            descr.as_jitcode_exec().expect("live back edge"),
            jitcode.as_ref()
        ));
        assert_eq!(std::sync::Arc::strong_count(&jitcode), before);
    }

    #[test]
    fn from_canonical_carries_the_bodys_merge_point_offset() {
        let _test_gil = crate::test_gil();
        let core = BuildJitCode::new("portal");
        core.set_body(BuildJitCodeBody {
            jit_merge_point_offset: Some(3),
            ..BuildJitCodeBody::default()
        });
        assert_eq!(
            JitCode::from_canonical(core).exec.jit_merge_point_offset,
            Some(3)
        );
    }

    /// A residual funcptr held in a working register is read through the
    /// constant moved into it; a constant funcptr is read directly.
    #[test]
    fn blackhole_unresolved_call_reads_register_and_constant_funcptrs() {
        let _test_gil = crate::test_gil();
        use majit_jitcode::insns::{BC_MOVE_I, BC_RESIDUAL_CALL_R_V};
        let symbolic = majit_jitcode::codewriter::call::symbolic_fnaddr_for_segments([
            "blackhole_unresolved_call_test_target",
        ]);
        let real = 0x1234_5678i64;
        let body_from = |funcptr_operand: u8, constants_i: Vec<i64>, starts: Option<&[usize]>| {
            let core = BuildJitCode::new("helper");
            core.set_body(BuildJitCodeBody {
                c_num_regs_i: 1,
                // r0 <- constants_i[0]; residual_call_r_v funcptr, [], descr 0
                code: vec![
                    BC_MOVE_I,
                    1,
                    0,
                    BC_RESIDUAL_CALL_R_V,
                    funcptr_operand,
                    0,
                    0,
                    0,
                ],
                constants_i,
                startpoints: Some([0, 3].into_iter().collect()),
                ..BuildJitCodeBody::default()
            });
            compute_blackhole_may_reject_unresolved_call(&JitCode::from_canonical(core), starts)
        };
        let body = |funcptr_operand: u8, constants_i: Vec<i64>| {
            body_from(funcptr_operand, constants_i, None)
        };
        assert!(
            body(0, vec![symbolic]),
            "register funcptr holding a symbolic hash"
        );
        assert!(
            !body(0, vec![real]),
            "register funcptr holding a host address"
        );
        assert!(body(1, vec![symbolic]), "constant symbolic funcptr");
        assert!(!body(1, vec![real]), "constant host funcptr");
        assert!(
            !body_from(0, vec![symbolic], Some(&[0])),
            "the residual is not among the starts read"
        );
        assert!(
            body_from(0, vec![symbolic], Some(&[3])),
            "a partial read still sees moves outside the starts read"
        );
    }

    /// A residual whose funcptr is a host address still blocks when an int
    /// argument is a recorded symbolic fnaddr (constant operand or a register
    /// the body copies that hash into). An integer that only looks like one
    /// does not block.
    #[test]
    fn blackhole_unresolved_call_int_arg_symbolic_is_a_blocker() {
        let _test_gil = crate::test_gil();
        use majit_jitcode::insns::{BC_MOVE_I, BC_RESIDUAL_CALL_IR_V, BC_RESIDUAL_CALL_R_V};
        fn target() -> i64 {
            majit_jitcode::codewriter::call::symbolic_fnaddr_for_segments([
                "blackhole_unresolved_call_int_arg_test_target",
            ])
        }
        let hooks = crate::HostHooks {
            symbolic_fnaddr_path_resolver: Some(|fnaddr| (fnaddr == target()).then_some("target")),
            ..crate::HostHooks::default()
        };
        let symbolic = target();
        let real = 0x1234_5678i64;
        let reject = |code: Vec<u8>, constants_i: Vec<i64>, starts: Vec<usize>| {
            let core = BuildJitCode::new("helper");
            core.set_body(BuildJitCodeBody {
                c_num_regs_i: 1,
                code,
                constants_i,
                startpoints: Some(starts.into_iter().collect()),
                ..BuildJitCodeBody::default()
            });
            let jitcode = JitCode::from_canonical(core);
            crate::pyjitpl::with_host_hooks(hooks, || {
                compute_blackhole_may_reject_unresolved_call(&jitcode, None)
            })
        };
        // residual_call_ir_v/iIRd: funcptr = constants_i[0] (real), I = [constants_i[1]]
        assert!(
            reject(
                vec![BC_RESIDUAL_CALL_IR_V, 1, 1, 2, 0, 0, 0],
                vec![real, symbolic],
                vec![0],
            ),
            "constant int argument holding a symbolic hash"
        );
        assert!(
            !reject(
                vec![BC_RESIDUAL_CALL_IR_V, 1, 1, 2, 0, 0, 0],
                vec![real, real],
                vec![0],
            ),
            "constant int argument holding a host address"
        );
        for plain in [
            i64::MAX,
            majit_jitcode::codewriter::call::SYMBOLIC_FNADDR_BASE as i64 | 1,
        ] {
            assert!(majit_jitcode::codewriter::call::is_symbolic_fnaddr(plain));
            assert!(
                !reject(
                    vec![BC_RESIDUAL_CALL_IR_V, 1, 1, 2, 0, 0, 0],
                    vec![real, plain],
                    vec![0],
                ),
                "plain integer {plain:#x}"
            );
        }
        // r0 <- symbolic; residual funcptr = real constant; I = [r0]
        assert!(
            reject(
                vec![BC_MOVE_I, 1, 0, BC_RESIDUAL_CALL_IR_V, 2, 1, 0, 0, 0, 0],
                vec![symbolic, real],
                vec![0, 3],
            ),
            "register int argument holding a symbolic hash"
        );
        assert!(
            !reject(vec![BC_RESIDUAL_CALL_R_V, 1, 0, 0, 0], vec![real], vec![0],),
            "no int arguments, real funcptr"
        );
    }

    /// A callee without a callable address whose body has `abort` is
    /// byte-interpreted and cannot be finished; the same op in the root
    /// alone does not change the answer.
    #[test]
    fn blackhole_may_reject_unresolved_call_on_abort_in_a_callee() {
        let _test_gil = crate::test_gil();
        let mut callee = JitCodeBuilder::new();
        callee.abort();
        let callee = std::sync::Arc::new(callee.finish());
        assert!(
            !majit_jitcode::codewriter::call::is_callable_fnaddr(callee.fnaddr),
            "the callee has no callable address, so the blackhole byte-interprets it"
        );

        let mut root = JitCodeBuilder::new();
        let descr = root.add_sub_jitcode_arc(std::sync::Arc::clone(&callee));
        root.inline_call(descr);
        root.void_return();
        let root = root.finish();
        assert!(
            root.blackhole_may_reject_unresolved_call(),
            "an inline call into an abort body without a callable address rejects"
        );

        let mut abort_root = JitCodeBuilder::new();
        abort_root.abort();
        let abort_root = abort_root.finish();
        assert!(
            !abort_root.blackhole_may_reject_unresolved_call(),
            "abort in the root alone does not change the answer"
        );
    }

    /// A taken `conditional_call_*` with a symbolic funcptr is rejected: the
    /// blackhole handlers run it through `require_callable_fnaddr`.
    #[test]
    fn blackhole_may_reject_unresolved_call_of_a_conditional_call() {
        let _test_gil = crate::test_gil();
        let symbolic = majit_jitcode::codewriter::call::symbolic_fnaddr_for_segments([
            "conditional_call_target",
        ]);
        let address = build_callee_address as *const () as i64;
        let body = |funcptr: i64, emit: fn(&mut JitCodeBuilder, u16)| {
            let mut builder = JitCodeBuilder::new();
            let idx = builder.add_fn_ptr(funcptr as *const ());
            emit(&mut builder, idx);
            builder.void_return();
            builder.finish()
        };
        let emitters: [fn(&mut JitCodeBuilder, u16); 3] = [
            |builder, idx| builder.conditional_call_ir_v_typed_args(idx, 0, &[]),
            |builder, idx| builder.conditional_call_value_ir_i_typed_args(idx, 0, &[], 1),
            |builder, idx| builder.conditional_call_value_ir_r_typed_args(idx, 0, &[], 1),
        ];
        for emit in emitters {
            assert!(
                body(symbolic, emit).blackhole_may_reject_unresolved_call(),
                "symbolic funcptr of a conditional call"
            );
            assert!(
                !body(address, emit).blackhole_may_reject_unresolved_call(),
                "callable address of a conditional call"
            );
        }
    }

    /// A callee with a callable address is called when its body has a call
    /// without one, or an `abort` marker; the body that calls it is entered.
    #[test]
    fn must_be_called_by_tracer_asks_each_body_for_itself() {
        let _test_gil = crate::test_gil();
        let address = build_callee_address as *const () as i64;
        let build = |fnaddr: i64, body: &dyn Fn(&mut JitCodeBuilder)| {
            let mut builder = JitCodeBuilder::new();
            body(&mut builder);
            builder.void_return();
            let mut jitcode = builder.finish();
            jitcode.core_mut().fnaddr = fnaddr;
            jitcode
        };
        let calls = |target: i64| {
            move |builder: &mut JitCodeBuilder| {
                let func = builder.add_fn_ptr(target as *const ());
                builder.residual_call_void_canonical_via_target(func, &[]);
            }
        };
        let symbolic =
            majit_jitcode::codewriter::call::symbolic_fnaddr_for_segments(["unlinked_callee"]);
        let unbound = build(address, &calls(symbolic));
        assert!(unbound.must_be_called_by_tracer());
        assert!(!build(address, &calls(address)).must_be_called_by_tracer());
        assert!(build(address, &|builder| builder.abort()).must_be_called_by_tracer());

        let unbound = std::sync::Arc::new(unbound);
        let caller = build(address, &|builder| {
            let descr = builder.add_sub_jitcode_arc(unbound.clone());
            builder.inline_call(descr);
        });
        assert!(!caller.must_be_called_by_tracer());

        // Without an address the callee can only be entered, so its caller is
        // the one to call.
        let entered = build(0, &calls(symbolic));
        assert!(!entered.must_be_called_by_tracer());
        let entered = std::sync::Arc::new(entered);
        let caller = build(address, &|builder| {
            let descr = builder.add_sub_jitcode_arc(entered.clone());
            builder.inline_call(descr);
        });
        assert!(caller.must_be_called_by_tracer());
    }

    extern "C" fn build_callee_address() {}

    /// A body with no marker keeps `None`, so "has no merge point" stays
    /// distinguishable from "has one at offset 0".
    #[test]
    fn from_canonical_leaves_a_markerless_body_without_an_offset() {
        let _test_gil = crate::test_gil();
        let core = BuildJitCode::new("callee");
        core.set_body(BuildJitCodeBody::default());
        assert_eq!(
            JitCode::from_canonical(core).exec.jit_merge_point_offset,
            None
        );
    }

    #[test]
    fn wellknown_bh_insns_stays_canonical_and_avoids_false_call_family_keys() {
        let _test_gil = crate::test_gil();
        use majit_jitcode::insns as ti;
        let insns = wellknown_bh_insns();
        assert!(
            !insns.contains_key("jump/L"),
            "wellknown_bh_insns must keep the canonical goto/L spelling",
        );
        // Canonical RPython `conditional_call_*` / `record_known_result_*`
        // keys (`blackhole.py bhimpl_conditional_call_ir_v` + `:621-630`) are pinned at the
        // distinct bytes [`BC_CONDITIONAL_CALL_*`] / [`BC_RECORD_KNOWN_RESULT_*`].
        assert_eq!(
            insns.get("conditional_call_ir_v/iiIRd").copied(),
            Some(ti::BC_CONDITIONAL_CALL_IR_V),
        );
        assert_eq!(
            insns.get("conditional_call_value_ir_i/iiIRd>i").copied(),
            Some(ti::BC_CONDITIONAL_CALL_VALUE_IR_I),
        );
        assert_eq!(
            insns.get("conditional_call_value_ir_r/riIRd>r").copied(),
            Some(ti::BC_CONDITIONAL_CALL_VALUE_IR_R),
        );
        assert_eq!(
            insns.get("record_known_result_i_ir_v/iiIRd").copied(),
            Some(ti::BC_RECORD_KNOWN_RESULT_I_IR_V),
        );
        assert_eq!(
            insns.get("record_known_result_r_ir_v/riIRd").copied(),
            Some(ti::BC_RECORD_KNOWN_RESULT_R_IR_V),
        );
        // Canonical `inline_call_*/d{R,IR,IRF}>{i,r,v,f}` keys live in
        // `wellknown_bh_insns()` with their own distinct `BC_*` bytes
        // (187-194); the pyre-only nested-bytecode adapter
        // `inline_call_nested_ext/P` reuses `BC_INLINE_CALL = 17` and is
        // quarantined in `extension_insns()`.  The two byte ranges
        // are disjoint, so they cannot collide on dispatch.
        assert!(insns.contains_key("inline_call_ir_r/dIR>r"));
        assert!(insns.contains_key("inline_call_irf_f/dIRF>f"));
        assert_ne!(
            insns.get("inline_call_ir_r/dIR>r").copied(),
            Some(majit_jitcode::insns::BC_INLINE_CALL),
            "canonical inline_call_ir_r byte must NOT collide with \
             helper-side BC_INLINE_CALL adapter byte",
        );
        assert_eq!(
            insns.get("getfield_vable_i/rd>i"),
            Some(&super::insns::BC_GETFIELD_VABLE_I)
        );
        assert_eq!(
            insns.get("getfield_vable_r/rd>r"),
            Some(&super::insns::BC_GETFIELD_VABLE_R)
        );
        assert_eq!(
            insns.get("getfield_vable_f/rd>f"),
            Some(&super::insns::BC_GETFIELD_VABLE_F)
        );
        assert_eq!(
            insns.get("setfield_vable_i/rid"),
            Some(&super::insns::BC_SETFIELD_VABLE_I)
        );
        assert_eq!(
            insns.get("setfield_vable_r/rrd"),
            Some(&super::insns::BC_SETFIELD_VABLE_R)
        );
        assert_eq!(
            insns.get("setfield_vable_f/rfd"),
            Some(&super::insns::BC_SETFIELD_VABLE_F)
        );
        assert_eq!(
            insns.get("getarrayitem_vable_i/ridd>i"),
            Some(&super::insns::BC_GETARRAYITEM_VABLE_I)
        );
        assert_eq!(
            insns.get("getarrayitem_vable_r/ridd>r"),
            Some(&super::insns::BC_GETARRAYITEM_VABLE_R)
        );
        assert_eq!(
            insns.get("getarrayitem_vable_f/ridd>f"),
            Some(&super::insns::BC_GETARRAYITEM_VABLE_F)
        );
        assert_eq!(
            insns.get("setarrayitem_vable_i/riidd"),
            Some(&super::insns::BC_SETARRAYITEM_VABLE_I)
        );
        assert_eq!(
            insns.get("setarrayitem_vable_r/rirdd"),
            Some(&super::insns::BC_SETARRAYITEM_VABLE_R)
        );
        assert_eq!(
            insns.get("setarrayitem_vable_f/rifdd"),
            Some(&super::insns::BC_SETARRAYITEM_VABLE_F)
        );
        assert_eq!(
            insns.get("arraylen_vable/rdd>i"),
            Some(&super::insns::BC_ARRAYLEN_VABLE)
        );
        assert_eq!(
            insns.get("hint_force_virtualizable/r"),
            Some(&super::insns::BC_HINT_FORCE_VIRTUALIZABLE)
        );
        // of `pyre-call-family-canonical-migration.md` — canonical
        // residual_call_*_v opcodes reserved for emit migration.
        assert_eq!(
            insns.get("residual_call_r_v/iRd"),
            Some(&super::insns::BC_RESIDUAL_CALL_R_V),
        );
        assert_eq!(
            insns.get("residual_call_ir_v/iIRd"),
            Some(&super::insns::BC_RESIDUAL_CALL_IR_V),
        );
        assert_eq!(
            insns.get("residual_call_irf_v/iIRFd"),
            Some(&super::insns::BC_RESIDUAL_CALL_IRF_V),
        );
        assert_eq!(
            insns.get("recursive_call_i/iIRFIRF>i"),
            Some(&super::insns::BC_RECURSIVE_CALL_INT),
        );
        assert_eq!(
            insns.get("recursive_call_r/iIRFIRF>r"),
            Some(&super::insns::BC_RECURSIVE_CALL_REF),
        );
        assert_eq!(
            insns.get("recursive_call_f/iIRFIRF>f"),
            Some(&super::insns::BC_RECURSIVE_CALL_FLOAT),
        );
        assert_eq!(
            insns.get("recursive_call_v/iIRFIRF"),
            Some(&super::insns::BC_RECURSIVE_CALL_VOID),
        );
    }

    /// The `extension_insns()` quarantine holds the borrow-checker abort
    /// signals, the proc-macro JIT-machine state addressing keys, and
    /// pyre-only adapters (`inline_call_nested_ext/P`, `abort/>r`).
    /// `wellknown_bh_insns()` is a strict subset of RPython's canonical
    /// opname universe; `insn_byte` merges both tables so build-time
    /// `write_insn(...)` callers continue to resolve unchanged.
    #[test]
    fn extension_insns_quarantines_runtime_keys_out_of_wellknown() {
        let _test_gil = crate::test_gil();
        let wellknown = wellknown_bh_insns();
        let extension = extension_insns();

        let pairs = [
            // Borrow-checker abort signals.
            ("abort/", insns::BC_ABORT),
            ("abort_permanent/", insns::BC_ABORT_PERMANENT),
            // Proc-macro JIT-machine state addressing.
            ("load_state_field_ref/dr", insns::BC_LOAD_STATE_FIELD_REF),
            ("store_state_field_ref/dr", insns::BC_STORE_STATE_FIELD_REF),
            ("load_state_field/di", insns::BC_LOAD_STATE_FIELD),
            ("store_state_field/di", insns::BC_STORE_STATE_FIELD),
            // pyre nested-bytecode inline_call (pyre-only `P` argcode).
            ("inline_call_nested_ext/P", insns::BC_INLINE_CALL),
            // Ref-result variant of the borrow-checker abort signal.
            ("abort/>r", majit_jitcode::insns::BC_ABORT_RESULT_R),
            ("abort/>i", majit_jitcode::insns::BC_ABORT_RESULT_I),
        ];

        for (key, expected_byte) in pairs {
            assert!(
                !wellknown.contains_key(key),
                "{key} must be quarantined in extension_insns(), not \
                 wellknown_bh_insns()",
            );
            assert_eq!(
                extension.get(key),
                Some(&expected_byte),
                "{key} must be present in extension_insns() with the \
                 fixed BC_* byte",
            );
            assert_eq!(
                majit_jitcode::insns::insn_byte(key),
                expected_byte,
                "insn_byte must resolve {key} via the merged extension+\
                 wellknown table",
            );
        }
    }
}
