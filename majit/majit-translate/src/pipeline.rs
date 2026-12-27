//! Pipeline result types.
//!
//! Data carriers consumed by codegen + downstream tooling. The
//! production producer is `lib::analyze_pipeline_from_module_paths` (which
//! resolves explicitly configured JIT drivers and compiles the graph closure
//! reachable from their portals).

use serde::{Deserialize, Serialize};

use crate::flatten::SSARepr;
use crate::jtransform::{GraphTransformConfig, GraphTransformNote};
use crate::parse::CallPath;

pub use crate::model::{GraphIdentity, LoweredSignature, SourceParamSlot};

fn usize_is_zero(n: &usize) -> bool {
    *n == 0
}

fn serde_skip_if_false(v: &bool) -> bool {
    !*v
}

/// JitDriver portal binding.
///
/// RPython equivalent: `JitDriverStaticData.portal_graph` + the driver's
/// `greens=[...]`/`reds=[...]`/`virtualizables=[...]` declarations
/// (`rlib/jit.py::JitDriver`).
/// `CallControl.setup_jitdriver` consumes this to register the portal
/// entry point and its green/red layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitDriverSpec {
    /// Exact, qualified graph identity of the portal entry point.
    ///
    /// Resolution is deliberately exact: leaf-name fallback makes portal
    /// selection depend on unrelated functions and aliases in the input set.
    pub portal: CallPath,
    /// Exact identity of the synthetic portal runner function.
    ///
    /// RPython: `JitDriverStaticData.portal_runner_ptr`.  This is distinct
    /// from both `portal_graph` and `_jit_merge_point_in`: only direct calls
    /// to the runner classify as recursive in `CallControl.guess_call_kind`.
    #[serde(default)]
    pub portal_runner: Option<CallPath>,
    pub greens: Vec<String>,
    pub reds: Vec<String>,
    /// Optional operand-kind declarations parallel to `greens`.
    ///
    /// Upstream derives the portal argument kinds from `PORTALFUNC.ARGS` in
    /// warmspot.py make_args_specification. This layer does not carry that portal signature,
    /// so consumers may declare the positional marker kinds and the codewriter
    /// checks them. This is the positional-argument counterpart to the keyword
    /// validation in rlib/jit.py:892-901.
    #[serde(default)]
    pub green_kinds: Vec<majit_ir::Type>,
    /// Optional operand-kind declarations parallel to `reds`. Empty leaves
    /// the check disabled, which keeps auto-red drivers and legacy tests
    /// compatible.
    #[serde(default)]
    pub red_kinds: Vec<majit_ir::Type>,
    /// RPython: `jitdriver.autoreds` — true when the driver declared
    /// `reds='auto'` and the portal marker reds must be discovered by
    /// `autodetect_jit_markers_redvars`.
    #[serde(default)]
    pub autoreds: bool,
    /// Optional explicit virtualizable red names. Empty means no
    /// virtualizable, which matches the common non-pyre case.
    #[serde(default)]
    pub virtualizables: Vec<String>,
    /// Optional red-type identities parallel to `reds`, mirroring the
    /// `_JIT_ENTER_FUNCTYPE.ARGS` information warmspot uses upstream.
    #[serde(default)]
    pub red_types: Vec<String>,
    /// Register the driver against a `warmspot.py
    /// split_graph_and_record_jitdriver` copy of the portal graph, split
    /// before its `jit_merge_point`, instead of against the graph that
    /// contains the marker.
    ///
    /// Default true for a declared-reds portal: `register_configured_jitdrivers`
    /// copies the graph and splits it before `jit_merge_point`. Autoreds
    /// drivers run `autodetect_jit_markers_redvars` first so the split has
    /// a fixed `numreds`, matching `warmspot.py find_portals`.
    #[serde(default)]
    pub split_portal: bool,
    /// Interpreter function whose definition the portal replaces
    /// (`interp_jit.py` `class __extend__(PyFrame): def dispatch`). Every
    /// spelling of it shares the rewritten origportal graph, so its callers
    /// see `return portal_runner(*args)`. The runtime function keeps its body.
    /// Autoreds split portals use the same alias after
    /// `warmspot.py rewrite_jit_merge_point` has filled in the autodetected
    /// reds (`support.py autodetect_jit_markers_redvars`).
    #[serde(default)]
    pub extends: Option<CallPath>,
}

/// Configuration for the full analysis pipeline.
///
/// RPython: implicit in `CodeWriter.__init__` + `CallControl.__init__`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineConfig {
    /// jtransform configuration (virtualizable fields, call classification).
    pub transform: GraphTransformConfig,
    /// Explicit JIT-driver bindings consumed by
    /// `CallControl::setup_jitdriver`.
    ///
    /// RPython supports multiple JitDrivers, so the public configuration is
    /// plural even though current Pyre and Boa integrations each register one.
    /// Every public analyzer produces JitCodes, so callers must provide at
    /// least one driver explicitly; there is no consumer-neutral default
    /// portal.
    pub jit_drivers: Vec<JitDriverSpec>,
    /// Opt-in receiver-driven method-dispatch families (issue #346):
    /// qualified `name_path()`s of `>=2`-impl traits whose `dyn Trait`
    /// receivers should annotate to a base `ClassDef` linking the impl
    /// subclasses (so a method getattr resolves the impl `MethodDesc`
    /// family via the attrfamily merge).  Empty for pyre production — its
    /// multi-impl traits keep their classdef-less / fail-loud
    /// disposition; a consumer opts its own traits in by name.
    #[serde(default)]
    pub register_trait_families: Vec<String>,
    /// Graphs seeded into the `find_all_graphs` BFS beside the portals.
    ///
    /// `call.py` seeds `support.inline_calls_to`: helper graphs the
    /// portal never calls in source because the codewriter lowers an
    /// operation straight to a residual call of that helper.  A host that
    /// lowers an opcode to a residual the same way names the residual's
    /// body here, so the graph exists for a trace to descend
    /// (`CallControl::register_helper_graph`).
    #[serde(default)]
    pub helper_graphs: Vec<CallPath>,
    /// Canonical `support.py` `builtin_func_for_spec` impl name → the host
    /// graph that implements it.
    ///
    /// `call.py` `find_all_graphs` walks `support.inline_calls_to` and seeds
    /// `c_func.value._obj.graph` from `builtin_func_for_spec`.
    /// `setup_extra_builtin` names that graph `_ll_<n>_<oopspec>`, the
    /// single-segment path the seed looks up. A host whose graph is
    /// registered under another path lists `(name, source)` here so the
    /// pipeline registers the graph found at `source` under `name`.
    #[serde(default)]
    pub builtin_graphs: Vec<(String, CallPath)>,
}

/// Result of running the full pipeline on a single function.
///
/// RPython: the result of `transform_graph_to_jitcode()` — one per function.
#[derive(Debug, Clone, Serialize)]
pub struct PipelineResult {
    pub name: String,
    pub original_blocks: usize,
    pub annotations_count: usize,
    pub vable_rewrites: usize,
    pub transform_notes: Vec<GraphTransformNote>,
    /// RPython: the SSARepr produced by flatten_graph().
    ///
    /// This stays in-memory only. Build artifacts persist the assembled
    /// JitCodes and driver metadata, not the debug SSA dump.
    #[serde(skip, default)]
    pub flattened: SSARepr,
}

pub use majit_jitcode::artifacts::CompiledJitDriver;

/// What the translator knows about a callee it could only give a symbolic
/// address: the path the jitcodes record, the calldescr ABI that path's
/// graph lowers to, and the LLBC signature.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SymbolicFnaddrTarget {
    /// `CallPath::canonical_key()`: the string in `symbolic_fnaddr_paths`,
    /// without the suffix [`Self::native_entry`] stands for.
    pub path: String,
    /// The symbol is the function's own entry
    /// (`majit_ir::helper_fnaddr::NATIVE_ENTRY_SUFFIX`): the published
    /// address is the function, not an adapter.
    #[serde(default)]
    pub native_entry: bool,
    /// Word-ABI string (`"ww>w"`-style) from the recorded
    /// [`LoweredSignature`], or `CallControl::calldescr_abi_for_path` when that
    /// mint missed.
    pub abi: Option<String>,
    /// Calldescr signature recorded when the JitCode or residual
    /// `ConstFnAddr` was minted. `None` when neither mint saw a calldescr.
    /// `crate::fnaddr_publication::plan_adapter` turns this plus `decl`
    /// into the generated adapter's `AdapterPlan`.
    #[serde(default)]
    pub lowered: Option<LoweredSignature>,
    /// The graph's `exceptiontransformed`: its `Result<T, E>` return was peeled to `T`.
    /// For a funcobj without a graph, whether its calls take the peeled `T` back
    /// ([`crate::model::CallSiteAbi`]).
    pub exception_transformed: bool,
    /// The LLBC function declaration whose name path equals `path`,
    /// or `<local crate>::<path>` for exactly one local crate root. `None` when there is none or more than one.
    pub decl: Option<SymbolicTargetDecl>,
    /// The declaration's own `item_meta.name_path()` when it differs from
    /// `path` only by the local crate prefix `path` was stripped of; the
    /// Rust spelling an adapter calls. `None` when `decl` is `None`.
    #[serde(default)]
    pub decl_path: Option<String>,
    /// Word arguments whose graph input is the caller-owned GC cell used for
    /// an exclusive borrow. This is graph ABI, not Rust declaration ABI:
    /// `getfunctionptr(graph)` accepts the graph's own inputargs. For a funcobj
    /// without a graph its calls say it ([`crate::model::CallSiteAbi`]).
    #[serde(default)]
    pub cell_args: Vec<bool>,
    /// `(parameter, words)` of each parameter that is a parent pointer in
    /// this graph (`InteriorPtrRepr`), while `decl` takes the address of the
    /// field after the first `words` pointers of the parent.
    #[serde(default)]
    pub interior_args: Vec<(usize, usize)>,
    /// Graph identity attached when the JitCode or residual ConstFnAddr
    /// was minted (`CallControl.get_jitcode` / `getfunctionptr(graph)`).
    #[serde(default)]
    pub identity: GraphIdentity,
    /// `decl` was recovered by display-path equality after the identity
    /// join missed. Diagnostic only; the census should drive this to 0.
    #[serde(default)]
    pub decl_by_path_fallback: bool,
    /// `abi` was recovered by path/`JitCode.calldescr` after the mint-time
    /// signature missed. Diagnostic only; the census should drive this to 0.
    #[serde(default)]
    pub abi_by_path_fallback: bool,
    /// `FUNC` of the pointer the call stub `path` calls
    /// (`descr.py CallDescr.create_call_stub`). Its first formal is that
    /// pointer, before the words of `abi`. `None` for a function.
    #[serde(default)]
    pub fn_ptr: Option<FnPtrSignature>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolicTargetDecl {
    /// `item_meta.attr_info.public`.
    pub public: bool,
    /// `item_meta.is_local`.
    pub is_local: bool,
    /// `generics` declares type or const parameters, or trait clauses.
    pub is_generic: bool,
    /// The name's second-to-last segment is an `Impl` segment (an inherent or trait method).
    pub is_method: bool,
    /// `signature.is_unsafe`.
    pub is_unsafe: bool,
    pub inputs: Vec<TyShape>,
    /// Parallel to [`Self::inputs`]: Charon shows a `Copy` impl (derive or
    /// explicit) for that parameter type, nested payloads included. Empty in
    /// unit tests that do not load LLBC; classify then uses a structural
    /// Copy check that treats unknown ADTs as not Copy.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs_copy: Vec<bool>,
    pub output: TyShape,
    /// Charon-rendered self type of an inherent/trait impl. None for a free fn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub impl_self_ty: Option<String>,
    /// Trait path plus its own args (Self stripped) for a trait-impl method.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub impl_trait: Option<String>,
    /// How many leading type args of `identity.instance_args` belong to the
    /// impl (Charon parent generics). The rest are the function's.
    #[serde(default, skip_serializing_if = "usize_is_zero")]
    pub impl_type_argc: usize,
    /// FunDecl `item_meta.span` source file (`Llbc::file_path`), filled
    /// from the module item's `item_meta` when the FunDecl span has no file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_source_file: Option<String>,
    /// Crate-qualified defining module segments (`fundecl_module`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_module_path: Option<Vec<String>>,
    /// The declaration is foreign and named by a harvested funcptr marker
    /// (`register_external!`), so its adapter is published by the crate
    /// holding the marker.
    ///
    /// `extfunc.py` `register_external`; `lltype.functionptr`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub registered_external: bool,
    /// Artefact crate holding the harvested `register_external` marker
    /// for this declaration (local or foreign); used to reject duplicate
    /// registrations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registered_external_owner: Option<String>,
    /// The body returns with slots still published above the depth it was
    /// entered at (`Llbc::is_stack_leaves_above_fn`), or returns the index of
    /// such a slot (`Llbc::is_stack_returns_index_fn`): it pins on its
    /// caller's bracket, and the caller's close is what rewinds them. An
    /// adapter around such a body must not open a bracket of its own.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub leaves_caller_roots: bool,
}

/// The shape of one LLBC type, enough to choose a word conversion.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TyShape {
    Unit,
    Bool,
    Char,
    /// Builtin `str` (`rstr.py` `STR`).
    Str,
    /// `signed`, width in bits (`isize`/`usize` report the target pointer width).
    /// `pointer_sized` marks `isize`/`usize`: `bits` alone cannot tell them
    /// from the fixed-width type of the artefact's target, and an adapter
    /// compiled for another pointer width needs the declared type.
    Int {
        signed: bool,
        bits: u32,
        pointer_sized: bool,
    },
    Float {
        bits: u32,
    },
    /// `*const T` / `*mut T`; `sized` is false for `str`, slices, `dyn`.
    RawPtr {
        mutable: bool,
        sized: bool,
        pointee: Box<TyShape>,
    },
    /// `&T` / `&mut T`; `sized` is false for `str`, slices, `dyn`.
    /// `pointee` is the shape of `T` (`lltype.py` `Ptr.TO` / `getfunctionptr`
    /// `FuncType` from the graph's full argument types).
    Ref {
        mutable: bool,
        sized: bool,
        pointee: Box<TyShape>,
    },
    /// `&T` / `&mut T` of a payload-word ADT. `Rvalue::Ref` is identity on
    /// T's word (`tyref_is_borrowed_rootscope_word`,
    /// `tyref_is_borrowed_fieldless_enum_free`,
    /// `tyref_is_borrowed_transparent_scalar`, a `repr(transparent)`
    /// RawPtr wrapper). The register is that word, not an address.
    BorrowedScalarAdt {
        mutable: bool,
        path: String,
    },
    /// `[T]` (the unsized slice type, not the reference).
    Slice {
        elem: Box<TyShape>,
    },
    /// `[T; N]`.
    Array {
        elem: Box<TyShape>,
    },
    /// `(T, U, …)`. Empty tuples are [`TyShape::Unit`].
    Tuple {
        elems: Vec<TyShape>,
    },
    /// An ADT: its `name_path()` and the shapes of its type arguments.
    Adt {
        path: String,
        args: Vec<TyShape>,
        /// Native layout contains a ref/ptr/Box to an unsized pointee
        /// (`str`, `[T]`, `dyn _`, or a DST ADT such as `Wtf8`). A
        /// one-word GC box must not be reinterpreted as that ADT
        /// (`getfunctionptr` adapter ABI).
        #[serde(default, skip_serializing_if = "serde_skip_if_false")]
        unsized_pointee_field: bool,
    },
    /// `dyn Trait`. A DST recorded as a `Ref` / `RawPtr` pointee.
    Dyn,
    /// FunDecl type parameter (`TypeVar` Bound[0, i] / Free i / bare index).
    /// A sized `&TypeVar` is rewritten to [`TyShape::BorrowedScalarAdt`] when
    /// `identity.instance_args[i]` is an identity-lowered ADT
    /// (`substituted_signature` indexes the same list).
    TypeVar {
        index: usize,
    },
    /// Function pointer (`FnPtr`). `history.py` `getkind`: an `lltype.Ptr`
    /// whose `TO._gckind == 'raw'` is `"int"`; `Ptr(FuncType)` is raw, so
    /// it is one int word.
    FnPtr,
    /// Fieldless enum of a function-pointer signature. Its lowered value is
    /// the discriminant (`history.getkind` `'int'`); its native form is the
    /// tag, whose width leaves the rest of the register undefined.
    FieldlessEnum {
        path: String,
    },
    /// Anything else (never, TraitType, ...).
    Other,
}

/// `lltype.py FuncType` ARGS / RESULT of a called function pointer, in the
/// declared native types. An upstream function pointer has one C ABI. A Rust
/// one has the ABI these types select.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FnPtrSignature {
    /// Charon's `abi` of the pointer type (`"Rust"`, `"C"`, ...).
    pub abi: String,
    pub is_unsafe: bool,
    pub inputs: Vec<TyShape>,
    pub output: TyShape,
    /// `exceptiontransform.py`: the front end lowers the call to the `T` of a
    /// `Result<T, E>` whose `E` is the program's error carrier. A program
    /// without a carrier keeps the `Result`.
    pub exception_transformed: bool,
}

impl TyShape {
    /// Nominal ADT whose native layout has no fat-pointer field.
    pub fn adt(path: impl Into<String>, args: Vec<TyShape>) -> Self {
        Self::Adt {
            path: path.into(),
            args,
            unsized_pointee_field: false,
        }
    }

    /// Nominal ADT whose native layout contains a ref/ptr/Box to unsized.
    pub fn adt_fat(path: impl Into<String>, args: Vec<TyShape>) -> Self {
        Self::Adt {
            path: path.into(),
            args,
            unsized_pointee_field: true,
        }
    }

    /// `(signed, size in bytes)` of an integer in a word register.
    pub fn int_layout(&self) -> Option<(bool, usize)> {
        match self {
            Self::Bool => Some((false, 1)),
            Self::Char => Some((false, 4)),
            Self::Int { signed, bits, .. } if *bits <= 64 => Some((*signed, *bits as usize / 8)),
            _ => None,
        }
    }
}

/// Result of running the pipeline on a full program.
#[derive(Debug, Clone, Serialize)]
pub struct ProgramPipelineResult {
    pub functions: Vec<PipelineResult>,
    /// Explicit driver-to-main-JitCode mapping. Consumers should use this
    /// instead of rediscovering portals by scanning JitCode flags or names.
    pub jit_drivers: Vec<CompiledJitDriver>,
    /// RPython: all_jitcodes returned by CodeWriter.make_jitcodes() (codewriter.py).
    /// Assembled JitCode bytecode for each transformed graph. `Arc` so the
    /// shells handed out earlier (e.g. into
    /// `JitDriverStaticData.mainjitcode` or `IndirectCallTargets`) share
    /// identity with the values appearing here.
    pub jitcodes: Vec<std::sync::Arc<crate::jitcode::JitCode>>,
    /// Every symbolic fnaddr placeholder minted while codewriting, paired with
    /// a description of the callee it stands for.  Lets a consumer resolve a
    /// symbolic funcbox constant back to the function it replaced.
    pub symbolic_fnaddr_paths: Vec<(i64, String)>,
    /// Per-path facts for each row of [`Self::symbolic_fnaddr_paths`], same
    /// order. A consumer that emits a word-ABI adapter (`rtyper.py`
    /// `getfunctionptr`) reads the calldescr ABI and the LLBC signature here.
    #[serde(default)]
    pub symbolic_fnaddr_targets: Vec<SymbolicFnaddrTarget>,
    /// RPython `Assembler.indirectcalltargets`, encoded by identity as dense
    /// indices into `jitcodes`.
    #[serde(default)]
    pub indirectcalltarget_indices: Vec<usize>,
    /// RPython: `rpython/jit/codewriter/call.py:87 self.jitcodes`
    /// (graph-keyed dict). Pyre uses `CallPath` as graph identity at the
    /// module boundary. Paired with `jitcodes` (which mirrors
    /// `self.all_jitcodes` from `call.py:88`) so consumers can look up a
    /// JitCode either by alloc-order index or by graph key.
    ///
    /// Skipped by serde because serde_json cannot serialize a map
    /// keyed by a struct (`CallPath` is not a `String`). The
    /// `jit_metadata.json` round-trip used by `pyre-jit-trace/build.rs`
    /// does not need this view — it reads the alloc-ordered `jitcodes`
    /// vector directly. Consumers that require `by_path` read it from
    /// the live in-memory `ProgramPipelineResult`, not from the JSON
    /// artifact.
    #[serde(skip)]
    pub jitcodes_by_path:
        indexmap::IndexMap<crate::parse::CallPath, std::sync::Arc<crate::jitcode::JitCode>>,
    /// GraphStore alias spellings of each `jitcodes[i]` besides the
    /// canonical `jitcodes_by_path` key. Frozen into
    /// `JitCodeIndex.alias_groups` so `pathed_jitcode` can resolve any
    /// spelling of the one graph (`call.py CallControl.get_jitcode` keys
    /// by graph object). `CallControl.jitcodes` itself stays one harvest
    /// key.
    #[serde(skip)]
    pub jitcode_alias_paths: Vec<Vec<crate::parse::CallPath>>,
    /// `(impl_key, trait_leaf, method)` whose rustc vtable slot is the
    /// trait default body. Frozen into `JitCodeIndex` so
    /// `bytecode_for_address` binds the base jitcode the way
    /// `getfunctionptr(graph)` shares the base funcptr.
    #[serde(default)]
    pub inherited_trait_defaults: Vec<(String, String, String)>,
    /// RPython: `Assembler.insns` (assembler.py:?). The opcode-key → u8
    /// table grown on-demand by `write_insn`. Persisted alongside the
    /// jitcodes so the runtime can map bytecode bytes back to opnames —
    /// without it, the u8 opcodes embedded in `JitCode.code` are opaque
    /// (the mapping is local to the build-time assembler instance).
    /// Consumed by `BlackholeInterpBuilder::setup_insns` at runtime.
    #[serde(default)]
    pub insns: indexmap::IndexMap<String, u8>,
    /// RPython: `Assembler.descrs` (assembler.py), consumed by
    /// `BlackholeInterpBuilder.setup_descrs(asm.descrs)`
    /// (blackhole.py, 102-103). Each 'd'/'j' argcode in a
    /// `JitCode.code` byte stream indexes into this shared descr pool
    /// to read field offsets / call descrs / sub-JitCodes.
    ///
    /// Persisted alongside `insns` so `BlackholeInterpBuilder` at
    /// runtime can call `setup_descrs(descrs)` and dispatch any 'd'/'j'
    /// argcode opname through the shared pool — matches RPython's
    /// single-store descr model.
    #[serde(default)]
    pub descrs: Vec<crate::jitcode::BhDescr>,
    /// RPython: `Assembler.all_liveness` (assembler.py) — the shared,
    /// deduplicated `(live_i, live_r, live_f)` byte stream that every
    /// `BC_LIVE` op's baked 2-byte offset (in `JitCode.code`) indexes into.
    ///
    /// Persisted alongside `insns`/`descrs` so a runtime consumer re-tracing
    /// a build-time jitcode (whose `BC_LIVE` liveness offsets are baked at
    /// build time) can resolve those offsets through
    /// `metainterp_sd.liveness_info` — the target of `pyjitpl.py:2264
    /// self.liveness_info = "".join(asm.all_liveness)`.
    #[serde(default)]
    pub all_liveness: Vec<u8>,
    /// `CallInfoCollection` rows exported after `make_jitcodes`:
    /// `(oopspecindex, Assembler.descrs index, build-time func address)`.
    #[serde(default)]
    pub callinfo_rows: Vec<majit_ir::effectinfo::CallInfoRow>,
    /// The `(gccache slot key, mint arguments)` pairs behind every descr an
    /// `EffectInfo` raw set names — see `majit_ir::descr::ei_descr_mints_snapshot`.
    ///
    /// `descrs` above is upstream's `opcode_descrs` (`pyjitpl.py
    /// setup_descrs(asm.descrs)`), not its `all_descrs` (`pyjitpl.py
    /// self.cpu.setup_descrs()`, the full gccache walk at `descr.py`).
    /// A descr the analyzer minted only to fill a raw set is named by no
    /// opcode, so it is absent from `descrs` and would have no slot to resolve
    /// against once the process boundary is crossed. Upstream never needs this
    /// because there is one gccache in one process.
    #[serde(default)]
    pub ei_descr_mints: Vec<majit_ir::effectinfo::DescrMintEntry>,
    /// Policy-declined residual callees that still need a callable address.
    /// Consumed by `pyre-jit-trace/build.rs` to emit generated residual shims.
    #[serde(default)]
    pub residual_shim_targets: Vec<crate::residual_shim::ResidualShimTarget>,
    pub total_blocks: usize,
    pub total_ops: usize,
    pub total_vable_rewrites: usize,
    /// Parent-before-child rows of minted exception classes.
    ///
    /// The prepass renders these into `minted_exception_classes.rs`.
    /// The names are intern keys, not this process's addresses, so the
    /// file is not a host-addressed output. `None` is a hierarchy base
    /// (RPython `Exception`). Skipped by serde: the JSON artifact does
    /// not carry it, and a consumer reads the generated source.
    #[serde(skip)]
    pub minted_exception_classes: Vec<crate::front::llbc_hints::MintedExceptionClassEmit>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::flatten::{FlatOp, SSARepr};
    use crate::flowspace::model::ConstValue;
    use crate::jitcode::JitCode;

    #[test]
    fn serialized_program_pipeline_skips_flattened_ssa_consts() {
        let flattened = SSARepr {
            name: "consts".into(),
            insns: vec![FlatOp::RefReturn(crate::flatten::RegOrConst::Const(
                crate::flowspace::model::Constant::new(ConstValue::byte_str("hello")),
            ))],
            num_blocks: 1,
            insns_pos: None,
        };
        let program = ProgramPipelineResult {
            functions: vec![PipelineResult {
                name: "consts".into(),
                original_blocks: 1,
                annotations_count: 0,
                vable_rewrites: 0,
                transform_notes: Vec::new(),
                flattened: flattened.clone(),
            }],
            jit_drivers: vec![CompiledJitDriver {
                portal: CallPath::from_segments(["eval", "mainloop"]),
                portal_runner: None,
                main_jitcode_index: 0,
                greens: Vec::new(),
                reds: Vec::new(),
                green_args_spec: Vec::new(),
                red_args_types: Vec::new(),
                red_marker_positions: None,
                virtualizables: Vec::new(),
            }],
            jitcodes: vec![Arc::new(JitCode::new("consts"))],
            symbolic_fnaddr_paths: Vec::new(),
            symbolic_fnaddr_targets: Vec::new(),
            indirectcalltarget_indices: Vec::new(),
            jitcodes_by_path: indexmap::IndexMap::new(),
            jitcode_alias_paths: Vec::new(),
            inherited_trait_defaults: Vec::new(),
            insns: indexmap::IndexMap::new(),
            descrs: Vec::new(),
            all_liveness: Vec::new(),
            callinfo_rows: Vec::new(),
            ei_descr_mints: Vec::new(),
            residual_shim_targets: Vec::new(),
            total_blocks: 1,
            total_ops: 1,
            total_vable_rewrites: 0,
            minted_exception_classes: Vec::new(),
        };

        let json = serde_json::to_string(&program).expect("program pipeline should serialize");
        assert!(
            !json.contains("flattened"),
            "serialized artifact should not persist debug SSA payloads"
        );
        assert_eq!(
            serde_json::to_value(&program).unwrap()["jit_drivers"][0]["main_jitcode_index"],
            0,
        );
    }

    #[test]
    fn serialized_pipeline_config_requires_explicit_jit_drivers() {
        let config = PipelineConfig {
            transform: GraphTransformConfig::default(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
            jit_drivers: vec![JitDriverSpec {
                portal: CallPath::from_segments(["engine", "mainloop"]),
                portal_runner: None,
                greens: Vec::new(),
                reds: Vec::new(),
                green_kinds: Vec::new(),
                red_kinds: Vec::new(),
                autoreds: false,
                virtualizables: Vec::new(),
                red_types: Vec::new(),
                split_portal: false,
                extends: None,
            }],
            register_trait_families: Vec::new(),
        };
        let mut value = serde_json::to_value(config).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .remove("jit_drivers")
            .unwrap();

        let error = serde_json::from_value::<PipelineConfig>(value).unwrap_err();
        assert!(
            error.to_string().contains("missing field `jit_drivers`"),
            "missing driver configuration must fail during deserialization: {error}",
        );
    }
}
