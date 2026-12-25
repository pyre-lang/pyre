//! `rpython/memory/gctransform/framework.py` — which operations can collect.
//!
//! Upstream answers this by construction: `BaseFrameworkGCTransformer` has one
//! `gct_*` handler per operation that can reach the collector, and each of them
//! brackets its operation with
//!
//! ```text
//! livevars = self.push_roots(hop)
//! ...
//! self.pop_roots(hop, livevars)
//! ```
//!
//! (`framework.py:790, 853, 901, 908, 971, 1022, 1050, 1150, …` — about thirty
//! pairs).  The live set is never written by hand either:
//! `get_livevars_for_roots` (`framework.py`) takes `hop.livevars_after_op()`
//! straight off the flow graph, and for a moving GC deliberately drops the
//! current operation's own arguments — *"moving GCs don't borrow, so the caller
//! does not need to keep the arguments alive"*.
//!
//! The flowspace rewrite below uses the already-ported `CollectAnalyzer` and
//! emits the same markers. The remainder of this file is the native-Rust audit
//! for source paths compiled directly by rustc: it answers the reachability
//! question over the *resolved* ULLBC call graph. A Call terminator names its
//! callee as `Fun::Regular(FunDeclId)`, so closing over callers cannot be
//! widened by two functions sharing a leaf name.
//!
//! # What actually collects
//!
//! Settled in source on 2026-08-19, because getting this backwards is what
//! makes an audit report windows that are not defects:
//!
//! - The **host** allocation path does **not** collect.  `try_gc_alloc`
//!   (`pyre-object/src/gc_hook.rs`) reaches the backend hook
//!   `dynasm_alloc_nursery_typed` (`majit-backend-dynasm/src/runner.rs`), whose
//!   own comment states it: *"host-side allocation must not trigger collection:
//!   the caller holds a raw `*mut u8` on the Rust stack that is NOT registered
//!   as a GC root."*  It routes to `try_alloc_nursery_no_collect_typed`, which
//!   bumps the nursery or spills to old-gen, and an object born old while a
//!   major cycle is marking is born black (`oldgen_birth_flags`).  So neither a
//!   minor nor a sweep can touch what such a call leaves behind.
//! - What collects is **application-level Python**: it can reach JIT-compiled
//!   code, which allocates inline in the nursery and runs a minor when it
//!   fills.  The explicit collection entry points and the collecting nursery
//!   hook (`alloc_nursery_collecting_typed`, reserved for the elidable bigint
//!   payload helpers) are the other two.
//!
//! So the seeds below are *dispatch* entry points, never allocators.

use std::collections::{HashMap, HashSet};

use crate::flowspace::model::{GraphKey, GraphRef, Hlvalue, SpaceOperation, Variable};
use crate::translator::backendopt::collectanalyze::CollectAnalyzer;
use crate::translator::backendopt::graphanalyze::GraphAnalyzer;
use crate::translator::backendopt::support::var_needsgc;
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
use crate::translator::translator::TranslationContext;
use crate::translator::unsimplify::varoftype;

/// `framework.py::BaseFrameworkGCTransformer`'s marker-insertion half.
///
/// The collector-specific operation rewrites still live beside their runtime
/// helpers.  This carrier owns the part every moving framework GC shares:
/// `CollectAnalyzer` decides whether an operation can collect and
/// `get_livevars_for_roots` computes the GC variables that have a use after
/// that operation. `ShadowStackFrameworkGCTransformer.push_roots` then spells
/// the answer as `gc_push_roots` / `gc_pop_roots` for `shadowcolor.py`.
pub struct BaseFrameworkGCTransformer<'t> {
    collect_analyzer: CollectAnalyzer<'t>,
    seen_graphs: HashSet<GraphKey>,
    /// `BaseGCTransformer.num_pushs`: number of individual roots emitted in
    /// the naive marker form, before shadow colouring coalesces their slots.
    pub num_pushs: usize,
}

impl<'t> BaseFrameworkGCTransformer<'t> {
    pub fn new(translator: &'t TranslationContext) -> Self {
        Self {
            collect_analyzer: CollectAnalyzer::new(translator),
            seen_graphs: HashSet::new(),
            num_pushs: 0,
        }
    }

    /// `BaseFrameworkGCTransformer.get_livevars_for_roots` for a moving GC.
    ///
    /// `livevars` is the transform block's ordered list of GC variables that
    /// have become live so far.  Moving GCs do not borrow current-operation
    /// arguments, so the ordinary case keeps only variables used later.  The
    /// `weakref_create` handler is upstream's one `keep_current_args=True`
    /// caller: its referent must survive the allocation even when that is its
    /// last graph use.
    fn get_livevars_for_roots(
        livevars: &[Variable],
        var_last_needed_in: &HashMap<Variable, usize>,
        operation: &SpaceOperation,
        index: usize,
        keep_current_args: bool,
    ) -> Vec<Variable> {
        let mut roots: Vec<Variable> = livevars
            .iter()
            .filter(|var| {
                var_last_needed_in
                    .get(*var)
                    .is_some_and(|last| *last > index)
            })
            .cloned()
            .collect();
        if keep_current_args {
            for arg in &operation.args {
                let Hlvalue::Variable(var) = arg else {
                    continue;
                };
                if var_needsgc(var)
                    && var_last_needed_in
                        .get(var)
                        .is_some_and(|last| *last == index)
                    && !roots.contains(var)
                {
                    roots.push(var.clone());
                }
            }
        }
        roots
    }

    fn marker(opname: &str, roots: &[Variable]) -> SpaceOperation {
        SpaceOperation::new(
            opname,
            roots.iter().cloned().map(Hlvalue::Variable).collect(),
            Hlvalue::Variable(varoftype(LowLevelType::Void, None)),
        )
    }

    /// Operations whose `framework.py gct_*` handler calls `push_roots`
    /// independently of `CollectAnalyzer.analyze(spaceop)`.
    ///
    /// Most rows also carry `LL_OPERATIONS[opname].canmallocgc` and therefore
    /// agree with the analyzer. The explicit list is still load-bearing for
    /// `gct_gc_obtain_free_space`, the `gct_gc_get_rpy_*` family and the
    /// type-id helpers: upstream lowers those LLOps to collecting helper calls
    /// even though their original descriptors have `canmallocgc=False`.
    /// The three `gc_thread_*` brackets are conditional on thread-hook
    /// function pointers that this transformer does not expose; they remain
    /// ordinary LLOps until that root-walker surface is ported rather than
    /// silently taking the enabled-hook branch.
    fn handler_pushes_roots(opname: &str) -> bool {
        matches!(
            opname,
            "gc__collect"
                | "gc__collect_step"
                | "gc_heap_stats"
                | "do_malloc_fixedsize"
                | "do_malloc_fixedsize_clear"
                | "do_malloc_varsize"
                | "do_malloc_varsize_clear"
                | "weakref_create"
                | "gc_identityhash"
                | "gc_id"
                | "gc_obtain_free_space"
                | "gc_get_rpy_roots"
                | "gc_get_rpy_referents"
                | "gc_get_rpy_memory_usage"
                | "gc_get_rpy_type_index"
                | "gc_is_rpy_instance"
                | "gc_dump_rpy_heap"
                | "gc_typeids_z"
                | "gc_typeids_list"
        )
    }

    /// `BaseGCTransformer.transform_block` plus
    /// `BaseFrameworkGCTransformer.gct_direct_call` and the collecting LLOp
    /// handlers, restricted to the root markers they all have in common.
    fn transform_block(&mut self, block: &crate::flowspace::model::BlockRef) {
        let (inputargs, operations, exits) = {
            let block = block.borrow();
            (
                block.inputargs.clone(),
                block.operations.clone(),
                block.exits.clone(),
            )
        };

        #[expect(
            clippy::mutable_key_type,
            reason = "RPython keys var_last_needed_in by Variable identity; its hash excludes annotation/concretetype cells"
        )]
        let mut var_last_needed_in: HashMap<Variable, usize> = HashMap::new();
        for (index, operation) in operations.iter().enumerate() {
            for arg in &operation.args {
                if let Hlvalue::Variable(var) = arg
                    && var_needsgc(var)
                {
                    var_last_needed_in.insert(var.clone(), index);
                }
            }
        }
        for link in exits {
            for arg in &link.borrow().args {
                if let Some(Hlvalue::Variable(var)) = arg
                    && var_needsgc(var)
                {
                    var_last_needed_in.insert(var.clone(), operations.len() + 1);
                }
            }
        }

        // Moving-GC `compute_borrowed_vars` returns false for every variable,
        // so all GC-pointer inputargs begin in `self.livevars`.
        let mut livevars: Vec<Variable> = inputargs
            .into_iter()
            .filter_map(|value| match value {
                Hlvalue::Variable(var) if var_needsgc(&var) => Some(var),
                _ => None,
            })
            .collect();
        let mut rewritten = Vec::with_capacity(operations.len());
        for (index, operation) in operations.into_iter().enumerate() {
            let can_collect = self.collect_analyzer.analyze(&operation, None, &())
                || Self::handler_pushes_roots(&operation.opname);
            if can_collect {
                let roots = Self::get_livevars_for_roots(
                    &livevars,
                    &var_last_needed_in,
                    &operation,
                    index,
                    operation.opname == "weakref_create",
                );
                self.num_pushs += roots.len();
                rewritten.push(Self::marker("gc_push_roots", &roots));
                rewritten.push(operation.clone());
                // Emitted even for an empty live set: shadowcolor.py's
                // move_pushes_earlier relies on the matching delimiter.
                rewritten.push(Self::marker("gc_pop_roots", &roots));
            } else {
                rewritten.push(operation.clone());
            }
            if let Hlvalue::Variable(result) = &operation.result
                && var_needsgc(result)
            {
                livevars.push(result.clone());
            }
        }
        block.borrow_mut().operations = rewritten;
    }

    /// `BaseGCTransformer.transform_graph`: insert the naive root markers once
    /// per reachable block. `shadowstack.py` invokes `shadowcolor.py` only
    /// after every graph has passed through this method.
    pub fn transform_graph(&mut self, graph: &GraphRef) {
        let key = GraphKey::of(graph);
        if !self.seen_graphs.insert(key) {
            return;
        }
        let blocks = graph.borrow().iterblocks();
        for block in blocks {
            self.transform_block(&block);
        }
    }
}

/// A resolved ULLBC call graph: which function calls which.
pub struct CallGraph {
    /// `def_id -> fully qualified name`
    pub names: HashMap<u64, String>,
    /// `def_id -> the spelling [`Joined`] identifies a function by`.  The name
    /// for everything charon spelled out, the name plus the item's source line
    /// where it did not.
    pub keys: HashMap<u64, String>,
    /// `def_id -> callees`, from `Fun::Regular` Call terminators only.
    pub callees: HashMap<u64, HashSet<u64>>,
    /// `def_id -> callers`, the reverse index.
    pub callers: HashMap<u64, HashSet<u64>>,
    /// Functions with at least one Call terminator this pass could not resolve
    /// to a `FunDeclId` — a call through a function pointer, a trait object or
    /// a closure.  Reported rather than dropped: an unresolved edge is exactly
    /// where "can this reach Python" stops being decidable from the graph.
    pub indirect: HashSet<u64>,
    /// What the unresolved calls actually were.  A taint that swallows a third
    /// of the graph is only actionable if you know whether it is `dyn Error`
    /// or something that can reach Python.
    pub opaque: OpaqueCensus,
    /// `(callee FunDecl id, resolved TraitImpl binding key) → node id`.
    /// Identity entries (`value == callee`) record that this instantiation
    /// was considered and kept the generic node. Specialized nodes are
    /// fresh ids; [`Self::callee_node`] looks them up.
    pub spec_memo: HashMap<(u64, String), u64>,
}

/// The unresolved calls, bucketed by what could not be resolved.
#[derive(Default)]
pub struct OpaqueCensus {
    /// `dyn Trait` dispatch, counted per trait name.
    pub dyn_trait: HashMap<String, usize>,
    /// A call of a function-typed value whose trait could not be named — a
    /// `global_hook!` cell read, a function passed in as an argument.
    pub fn_value: usize,
    /// The unresolved calls split by which spelling charon used, so a bucket
    /// is never reasoned about as if it were all one thing.
    pub by_variant: HashMap<&'static str, usize>,
    /// Anything else the reader could not classify.
    pub unknown: usize,
}

impl CallGraph {
    /// Shared helper: the node a Regular call site names, given the caller's
    /// resolved clause bindings and the call site's `FunId::Regular` plus
    /// `generics.trait_refs`. Lookup-only on a finished graph: a miss is the
    /// generic FunDecl id, never a narrower answer than [`build`] recorded.
    pub fn callee_node(
        &self,
        llbc: &majit_charon_reader::Llbc,
        caller_bindings: &[serde_json::Value],
        callee: u64,
        generics: &serde_json::Value,
    ) -> u64 {
        super::instantiate::callee_node_for_call(self, llbc, caller_bindings, callee, generics)
    }
}

/// Whether a `CallKind::Trait` payload's trait reference is a `dyn` one.
///
/// `[trait_ref, method_index, fun_decl_id]` — charon resolves the method and
/// puts its `FunDeclId` third, so a trait call is a real edge.  The exception
/// is a `Dyn` trait reference, where the third element names the trait's own
/// method declaration and the actual body is only known at run time.
/// The discriminant of a `CallKind::Trait` payload's trait reference.
pub fn trait_ref_kind(llbc: &majit_charon_reader::Llbc, tref: &serde_json::Value) -> String {
    let body = if let Some(id) = tref.get("Deduplicated").and_then(|x| x.as_u64()) {
        match llbc.dedup_trait_body(id) {
            Some(b) => b,
            None => return "unresolved-dedup".into(),
        }
    } else if let Some(inline) = tref.pointer("/Value/1") {
        inline
    } else {
        return "no-body".into();
    };
    match body.get("kind") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Object(m)) => m.keys().next().cloned().unwrap_or_default(),
        _ => "none".into(),
    }
}

/// The dispatch entry points application-level Python is reached through.
///
/// Matched on the trailing path segments so a crate rename cannot silently
/// empty the seed set; a seed that matches nothing is reported by
/// [`CallGraph::seed_report`].
pub const PYTHON_DISPATCH_SEEDS: &[&str] = &[
    // The generic callable dispatchers.
    "call::call_callable",
    "call::call_callable_in_ctx",
    "call::call_callable_with_mode",
    "call::call_user_function",
    "call::call_user_function_plain",
    "call::call_user_function_with_args",
    "call::call_user_function_resolved_frameless",
    "call::builtin_code_call_positional",
    "call::call_builtin_code_positional",
    // The gateway's indirect call into a builtin's Rust body.
    "gateway::builtin_code_call",
    "gateway::builtin_code_fastcall_0",
    "gateway::builtin_code_fastcall_1",
    "gateway::builtin_code_fastcall_2",
    "gateway::builtin_code_fastcall_3",
    "gateway::builtin_code_fastcall_4",
    // The frame executors.  `execute_frame` and its resumed twin are inherent
    // methods, so the `impl` block sits in the path as an opaque segment and
    // the bare `pyframe::execute_frame` spelling can never match.
    "eval::eval_loop_plain",
    "eval::eval_frame_plain_with_resume",
    "eval::eval_loop",
    "pyframe::<Impl>::execute_frame",
    "pyframe::<Impl>::resume_execute_frame",
    // The JIT layer's routes back into interpretation.  An artefact extracted
    // for `pyre-jit` carries only part of `pyre-interpreter`, so most of the
    // entries above are absent from it and the closure comes out at 0% -- a
    // scan over that is vacuous rather than clean.  These are the portal and
    // blackhole entries that artefact does carry.
    "call::pypyjit_portal_runner",
    "call_jit::ll_portal_runner_shim",
    "call_jit::run_frame_through_portal",
    "call_jit::bh_portal_runner_c",
    "call_jit::bh_call_self_recursive_portal",
    "eval::portal_runner",
    "eval::portal_runner_dispatch",
    "eval::portal_runner_body_result",
    "eval::ll_portal_runner",
    "eval::portal_body_result",
    "eval::call_assembler_portal_body_result",
    "eval::continue_entered_frame",
    "eval::portal_activation_result",
    "eval::portal_traced_activation_result",
    "eval::portal_activation_bracketed",
    "eval::enter_portal",
    "eval::eval_loop_jit",
    // The space-level helpers most builtins reach Python through.
    "baseobjspace::call_function",
    "baseobjspace::call_method",
    "baseobjspace::call_obj_args",
    "descroperation::try_call_special",
];

/// Explicit collection entry points and the collecting host allocator.
///
/// These are the same external symbols `majit-translate`'s call control marks
/// `canmallocgc` (`lib.rs`, the `mark_canmallocgc` loop): the `*_collecting_*`
/// allocators run a minor collection when the nursery cannot satisfy the
/// request, and the `collect_*` entries are requested collections outright.
/// They carry no lowered body, so nothing reaches them transitively — they have
/// to be named, or every direct caller (`pyre_object_gc_alloc_collecting_trampoline`
/// in `pyre-jit/src/eval.rs`, say) is classified non-collecting and so is
/// everything above it.
///
/// ⛔ The plain host allocator is deliberately **not** here.  `try_gc_alloc`
/// routes to `alloc_nursery_typed` and on through the backend's
/// `dynasm_alloc_nursery_typed`, which falls back to old-gen rather than
/// collect precisely because its caller holds an unregistered raw pointer; so
/// no host-side `w_*_new` is a collection point, and seeding one would report
/// every allocating body in the interpreter.  A minor runs from compiled code
/// allocating inline in the nursery, from the elidable bigint payload helpers,
/// and from a requested collection — which is why an artefact carrying only
/// interpreter bodies legitimately matches none of the allocator entries and
/// takes its whole closure from [`PYTHON_DISPATCH_SEEDS`].
///
/// `malloc_varsize_clear` is seeded through [`CallGraph::collecting_seed_ids`]
/// because it allocates through the collecting rooted hook.
pub const COLLECTING_SEEDS: &[&str] = &[
    "majit_gc::alloc_nursery_collecting_typed",
    "majit_gc::alloc_fast_nursery_collecting_typed_rooted",
    "majit_gc::alloc_fast_nursery_collecting_typed_roots",
    // Reported UNMATCHED, and that is the answer rather than a gap: these are
    // `#[inline]` and reached only from the two wrappers above them
    // (`majit-gc/src/lib.rs`) and from the dynasm runner's hook, which is not
    // in the analysed artefacts.  `reaching(standalone_X)` is therefore a
    // subset of `reaching(X)`, so naming them adds no closure -- they are kept
    // so a future extraction that does carry them is seeded, and the gate pins
    // the unmatched set so the pair cannot quietly grow.
    "majit_gc::standalone_alloc_nursery_collecting_typed_rooted",
    "majit_gc::standalone_alloc_fast_nursery_collecting_typed_rooted",
    "majit_gc::standalone_alloc_fast_nursery_collecting_typed_roots",
    // The generation-carrying entry every backend trampoline dispatches to;
    // `collect_full` is its `gen = 2` shim and no extracted crate calls it.
    "majit_gc::collect_generation",
    "majit_gc::collect_step",
    "majit_gc::collect_oldgen_nonmoving",
    // `external_malloc`'s `threshold_reached` collection, for a host object
    // whose payload is charged as memory pressure instead of allocated.
    "majit_gc::maybe_collect_for_external_malloc",
    // `incminimark.py` `minor_collection_with_major_progress`.
    "majit_gc::collect_nursery_with_major_progress",
    // The host hook the interpreter reaches them through.
    "gc_hook::try_gc_alloc_collecting",
    "gc_hook::try_gc_alloc_collecting_raw",
    // A requested collection, which is the one collection point an interpreter
    // body reaches without running Python at all (`gc.collect()`).
    "gc_hook::try_gc_collect",
    "gc_hook::try_gc_collect_step",
    "gc_hook::try_gc_collect_oldgen",
    // `lloperation.py` `gc_identityhash` `canmallocgc=True` (and `gc_id` the
    // same). MiniMark's public dispatcher covers both operations.
    "majit_gc::gc_id_or_identityhash",
    // rffi.py llexternal random_effects_on_gcobjs (invoke_around_handlers): leaving the census for an external
    // block lets another thread collect and move objects (CollectAnalyzer.analyze_external_call).
    "majit_gc::gc_sync::before_external_block",
];

/// Public `majit_gc` dispatchers whose every path, including the installed
/// MiniMark implementation of the trait method they dispatch to, performs
/// no collection. Analog of `lloperation.py` `LL_OPERATIONS` rows with
/// `canmallocgc=False`. A name not listed stays in `indirect`.
const NONCOLLECTING_GC_OPS: &[&str] = &[
    "majit_gc::gc_write_barrier",
    "majit_gc::gc_write_barrier_managed",
    "majit_gc::gc_write_barrier_from_array",
    "majit_gc::gc_write_barrier_before_move",
    "majit_gc::gc_writebarrier_before_copy",
    "majit_gc::can_move",
    "majit_gc::pin",
    "majit_gc::unpin",
    "majit_gc::is_pinned",
    "majit_gc::gc_register_finalizer",
    "majit_gc::gc_ignore_finalizer",
    "majit_gc::gc_fq_next_dead",
    "majit_gc::gc_set_enabled",
    "majit_gc::gc_isenabled",
    "majit_gc::gc_shrink_array",
];

/// Closed callee families for `global_hook!` wrappers.
///
/// `GraphAnalyzer.analyze_indirect_call` walks a known `graphs` set;
/// `top_result` is only when `graphs is None`. Each wrapper here reads one
/// `FnPtrCell` whose production body is installed by
/// `install_pyre_object_hooks` (plus `register_maybe_finalizer_hook` and
/// `register_stale_array_holder_hook`), so the trampoline is a one-element
/// family rather than an unknown fn-pointer. MiniMark `id` / `identityhash`
/// join through the trampoline; collection is the `lloperation.py`
/// `gc_identityhash` / `gc_id` `canmallocgc=True` seed on
/// `gc_id_or_identityhash`.
pub const HOOK_CALL_FAMILIES: &[(&str, &[&str])] = &[
    (
        "gc_hook::try_gc_alloc",
        &["eval::pyre_object_gc_alloc_trampoline"],
    ),
    (
        "gc_hook::try_gc_alloc_with_placement",
        &["eval::pyre_object_gc_alloc_with_placement_trampoline"],
    ),
    (
        "gc_hook::try_gc_alloc_stable",
        &["eval::pyre_object_gc_alloc_stable_trampoline"],
    ),
    (
        "gc_hook::try_gc_alloc_stable_raw",
        &["eval::pyre_object_gc_alloc_stable_trampoline"],
    ),
    (
        "gc_hook::try_gc_alloc_young_nonmoving_raw",
        &["eval::pyre_object_gc_alloc_young_nonmoving_trampoline"],
    ),
    (
        "gc_hook::try_gc_alloc_young_nonmoving_no_collect_raw",
        &["eval::pyre_object_gc_alloc_young_nonmoving_no_collect_trampoline"],
    ),
    (
        "gc_hook::try_gc_alloc_nursery_raw",
        &["eval::pyre_object_gc_alloc_trampoline"],
    ),
    (
        "gc_hook::try_gc_alloc_collecting",
        &["eval::pyre_object_gc_alloc_collecting_trampoline"],
    ),
    (
        "gc_hook::try_gc_alloc_collecting_raw",
        &["eval::pyre_object_gc_alloc_collecting_trampoline"],
    ),
    (
        "gc_hook::try_gc_collect",
        &["eval::pyre_object_gc_collect_trampoline"],
    ),
    (
        "gc_hook::try_gc_collect_step",
        &["eval::pyre_object_gc_collect_step_trampoline"],
    ),
    (
        "gc_hook::try_gc_collect_oldgen",
        &["eval::pyre_object_gc_collect_oldgen_trampoline"],
    ),
    (
        "gc_hook::try_gc_minor_with_major_progress",
        &["eval::pyre_object_gc_collect_nursery_trampoline"],
    ),
    (
        "gc_hook::try_gc_set_enabled",
        &["eval::pyre_object_gc_set_enabled_trampoline"],
    ),
    (
        "gc_hook::try_gc_isenabled",
        &["eval::pyre_object_gc_isenabled_trampoline"],
    ),
    (
        "gc_hook::try_gc_register_finalizer",
        &["eval::pyre_object_gc_register_finalizer_trampoline"],
    ),
    (
        "gc_hook::try_gc_ignore_finalizer",
        &["eval::pyre_object_gc_ignore_finalizer_trampoline"],
    ),
    (
        "gc_hook::maybe_register_finalizer",
        &["executioncontext::maybe_register_user_finalizer"],
    ),
    (
        "gc_hook::try_gc_major_threshold_reached",
        &["eval::pyre_object_gc_major_threshold_reached_trampoline"],
    ),
    (
        "gc_hook::try_gc_add_root",
        &["eval::pyre_object_gc_add_root_trampoline"],
    ),
    (
        "gc_hook::try_gc_remove_root",
        &["eval::pyre_object_gc_remove_root_trampoline"],
    ),
    (
        "gc_hook::report_stale_array_holder",
        &["pyframe::report_stale_locals_array_holder"],
    ),
    (
        "gc_hook::try_gc_owns_object",
        &["eval::pyre_object_gc_owns_object_trampoline"],
    ),
    (
        "gc_hook::gc_id",
        &["eval::pyre_object_gc_identity_hash_trampoline"],
    ),
    (
        "gc_hook::gc_identityhash",
        &["eval::pyre_object_gc_identity_hash_trampoline"],
    ),
    (
        "gc_hook::id_or_identityhash",
        &["eval::pyre_object_gc_identity_hash_trampoline"],
    ),
    (
        "gc_hook::try_gc_write_barrier",
        &["eval::pyre_object_gc_write_barrier_trampoline"],
    ),
    (
        "gc_hook::try_gc_write_barrier_prebuilt",
        &[
            "eval::pyre_object_gc_owns_object_trampoline",
            "eval::pyre_object_gc_write_barrier_trampoline",
        ],
    ),
    (
        "gc_hook::try_gc_write_barrier_from_array",
        &["eval::pyre_object_gc_write_barrier_from_array_trampoline"],
    ),
    (
        "gc_hook::try_gc_write_barrier_before_move",
        &["eval::pyre_object_gc_write_barrier_before_move_trampoline"],
    ),
    (
        "gc_hook::try_gc_write_barrier_managed",
        &["eval::pyre_object_gc_write_barrier_managed_trampoline"],
    ),
    // `exceptiontransform.py` `rpyexc_occurred` / `rpyexc_fetch_exception`
    // read `exc_data` directly. pyre installs the reader: the backend cell
    // (`install_jit_call_bridge`) or, in an interpreter-only build, the
    // blackhole cell (`register_interpreter_rpyexc_fallback`).
    (
        "interp_exceptions::rpyexc_occurred",
        &["call_jit::jit_exc_peek_shim", "runtime_ops::rpyexc_peek_bh"],
    ),
    (
        "interp_exceptions::rpyexc_fetch",
        &[
            "call_jit::jit_exc_fetch_shim",
            "runtime_ops::rpyexc_fetch_bh",
        ],
    ),
];

/// Public majit_gc dispatchers that can collect and must stay in
/// `indirect`. They are not [`COLLECTING_SEEDS`]: proving
/// `alloc_young_nonmoving_typed` would mark every host `FrameBox`
/// birth as an unbracketed collecting call.
const OPAQUE_COLLECTING_GC_DISPATCH: &[&str] = &["majit_gc::alloc_young_nonmoving_typed"];

/// Bodiless `majit_ir::quasiimmut` entries whose bodies dispatch through
/// `dyn QuasiImmutLoopToken`. The callee is outside the artefacts, so a
/// Regular call is `graphanalyze.py GraphAnalyzer.analyze` with no graph:
/// `top_result`.
const UNRESOLVED_QUASIIMMUT_DISPATCH: &[&str] = &[
    "majit_ir::quasiimmut::<Impl>::invalidate",
    "majit_ir::quasiimmut::<Impl>::register_loop_token",
];

/// `register_stale_array_holder_hook` installs this abort reporter.
/// Its body calls `emit_stderr`, which can reach Python; a
/// flow-insensitive `GraphAnalyzer.analyze_indirect_call` edge would
/// then prove every `try_gc_write_barrier_from_array` caller collecting
/// and fire the alias-closed tier-1.5 invariant. The family edge is
/// kept; the reporter's callees are not.
const ABORT_REPORTER_LEAVES: &[&str] = &["pyframe::report_stale_locals_array_holder"];

fn name_matches_seed(name: &str, pat: &str) -> bool {
    name == pat || name.ends_with(&format!("::{pat}"))
}

/// [`HOOK_CALL_FAMILIES`] wrapper keys, plus nested helpers Charon
/// records under the wrapper (`_jit_look_inside_*`, `_MAJIT_OPAQUE`).
/// `try_gc_write_barrier_managed` does not match `try_gc_write_barrier`
/// because the nested form requires `::{pat}::`.
fn name_matches_hook_wrapper(name: &str, pat: &str) -> bool {
    name_matches_seed(name, pat) || name.contains(&format!("::{pat}::"))
}

/// Last `::` segment after dropping a `#…` specialization suffix.
///
/// Charon records a spec as `name#0=…`; that suffix can itself contain `::`.
/// Strip the first `#` first so last-segment matchers still see the helper
/// `CollectAnalyzer.analyze_simple_operation` would classify.
fn name_last_segment(name: &str) -> &str {
    let without_spec = name.split_once('#').map(|(base, _)| base).unwrap_or(name);
    without_spec.rsplit("::").next().unwrap_or(without_spec)
}

/// `lltype.malloc` typed helpers that still call their allocation hook;
/// only the `GcType::type_id` unresolved call is discharged, plus
/// `malloc_varsize_clear`'s `GcArrayType` accessors.
/// `CollectAnalyzer.analyze_simple_operation` does not treat type_id as
/// `canmallocgc`. Specs keep the `#…` suffix; the last segment match
/// covers both.
fn name_is_typed_malloc_helper(name: &str) -> bool {
    matches!(
        name_last_segment(name),
        "malloc_typed_managed"
            | "malloc_typed"
            | "malloc_typed_immortal"
            | "malloc_typed_stable"
            | "malloc_varsize_clear"
            | "malloc_varsize_str"
    )
}

/// `lltype.malloc(ARRAY, n, zero=True)` / `lltype.malloc(STR, n)`:
/// `malloc_varsize` flavor=gc.
/// `CollectAnalyzer.analyze_simple_operation` returns True.
/// Specs keep the `#…` suffix; last-segment match covers both.
fn name_is_varsize_malloc_helper(name: &str) -> bool {
    matches!(
        name_last_segment(name),
        "malloc_varsize_clear" | "malloc_varsize_str"
    )
}

/// Host `incminimark.malloc_fixedsize` twins. Exact last-segment match so
/// `alloc_nursery_collecting_typed` and `alloc_nursery_typed_with_placement`
/// stay out. Specs keep the `#…` suffix; last-segment match covers both.
fn name_is_fixedsize_gc_malloc(name: &str) -> bool {
    matches!(
        name_last_segment(name),
        "alloc_nursery_typed" | "alloc_oldgen_typed"
    )
}

/// Host calls that leave the collector's RUNNING census.
///
/// `gc_sync::before_external_block` drops the GIL and that census, so another
/// mutator can minor-collect while this thread waits. A `push_roots` bracket
/// that reaches one of these is justified (`instance_lock`, `w_list_lock`).
/// These are not [`COLLECTING_SEEDS`]: unioning them into that set would treat
/// every such wait as a collection, and the unbracketed ratchet would then
/// fail on callers that hold a word across the wait without their own bracket.
pub const SAFEPOINT_SEEDS: &[&str] = &["gc_sync::before_external_block"];

impl CallGraph {
    /// Every function that can transitively reach one of `seeds`.
    pub fn reaching(&self, seeds: &HashSet<u64>) -> HashSet<u64> {
        let mut out: HashSet<u64> = seeds.clone();
        let mut work: Vec<u64> = seeds.iter().copied().collect();
        while let Some(cur) = work.pop() {
            let Some(ups) = self.callers.get(&cur) else {
                continue;
            };
            for &up in ups {
                if out.insert(up) {
                    work.push(up);
                }
            }
        }
        out
    }

    /// A shortest call chain from `from` down to one of `seeds`, as names.
    ///
    /// A reachability verdict is only as good as the path behind it, and a
    /// path through an error-formatting helper is a very different claim from
    /// one through a dunder invocation.  Adjudicating a finding means reading
    /// this, not trusting the bit.
    pub fn path_to(&self, from: u64, seeds: &HashSet<u64>) -> Option<Vec<String>> {
        let mut prev: HashMap<u64, u64> = HashMap::new();
        let mut seen: HashSet<u64> = HashSet::from([from]);
        let mut queue: std::collections::VecDeque<u64> = std::collections::VecDeque::from([from]);
        while let Some(cur) = queue.pop_front() {
            if seeds.contains(&cur) {
                let mut chain = vec![cur];
                let mut walk = cur;
                while let Some(&up) = prev.get(&walk) {
                    chain.push(up);
                    walk = up;
                }
                chain.reverse();
                return Some(
                    chain
                        .into_iter()
                        .map(|id| {
                            self.names
                                .get(&id)
                                .map(|n| n.rsplit("::").take(2).collect::<Vec<_>>().join("::"))
                                .unwrap_or_else(|| format!("#{id}"))
                        })
                        .collect(),
                );
            }
            for &down in self.callees.get(&cur).into_iter().flatten() {
                if seen.insert(down) {
                    prev.insert(down, cur);
                    queue.push_back(down);
                }
            }
        }
        None
    }

    /// Resolve the configured seed patterns against the real name table.
    pub fn seeds_for(&self, patterns: &[&str]) -> (HashSet<u64>, Vec<String>) {
        let mut ids = HashSet::new();
        let mut unmatched = Vec::new();
        for pat in patterns {
            let mut any = false;
            for (&id, name) in &self.names {
                // Anchored on a path separator: an unanchored `ends_with`
                // would let `fastcall::call_callable` answer for the
                // `call::call_callable` seed, and an over-matched seed widens
                // every verdict downstream of `reaching`.
                if name_matches_seed(name, pat) {
                    ids.insert(id);
                    any = true;
                }
            }
            if !any {
                unmatched.push((*pat).to_string());
            }
        }
        (ids, unmatched)
    }

    /// A seed pattern that matches nothing is a silently empty analysis, so
    /// name them rather than let the closure come back small and look clean.
    pub fn seed_report(&self, patterns: &[&str]) -> String {
        let (ids, unmatched) = self.seeds_for(patterns);
        let mut s = format!("{} seed function(s)", ids.len());
        if !unmatched.is_empty() {
            s.push_str(&format!("; UNMATCHED patterns: {unmatched:?}"));
        }
        s
    }

    /// Collecting seeds for reachability.
    ///
    /// [`COLLECTING_SEEDS`] plus every `malloc_varsize_clear` node (template
    /// and `#…` specs) and `malloc_varsize_str`. `CollectAnalyzer.analyze_simple_operation` answers
    /// can-collect for `malloc_varsize` with `flavor == 'gc'`.
    pub fn collecting_seed_ids(&self) -> HashSet<u64> {
        let (mut ids, _) = self.seeds_for(COLLECTING_SEEDS);
        for (&id, name) in &self.names {
            if name_is_varsize_malloc_helper(name) {
                ids.insert(id);
            }
        }
        ids
    }

    /// Host `alloc_nursery_typed` / `alloc_oldgen_typed` node ids (template
    /// and `#…` specs). `CollectAnalyzer.analyze_simple_operation` answers
    /// True for `malloc` flavor gc; the host twins do not collect today.
    /// Used by the "if host malloc collected" measurement and to justify
    /// `push_roots` brackets whose function reaches a gc malloc.
    pub fn fixedsize_gc_malloc_ids(&self) -> HashSet<u64> {
        self.names
            .iter()
            .filter(|(_, name)| name_is_fixedsize_gc_malloc(name))
            .map(|(&id, _)| id)
            .collect()
    }

    /// `GraphAnalyzer.analyze_indirect_call` over a hook wrapper's closed
    /// trampoline family.
    ///
    /// A Dynamic / Ptr call inside a [`HOOK_CALL_FAMILIES`] wrapper is a
    /// known `graphs` set, not `graphs is None`. Edges are added only when
    /// every family name resolves (never drop a member silently). Called
    /// from the artefact build and again from [`Joined::build`], because a
    /// trampoline can live in a donor artefact.
    pub fn apply_hook_call_families(&mut self) {
        for &(wrapper_pat, family) in HOOK_CALL_FAMILIES {
            let wrappers: Vec<u64> = self
                .names
                .iter()
                .filter(|(id, name)| {
                    self.indirect.contains(id) && name_matches_hook_wrapper(name, wrapper_pat)
                })
                .map(|(&id, _)| id)
                .collect();
            if wrappers.is_empty() {
                continue;
            }
            let mut member_ids: Vec<u64> = Vec::new();
            let mut missing = false;
            for &member_pat in family {
                let mut any = false;
                for (&id, name) in &self.names {
                    if name_matches_seed(name, member_pat) {
                        member_ids.push(id);
                        any = true;
                    }
                }
                if !any {
                    missing = true;
                    break;
                }
            }
            if missing {
                continue;
            }
            for w in wrappers {
                let entry = self.callees.entry(w).or_default();
                for &m in &member_ids {
                    entry.insert(m);
                    self.callers.entry(m).or_default().insert(w);
                }
                self.indirect.remove(&w);
            }
        }
        self.leaf_abort_reporters();
        self.drop_noncollecting_gc_dispatch();
        self.mark_unresolved_quasiimmut_dispatch();
    }

    /// Keep the [`HOOK_CALL_FAMILIES`] edge to an abort reporter and
    /// drop the reporter's own callees. See [`ABORT_REPORTER_LEAVES`].
    fn leaf_abort_reporters(&mut self) {
        let ids: Vec<u64> = self
            .names
            .iter()
            .filter(|(_, name)| {
                ABORT_REPORTER_LEAVES
                    .iter()
                    .any(|pat| name_matches_seed(name, pat))
            })
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            if let Some(cs) = self.callees.get_mut(&id) {
                cs.clear();
            }
        }
    }

    /// Drop `indirect` on [`NONCOLLECTING_GC_OPS`] dispatchers a trampoline
    /// Regular-calls, and on typed `lltype.malloc` helpers whose
    /// unresolved call is `GcType::type_id`. `gct_gc_writebarrier`
    /// does not `push_roots`; `CollectAnalyzer.analyze_simple_operation`
    /// treats `gc_writebarrier` / `gc_fq_register` as `canmallocgc=False`.
    /// Collection is [`COLLECTING_SEEDS`]; [`OPAQUE_COLLECTING_GC_DISPATCH`]
    /// stays unresolved so a host `FrameBox` birth is not proven collecting.
    fn drop_noncollecting_gc_dispatch(&mut self) {
        let collecting = self.seeds_for(COLLECTING_SEEDS).0;
        let drop: Vec<u64> = self
            .names
            .iter()
            .filter(|(id, name)| {
                self.indirect.contains(id)
                    && (NONCOLLECTING_GC_OPS
                        .iter()
                        .any(|pat| name_matches_seed(name, pat))
                        || name_is_typed_malloc_helper(name))
                    && !collecting.contains(id)
                    && !OPAQUE_COLLECTING_GC_DISPATCH
                        .iter()
                        .any(|pat| name_matches_seed(name, pat))
            })
            .map(|(&id, _)| id)
            .collect();
        for id in drop {
            self.indirect.remove(&id);
        }
    }

    /// Mark bodiless [`UNRESOLVED_QUASIIMMUT_DISPATCH`] callees `indirect`.
    /// The dyn loop-token dispatch lives in those bodies, which the
    /// artefacts do not carry (`GraphAnalyzer.analyze` `top_result`).
    fn mark_unresolved_quasiimmut_dispatch(&mut self) {
        let ids: Vec<u64> = self
            .names
            .iter()
            .filter(|(_, name)| {
                UNRESOLVED_QUASIIMMUT_DISPATCH
                    .iter()
                    .any(|pat| name_matches_seed(name, pat))
            })
            .map(|(&id, _)| id)
            .collect();
        for id in ids {
            self.indirect.insert(id);
        }
    }
}

/// Several artefacts' call graphs, joined on fully qualified name.
///
/// A charon artefact carries only what rustc monomorphised into that crate, so
/// `pyre-jit.ullbc` holds the portal and the blackhole and almost none of the
/// interpreter they call into: its own closure comes out at 1%, and a scan over
/// it reports nothing because nothing in it reaches a seed — not because the
/// crate is clean.  Upstream never meets this: RPython analyses one translated
/// program, and `collect_analyzer` closes over the whole call graph at once.
/// So the artefacts are joined back into one graph here.
///
/// # The name does not always identify a function; the name and line do
///
/// `ItemMeta::name_path` renders an `impl` block as the opaque segment
/// `<Impl>`, so two inherent `new`s on types in the same module are both
/// spelled `pyframe::<Impl>::new`.  Joining on that spelling merges them into one node
/// and invents an edge from every caller of one to every callee of the other —
/// which is how a `getorcreatedebug` that only allocates came out reaching
/// `call_user_function_with_args`.  Widening is not automatically safe here:
/// `framework.py` over-brackets rather than under-brackets, but a fabricated
/// path is not conservatism, it is a wrong answer with a citation.
///
/// Holding every opaque spelling apart is not the answer either, and errs the
/// more dangerous way.  The join exists because one artefact declares what
/// another defines; refusing to join `pyframe::<Impl>::new` leaves the
/// declaration a childless leaf, and a caller that reaches a collection only
/// through it comes back "cannot reach" — an under-approximation, which is how
/// a required root bracket gets reported as unjustified.
///
/// So the key is [`CallGraph::keys`]: the name, plus the item's own source
/// line where the name went opaque.  Charon stamps that line from the
/// definition, so it survives into every artefact that carries the item, while
/// two items collapsing onto one spelling are written at two different lines.
/// A key **one artefact carries more than once** is still not a join key —
/// each occurrence keeps its own node — and [`Self::ambiguous_names`] reports
/// what that held back.
///
/// Measured on `pyre-interpreter` joined with `pyre-jit`: of the 1120 opaque
/// names both artefacts carry, 779 are a single item per artefact whose lines
/// agree — real joins, which keying on the bare name would have merged by luck
/// and blacklisting the spelling would have lost — 7 disagree, which is the
/// collision the key exists to catch, and 334 already repeat inside an
/// artefact.  Against the bare-name key that gives 1913 spellings merged
/// rather than 1337 and 215 held apart rather than 2417, and the scan answers
/// the same 5317/41572 reachable, 583 justified and 256 cannot-reach either
/// way.
pub struct Joined {
    /// The joined graph.  Its `opaque` census is left empty: an opaque *count*
    /// is per-artefact accounting, and summing two of them double-counts every
    /// body both artefacts carry.  `indirect` is joined, being a per-function
    /// fact.
    pub graph: CallGraph,
    /// `part index -> (that artefact's def id -> node id)`.
    canonical: Vec<HashMap<u64, u64>>,
    /// Unambiguous names carried by more than one artefact — what the join
    /// actually merged.
    pub joined_names: usize,
    /// Join keys held apart: carried more than once by some artefact, so the
    /// key names no single function there.
    pub ambiguous_names: usize,
}

impl Joined {
    pub fn build(parts: &[&CallGraph]) -> Self {
        let mut ambiguous: HashSet<&str> = HashSet::new();
        for part in parts {
            let mut seen: HashSet<&str> = HashSet::new();
            for key in part.keys.values() {
                if !seen.insert(key.as_str()) {
                    ambiguous.insert(key.as_str());
                }
            }
        }
        let mut shared: HashMap<&str, u64> = HashMap::new();
        let mut names: HashMap<u64, String> = HashMap::new();
        let mut joined_keys: HashMap<u64, String> = HashMap::new();
        let mut canonical: Vec<HashMap<u64, u64>> = Vec::with_capacity(parts.len());
        let mut next = 0u64;
        let mut joined_names = 0usize;
        for part in parts {
            // Sorted, so the numbering does not depend on hash order and two
            // runs over the same inputs print the same ids.
            let mut sorted: Vec<(&u64, &String)> = part.keys.iter().collect();
            sorted.sort_unstable_by(|a, b| a.1.cmp(b.1).then(a.0.cmp(b.0)));
            let mut mine: HashMap<u64, u64> = HashMap::new();
            for (&def_id, key) in sorted {
                let name = &part.names[&def_id];
                let id = if ambiguous.contains(key.as_str()) {
                    let id = next;
                    next += 1;
                    names.insert(id, name.clone());
                    joined_keys.insert(id, key.clone());
                    id
                } else if let Some(&id) = shared.get(key.as_str()) {
                    joined_names += 1;
                    id
                } else {
                    let id = next;
                    next += 1;
                    names.insert(id, name.clone());
                    joined_keys.insert(id, key.clone());
                    shared.insert(key.as_str(), id);
                    id
                };
                mine.insert(def_id, id);
            }
            canonical.push(mine);
        }
        let mut callees: HashMap<u64, HashSet<u64>> = HashMap::new();
        let mut indirect: HashSet<u64> = HashSet::new();
        for (part, map) in parts.iter().zip(&canonical) {
            for (caller, cs) in &part.callees {
                let Some(&from) = map.get(caller) else {
                    continue;
                };
                let entry = callees.entry(from).or_default();
                for callee in cs {
                    if let Some(&to) = map.get(callee) {
                        entry.insert(to);
                    }
                }
            }
            for id in &part.indirect {
                if let Some(&c) = map.get(id) {
                    indirect.insert(c);
                }
            }
        }
        let mut graph = CallGraph {
            names,
            keys: joined_keys,
            callees,
            callers: HashMap::new(),
            indirect,
            opaque: OpaqueCensus::default(),
            spec_memo: HashMap::new(),
        };
        // Family members are often in a donor artefact; the joined name
        // table is the first place every trampoline is visible at once.
        graph.apply_hook_call_families();
        for (&caller, cs) in &graph.callees {
            for &c in cs {
                graph.callers.entry(c).or_default().insert(caller);
            }
        }
        Self {
            graph,
            canonical,
            joined_names,
            ambiguous_names: ambiguous.len(),
        }
    }

    /// Project a set of joined nodes back onto one artefact's def ids, so the
    /// liveness scan — which walks that artefact's bodies — can be asked the
    /// whole-program question.  `part` indexes the slice `build` was given.
    pub fn project(&self, part: usize, joined: &HashSet<u64>) -> HashSet<u64> {
        self.canonical[part]
            .iter()
            .filter(|(_, cid)| joined.contains(cid))
            .map(|(&def_id, _)| def_id)
            .collect()
    }

    /// Map one artefact's def id onto the joined graph's node id.
    ///
    /// `path_to` on the joined graph wants these ids; a liveness finding
    /// reports the artefact's.  `part` indexes the slice `build` was given.
    pub fn canonical_id(&self, part: usize, def_id: u64) -> Option<u64> {
        self.canonical.get(part)?.get(&def_id).copied()
    }
}

/// Where each function-pointer call gets its callee from, counted by source.
///
/// A count of unresolved calls says how much is opaque; this says *what* is
/// opaque, which is the part that decides whether modelling it is worth
/// anything.  The walk is flow-insensitive on purpose — it answers "what kind
/// of thing lands in this local", not "which value on this path".
pub fn dynamic_call_sources(llbc: &majit_charon_reader::Llbc) -> HashMap<String, usize> {
    use majit_charon_reader::ullbc::{
        CallFunc, CallKind, FunId, Operand, Place, PlaceKind, Rvalue, StmtKind, TermKind,
    };

    fn root(p: &Place) -> Option<u64> {
        match &p.kind {
            PlaceKind::Local(i) => Some(*i),
            PlaceKind::Projection(b, _) => root(b),
            _ => None,
        }
    }
    fn op_local(o: &Operand) -> Option<u64> {
        match o {
            Operand::Copy(p) | Operand::Move(p) => root(p),
            Operand::Const(_) => None,
        }
    }

    let mut out: HashMap<String, usize> = HashMap::new();
    for fd in llbc.iter_local_fns() {
        let Some(body) = fd.unstructured() else {
            continue;
        };
        // Cleanup reached only through `on_unwind` is outside the flow
        // graph (`strip_cleanup_blocks`); a drop-glue call there is
        // not a definition this walk should chase. `forward_reachable_mask`
        // stops at `Unknown`, so a later non-cleanup block is still walked.
        let forward = crate::front::mir::forward_reachable_mask(llbc, &body);
        let mut defs: HashMap<u64, Rvalue> = HashMap::new();
        let mut from_call: HashMap<u64, String> = HashMap::new();
        let mut projected: HashMap<u64, String> = HashMap::new();
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !call_graph_walks_block(bb, forward[bb_idx]) {
                continue;
            }
            for st in &bb.statements {
                if let Ok(StmtKind::Assign(p, rv)) = st.stmt_kind_ref()
                    && let Some(l) = root(&p)
                {
                    if let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = &rv
                        && let PlaceKind::Projection(_, elem) = &src.kind
                    {
                        projected.insert(l, elem.label());
                    }
                    defs.insert(l, rv.clone());
                }
            }
            if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
                && let Some(l) = root(&call.dest)
                && let CallFunc::Regular(reg) = &call.func
                && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
            {
                let name = llbc
                    .fn_by_id(*id)
                    .map(|f| f.item_meta.name_path_str())
                    .unwrap_or_default();
                from_call.insert(l, name.rsplit("::").take(2).collect::<Vec<_>>().join("::"));
            }
        }
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !call_graph_walks_block(bb, forward[bb_idx]) {
                continue;
            }
            let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                continue;
            };
            let CallFunc::Dynamic(op, _) = &call.func else {
                continue;
            };
            let mut cur = op_local(op);
            let mut seen: HashSet<u64> = HashSet::new();
            let label = loop {
                let Some(l) = cur else {
                    break "operand is not a local".to_string();
                };
                if !seen.insert(l) {
                    break "cycle".to_string();
                }
                if let Some(callee) = from_call.get(&l) {
                    break format!("<- {callee}");
                }
                match defs.get(&l) {
                    None => {
                        break if l >= 1 && l <= body.locals.arg_count {
                            "<- this fn's own parameter".to_string()
                        } else {
                            "<- no definition".to_string()
                        };
                    }
                    Some(Rvalue::Use(o, _) | Rvalue::Cast(_, o, _)) => {
                        if let Some(nl) = op_local(o) {
                            cur = Some(nl);
                            continue;
                        }
                        break match projected.get(&l) {
                            Some(f) => format!("<- field {f}"),
                            None => "<- constant".to_string(),
                        };
                    }
                    Some(Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. }) => {
                        if let PlaceKind::Projection(_, elem) = &place.kind {
                            break format!("<- &field {}", elem.label());
                        }
                        match root(place) {
                            Some(nl) if nl != l => {
                                cur = Some(nl);
                                continue;
                            }
                            _ => break "<- borrow".to_string(),
                        }
                    }
                    Some(other) => {
                        break format!("<- rvalue {}", rvalue_label(other));
                    }
                }
            };
            *out.entry(label).or_insert(0) += 1;
        }
    }
    out
}

fn rvalue_label(r: &majit_charon_reader::ullbc::Rvalue) -> &'static str {
    use majit_charon_reader::ullbc::Rvalue as R;
    match r {
        R::Use(..) => "Use",
        R::BinaryOp(..) => "BinaryOp",
        R::UnaryOp(..) => "UnaryOp",
        R::Ref { .. } => "Ref",
        R::Aggregate(..) => "Aggregate",
        R::Discriminant(_) => "Discriminant",
        R::Cast(..) => "Cast",
        R::Len(_) => "Len",
        R::Repeat { .. } => "Repeat",
        R::ShallowInitBox(..) => "ShallowInitBox",
        R::RawPtr { .. } => "RawPtr",
        R::NullaryOp(..) => "NullaryOp",
        R::Unknown => "Unknown",
    }
}

/// Blocks `GraphAnalyzer.analyze_direct_call` walks. Unwind-only
/// cleanup is outside `strip_cleanup_blocks`; every other block is in
/// the flow graph. `forward_reachable_mask` stops at `Unknown`, so a
/// later non-cleanup Call is still walked here.
pub(crate) fn call_graph_walks_block(
    bb: &majit_charon_reader::ullbc::BasicBlock,
    forward: bool,
) -> bool {
    forward || !bb.is_cleanup
}

/// `GraphAnalyzer.analyze` returns `top_result()` when call information
/// is unavailable (`DelayedPointer`, missing `graph`, `indirect_call`
/// with `graphs is None`). An unparsed or `Unknown` terminator is that
/// case for this walk.
pub(crate) fn call_graph_flow_is_incomplete(
    llbc: &majit_charon_reader::Llbc,
    bb: &majit_charon_reader::ullbc::BasicBlock,
) -> bool {
    match bb.term_ref(llbc) {
        Ok(majit_charon_reader::ullbc::TermKind::Unknown) | Err(_) => true,
        Ok(_) => false,
    }
}

/// Build the call graph of one charon artefact.
///
/// Only `Call` terminators contribute edges, and only when charon already
/// resolved the callee to a `FunDeclId` — or, for a generic callee, to the
/// specialized node its call-site `trait_refs` select (`analyze_direct_call`
/// walking `FunctionDesc.cachedgraph`).  Everything else — `dyn` dispatch, a
/// function-pointer call, a trait call whose clause the caller cannot
/// resolve — marks the caller in [`CallGraph::indirect`] instead of inventing
/// an edge. A `CallKind::Trait` on a generic body is recovered by
/// propagating the caller's instantiation; see [`super::instantiate`].
///
/// Workspace crates are empty: `GraphAnalyzer.analyze_external_call` is not
/// applied (every bodiless callee keeps the generic/unresolved path).
pub fn build(llbc: &majit_charon_reader::Llbc) -> CallGraph {
    build_with_workspace_crates(llbc, &HashSet::new())
}

/// [`build`] with the cargo workspace crate list (`-` → `_`).
///
/// A bodiless callee whose crate is not in this set is
/// `GraphAnalyzer.analyze_external_call`. An empty set classifies no
/// callee as external.
pub fn build_with_workspace_crates(
    llbc: &majit_charon_reader::Llbc,
    workspace_crates: &HashSet<String>,
) -> CallGraph {
    super::instantiate::build_call_graph(llbc, workspace_crates)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::RefCell;
    use std::rc::Rc;

    use crate::flowspace::model::{Block, BlockRefExt, ConstValue, Constant, FunctionGraph, Link};
    use crate::translator::rtyper::lltypesystem::lltype::{Ptr, PtrTarget, Struct};

    fn gc_var(name: &str) -> Variable {
        let var = Variable::named(name);
        var.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(Struct::gc_with_hints(name, vec![], vec![])),
        }))));
        var
    }

    fn signed_var(name: &str) -> Variable {
        let var = Variable::named(name);
        var.set_concretetype(Some(LowLevelType::Signed));
        var
    }

    fn single_block_graph(
        name: &str,
        input: Variable,
        operations: Vec<SpaceOperation>,
        returned: Variable,
    ) -> GraphRef {
        let start = Block::shared(vec![Hlvalue::Variable(input)]);
        start.borrow_mut().operations = operations;
        let graph = FunctionGraph::new(name, start.clone());
        start.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(returned)],
                Some(graph.returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);
        Rc::new(RefCell::new(graph))
    }

    #[test]
    fn collecting_operation_is_bracketed_with_gc_values_live_after_it() {
        let root = gc_var("root");
        let stats = signed_var("stats");
        let returned = gc_var("returned");
        let graph = single_block_graph(
            "live_after",
            root.clone(),
            vec![
                SpaceOperation::new("gc_heap_stats", vec![], Hlvalue::Variable(stats)),
                SpaceOperation::new(
                    "same_as",
                    vec![Hlvalue::Variable(root.clone())],
                    Hlvalue::Variable(returned.clone()),
                ),
            ],
            returned,
        );
        let translator = TranslationContext::new();
        let mut transformer = BaseFrameworkGCTransformer::new(&translator);

        transformer.transform_graph(&graph);

        let operations = graph.borrow().startblock.borrow().operations.clone();
        assert_eq!(
            operations
                .iter()
                .map(|operation| operation.opname.as_str())
                .collect::<Vec<_>>(),
            ["gc_push_roots", "gc_heap_stats", "gc_pop_roots", "same_as"]
        );
        assert_eq!(operations[0].args, vec![Hlvalue::Variable(root.clone())]);
        assert_eq!(operations[2].args, vec![Hlvalue::Variable(root)]);
        assert_eq!(transformer.num_pushs, 1);
    }

    #[test]
    fn handler_bracket_is_not_lost_when_llop_canmallocgc_is_false() {
        let root = gc_var("root");
        let space = signed_var("space");
        let returned = gc_var("returned");
        let graph = single_block_graph(
            "handler_override",
            root.clone(),
            vec![
                SpaceOperation::new(
                    "gc_obtain_free_space",
                    vec![Hlvalue::Constant(Constant::with_concretetype(
                        ConstValue::Int(4096),
                        LowLevelType::Signed,
                    ))],
                    Hlvalue::Variable(space),
                ),
                SpaceOperation::new(
                    "same_as",
                    vec![Hlvalue::Variable(root.clone())],
                    Hlvalue::Variable(returned.clone()),
                ),
            ],
            returned,
        );
        let translator = TranslationContext::new();
        let mut analyzer = CollectAnalyzer::new(&translator);
        assert!(
            !analyzer.analyze(&graph.borrow().startblock.borrow().operations[0], None, &()),
            "the regression is specifically the handler/analyzer distinction"
        );
        let mut transformer = BaseFrameworkGCTransformer::new(&translator);

        transformer.transform_graph(&graph);

        let operations = graph.borrow().startblock.borrow().operations.clone();
        assert_eq!(operations[0].opname, "gc_push_roots");
        assert_eq!(operations[0].args, vec![Hlvalue::Variable(root.clone())]);
        assert_eq!(operations[2].opname, "gc_pop_roots");
        assert_eq!(operations[2].args, vec![Hlvalue::Variable(root)]);
    }

    #[test]
    fn moving_gc_drops_a_collecting_operations_last_use_argument() {
        let referent = gc_var("referent");
        let identity = signed_var("identity");
        let graph = single_block_graph(
            "moving_does_not_borrow",
            referent.clone(),
            vec![SpaceOperation::new(
                "gc_identityhash",
                vec![Hlvalue::Variable(referent)],
                Hlvalue::Variable(identity.clone()),
            )],
            identity,
        );
        let translator = TranslationContext::new();
        let mut transformer = BaseFrameworkGCTransformer::new(&translator);

        transformer.transform_graph(&graph);

        let operations = graph.borrow().startblock.borrow().operations.clone();
        assert_eq!(operations[0].opname, "gc_push_roots");
        assert!(operations[0].args.is_empty());
        assert_eq!(operations[2].opname, "gc_pop_roots");
        assert!(operations[2].args.is_empty());
    }

    #[test]
    fn weakref_create_keeps_its_last_use_argument_alive() {
        let referent = gc_var("referent");
        let weakref = gc_var("weakref");
        let graph = single_block_graph(
            "weakref_argument",
            referent.clone(),
            vec![SpaceOperation::new(
                "weakref_create",
                vec![Hlvalue::Variable(referent.clone())],
                Hlvalue::Variable(weakref.clone()),
            )],
            weakref,
        );
        let translator = TranslationContext::new();
        let mut transformer = BaseFrameworkGCTransformer::new(&translator);

        transformer.transform_graph(&graph);

        let operations = graph.borrow().startblock.borrow().operations.clone();
        assert_eq!(
            operations[0].args,
            vec![Hlvalue::Variable(referent.clone())]
        );
        assert_eq!(operations[2].args, vec![Hlvalue::Variable(referent)]);
    }

    #[test]
    fn graph_is_transformed_only_once() {
        let root = gc_var("root");
        let stats = signed_var("stats");
        let graph = single_block_graph(
            "once",
            root,
            vec![SpaceOperation::new(
                "gc_heap_stats",
                vec![],
                Hlvalue::Variable(stats.clone()),
            )],
            stats,
        );
        let translator = TranslationContext::new();
        let mut transformer = BaseFrameworkGCTransformer::new(&translator);

        transformer.transform_graph(&graph);
        transformer.transform_graph(&graph);

        assert_eq!(graph.borrow().startblock.borrow().operations.len(), 3);
    }

    /// One artefact's graph: `(def_id, name, line)` per function, plus edges.
    fn part(fns: &[(u64, &str, u64)], edges: &[(u64, u64)]) -> CallGraph {
        let mut names = HashMap::new();
        let mut keys = HashMap::new();
        let mut callees: HashMap<u64, HashSet<u64>> = HashMap::new();
        for &(id, name, line) in fns {
            names.insert(id, name.to_string());
            keys.insert(
                id,
                if name.contains('<') {
                    format!("{name}@{line}")
                } else {
                    name.to_string()
                },
            );
            callees.entry(id).or_default();
        }
        let mut callers: HashMap<u64, HashSet<u64>> = HashMap::new();
        for &(from, to) in edges {
            callees.entry(from).or_default().insert(to);
            callers.entry(to).or_default().insert(from);
        }
        CallGraph {
            names,
            keys,
            callees,
            callers,
            indirect: HashSet::new(),
            opaque: OpaqueCensus::default(),
            spec_memo: HashMap::new(),
        }
    }

    fn node_of(j: &Joined, part: usize, def_id: u64) -> u64 {
        j.canonical[part][&def_id]
    }

    /// The join exists for this: one artefact declares `pyframe::<Impl>::new`
    /// and calls it, the other defines it.  The opaque spelling must not stop
    /// the caller from reaching what the body reaches.
    #[test]
    fn an_opaque_name_at_one_line_joins_across_artefacts() {
        let declaring = part(
            &[
                (1, crate::runtime_names::symbols::PYFRAME_NEW, 40),
                (2, "pyre::caller", 9),
            ],
            &[(2, 1)],
        );
        let defining = part(
            &[
                (1, crate::runtime_names::symbols::PYFRAME_NEW, 40),
                (7, "pyre::allocates", 80),
            ],
            &[(1, 7)],
        );
        let joined = Joined::build(&[&declaring, &defining]);
        assert_eq!(node_of(&joined, 0, 1), node_of(&joined, 1, 1));
        let caller = node_of(&joined, 0, 2);
        let allocates = node_of(&joined, 1, 7);
        let reached = joined.graph.reaching(&HashSet::from([allocates]));
        assert!(
            reached.contains(&caller),
            "the caller lost the body it declares"
        );
    }

    /// Two different functions rendering to one spelling are two nodes, so no
    /// edge is invented between a caller of one and a callee of the other.
    #[test]
    fn one_opaque_spelling_at_two_lines_stays_two_functions() {
        let a = part(
            &[
                (1, crate::runtime_names::symbols::PYFRAME_NEW, 40),
                (2, "pyre::caller", 9),
            ],
            &[(2, 1)],
        );
        let b = part(
            &[
                (1, crate::runtime_names::symbols::PYFRAME_NEW, 512),
                (7, "pyre::allocates", 80),
            ],
            &[(1, 7)],
        );
        let joined = Joined::build(&[&a, &b]);
        assert_ne!(node_of(&joined, 0, 1), node_of(&joined, 1, 1));
        let caller = node_of(&joined, 0, 2);
        let allocates = node_of(&joined, 1, 7);
        let reached = joined.graph.reaching(&HashSet::from([allocates]));
        assert!(
            !reached.contains(&caller),
            "the join invented a path between two different functions"
        );
    }

    /// A key one artefact carries twice names no single function there.
    #[test]
    fn a_key_repeated_inside_one_artefact_is_not_a_join_key() {
        let a = part(
            &[
                (1, crate::runtime_names::symbols::PYFRAME_NEW, 40),
                (2, crate::runtime_names::symbols::PYFRAME_NEW, 40),
            ],
            &[],
        );
        let b = part(&[(1, crate::runtime_names::symbols::PYFRAME_NEW, 40)], &[]);
        let joined = Joined::build(&[&a, &b]);
        assert_eq!(joined.joined_names, 0);
        assert_eq!(joined.ambiguous_names, 1);
        assert_ne!(node_of(&joined, 0, 1), node_of(&joined, 0, 2));
        assert_ne!(node_of(&joined, 0, 1), node_of(&joined, 1, 1));
    }

    /// What charon spelled out joins on the name alone, at any line — a
    /// declaration and its definition are not required to agree on one.
    #[test]
    fn a_fully_spelled_name_joins_on_the_name() {
        let a = part(&[(1, "pyre::call::call_function_impl_result", 100)], &[]);
        let b = part(&[(9, "pyre::call::call_function_impl_result", 100)], &[]);
        let joined = Joined::build(&[&a, &b]);
        assert_eq!(node_of(&joined, 0, 1), node_of(&joined, 1, 9));
        assert_eq!(joined.joined_names, 1);
    }

    /// `project` answers in the asked artefact's own def ids.
    #[test]
    fn project_maps_a_joined_node_back_onto_one_artefacts_ids() {
        let a = part(&[(1, crate::runtime_names::symbols::PYFRAME_NEW, 40)], &[]);
        let b = part(&[(5, crate::runtime_names::symbols::PYFRAME_NEW, 40)], &[]);
        let joined = Joined::build(&[&a, &b]);
        let node = node_of(&joined, 0, 1);
        assert_eq!(
            joined.project(0, &HashSet::from([node])),
            HashSet::from([1])
        );
        assert_eq!(
            joined.project(1, &HashSet::from([node])),
            HashSet::from([5])
        );
        assert_eq!(joined.canonical_id(0, 1), Some(node));
        assert_eq!(joined.canonical_id(1, 5), Some(node));
        assert_eq!(joined.canonical_id(0, 99), None);
    }

    fn item_meta(path: &[&str]) -> serde_json::Value {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        serde_json::json!({
            "name": path.iter().map(|s| serde_json::json!({"Ident": [s, 0]})).collect::<Vec<_>>(),
            "span": span,
            "source_text": null,
            "is_local": true,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}
        })
    }

    /// Body whose only Call to `cleanup_only` (id 2) sits in a cleanup
    /// block reached through `on_unwind`.
    fn llbc_with_cleanup_only_call() -> majit_charon_reader::Llbc {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let gens = serde_json::json!({
            "regions": [], "types": [], "const_generics": [], "trait_refs": []
        });
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let call_bb = |fun: u64, target: u64, on_unwind: u64, is_cleanup: bool| {
            serde_json::json!({
                "statements": [],
                "kind": if is_cleanup { "Cleanup" } else { "Regular" },
                "terminator": {"span": span.clone(), "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {"kind": {"Fun": fun}, "generics": gens.clone()}},
                        "args": []}, "dest": place(0),
                    "target": target,
                    "on_unwind": on_unwind
                }}}
            })
        };
        let holder = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["fixture", "holder"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [
                    {"index": 0, "name": null, "span": span.clone(), "ty": scalar.clone()}
                ]},
                "body": [
                    call_bb(1, 1, 2, false),
                    {"statements": [], "kind": "Regular", "terminator": {
                        "span": span.clone(), "kind": "Return"
                    }},
                    call_bb(2, 3, 3, true),
                    {"statements": [], "kind": "Cleanup", "terminator": {
                        "span": span.clone(), "kind": "UnwindResume"
                    }}
                ]
            }}
        });
        let opaque = |id: u64, name: &str| {
            serde_json::json!({
                "def_id": id,
                "item_meta": item_meta(&["fixture", name]),
                "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                "body": "Opaque"
            })
        };
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [holder, opaque(1, "normal_callee"), opaque(2, "cleanup_only")],
                "global_decls": [],
                "trait_decls": [],
                "trait_impls": []
            }
        });
        majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("cleanup-call fixture parses")
    }

    /// Regular, trait-default, and harvested FnPtr-field Dynamic callees
    /// of every Call terminator in `body`. Regular Fun ids go through the
    /// same helper `build` uses, so a specialized instantiation is the
    /// node the oracle names.
    fn all_block_callees(
        llbc: &majit_charon_reader::Llbc,
        body: &majit_charon_reader::ullbc::Unstructured,
        cg: &CallGraph,
    ) -> HashSet<u64> {
        use majit_charon_reader::ullbc::{CallFunc, CallKind, FunId, TermKind};
        let mut entry = HashSet::new();
        for bb in body.body() {
            let Ok(TermKind::Call { call, .. }) = bb.term(llbc) else {
                continue;
            };
            match &call.func {
                CallFunc::Regular(reg) => match &reg.kind {
                    CallKind::Fun(FunId::Regular { id }) => {
                        entry.insert(cg.callee_node(llbc, &[], *id, &reg.generics));
                    }
                    CallKind::Trait(v) => {
                        if let Some(c) = v.get(2).and_then(|x| x.as_u64())
                            && llbc.fn_by_id(c).and_then(|f| f.unstructured()).is_some()
                        {
                            entry.insert(c);
                        }
                    }
                    _ => {}
                },
                CallFunc::Dynamic(op, _) => {
                    if let Some(members) =
                        super::super::instantiate::fnptr_field_analyze_indirect_call(llbc, body, op)
                    {
                        let empty_generics = serde_json::json!({
                            "regions": [],
                            "types": [],
                            "const_generics": [],
                            "trait_refs": [],
                        });
                        for member_id in members {
                            entry.insert(cg.callee_node(llbc, &[], member_id, &empty_generics));
                        }
                    }
                }
                _ => {}
            }
        }
        entry
    }

    /// A Call that exists only on the `on_unwind` cleanup chain is not a
    /// call-graph edge, matching `strip_cleanup_blocks` of the same body.
    #[test]
    fn cleanup_only_call_is_not_a_call_graph_edge() {
        use majit_charon_reader::ullbc::strip_cleanup_blocks;

        let llbc = llbc_with_cleanup_only_call();
        let cg = build(&llbc);
        let holder = cg.callees.get(&0).expect("holder is a local fn");
        assert!(holder.contains(&1), "forward Call to normal_callee");
        assert!(
            !holder.contains(&2),
            "cleanup-only Call must not be an edge: {holder:?}"
        );

        let fd = llbc.fn_by_id(0).expect("holder decl");
        let stripped = strip_cleanup_blocks(fd.unstructured().expect("Unstructured body"));
        assert_eq!(
            holder,
            &all_block_callees(&llbc, &stripped, &cg),
            "retained-body edges must equal strip_cleanup_blocks"
        );
    }

    /// Every Unstructured body in pyre-object yields the same call-graph
    /// edges as `strip_cleanup_blocks` of that body.
    #[test]
    fn object_ullbc_call_graph_matches_strip_cleanup_blocks() {
        use majit_charon_reader::ullbc::strip_cleanup_blocks;

        let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
        let llbc = crate::test_support::load_ullbc(path);
        let cg = build(llbc);
        for fd in llbc.iter_fun_decls() {
            let Some(body) = fd.unstructured() else {
                continue;
            };
            let stripped = strip_cleanup_blocks(body);
            let got = cg.callees.get(&fd.def_id).cloned().unwrap_or_default();
            let want = all_block_callees(llbc, &stripped, &cg);
            assert_eq!(
                got,
                want,
                "call-graph edges of {} (id {}) must equal strip_cleanup_blocks",
                fd.item_meta.name_path_str(),
                fd.def_id
            );
        }
    }

    /// Body whose first terminator is unparsed (`Unknown`) and whose next
    /// non-cleanup block is a Call. `forward_reachable_mask` stops at
    /// the Unknown, so the Call is not in the mask.
    fn llbc_with_unknown_terminator_then_call() -> majit_charon_reader::Llbc {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let gens = serde_json::json!({
            "regions": [], "types": [], "const_generics": [], "trait_refs": []
        });
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let holder = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["fixture", "holder"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [
                    {"index": 0, "name": null, "span": span.clone(), "ty": scalar.clone()}
                ]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {
                        "span": span.clone(), "kind": "InlineAsm"
                    }},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": gens.clone()}},
                            "args": []}, "dest": place(0),
                        "target": 2,
                        "on_unwind": 2
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {
                        "span": span.clone(), "kind": "Return"
                    }}
                ]
            }}
        });
        let callee = serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta(&["fixture", "downstream_callee"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": "Opaque"
        });
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [holder, callee],
                "global_decls": [],
                "trait_decls": [],
                "trait_impls": []
            }
        });
        majit_charon_reader::Llbc::from_slice_lenient(file.to_string().as_bytes())
            .expect("unknown-then-call fixture parses")
    }

    /// A parseable Call after an `Unknown` terminator stays an edge, and
    /// the caller is `indirect` (`GraphAnalyzer.analyze` `top_result`).
    #[test]
    fn unknown_terminator_keeps_downstream_call_edge() {
        let llbc = llbc_with_unknown_terminator_then_call();
        let fd = llbc.fn_by_id(0).expect("holder decl");
        let body = fd.unstructured().expect("Unstructured body");
        let forward = crate::front::mir::forward_reachable_mask(&llbc, &body);
        assert!(forward[0], "Unknown block is reached");
        assert!(
            !forward[1],
            "mask stops at Unknown; Call block is not forward"
        );

        let cg = build(&llbc);
        let holder = cg.callees.get(&0).expect("holder is a local fn");
        assert!(
            holder.contains(&1),
            "Call after Unknown must remain an edge: {holder:?}"
        );
        assert!(
            cg.indirect.contains(&0),
            "Unknown terminator is GraphAnalyzer.analyze top_result"
        );
    }

    /// Generic `mk` with a `Clause`-bound Trait call, plus a concrete
    /// `TraitImpl` caller and an unresolved-clause caller.
    fn llbc_clause_trait_instantiation() -> majit_charon_reader::Llbc {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let empty_g = serde_json::json!({
            "regions": [], "types": [], "const_generics": [], "trait_refs": []
        });
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let local = |id: u64| {
            serde_json::json!({
                "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
            })
        };
        let unstructured = |blocks: Vec<serde_json::Value>| {
            serde_json::json!({
                "Unstructured": {
                    "span": span.clone(),
                    "locals": {"arg_count": 0, "locals": [local(0)]},
                    "body": blocks
                }
            })
        };
        let call_term = |func: serde_json::Value, target: u64, on_unwind: u64| {
            serde_json::json!({
                "statements": [],
                "kind": "Regular",
                "terminator": {"span": span.clone(), "kind": {"Call": {
                    "call": {"func": func, "args": []}, "dest": place(0),
                    "target": target,
                    "on_unwind": on_unwind
                }}}
            })
        };
        let ret = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "Return"}
        });
        let unwind = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "UnwindResume"}
        });
        let impl_ref = serde_json::json!({
            "kind": {"TraitImpl": {
                "id": 0,
                "generics": {
                    "regions": [], "types": [], "const_generics": [], "trait_refs": []
                }
            }}
        });
        let clause_ref = serde_json::json!({
            "kind": {"Clause": {"Bound": [0, 0]}}
        });
        let fun =
            |id: u64, name: &str, body: serde_json::Value, generics: Option<serde_json::Value>| {
                let mut row = serde_json::json!({
                    "def_id": id,
                    "item_meta": item_meta(&["fixture", name]),
                    "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                    "body": body
                });
                if let Some(g) = generics {
                    row.as_object_mut().unwrap().insert("generics".into(), g);
                }
                row
            };
        let mk = fun(
            3,
            "mk",
            unstructured(vec![
                call_term(
                    serde_json::json!({"Regular": {
                        "kind": {"Trait": [clause_ref.clone(), 0]},
                        "generics": empty_g.clone()
                    }}),
                    2,
                    1,
                ),
                unwind.clone(),
                ret.clone(),
            ]),
            Some(serde_json::json!({
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_clauses": [{"clause_id": 0}],
                "regions_outlive": [],
                "types_outlive": [],
                "trait_type_constraints": []
            })),
        );
        let closure = fun(1, "closure_body", unstructured(vec![ret.clone()]), None);
        let use_concrete = fun(
            0,
            "use_concrete",
            unstructured(vec![
                call_term(
                    serde_json::json!({"Regular": {
                        "kind": {"Fun": 3},
                        "generics": {
                            "regions": [],
                            "types": [],
                            "const_generics": [],
                            "trait_refs": [impl_ref]
                        }
                    }}),
                    2,
                    1,
                ),
                unwind.clone(),
                ret.clone(),
            ]),
            None,
        );
        let use_open = fun(
            2,
            "use_open",
            unstructured(vec![
                call_term(
                    serde_json::json!({"Regular": {
                        "kind": {"Fun": 3},
                        "generics": {
                            "regions": [],
                            "types": [],
                            "const_generics": [],
                            "trait_refs": [clause_ref]
                        }
                    }}),
                    2,
                    1,
                ),
                unwind,
                ret,
            ]),
            None,
        );
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [use_concrete, closure, use_open, mk],
                "global_decls": [],
                "trait_decls": [{
                    "def_id": 0,
                    "item_meta": item_meta(&["fixture", "Apply"])
                }],
                "trait_impls": [{
                    "def_id": 0,
                    "methods": [{
                        "kind": {"TraitMethod": [0, 0]},
                        "skip_binder": {"id": 1}
                    }],
                    "impl_trait": {
                        "id": 0,
                        "generics": {
                            "regions": [], "types": [],
                            "const_generics": [], "trait_refs": []
                        }
                    },
                    "implied_trait_refs": []
                }]
            }
        });
        majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("clause-trait fixture parses")
    }

    /// A generic fn with a `Clause`-bound Trait call, called with a concrete
    /// closure impl, yields a non-indirect specialized node with an edge to
    /// the closure body.
    #[test]
    fn concrete_trait_impl_specializes_clause_trait_call() {
        let llbc = llbc_clause_trait_instantiation();
        let cg = build(&llbc);
        assert!(
            cg.indirect.contains(&3),
            "the generic template stays indirect: {:?}",
            cg.indirect
        );
        let concrete = llbc.fn_by_id(0).expect("use_concrete");
        let body = concrete.unstructured().expect("body");
        let (callee, generics) = {
            use majit_charon_reader::ullbc::{CallFunc, CallKind, FunId, TermKind};
            let TermKind::Call { call, .. } = body.body()[0].term(&llbc).expect("call") else {
                panic!("expected Call");
            };
            let CallFunc::Regular(reg) = &call.func else {
                panic!("expected Regular");
            };
            let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
                panic!("expected Fun Regular");
            };
            (*id, (*reg.generics).clone())
        };
        let spec = cg.callee_node(&llbc, &[], callee, &generics);
        assert_ne!(spec, 3, "concrete call must name a specialized node");
        assert!(
            !cg.indirect.contains(&spec),
            "specialized node must not be indirect"
        );
        let spec_callees = cg.callees.get(&spec).expect("spec node callees");
        assert!(
            spec_callees.contains(&1),
            "spec node must edge to the closure body, callees={spec_callees:?}"
        );
        let caller_callees = cg.callees.get(&0).expect("use_concrete callees");
        assert!(
            caller_callees.contains(&spec),
            "concrete caller must edge to the spec node, callees={caller_callees:?}"
        );
        assert!(
            !caller_callees.contains(&3),
            "concrete caller must not keep the generic edge, callees={caller_callees:?}"
        );
    }

    /// The same generic, called through an unresolved clause, keeps the
    /// generic node and that node stays indirect.
    #[test]
    fn unresolved_clause_keeps_generic_indirect() {
        let llbc = llbc_clause_trait_instantiation();
        let cg = build(&llbc);
        assert!(cg.indirect.contains(&3), "generic mk stays indirect");
        let open = llbc.fn_by_id(2).expect("use_open");
        let body = open.unstructured().expect("body");
        let (callee, generics) = {
            use majit_charon_reader::ullbc::{CallFunc, CallKind, FunId, TermKind};
            let TermKind::Call { call, .. } = body.body()[0].term(&llbc).expect("call") else {
                panic!("expected Call");
            };
            let CallFunc::Regular(reg) = &call.func else {
                panic!("expected Regular");
            };
            let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
                panic!("expected Fun Regular");
            };
            (*id, (*reg.generics).clone())
        };
        let node = cg.callee_node(&llbc, &[], callee, &generics);
        assert_eq!(node, 3, "unresolved clause must keep the generic node");
        let open_callees = cg.callees.get(&2).expect("use_open callees");
        assert!(
            open_callees.contains(&3),
            "unresolved caller must edge to the generic node, callees={open_callees:?}"
        );
    }

    /// Generic `outer` Regular-calls generic `inner`; only `inner` has the
    /// Clause Trait terminator. A monomorphic `TraitImpl` site must still
    /// specialize both.
    fn llbc_forwarding_generic_instantiation() -> majit_charon_reader::Llbc {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let empty_g = serde_json::json!({
            "regions": [], "types": [], "const_generics": [], "trait_refs": []
        });
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let local = |id: u64| {
            serde_json::json!({
                "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
            })
        };
        let unstructured = |blocks: Vec<serde_json::Value>| {
            serde_json::json!({
                "Unstructured": {
                    "span": span.clone(),
                    "locals": {"arg_count": 0, "locals": [local(0)]},
                    "body": blocks
                }
            })
        };
        let call_term = |func: serde_json::Value, target: u64, on_unwind: u64| {
            serde_json::json!({
                "statements": [],
                "kind": "Regular",
                "terminator": {"span": span.clone(), "kind": {"Call": {
                    "call": {"func": func, "args": []}, "dest": place(0),
                    "target": target,
                    "on_unwind": on_unwind
                }}}
            })
        };
        let ret = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "Return"}
        });
        let unwind = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "UnwindResume"}
        });
        let impl_ref = serde_json::json!({
            "kind": {"TraitImpl": {
                "id": 0,
                "generics": {
                    "regions": [], "types": [], "const_generics": [], "trait_refs": []
                }
            }}
        });
        let clause_ref = serde_json::json!({
            "kind": {"Clause": {"Bound": [0, 0]}}
        });
        let fun =
            |id: u64, name: &str, body: serde_json::Value, generics: Option<serde_json::Value>| {
                let mut row = serde_json::json!({
                    "def_id": id,
                    "item_meta": item_meta(&["fixture", name]),
                    "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                    "body": body
                });
                if let Some(g) = generics {
                    row.as_object_mut().unwrap().insert("generics".into(), g);
                }
                row
            };
        let clause_generics = serde_json::json!({
            "regions": [],
            "types": [],
            "const_generics": [],
            "trait_clauses": [{"clause_id": 0}],
            "regions_outlive": [],
            "types_outlive": [],
            "trait_type_constraints": []
        });
        let inner = fun(
            2,
            "inner",
            unstructured(vec![
                call_term(
                    serde_json::json!({"Regular": {
                        "kind": {"Trait": [clause_ref.clone(), 0]},
                        "generics": empty_g.clone()
                    }}),
                    2,
                    1,
                ),
                unwind.clone(),
                ret.clone(),
            ]),
            Some(clause_generics.clone()),
        );
        let outer = fun(
            3,
            "outer",
            unstructured(vec![
                call_term(
                    serde_json::json!({"Regular": {
                        "kind": {"Fun": 2},
                        "generics": {
                            "regions": [],
                            "types": [],
                            "const_generics": [],
                            "trait_refs": [clause_ref]
                        }
                    }}),
                    2,
                    1,
                ),
                unwind.clone(),
                ret.clone(),
            ]),
            Some(clause_generics),
        );
        let closure = fun(1, "closure_body", unstructured(vec![ret.clone()]), None);
        let use_concrete = fun(
            0,
            "use_concrete",
            unstructured(vec![
                call_term(
                    serde_json::json!({"Regular": {
                        "kind": {"Fun": 3},
                        "generics": {
                            "regions": [],
                            "types": [],
                            "const_generics": [],
                            "trait_refs": [impl_ref]
                        }
                    }}),
                    2,
                    1,
                ),
                unwind,
                ret,
            ]),
            None,
        );
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [use_concrete, closure, inner, outer],
                "global_decls": [],
                "trait_decls": [{
                    "def_id": 0,
                    "item_meta": item_meta(&["fixture", "Apply"])
                }],
                "trait_impls": [{
                    "def_id": 0,
                    "methods": [{
                        "kind": {"TraitMethod": [0, 0]},
                        "skip_binder": {"id": 1}
                    }],
                    "impl_trait": {
                        "id": 0,
                        "generics": {
                            "regions": [], "types": [],
                            "const_generics": [], "trait_refs": []
                        }
                    },
                    "implied_trait_refs": []
                }]
            }
        });
        majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("forwarding-generic fixture parses")
    }

    fn first_regular_fun_call(
        llbc: &majit_charon_reader::Llbc,
        fd_id: u64,
    ) -> (u64, serde_json::Value) {
        use majit_charon_reader::ullbc::{CallFunc, CallKind, FunId, TermKind};
        let fd = llbc.fn_by_id(fd_id).expect("fun decl");
        let body = fd.unstructured().expect("body");
        let TermKind::Call { call, .. } = body.body()[0].term(llbc).expect("call") else {
            panic!("expected Call");
        };
        let CallFunc::Regular(reg) = &call.func else {
            panic!("expected Regular");
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            panic!("expected Fun Regular");
        };
        (*id, (*reg.generics).clone())
    }

    /// Generic `outer<T: Tr>` whose body only Regular-calls generic
    /// `inner<T: Tr>` (which holds the Clause Trait call). A monomorphic
    /// caller with a `TraitImpl` gets a non-indirect spec of `outer` with
    /// an edge to a non-indirect spec of `inner`, which has an edge to the
    /// impl method.
    #[test]
    fn forwarding_generic_specializes_through_regular_call() {
        let llbc = llbc_forwarding_generic_instantiation();
        let cg = build(&llbc);
        assert!(
            cg.indirect.contains(&2),
            "the inner generic template stays indirect: {:?}",
            cg.indirect
        );
        let (callee, generics) = first_regular_fun_call(&llbc, 0);
        let spec_outer = cg.callee_node(&llbc, &[], callee, &generics);
        assert_ne!(spec_outer, 3, "concrete call must name a spec of outer");
        assert!(
            !cg.indirect.contains(&spec_outer),
            "spec of outer must not be indirect"
        );
        let outer_callees = cg.callees.get(&spec_outer).expect("spec outer callees");
        let spec_inner = outer_callees
            .iter()
            .copied()
            .find(|&id| id != 2 && id != 3)
            .expect("spec of outer must edge to a spec of inner");
        assert_ne!(spec_inner, 2, "inner spec must not be the generic");
        assert!(
            !cg.indirect.contains(&spec_inner),
            "spec of inner must not be indirect"
        );
        let inner_callees = cg.callees.get(&spec_inner).expect("spec inner callees");
        assert!(
            inner_callees.contains(&1),
            "spec of inner must edge to the impl method, callees={inner_callees:?}"
        );
        let caller_callees = cg.callees.get(&0).expect("use_concrete callees");
        assert!(
            caller_callees.contains(&spec_outer),
            "concrete caller must edge to spec outer, callees={caller_callees:?}"
        );
        assert!(
            !caller_callees.contains(&3),
            "concrete caller must not keep the generic outer edge, callees={caller_callees:?}"
        );
    }

    fn llbc_hook_wrapper(with_family_member: bool) -> majit_charon_reader::Llbc {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let local = |id: u64| {
            serde_json::json!({
                "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
            })
        };
        let ret = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "Return"}
        });
        let unwind = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "UnwindResume"}
        });
        let wrapper = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["gc_hook", "try_gc_write_barrier"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [local(0)]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Dynamic": [
                                {"Read": place(0)},
                                {"regions": []}
                            ]},
                            "args": []
                        },
                        "dest": place(0),
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    unwind,
                    ret
                ]
            }}
        });
        let mut fun_decls = vec![wrapper];
        if with_family_member {
            fun_decls.push(serde_json::json!({
                "def_id": 1,
                "item_meta": item_meta(&[
                    "eval",
                    "pyre_object_gc_write_barrier_trampoline"
                ]),
                "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                "body": "Opaque"
            }));
        }
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": fun_decls,
                "global_decls": [],
                "trait_decls": [],
                "trait_impls": []
            }
        });
        majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("hook-wrapper fixture parses")
    }

    /// A wrapper with a Ptr/Dynamic call and a resolved family entry is
    /// not `indirect` and has an edge to the family member.
    #[test]
    fn hook_wrapper_family_resolves_ptr_call() {
        let llbc = llbc_hook_wrapper(true);
        let cg = build(&llbc);
        assert!(
            !cg.indirect.contains(&0),
            "resolved family must drop indirect: {:?}",
            cg.indirect
        );
        let callees = cg.callees.get(&0).expect("wrapper callees");
        assert!(
            callees.contains(&1),
            "wrapper must edge to the family member, callees={callees:?}"
        );
    }

    /// A wrapper whose family name does not resolve stays `indirect`.
    #[test]
    fn hook_wrapper_unresolved_family_stays_indirect() {
        let llbc = llbc_hook_wrapper(false);
        let cg = build(&llbc);
        assert!(
            cg.indirect.contains(&0),
            "unresolved family must keep the wrapper indirect"
        );
        let callees = cg.callees.get(&0).cloned().unwrap_or_default();
        assert!(
            !callees.contains(&1),
            "missing family member must not invent an edge, callees={callees:?}"
        );
    }

    /// Trampoline Regular-calls a majit_gc dispatcher whose body is
    /// Dynamic (`gc_writebarrier` `canmallocgc=False`). The wrapper
    /// must leave `reaching(indirect)`.
    #[test]
    fn hook_wrapper_gc_dispatch_not_in_reaching_indirect() {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let empty_g = serde_json::json!({
            "regions": [], "types": [], "const_generics": [], "trait_refs": []
        });
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let local = |id: u64| {
            serde_json::json!({
                "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
            })
        };
        let ret = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "Return"}
        });
        let unwind = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "UnwindResume"}
        });
        let wrapper = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["gc_hook", "try_gc_write_barrier"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [local(0)]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Dynamic": [
                                {"Read": place(0)},
                                {"regions": []}
                            ]},
                            "args": []
                        },
                        "dest": place(0),
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    unwind.clone(),
                    ret.clone()
                ]
            }}
        });
        let trampoline = serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta(&[
                "eval",
                "pyre_object_gc_write_barrier_trampoline"
            ]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [local(0)]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {
                                "kind": {"Fun": 2},
                                "generics": empty_g
                            }},
                            "args": []
                        },
                        "dest": place(0),
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    unwind.clone(),
                    ret.clone()
                ]
            }}
        });
        let dispatch = serde_json::json!({
            "def_id": 2,
            "item_meta": item_meta(&["majit_gc", "gc_write_barrier"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [local(0)]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Dynamic": [
                                {"Read": place(0)},
                                {"regions": []}
                            ]},
                            "args": []
                        },
                        "dest": place(0),
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    unwind,
                    ret
                ]
            }}
        });
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [wrapper, trampoline, dispatch],
                "global_decls": [],
                "trait_decls": [],
                "trait_impls": []
            }
        });
        let llbc = majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("hook-dispatch fixture parses");
        let cg = build(&llbc);
        assert!(
            !cg.indirect.contains(&0),
            "wrapper must drop indirect: {:?}",
            cg.indirect
        );
        assert!(
            !cg.indirect.contains(&2),
            "majit_gc dispatcher must drop indirect: {:?}",
            cg.indirect
        );
        let opaque = cg.reaching(&cg.indirect);
        assert!(
            !opaque.contains(&0),
            "wrapper must not stay in reaching(indirect): {:?}",
            opaque
        );
    }

    /// The abort reporter's body may Regular-call a collecting seed
    /// (`emit_stderr` reaches Python). The family edge is recorded; the
    /// reporter does not forward that seed, so the wrapper stays out of
    /// `reaching(collecting_seed_ids())`.
    #[test]
    fn abort_reporter_family_does_not_prove_collection() {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let empty_g = serde_json::json!({
            "regions": [], "types": [], "const_generics": [], "trait_refs": []
        });
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let local = |id: u64| {
            serde_json::json!({
                "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
            })
        };
        let ret = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "Return"}
        });
        let unwind = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "UnwindResume"}
        });
        let wrapper = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["gc_hook", "report_stale_array_holder"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [local(0)]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Dynamic": [
                                {"Read": place(0)},
                                {"regions": []}
                            ]},
                            "args": []
                        },
                        "dest": place(0),
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    unwind.clone(),
                    ret.clone()
                ]
            }}
        });
        let reporter = serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta(&[
                "pyframe",
                "report_stale_locals_array_holder"
            ]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [local(0)]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {
                                "kind": {"Fun": 2},
                                "generics": empty_g
                            }},
                            "args": []
                        },
                        "dest": place(0),
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    unwind.clone(),
                    ret.clone()
                ]
            }}
        });
        let collect = serde_json::json!({
            "def_id": 2,
            "item_meta": item_meta(&["gc_hook", "try_gc_collect"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": "Opaque"
        });
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [wrapper, reporter, collect],
                "global_decls": [],
                "trait_decls": [],
                "trait_impls": []
            }
        });
        let llbc = majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("abort-reporter fixture parses");
        let cg = build(&llbc);
        assert!(
            !cg.indirect.contains(&0),
            "wrapper must drop indirect: {:?}",
            cg.indirect
        );
        let wrapper_callees = cg.callees.get(&0).expect("wrapper callees");
        assert!(
            wrapper_callees.contains(&1),
            "family edge to the abort reporter must remain, callees={wrapper_callees:?}"
        );
        let reporter_callees = cg.callees.get(&1).cloned().unwrap_or_default();
        assert!(
            reporter_callees.is_empty(),
            "abort reporter must be a leaf, callees={reporter_callees:?}"
        );
        let collecting = cg.collecting_seed_ids();
        let reach = cg.reaching(&collecting);
        assert!(
            !reach.contains(&0),
            "wrapper must not prove collection through the abort reporter: {reach:?}"
        );
    }

    /// A typed `lltype.malloc` helper whose body is Dynamic is still
    /// `canmallocgc=False`; it must leave `indirect`.
    #[test]
    fn typed_malloc_helper_drops_indirect() {
        let llbc = {
            let span = serde_json::json!({
                "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
            });
            let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
            let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
            let local = |id: u64| {
                serde_json::json!({
                    "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
                })
            };
            let ret = serde_json::json!({
                "statements": [], "kind": "Regular",
                "terminator": {"span": span.clone(), "kind": "Return"}
            });
            let unwind = serde_json::json!({
                "statements": [], "kind": "Regular",
                "terminator": {"span": span.clone(), "kind": "UnwindResume"}
            });
            let malloc = serde_json::json!({
                "def_id": 0,
                "item_meta": item_meta(&["lltype", "malloc_typed_managed"]),
                "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                "body": {"Unstructured": {
                    "span": span.clone(),
                    "locals": {"arg_count": 0, "locals": [local(0)]},
                    "body": [
                        {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                            "call": {
                                "func": {"Dynamic": [
                                    {"Read": place(0)},
                                    {"regions": []}
                                ]},
                                "args": []
                            },
                            "dest": place(0),
                            "target": 2,
                            "on_unwind": 1
                        }}}},
                        unwind,
                        ret
                    ]
                }}
            });
            let file = serde_json::json!({
                "charon_version": "0.1.201",
                "has_errors": false,
                "translated": {
                    "crate_name": "fixture",
                    "type_decls": [],
                    "fun_decls": [malloc],
                    "global_decls": [],
                    "trait_decls": [],
                    "trait_impls": []
                }
            });
            majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
                .expect("typed-malloc fixture parses")
        };
        let cg = build(&llbc);
        assert!(
            !cg.indirect.contains(&0),
            "typed malloc helper must drop indirect: {:?}",
            cg.indirect
        );
    }

    /// A `malloc_varsize_clear` helper whose body is a Trait call is
    /// discharged from `indirect`; `CollectAnalyzer.analyze_simple_operation`
    /// treats `malloc_varsize` as `canmallocgc`, so the template and its
    /// `#…` spec are collecting seeds.
    #[test]
    fn varsize_malloc_helper_is_a_collecting_seed() {
        let llbc = {
            let span = serde_json::json!({
                "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
            });
            let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
            let empty_g = serde_json::json!({
                "regions": [], "types": [], "const_generics": [], "trait_refs": []
            });
            let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
            let local = |id: u64| {
                serde_json::json!({
                    "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
                })
            };
            let ret = serde_json::json!({
                "statements": [], "kind": "Regular",
                "terminator": {"span": span.clone(), "kind": "Return"}
            });
            let unwind = serde_json::json!({
                "statements": [], "kind": "Regular",
                "terminator": {"span": span.clone(), "kind": "UnwindResume"}
            });
            let malloc = serde_json::json!({
                "def_id": 0,
                "item_meta": item_meta(&["lltype", "malloc_varsize_clear"]),
                "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                "body": {"Unstructured": {
                    "span": span.clone(),
                    "locals": {"arg_count": 0, "locals": [local(0)]},
                    "body": [
                        {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                            "call": {
                                "func": {"Regular": {
                                    "kind": {"Trait": [{"kind": {"Clause": {"Bound": [0, 0]}}}, 0]},
                                    "generics": empty_g
                                }},
                                "args": []
                            },
                            "dest": place(0),
                            "target": 2,
                            "on_unwind": 1
                        }}}},
                        unwind,
                        ret
                    ]
                }}
            });
            let spec = serde_json::json!({
                "def_id": 1,
                "item_meta": item_meta(&[
                    "pyre_object",
                    "lltype",
                    "malloc_varsize_clear#0=pyre_object::lltype::GcArrayType<pyre_object::object_array::ItemsBlock>"
                ]),
                "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                "body": "Opaque"
            });
            let file = serde_json::json!({
                "charon_version": "0.1.201",
                "has_errors": false,
                "translated": {
                    "crate_name": "fixture",
                    "type_decls": [],
                    "fun_decls": [malloc, spec],
                    "global_decls": [],
                    "trait_decls": [],
                    "trait_impls": []
                }
            });
            majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
                .expect("varsize-malloc fixture parses")
        };
        let cg = build(&llbc);
        assert!(
            !cg.indirect.contains(&0),
            "varsize malloc helper must drop indirect: {:?}",
            cg.indirect
        );
        let seeds = cg.collecting_seed_ids();
        assert!(
            seeds.contains(&0),
            "template must be a collecting seed: {seeds:?}"
        );
        assert_eq!(
            cg.names.get(&1).map(String::as_str),
            Some(
                "pyre_object::lltype::malloc_varsize_clear#0=pyre_object::lltype::GcArrayType<pyre_object::object_array::ItemsBlock>"
            )
        );
        assert!(
            seeds.contains(&1),
            "spec node must be a collecting seed: {seeds:?}"
        );
    }

    /// Host `alloc_nursery_typed` / `alloc_oldgen_typed` (template and `#…`
    /// spec) are the "if host malloc collected" measurement set, not
    /// [`collecting_seed_ids`]. `alloc_nursery_collecting_typed` is the
    /// reverse.
    #[test]
    fn fixedsize_gc_malloc_ids_are_not_collecting_seeds() {
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let opaque = |def_id: u64, path: &[&str]| {
            serde_json::json!({
                "def_id": def_id,
                "item_meta": item_meta(path),
                "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                "body": "Opaque"
            })
        };
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [
                    opaque(0, &["majit_gc", "alloc_nursery_typed"]),
                    opaque(1, &["majit_gc", "alloc_oldgen_typed"]),
                    opaque(2, &["majit_gc", "alloc_nursery_collecting_typed"]),
                    opaque(3, &[
                        "majit_gc",
                        "alloc_nursery_typed#0=GcType<WIntObject>"
                    ]),
                    opaque(4, &["majit_gc", "alloc_nursery_typed_with_placement"]),
                    opaque(5, &[
                        "majit_gc",
                        "alloc_nursery_typed#0=some_crate::GcType<some_crate::WIntObject>"
                    ]),
                ],
                "global_decls": [],
                "trait_decls": [],
                "trait_impls": []
            }
        });
        let llbc = majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("fixedsize-malloc fixture parses");
        let cg = build(&llbc);
        let host = cg.fixedsize_gc_malloc_ids();
        let collecting = cg.collecting_seed_ids();
        assert!(
            host.contains(&0),
            "nursery template must be a host-malloc id: {host:?}"
        );
        assert!(
            host.contains(&1),
            "oldgen template must be a host-malloc id: {host:?}"
        );
        assert!(
            host.contains(&3),
            "nursery spec must be a host-malloc id: {host:?}"
        );
        assert!(
            !host.contains(&2),
            "collecting twin must stay out of host-malloc ids: {host:?}"
        );
        assert!(
            !host.contains(&4),
            "with_placement must stay out of host-malloc ids: {host:?}"
        );
        assert!(
            !collecting.contains(&0),
            "nursery template must not be a collecting seed: {collecting:?}"
        );
        assert!(
            !collecting.contains(&1),
            "oldgen template must not be a collecting seed: {collecting:?}"
        );
        assert!(
            !collecting.contains(&3),
            "nursery spec must not be a collecting seed: {collecting:?}"
        );
        assert!(
            collecting.contains(&2),
            "collecting twin must remain a collecting seed: {collecting:?}"
        );
        assert!(
            host.contains(&5),
            "nursery spec with `::` in the suffix must be a host-malloc id: {host:?}"
        );
        assert!(
            !collecting.contains(&5),
            "nursery spec with `::` in the suffix must not be a collecting seed: {collecting:?}"
        );
    }

    /// `#…` instantiation suffixes can contain `::`; last-segment matchers
    /// strip that suffix first so they still see the helper name
    /// `CollectAnalyzer.analyze_simple_operation` would classify.
    #[test]
    fn name_last_segment_strips_spec_suffix_before_path() {
        assert!(name_is_fixedsize_gc_malloc(
            "majit_gc::alloc_nursery_typed#0=some_crate::GcType<some_crate::WIntObject>"
        ));
        assert!(name_is_fixedsize_gc_malloc(
            "majit_gc::alloc_oldgen_typed#0=some_crate::GcType<some_crate::WIntObject>"
        ));
        assert!(!name_is_fixedsize_gc_malloc(
            "majit_gc::alloc_nursery_collecting_typed#0=a::B"
        ));
        assert!(!name_is_fixedsize_gc_malloc(
            "majit_gc::alloc_nursery_typed_with_placement#0=a::B"
        ));
        assert!(name_is_typed_malloc_helper(
            "pyre_object::lltype::malloc_typed#0=a::b::C<d::E>"
        ));
        assert_eq!(name_last_segment("a::b::c"), "c");
        assert_eq!(name_last_segment("a::f#0=x::y"), "f");
    }

    /// A `core::convert` `into` template whose body is a Trait call
    /// stays in `indirect`: `From::from` is arbitrary code.
    #[test]
    fn convert_into_template_stays_indirect() {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let local = |id: u64| {
            serde_json::json!({
                "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
            })
        };
        let ret = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "Return"}
        });
        let unwind = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "UnwindResume"}
        });
        let into = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["convert", "into"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [local(0)]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Dynamic": [
                                {"Read": place(0)},
                                {"regions": []}
                            ]},
                            "args": []
                        },
                        "dest": place(0),
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    unwind,
                    ret
                ]
            }}
        });
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [into],
                "global_decls": [],
                "trait_decls": [],
                "trait_impls": []
            }
        });
        let llbc = majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("convert-into fixture parses");
        let cg = build(&llbc);
        assert!(
            cg.indirect.contains(&0),
            "convert into template must stay indirect: {:?}",
            cg.indirect
        );
    }

    fn workspace_list(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| (*s).to_string()).collect()
    }

    /// Caller Regular-calls generic `into` with a `TraitImpl`; `into` Trait-calls
    /// a Clause that resolves to an Opaque method at `method_path`.
    fn llbc_blanket_into_opaque(method_path: &[&str]) -> majit_charon_reader::Llbc {
        llbc_blanket_into_opaque_bound(method_path, true, serde_json::json!([]))
    }

    fn llbc_blanket_into_opaque_bound(
        method_path: &[&str],
        bind_impl: bool,
        method_inputs: serde_json::Value,
    ) -> majit_charon_reader::Llbc {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let empty_g = serde_json::json!({
            "regions": [], "types": [], "const_generics": [], "trait_refs": []
        });
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let local = |id: u64| {
            serde_json::json!({
                "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
            })
        };
        let unstructured = |blocks: Vec<serde_json::Value>| {
            serde_json::json!({
                "Unstructured": {
                    "span": span.clone(),
                    "locals": {"arg_count": 0, "locals": [local(0)]},
                    "body": blocks
                }
            })
        };
        let call_term = |func: serde_json::Value, target: u64, on_unwind: u64| {
            serde_json::json!({
                "statements": [],
                "kind": "Regular",
                "terminator": {"span": span.clone(), "kind": {"Call": {
                    "call": {"func": func, "args": []}, "dest": place(0),
                    "target": target,
                    "on_unwind": on_unwind
                }}}
            })
        };
        let ret = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "Return"}
        });
        let unwind = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "UnwindResume"}
        });
        let impl_ref = serde_json::json!({
            "kind": {"TraitImpl": {
                "id": 0,
                "generics": {
                    "regions": [], "types": [], "const_generics": [], "trait_refs": []
                }
            }}
        });
        let clause_ref = serde_json::json!({
            "kind": {"Clause": {"Bound": [0, 0]}}
        });
        let fun = |id: u64, path: &[&str], body: serde_json::Value| {
            serde_json::json!({
                "def_id": id,
                "item_meta": item_meta(path),
                "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                "body": body,
                "generics": {
                    "regions": [],
                    "types": [],
                    "const_generics": [],
                    "trait_clauses": [{"clause_id": 0}],
                    "regions_outlive": [],
                    "types_outlive": [],
                    "trait_type_constraints": []
                }
            })
        };
        let into = fun(
            2,
            &["core", "convert", "into"],
            unstructured(vec![
                call_term(
                    serde_json::json!({"Regular": {
                        "kind": {"Trait": [clause_ref, 0]},
                        "generics": empty_g.clone()
                    }}),
                    2,
                    1,
                ),
                unwind.clone(),
                ret.clone(),
            ]),
        );
        let method = serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta(method_path),
            "signature": {
                "is_unsafe": false,
                "inputs": method_inputs,
                "output": scalar.clone()
            },
            "body": "Opaque"
        });
        let callee_ref = if bind_impl { impl_ref } else { clause_ref };
        let use_concrete = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["fixture", "use_concrete"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": unstructured(vec![
                call_term(
                    serde_json::json!({"Regular": {
                        "kind": {"Fun": 2},
                        "generics": {
                            "regions": [],
                            "types": [],
                            "const_generics": [],
                            "trait_refs": [callee_ref]
                        }
                    }}),
                    2,
                    1,
                ),
                unwind,
                ret,
            ])
        });
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [use_concrete, method, into],
                "global_decls": [],
                "trait_decls": [{
                    "def_id": 0,
                    "item_meta": item_meta(&["core", "convert", "From"])
                }],
                "trait_impls": [{
                    "def_id": 0,
                    "methods": [{
                        "kind": {"TraitMethod": [0, 0]},
                        "skip_binder": {"id": 1}
                    }],
                    "impl_trait": {
                        "id": 0,
                        "generics": {
                            "regions": [], "types": [],
                            "const_generics": [], "trait_refs": []
                        }
                    },
                    "implied_trait_refs": []
                }]
            }
        });
        majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("blanket-into fixture parses")
    }

    fn llbc_regular_external(
        trait_ref: serde_json::Value,
        with_callback: bool,
    ) -> majit_charon_reader::Llbc {
        llbc_regular_external_call(
            serde_json::json!({
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": [trait_ref]
            }),
            with_callback,
            vec![],
            serde_json::json!([]),
        )
    }

    fn llbc_regular_external_call(
        call_generics: serde_json::Value,
        with_callback: bool,
        type_decls: Vec<serde_json::Value>,
        external_inputs: serde_json::Value,
    ) -> majit_charon_reader::Llbc {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let empty_g = serde_json::json!({
            "regions": [], "types": [], "const_generics": [], "trait_refs": []
        });
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let local = |id: u64| {
            serde_json::json!({
                "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
            })
        };
        let unstructured = |blocks: Vec<serde_json::Value>| {
            serde_json::json!({
                "Unstructured": {
                    "span": span.clone(),
                    "locals": {"arg_count": 0, "locals": [local(0)]},
                    "body": blocks
                }
            })
        };
        let call_term = |func: serde_json::Value, target: u64, on_unwind: u64| {
            serde_json::json!({
                "statements": [],
                "kind": "Regular",
                "terminator": {"span": span.clone(), "kind": {"Call": {
                    "call": {"func": func, "args": []}, "dest": place(0),
                    "target": target,
                    "on_unwind": on_unwind
                }}}
            })
        };
        let ret = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "Return"}
        });
        let unwind = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "UnwindResume"}
        });
        let caller = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["fixture", "caller"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": unstructured(vec![
                call_term(
                    serde_json::json!({"Regular": {
                        "kind": {"Fun": 1},
                        "generics": call_generics
                    }}),
                    2,
                    1,
                ),
                unwind.clone(),
                ret.clone(),
            ])
        });
        let external = serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta(&["core", "external_opaque"]),
            "signature": {
                "is_unsafe": false,
                "inputs": external_inputs,
                "output": scalar.clone()
            },
            "body": "Opaque"
        });
        let mut fun_decls = vec![caller, external];
        let mut trait_impls = Vec::new();
        let mut trait_decls = Vec::new();
        if with_callback {
            fun_decls.push(serde_json::json!({
                "def_id": 2,
                "item_meta": item_meta(&["fixture", "callback"]),
                "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                "body": unstructured(vec![
                    call_term(
                        serde_json::json!({"Regular": {
                            "kind": {"Fun": 3},
                            "generics": empty_g.clone()
                        }}),
                        2,
                        1,
                    ),
                    unwind.clone(),
                    ret.clone(),
                ])
            }));
            fun_decls.push(serde_json::json!({
                "def_id": 3,
                "item_meta": item_meta(&["gc_hook", "try_gc_collect"]),
                "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
                "body": "Opaque"
            }));
            trait_decls.push(serde_json::json!({
                "def_id": 0,
                "item_meta": item_meta(&["fixture", "Hook"])
            }));
            trait_impls.push(serde_json::json!({
                "def_id": 0,
                "methods": [{
                    "kind": {"TraitMethod": [0, 0]},
                    "skip_binder": {"id": 2}
                }],
                "impl_trait": {
                    "id": 0,
                    "generics": {
                        "regions": [], "types": [],
                        "const_generics": [], "trait_refs": []
                    }
                },
                "implied_trait_refs": []
            }));
        }
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": type_decls,
                "fun_decls": fun_decls,
                "global_decls": [],
                "trait_decls": trait_decls,
                "trait_impls": trait_impls
            }
        });
        majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("regular-external fixture parses")
    }

    /// Specialized blanket-into: caller → generic fn with Clause → Opaque
    /// method in a non-workspace crate. The caller does not reach `indirect`.
    #[test]
    fn external_callee_without_callbacks_is_a_leaf() {
        let llbc = llbc_blanket_into_opaque(&["rustpython_wtf8", "from"]);
        let crates = workspace_list(&["fixture"]);
        let cg = build_with_workspace_crates(&llbc, &crates);
        assert!(
            cg.indirect.contains(&2),
            "the generic into template stays indirect: {:?}",
            cg.indirect
        );
        let (callee, generics) = first_regular_fun_call(&llbc, 0);
        let spec = cg.callee_node(&llbc, &[], callee, &generics);
        assert_ne!(spec, 2, "concrete call must name a specialized node");
        assert!(
            !cg.indirect.contains(&spec),
            "specialized into must not be indirect"
        );
        assert!(
            !cg.indirect.contains(&1),
            "external leaf must not be unresolved"
        );
        let spec_callees = cg.callees.get(&spec).expect("spec callees");
        assert!(
            spec_callees.contains(&1),
            "spec must edge to the opaque method, callees={spec_callees:?}"
        );
        let reached = cg.reaching(&cg.indirect);
        assert!(
            !reached.contains(&0),
            "caller must not reach indirect: {reached:?}"
        );
    }

    /// External bodiless callee whose trait_ref is a workspace TraitImpl
    /// whose method reaches a collecting seed.
    #[test]
    fn external_callee_with_workspace_impl_callback_reaches_it() {
        let impl_ref = serde_json::json!({
            "kind": {"TraitImpl": {
                "id": 0,
                "generics": {
                    "regions": [], "types": [], "const_generics": [], "trait_refs": []
                }
            }}
        });
        let llbc = llbc_regular_external(impl_ref, true);
        let crates = workspace_list(&["fixture"]);
        let cg = build_with_workspace_crates(&llbc, &crates);
        let seeds = cg.collecting_seed_ids();
        assert!(
            seeds.contains(&3),
            "try_gc_collect must be a seed: {seeds:?}"
        );
        let reached = cg.reaching(&seeds);
        assert!(
            reached.contains(&0),
            "caller must reach the seed via the workspace callback: {reached:?}"
        );
        let caller_callees = cg.callees.get(&0).expect("caller callees");
        assert!(
            caller_callees.contains(&1),
            "caller must edge to the external leaf, callees={caller_callees:?}"
        );
        assert!(
            caller_callees.contains(&2),
            "caller must edge to the workspace callback, callees={caller_callees:?}"
        );
        assert!(
            !cg.indirect.contains(&0),
            "resolved external call must not mark the caller indirect"
        );
        assert!(
            !cg.indirect.contains(&1),
            "external leaf must not be unresolved"
        );
    }

    /// Trait call whose ref is still a Clause stays unresolved, as today.
    /// (A Regular `Fun` to a bodiless decl with a Clause in generics stays a
    /// leaf and does not mark the caller unresolved — that is today's edge.)
    #[test]
    fn external_callee_with_unbound_clause_stays_unresolved() {
        let llbc = llbc_blanket_into_opaque_bound(
            &["rustpython_wtf8", "from"],
            false,
            serde_json::json!([]),
        );
        let crates = workspace_list(&["fixture"]);
        let cg = build_with_workspace_crates(&llbc, &crates);
        assert!(
            cg.indirect.contains(&2),
            "generic into with an unbound Clause stays unresolved: {:?}",
            cg.indirect
        );
        let reached = cg.reaching(&cg.indirect);
        assert!(
            reached.contains(&0),
            "caller of the unbound-clause template still reaches unresolved dispatch: {reached:?}"
        );
    }

    /// Bodiless non-workspace callee whose generic arg is a FnDef of a
    /// workspace function that calls a collecting seed.
    #[test]
    fn external_callee_with_fn_item_generic_reaches_it() {
        let fn_def = serde_json::json!({
            "FnDef": {
                "regions": [],
                "outlives": [],
                "skip_binder": {
                    "kind": {"Fun": 2},
                    "generics": {
                        "regions": [], "types": [], "const_generics": [], "trait_refs": []
                    }
                }
            }
        });
        let llbc = llbc_regular_external_call(
            serde_json::json!({
                "regions": [],
                "types": [fn_def],
                "const_generics": [],
                "trait_refs": []
            }),
            true,
            vec![],
            serde_json::json!([]),
        );
        let crates = workspace_list(&["fixture"]);
        let cg = build_with_workspace_crates(&llbc, &crates);
        let seeds = cg.collecting_seed_ids();
        assert!(
            seeds.contains(&3),
            "try_gc_collect must be a seed: {seeds:?}"
        );
        let reached = cg.reaching(&seeds);
        assert!(
            reached.contains(&0),
            "caller must reach the seed via the FnDef callback: {reached:?}"
        );
        let caller_callees = cg.callees.get(&0).expect("caller callees");
        assert!(
            caller_callees.contains(&1),
            "caller must edge to the external leaf, callees={caller_callees:?}"
        );
        assert!(
            caller_callees.contains(&2),
            "caller must edge to the FnDef function item, callees={caller_callees:?}"
        );
        assert!(
            !cg.indirect.contains(&0),
            "resolved external call must not mark the caller indirect"
        );
        assert!(
            !cg.indirect.contains(&1),
            "external leaf must not be unresolved"
        );
    }

    /// Generic arg is an ADT whose generics carry a trait_ref to a
    /// workspace TraitImpl whose method calls a collecting seed.
    #[test]
    fn external_callee_with_adt_trait_ref_impl_reaches_it() {
        let impl_ref = serde_json::json!({
            "kind": {"TraitImpl": {
                "id": 0,
                "generics": {
                    "regions": [], "types": [], "const_generics": [], "trait_refs": []
                }
            }}
        });
        let adt = serde_json::json!({
            "Adt": {
                "id": 0,
                "generics": {
                    "regions": [],
                    "types": [],
                    "const_generics": [],
                    "trait_refs": [impl_ref]
                }
            }
        });
        let type_decl = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["core", "iter", "adapters", "map", "Map"]),
            "kind": "Opaque"
        });
        let llbc = llbc_regular_external_call(
            serde_json::json!({
                "regions": [],
                "types": [adt],
                "const_generics": [],
                "trait_refs": []
            }),
            true,
            vec![type_decl],
            serde_json::json!([]),
        );
        let crates = workspace_list(&["fixture"]);
        let cg = build_with_workspace_crates(&llbc, &crates);
        let seeds = cg.collecting_seed_ids();
        assert!(
            seeds.contains(&3),
            "try_gc_collect must be a seed: {seeds:?}"
        );
        let reached = cg.reaching(&seeds);
        assert!(
            reached.contains(&0),
            "caller must reach the seed via the ADT trait_ref impl: {reached:?}"
        );
        let caller_callees = cg.callees.get(&0).expect("caller callees");
        assert!(
            caller_callees.contains(&1),
            "caller must edge to the external leaf, callees={caller_callees:?}"
        );
        assert!(
            caller_callees.contains(&2),
            "caller must edge to the workspace impl method, callees={caller_callees:?}"
        );
        assert!(
            !cg.indirect.contains(&0),
            "resolved external call must not mark the caller indirect"
        );
        assert!(
            !cg.indirect.contains(&1),
            "external leaf must not be unresolved"
        );
    }

    /// Trait call that resolves to a bodiless non-workspace method whose
    /// signature input is `&mut dyn Trait`. `analyze_external_call` is
    /// `top_result`: the specialized copy is minted and stays unresolved,
    /// so the caller reaches unresolved dispatch.
    #[test]
    fn external_callee_with_dyn_param_stays_unresolved() {
        let dyn_ref = serde_json::json!({
            "Ref": [{"Erased": null}, {"DynTrait": {"id": 0}}, "Mut"]
        });
        let llbc = llbc_blanket_into_opaque_bound(
            &["rustpython_wtf8", "from"],
            true,
            serde_json::json!([dyn_ref]),
        );
        let crates = workspace_list(&["fixture"]);
        let cg = build_with_workspace_crates(&llbc, &crates);
        assert!(
            cg.indirect.contains(&2),
            "generic into with a dyn-param external method stays unresolved: {:?}",
            cg.indirect
        );
        let (callee, generics) = first_regular_fun_call(&llbc, 0);
        let spec = cg.callee_node(&llbc, &[], callee, &generics);
        assert_ne!(spec, 2, "concrete call must name a specialized node");
        assert!(
            cg.indirect.contains(&spec),
            "dyn-param external trait method leaves the specialized copy unresolved"
        );
        let reached = cg.reaching(&cg.indirect);
        assert!(
            reached.contains(&0),
            "caller of the dyn-param external still reaches unresolved dispatch: {reached:?}"
        );
    }

    /// Opaque method in a workspace crate is not external: the specialized
    /// copy is minted and stays unresolved, so the caller reaches
    /// unresolved dispatch.
    #[test]
    fn bodiless_workspace_callee_stays_unresolved() {
        let llbc = llbc_blanket_into_opaque(&["fixture", "from"]);
        let crates = workspace_list(&["fixture"]);
        let cg = build_with_workspace_crates(&llbc, &crates);
        assert!(
            cg.indirect.contains(&2),
            "generic into stays indirect: {:?}",
            cg.indirect
        );
        let (callee, generics) = first_regular_fun_call(&llbc, 0);
        let spec = cg.callee_node(&llbc, &[], callee, &generics);
        assert_ne!(spec, 2, "concrete call must name a specialized node");
        assert!(
            cg.indirect.contains(&spec),
            "workspace Opaque method leaves the specialized copy unresolved"
        );
        assert!(
            cg.reaching(&cg.indirect).contains(&0),
            "caller must still reach unresolved dispatch"
        );
    }

    /// An absent workspace list classifies no callee as external.
    #[test]
    fn absent_workspace_list_does_not_classify_external() {
        let llbc = llbc_blanket_into_opaque(&["rustpython_wtf8", "from"]);
        let cg = build(&llbc);
        let (callee, generics) = first_regular_fun_call(&llbc, 0);
        let spec = cg.callee_node(&llbc, &[], callee, &generics);
        assert_ne!(spec, 2, "concrete call must name a specialized node");
        assert!(
            cg.indirect.contains(&spec),
            "without a workspace list the Opaque method stays Unresolved"
        );
        assert!(
            cg.reaching(&cg.indirect).contains(&0),
            "caller must still reach unresolved dispatch"
        );
    }

    /// A Regular call to a bodiless `majit_ir::quasiimmut` invalidation
    /// entry is unresolved: the callee dispatches through
    /// `dyn QuasiImmutLoopToken` and its body is outside the artefacts
    /// (`GraphAnalyzer.analyze` `top_result`).
    #[test]
    fn bodiless_quasiimmut_invalidate_is_unresolved_dispatch() {
        let mut cg = part(
            &[
                (0, "host::store_field", 10),
                (1, "majit_ir::quasiimmut::<Impl>::invalidate", 117),
                (2, "majit_ir::quasiimmut::<Impl>::register_loop_token", 91),
                (3, "majit_ir::quasiimmut::<Impl>::new", 66),
            ],
            &[(0, 1), (0, 2), (0, 3)],
        );
        assert!(
            cg.indirect.is_empty(),
            "precondition: Regular callees start as leaves"
        );
        cg.apply_hook_call_families();
        assert!(
            cg.indirect.contains(&1),
            "invalidate must be unresolved: {:?}",
            cg.indirect
        );
        assert!(
            cg.indirect.contains(&2),
            "register_loop_token must be unresolved: {:?}",
            cg.indirect
        );
        assert!(
            !cg.indirect.contains(&3),
            "new does not dispatch through the loop token: {:?}",
            cg.indirect
        );
        let reached = cg.reaching(&cg.indirect);
        assert!(
            reached.contains(&0),
            "the Regular caller reaches unresolved dispatch: {reached:?}"
        );
    }

    /// `lloperation.py` `gc_identityhash` `canmallocgc=True`. The MiniMark
    /// dispatcher is a collecting seed, and the hook wrapper reaches it
    /// through its trampoline family.
    #[test]
    fn identity_hash_dispatcher_is_a_collecting_seed() {
        let span = serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
        });
        let scalar = serde_json::json!({"Value": [1, {"Scalar": "Bool"}]});
        let empty_g = serde_json::json!({
            "regions": [], "types": [], "const_generics": [], "trait_refs": []
        });
        let place = |id: u64| serde_json::json!({"kind": {"Local": id}, "ty": scalar});
        let local = |id: u64| {
            serde_json::json!({
                "index": id, "name": null, "span": span.clone(), "ty": scalar.clone()
            })
        };
        let ret = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "Return"}
        });
        let unwind = serde_json::json!({
            "statements": [], "kind": "Regular",
            "terminator": {"span": span.clone(), "kind": "UnwindResume"}
        });
        let wrapper = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&["gc_hook", "gc_identityhash"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [local(0)]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Dynamic": [
                                {"Read": place(0)},
                                {"regions": []}
                            ]},
                            "args": []
                        },
                        "dest": place(0),
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    unwind.clone(),
                    ret.clone()
                ]
            }}
        });
        let trampoline = serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta(&[
                "eval",
                "pyre_object_gc_identity_hash_trampoline"
            ]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 0, "locals": [local(0)]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span.clone(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {
                                "kind": {"Fun": 2},
                                "generics": empty_g
                            }},
                            "args": []
                        },
                        "dest": place(0),
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    unwind.clone(),
                    ret.clone()
                ]
            }}
        });
        let dispatch = serde_json::json!({
            "def_id": 2,
            "item_meta": item_meta(&["majit_gc", "gc_id_or_identityhash"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": scalar.clone()},
            "body": "Opaque"
        });
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [],
                "fun_decls": [wrapper, trampoline, dispatch],
                "global_decls": [],
                "trait_decls": [],
                "trait_impls": []
            }
        });
        let llbc = majit_charon_reader::Llbc::from_slice(file.to_string().as_bytes())
            .expect("identity-hash fixture parses");
        let cg = build(&llbc);
        let seeds = cg.collecting_seed_ids();
        assert!(
            seeds.contains(&2),
            "gc_id_or_identityhash must be a collecting seed: {seeds:?}"
        );
        assert!(
            !cg.indirect.contains(&0),
            "wrapper family must drop indirect: {:?}",
            cg.indirect
        );
        let reach = cg.reaching(&seeds);
        assert!(
            reach.contains(&0),
            "wrapper must reach the identity-hash seed: {reach:?}"
        );
        assert!(
            reach.contains(&1),
            "trampoline must reach the identity-hash seed: {reach:?}"
        );
    }
}
