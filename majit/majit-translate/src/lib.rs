//! majit-translate: RPython translation pipeline.
//!
//! Upstream counterparts:
//! - `codewriter/` ← `rpython/jit/codewriter/`
//! - `flowspace/`, `annotator/`, `rtyper/`, `translator/` — line-by-line
//!   ports of `rpython/{flowspace,annotator,rtyper,translator}/`
//! - `translator/rtyper/legacy_{annotator,resolve,pipeline}.rs` —
//!   transitional pyre-only adapters with no upstream counterpart;
//!   slated for retirement once Skip categories close
//!   (see [`crate::translator::rtyper::cutover`])
//!
//! Everything under one crate because upstream has circular imports
//! (flowspace/operation.py ↔ annotator, annotator/annrpython.py ↔
//! rtyper/normalizecalls.py) that Cargo's DAG crate boundary cannot model.

/// Ask glibc `ptmalloc2` to return free heap arenas/pages to the OS between
/// large LLBC translation phases so transient allocations do not inflate Linux RSS.
pub(crate) fn trim_host_allocator() {
    #[cfg(target_env = "gnu")]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        unsafe {
            malloc_trim(0);
        }
    }
}

#[cfg_attr(
    test,
    expect(
        clippy::mutable_key_type,
        clippy::type_complexity,
        reason = "translator tests intentionally exercise RPython identity-keyed Variable maps and literal annotation signatures; Variable hashes only its immutable ID, and wrapping the upstream shapes would hide parity"
    )
)]
pub mod annotator;
pub mod artifacts;
#[cfg_attr(
    test,
    expect(
        clippy::mutable_key_type,
        clippy::arc_with_non_send_sync,
        reason = "codewriter tests preserve RPython object identity: Variables hash only immutable IDs and JitCode Arc values are shared identity handles confined to the single-threaded translation run"
    )
)]
pub mod codewriter;
pub use majit_config as config;
// Decline census — no upstream counterpart.  Upstream gates that cannot
// lower a shape raise a named error (`jtransform.py _handle_list_call`);
// every gate here declines silently, so the refusals are counted instead.
pub mod decline;
#[cfg_attr(
    test,
    expect(
        clippy::mutable_key_type,
        reason = "flowspace Variable keys compare and hash exclusively by immutable identity ID; interior annotation state is deliberately excluded, matching RPython's object-identity dictionaries"
    )
)]
pub mod flowspace;
#[cfg_attr(
    test,
    expect(
        clippy::mutable_key_type,
        reason = "these tests use Variable as RPython identity-dictionary keys; equality and hashing depend only on the immutable Variable ID"
    )
)]
pub mod tool;
pub use codewriter::fnaddr_publication::{
    AdapterPlan, ArgConversion, PlannedArg, ResultConversion, RootPlan, arg_reject_detail,
    plan_adapter, record_result_is_drop_unowned, result_needs_gc_ctor, result_needs_pyerror_word,
    result_reject_detail,
};
pub use codewriter::{
    assembler, call, flatten, fnaddr_publication, format, insns, jitcode, jtransform, liveness,
    policy, support,
};
pub use tool::algo::regalloc;

#[cfg_attr(
    test,
    expect(
        clippy::arc_with_non_send_sync,
        reason = "Arc is the established shared identity handle for generated JitCode; code generation is single-thread confined and never transfers its non-Send construction payload across threads"
    )
)]
mod codegen;
pub mod codeobject_layout;
pub mod fat_ptr_layout;
pub mod front;
pub mod vec_layout;
// TODO(pyre): pyre-interpreter handler JitCode registry
// (Rust source → FunctionGraph bridge with no RPython counterpart;
// upstream assumes rtyper-produced `translator.graphs` is already in
// memory at codewriter entry).
pub mod generated;
pub mod hints;
pub mod inline;
pub mod layout;
mod local_crates;
pub use local_crates::register_local_crate_roots;
pub mod memory;
pub mod model;
pub mod model_constfold;
pub mod model_malloc;
pub mod model_ssa;
pub mod module_path;
mod parse;
#[cfg_attr(
    test,
    expect(
        clippy::arc_with_non_send_sync,
        reason = "the pipeline returns Arc<JitCode> as a stable shared identity handle across generated artifacts; all mutation and use remain within the single-threaded translator"
    )
)]
pub mod pipeline;
mod profilefunc_family;
/// genc `FunctionCodeGenerator` analogue for policy-declined residual callees.
pub mod residual_shim;
mod runtime_names;
#[cfg(test)]
pub(crate) mod test_support;
mod unsimplify;
pub mod virtualizable_decl;
// `translator/` is the RPython-orthodox port home — see
// `translator/mod.rs` for the contract.  Currently hosts
// `translator/rtyper/{rclass.rs, rpbc.rs}`, the `rpython/rtyper/` 1:1
// port, alongside the transitional `legacy_{annotator,resolve,pipeline}.rs`
// adapters that the cutover (`translator/rtyper/cutover.rs`) consumes
// until the real-rtyper path types every production graph end-to-end.
#[cfg_attr(
    test,
    expect(
        clippy::mutable_key_type,
        clippy::arc_with_non_send_sync,
        clippy::type_complexity,
        reason = "rtyper parity tests intentionally retain RPython identity dictionaries, shared identity nodes, and literal nested signatures; keys hash immutable IDs and the translator is single-thread confined"
    )
)]
pub mod translator;

pub use call::{CallDescriptor, StructFieldLayout, StructLayout};
pub use codewriter::type_state::ConcreteType;
pub use flatten::{FlatOp, GraphFlattener, Label, RegKind, SSARepr, flatten_graph};
pub use front::{AstGraphOptions, SemanticFunction, SemanticProgram};
pub use jtransform::{
    CallEffectKind, CallEffectOverride, DeclaredCallEffects, DeclaredExtraEffect,
    GraphTransformConfig, GraphTransformResult, StructStorageDescriptor,
    VirtualizableFieldDescriptor, transform_graph,
};
pub use layout::{HeuristicLayoutProvider, LayoutProvider};
pub use model::{
    Block, BlockId, CallTarget, FunctionGraph, GraphIdentity, IndirectFamilyKey, LoweredSignature,
    OpKind, SourceParamSlot, SpaceOperation, ValueType,
};
pub use parse::{CallPath, GraphSpecialization};
pub use pipeline::{
    CompiledJitDriver, JitDriverSpec, PipelineConfig, PipelineResult, ProgramPipelineResult,
};

use serde::{Deserialize, Serialize};

// Enables focused tracing of prepass nondeterminism.
pub(crate) fn determinism_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("MAJIT_DETERMINISM_TRACE").is_some_and(|value| value == "1")
    })
}

/// Configuration for the canonical graph/pipeline analyzer.
///
/// Consumers supply graph-rewrite metadata such as virtualizable
/// field/array mappings before the codewriter-style passes run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyzeConfig {
    pub pipeline: PipelineConfig,
}

/// Trait implementation info
#[derive(Debug, Serialize, Deserialize)]
pub struct TraitImplInfo {
    pub trait_name: String,
    pub for_type: String,
    #[serde(default)]
    pub self_ty_root: Option<String>,
    pub methods: Vec<MethodInfo>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct MethodInfo {
    pub name: String,
    /// Canonical semantic graph for this method when available.
    #[serde(skip, default)]
    pub graph: Option<model::LazyGraph>,
    /// RPython: op.result.concretetype — return type for array identity.
    #[serde(default)]
    pub return_type: Option<String>,
    /// RPython: function-level JIT hints (elidable, close_stack, etc.).
    #[serde(default)]
    pub hints: Vec<String>,
}

/// Feature-gated SemanticProgram builder.
///
/// When the `mir-frontend` feature is enabled, route the build
/// through [`front::mir::build_semantic_program_from_llbcs`] using
/// LLBC artefacts discovered via, in priority order:
///
/// 1. Paths supplied by an explicit-LLBC analyzer entry point. These are the
///    complete input set and disable every fallback below.
/// 2. `MAJIT_MIR_FRONTEND_LLBC` env-var (OS path-list: `;`-separated on
///    Windows, `:`-separated elsewhere). Explicit override for CI /
///    test fixtures targeting a specific LLBC set.
///
/// Panics when neither source resolves. Artifact selection belongs to the
/// consumer because only the consumer knows which crates form its program.
fn build_semantic_program_via_active_frontend(
    module_paths: &[&str],
    static_addrs: HostStaticAddrs<'_>,
    jitdriver_receiver_roots: &[String],
    rewritten_origportals: &[String],
    explicit_llbc_paths: Option<&[&str]>,
    funcobj_declarations: &call::FuncObjDeclarations,
    lowering_skips: &front::mir::LoweringSkips,
    prof: &mut PhaseProfiler,
) -> (
    front::SemanticProgram,
    std::collections::HashSet<majit_ir::descr::StructId>,
    Vec<String>,
    std::collections::HashSet<majit_ir::descr::StructId>,
    std::collections::HashSet<majit_ir::descr::StructId>,
    SymbolicTargetDeclIndexes,
) {
    #[cfg(feature = "mir-frontend")]
    {
        // Accept an OS path-list so a consumer can pass its LLBC set in one
        // environment variable.
        // `std::env::split_paths` uses the platform separator (`;` on
        // Windows, `:` elsewhere) so a Windows drive letter like `Z:`
        // is not mistaken for a separator.  The single-path form also
        // works.
        //
        let resolved_paths: Option<Vec<String>> = explicit_llbc_paths
            .filter(|paths| !paths.is_empty())
            .map(|paths| paths.iter().map(|path| (*path).to_string()).collect())
            .or_else(|| {
                std::env::var_os("MAJIT_MIR_FRONTEND_LLBC")
                    .map(|v| {
                        std::env::split_paths(&v)
                            .filter(|p| !p.as_os_str().is_empty())
                            .map(|p| p.to_string_lossy().into_owned())
                            .collect()
                    })
                    // A present-but-blank override (`MAJIT_MIR_FRONTEND_LLBC=`)
                    // collects to an empty vec; treat it as unset instead of
                    // feeding an empty LLBC set into the frontend.
                    .filter(|paths: &Vec<String>| !paths.is_empty())
            });
        if let Some(paths) = resolved_paths {
            // The harvest loop parses each artefact once, releases its body
            // cache and clean mmap pages, and retains the `Llbc` values for
            // `discover_raw_struct_paths` and lowering (resetting `derived`
            // and `type_flag_memo` before lowering). `GraphBodyProvider` then
            // keeps each crate and the state its decls were lowered with.
            let use_target_declarations = layout::is_cross_target(
                &std::env::var("TARGET").unwrap_or_default(),
                &std::env::var("HOST").unwrap_or_default(),
            );
            let mut discovered = Vec::new();
            let mut foldable_cross = Vec::new();
            let mut foldable_impl_by_ord = Vec::new();
            let mut duplicate_leaf_facts = front::mir::DuplicateLeafFacts::default();
            let mut crate_names = Vec::new();
            let mut hints: std::collections::HashMap<String, Vec<String>> =
                std::collections::HashMap::new();
            let mut immutable_fields = std::collections::HashMap::new();
            let mut freeze_classes = std::collections::HashMap::new();
            let mut unsafe_fn_stubs = Vec::new();
            let mut residual_fn_catalog = Vec::new();
            let mut fun_decl_identity_aliases = Vec::new();
            let mut foreign_opaque_method_externals = Vec::new();
            let mut eval_hook_graphs = Vec::new();
            let mut eval_override_graphs = Vec::new();
            let mut profilefunc_graphs = Vec::new();
            let mut profilefunc_spellings = Vec::new();
            let mut fnptr_family_inputs = front::mir::FnPtrFamilyInputs::default();
            let mut inherited_trait_defaults = Vec::new();
            let mut declared_gc = front::mir::DeclaredGcFacts::default();
            let mut repr_transparent = std::collections::HashSet::new();
            let mut raw_alloc_flavor_structs = std::collections::HashSet::new();
            let mut fn_ptr_aliases = front::mir::FnPtrAliasDecls::default();
            let mut elidable_result_tuples = std::collections::HashSet::new();
            // `_exception_class_<Enum>` is a program-wide class property.
            // Each artefact appends its own harvest once, in dependency
            // order. A repeated `enum_path` panics. `exception_class_hint_ends[i]`
            // is the end of the prefix artefact `i` may see: earlier crates,
            // then its own markers. Later crates stay out of that prefix.
            let mut exception_class_hints: Vec<front::llbc_hints::ExceptionClassHint> = Vec::new();
            let mut exception_class_hint_ends: Vec<usize> = Vec::new();
            let mut copaque_identities: Vec<String> = Vec::new();
            // `_immutable_fields_` is a class attribute, and the marker const
            // stays in the declaring crate. Keyed as `program.immutable_fields`.
            let mut program_immutable_fields = std::collections::HashMap::new();
            // Root-stack effects, harvested in link order: each artefact is
            // analysed with the effects of the crates it depends on already
            // published, so a call into one of them reads that body's answer.
            let mut root_stack_crates: Vec<String> = Vec::new();
            let mut root_stack_touching: Vec<String> = Vec::new();
            // Identities (`scope_owner_identity`) are in dependency
            // order, so a crate's callees from earlier artefacts are
            // already classified when it is. `GraphAnalyzer` keys by
            // graph, never by `ItemMeta::name_path`.
            let mut stack_sensitive: Vec<String> = Vec::new();
            let mut stack_depth_neutral: Vec<String> = Vec::new();
            let mut stack_leaves_above: Vec<String> = Vec::new();
            let mut stack_param_slots: Vec<(String, Vec<u8>)> = Vec::new();
            let mut stack_returns_index: Vec<String> = Vec::new();
            let mut stack_observes: Vec<String> = Vec::new();
            let mut scope_owning_identities: Vec<String> = Vec::new();
            let mut rooted_value_producers: Vec<String> = Vec::new();
            let mut published_structs: Vec<front::mir::PublishedStructBody> = Vec::new();
            let mut loaded_llbcs: Vec<majit_charon_reader::Llbc> = Vec::with_capacity(paths.len());
            let mut host_only_functions = HostOnlyFunctions::default();
            let mut published_impls: Vec<front::mir::PublishedTraitImpl> = Vec::new();
            let mut harvest_crate = |p: &str, llbc: majit_charon_reader::Llbc| {
                llbc.register_rewritten_origportal_fns(rewritten_origportals.iter().cloned());
                // Seed before any query. `DuplicateLeafFacts::discover`
                // below reads `llbc_exception_class_hints`.
                let own_exception_class_hints =
                    front::llbc_hints::harvest_exception_class_hints_from_llbcs(
                        std::slice::from_ref(&llbc),
                    );
                front::llbc_hints::extend_program_exception_class_hints(
                    &mut exception_class_hints,
                    own_exception_class_hints,
                );
                front::mir::seed_program_exception_class_hints(
                    &llbc,
                    exception_class_hints.clone(),
                );
                copaque_identities.extend(
                    front::llbc_hints::harvest_copaque_identities_from_llbcs(std::slice::from_ref(
                        &llbc,
                    )),
                );
                copaque_identities.sort();
                copaque_identities.dedup();
                front::mir::seed_program_copaque_identities(&llbc, copaque_identities.clone());
                exception_class_hint_ends.push(exception_class_hints.len());
                for (name, fields) in front::llbc_hints::harvest_immutable_fields_from_llbcs(
                    std::slice::from_ref(&llbc),
                ) {
                    program_immutable_fields
                        .entry(name.clone())
                        .or_insert_with(|| fields.clone());
                    immutable_fields.entry(name).or_insert(fields);
                }
                llbc.register_stack_sensitive_fns(stack_sensitive.iter().cloned());
                llbc.register_stack_depth_neutral_fns(stack_depth_neutral.iter().cloned());
                llbc.register_stack_leaves_above_fns(stack_leaves_above.iter().cloned());
                llbc.register_stack_param_slots_fns(stack_param_slots.iter().cloned());
                llbc.register_stack_returns_index_fns(stack_returns_index.iter().cloned());
                llbc.register_stack_observes_fns(stack_observes.iter().cloned());
                let (sens, leaves, params, ret_idx, observes, neutrals) =
                    front::mir::discover_stack_fn_effects(&llbc);
                stack_observes.extend(observes);
                stack_sensitive.extend(sens);
                stack_leaves_above.extend(leaves);
                stack_param_slots.extend(params);
                stack_returns_index.extend(ret_idx);
                stack_depth_neutral.extend(neutrals);
                llbc.register_stack_sensitive_fns(stack_sensitive.iter().cloned());
                llbc.register_stack_leaves_above_fns(stack_leaves_above.iter().cloned());
                llbc.register_stack_param_slots_fns(stack_param_slots.iter().cloned());
                llbc.register_stack_returns_index_fns(stack_returns_index.iter().cloned());
                llbc.register_stack_observes_fns(stack_observes.iter().cloned());
                llbc.register_stack_depth_neutral_fns(stack_depth_neutral.iter().cloned());
                crate_names.push(llbc.crate_name().to_string());
                llbc.set_root_stack_effects(root_stack_crates.clone(), root_stack_touching.clone());
                // Earlier crates' answers are on the foreign decls before
                // this crate's bodies are walked, so a call into one of
                // them reads the defining crate's constructor.
                front::mir::mark_foreign_scope_owners(&llbc, &scope_owning_identities);
                let root_state = front::mir::RootStackState::new(&llbc);
                root_stack_touching.extend(front::mir::harvest_root_stack_touching_paths_with(
                    &llbc,
                    &root_state,
                ));
                for identity in front::mir::harvest_scope_owning_identities_with(&llbc, &root_state)
                {
                    if let Err(index) = scope_owning_identities.binary_search(&identity) {
                        scope_owning_identities.insert(index, identity);
                    }
                }
                published_structs.extend(front::mir::harvest_published_structs(&llbc));
                published_impls.extend(front::mir::harvest_published_trait_impls(&llbc));
                root_stack_crates.push(llbc.crate_name().to_string());
                discovered.extend(front::mir::discover_transparent_scalar_kinds(&llbc));
                // `_alloc_flavor_` is program-wide (`rclass.py` `getgcflavor`).
                // Discovery registers marked exception classes, so this
                // artefact's markers join the set first. A later type-decl
                // layout copy then sees the defining artefact's harvest.
                raw_alloc_flavor_structs.extend(
                    front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(
                        &llbc,
                    )),
                );
                fn_ptr_aliases.absorb(&llbc);
                duplicate_leaf_facts.absorb(front::mir::DuplicateLeafFacts::discover(
                    &llbc,
                    &raw_alloc_flavor_structs,
                ));
                declared_gc.absorb(front::mir::harvest_declared_gc_facts(&llbc));
                repr_transparent.extend(front::mir::harvest_repr_transparent_struct_ids(&llbc));
                // An initializer may read a constant of an earlier artefact.
                front::mir::attach_foldable_const_lits(
                    &llbc,
                    &front::mir::register_foldable_const_lits(foldable_cross.clone()),
                );
                let mut impl_folds = Vec::new();
                for (path, op) in front::mir::discover_foldable_const_lits(&llbc) {
                    if path.contains('<') {
                        impl_folds.push((path, op));
                    } else {
                        foldable_cross.push((path, op));
                    }
                }
                foldable_impl_by_ord.push(impl_folds);
                let own_hints =
                    front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(&llbc));
                rooted_value_producers.extend(
                    front::mir::harvest_rooted_value_producers_with_hints(&llbc, &own_hints),
                );
                elidable_result_tuples.extend(front::llbc_hints::harvest_elidable_result_tuples(
                    &llbc, &own_hints,
                ));
                for (k, v) in own_hints {
                    hints.entry(k).or_default().extend(v);
                }
                freeze_classes.extend(front::mir::harvest_freeze_classes_from_llbcs_with_known(
                    std::slice::from_ref(&llbc),
                    &freeze_classes,
                ));
                for path in front::mir::discover_eval_hook_graphs(&llbc) {
                    if !eval_hook_graphs.contains(&path) {
                        eval_hook_graphs.push(path);
                    }
                }
                for path in front::mir::discover_eval_override_graphs(&llbc) {
                    if !eval_override_graphs.contains(&path) {
                        eval_override_graphs.push(path);
                    }
                }
                for path in front::mir::discover_profilefunc_graphs(&llbc) {
                    if !profilefunc_graphs.contains(&path) {
                        profilefunc_graphs.push(path);
                    }
                }
                for spelling in front::mir::discover_profilefunc_spellings(&llbc) {
                    if !profilefunc_spellings.contains(&spelling) {
                        profilefunc_spellings.push(spelling);
                    }
                }
                fnptr_family_inputs.merge(front::mir::collect_fnptr_family_inputs(&llbc));
                inherited_trait_defaults.extend(front::mir::inherited_dyn_impl_methods(&llbc));
                if use_target_declarations {
                    host_only_functions.absorb(&llbc);
                }
                llbc.release_body_cache();
                llbc.release_clean_mmap_pages();
                loaded_llbcs.push(llbc);
                trim_host_allocator();
                prof.mark(&format!("    harvest {p}"));
            };
            if paths.len() <= 1 {
                for p in &paths {
                    let mut llbc = majit_charon_reader::Llbc::load(p)
                        .unwrap_or_else(|e| panic!("Step 4.4 cutover: load {p}: {e}"));
                    attach_own_layout_sidecar(&mut llbc, p);
                    harvest_crate(p, llbc);
                }
            } else {
                // Pipeline loading crate `i + 1` (and its layout sidecar) while
                // the main thread harvests crate `i`. A rendezvous channel keeps
                // at most one crate loaded ahead so RSS stays bounded.
                let paths_slice = paths.as_slice();
                std::thread::scope(|scope| {
                    let (tx, rx) = std::sync::mpsc::sync_channel::<(
                        &str,
                        Result<majit_charon_reader::Llbc, String>,
                    )>(0);
                    let loader = scope.spawn(move || {
                        for p in paths_slice {
                            let loaded = majit_charon_reader::Llbc::load(p.as_str())
                                .map(|mut llbc| {
                                    attach_own_layout_sidecar(&mut llbc, p.as_str());
                                    llbc
                                })
                                .map_err(|e| e.to_string());
                            if tx.send((p.as_str(), loaded)).is_err() {
                                break;
                            }
                        }
                    });
                    for (p, loaded) in rx {
                        let llbc =
                            loaded.unwrap_or_else(|e| panic!("Step 4.4 cutover: load {p}: {e}"));
                        harvest_crate(p, llbc);
                    }
                    loader.join().expect("LLBC loader thread panicked");
                });
            }
            for path in host_only_functions.finish() {
                hints
                    .entry(path)
                    .or_default()
                    .push("no_gc_effects".to_string());
            }
            inherited_trait_defaults.sort();
            inherited_trait_defaults.dedup();
            discovered.sort_by(|a, b| a.0.cmp(&b.0));
            discovered.dedup();
            let foldable_cross = front::mir::register_foldable_const_lits(foldable_cross);
            let cross_tombstoned_leaves = duplicate_leaf_facts.tombstoned_leaves();
            // Host artefacts and layout sidecars share crate_name values.
            // symbolic_fnaddr_targets_from treats two crate-prefix hits as
            // ambiguous, including the same root listed twice
            // (rtyper getfunctionptr).
            let mut unique_crate_names = Vec::new();
            for name in crate_names {
                if !unique_crate_names.iter().any(|seen| seen == &name) {
                    unique_crate_names.push(name);
                }
            }
            crate::local_crates::register_local_crate_roots(unique_crate_names);
            crate::profilefunc_family::register_profilefunc_family(
                profilefunc_graphs.clone(),
                profilefunc_spellings.clone(),
            );
            let (fnptr_field_families, nullable_fnptr_fields) =
                front::mir::resolve_fnptr_field_sources(&fnptr_family_inputs);

            let mut graph_bodies = front::graph_body::GraphBodyProvider::new(
                static_addrs,
                jitdriver_receiver_roots,
                hints.clone(),
                funcobj_declarations.clone(),
                lowering_skips.clone(),
            );
            let mut merged = None;
            let mut seen_function_keys = std::collections::HashSet::new();
            let mut seen_struct_names = std::collections::HashSet::new();
            let mut seen_trait_names = std::collections::HashSet::new();
            let mut symbolic_decl_rows: Vec<CollectedSymbolicDecl> = Vec::new();
            let mut host_decls: Vec<(FunDeclSite, u64)> = Vec::new();
            let mut identity_borrow_adt_paths = std::collections::BTreeSet::new();
            let mut fat_layout_adt_paths = std::collections::BTreeSet::new();
            let mut saw_target_declarations = false;
            let gc_struct_ids = declared_gc.gc_struct_ids();
            let field0_parents = declared_gc.field0_parent_ids().clone();
            rooted_value_producers.sort();
            rooted_value_producers.dedup();
            published_structs.sort_by(|a, b| a.path.cmp(&b.path));
            published_structs.dedup_by(|a, b| a.path == b.path);
            front::mir::link_raw_struct_paths(
                &loaded_llbcs.iter().collect::<Vec<_>>(),
                &discovered,
                &gc_struct_ids,
                &immutable_fields,
                &raw_alloc_flavor_structs,
            );
            for (ord, (p, mut llbc)) in paths.iter().zip(loaded_llbcs).enumerate() {
                llbc.set_exception_carrier(static_addrs.error_carrier.carrier_path);
                front::mir::mark_foreign_scope_owners(&llbc, &scope_owning_identities);
                front::mir::mark_foreign_rooted_value_producers(&llbc, &rooted_value_producers);
                llbc.register_raw_alloc_flavor_paths(raw_alloc_flavor_structs.iter().cloned());
                // Before the struct bodies: an imported `Self` declaration is
                // one of the opaque declarations they fill in.
                front::mir::apply_published_trait_impls(&mut llbc, &published_impls);
                front::mir::apply_published_structs(&mut llbc, &published_structs);
                // Clear Loop-1 derived caches and type-flag memos unconditionally
                // (even when `apply_published_structs` had no rows to apply) so
                // lowering sees only the post-harvest program-wide state.
                llbc.reset_derived();
                // `apply_published_structs` drops `Llbc::derived` through
                // `type_decls_mut` whenever it has rows to apply. Seed
                // after that drop and before `collect_*` / lowering. The
                // slice is this artefact's prefix, not later crates.
                front::mir::seed_program_exception_class_hints(
                    &llbc,
                    exception_class_hints[..exception_class_hint_ends[ord]].to_vec(),
                );
                front::mir::seed_program_copaque_identities(&llbc, copaque_identities.clone());
                front::mir::seed_program_immutable_fields(&llbc, program_immutable_fields.clone());
                if !eval_hook_graphs.is_empty() {
                    llbc.set_eval_hook_graphs(eval_hook_graphs.clone());
                }
                if !profilefunc_graphs.is_empty() {
                    llbc.set_profilefunc_graphs(profilefunc_graphs.clone());
                }
                if !profilefunc_spellings.is_empty() {
                    llbc.set_profilefunc_spellings(profilefunc_spellings.clone());
                }
                if !fnptr_field_families.is_empty() {
                    front::mir::seed_fnptr_field_families(&llbc, fnptr_field_families.clone());
                }
                llbc.set_root_stack_effects(root_stack_crates.clone(), root_stack_touching.clone());
                llbc.register_stack_sensitive_fns(stack_sensitive.iter().cloned());
                llbc.register_stack_depth_neutral_fns(stack_depth_neutral.iter().cloned());
                llbc.register_stack_leaves_above_fns(stack_leaves_above.iter().cloned());
                llbc.register_stack_param_slots_fns(stack_param_slots.iter().cloned());
                llbc.register_stack_returns_index_fns(stack_returns_index.iter().cloned());
                llbc.register_stack_observes_fns(stack_observes.iter().cloned());
                llbc.mark_stack_sensitive_fns_complete();
                front::mir::attach_foldable_const_lits(&llbc, &foldable_cross);
                front::mir::attach_foldable_const_lits(&llbc, &foldable_impl_by_ord[ord]);
                front::mir::register_ambiguous_impl_foldable_const_lits(&llbc);
                fun_decl_identity_aliases
                    .extend(front::mir::collect_fun_decl_identity_aliases(&llbc));
                if use_target_declarations {
                    let present = llbc.target_fun_decls().is_some();
                    assert!(
                        !p.ends_with(".layouts.ullbc") || present,
                        "target layout sidecar {p} lacks a declaration manifest; re-extract LLBC"
                    );
                    saw_target_declarations |= present;
                    host_decls.extend(
                        llbc.iter_fun_decls()
                            .filter_map(|fd| Some((FunDeclSite::of(&llbc, fd)?, fd.def_id))),
                    );
                }
                collect_symbolic_target_decls_with_gc(
                    &llbc,
                    &mut symbolic_decl_rows,
                    use_target_declarations,
                    &gc_struct_ids,
                );
                collect_identity_borrow_adt_paths(
                    &llbc,
                    &gc_struct_ids,
                    &mut identity_borrow_adt_paths,
                );
                collect_fat_layout_adt_paths(&llbc, &gc_struct_ids, &mut fat_layout_adt_paths);
                // Stub FUNC.RESULT is computed after intern-row harvest
                // inside `lower_prelinked_crate` so the classifier reads
                // the same registry ordinary lowering uses.
                residual_fn_catalog.extend(crate::residual_shim::catalog_from_llbc(&llbc));
                let mut prog = graph_bodies.lower_prelinked_crate(
                    llbc,
                    module_paths,
                    &cross_tombstoned_leaves,
                    &gc_struct_ids,
                    &raw_alloc_flavor_structs,
                );
                unsafe_fn_stubs.append(&mut prog.unsafe_fn_stubs);
                foreign_opaque_method_externals.append(&mut prog.foreign_opaque_method_externals);
                prof.mark(&format!("    lower {p}"));
                front::mir::absorb_semantic_program(
                    &mut merged,
                    prog,
                    &mut seen_function_keys,
                    &mut seen_struct_names,
                    &mut seen_trait_names,
                    &front::mir::semantic_function_dedup_key,
                );
            }
            assert!(
                !use_target_declarations || saw_target_declarations,
                "cross-target fnaddr publication requires target declaration manifests; re-extract LLBC"
            );
            bind_target_rows_to_host_decls(&mut symbolic_decl_rows, host_decls);
            let mut program = merged.unwrap_or_else(|| front::SemanticProgram {
                functions: Vec::new(),
                harvested_hints: std::collections::HashMap::new(),
                known_struct_names: std::collections::HashSet::new(),
                known_trait_names: std::collections::HashSet::new(),
                struct_fields: front::semantic::StructFieldRegistry::default(),
                immutable_fields: std::collections::HashMap::new(),
                freeze_classes: std::collections::HashMap::new(),
                raw_alloc_flavor_structs: std::collections::HashSet::new(),
                elidable_result_tuples: std::collections::HashSet::new(),
                exception_class_hints: Vec::new(),
                enum_variant_by_discriminant: std::collections::HashMap::new(),
                struct_origins: std::collections::HashMap::new(),
                struct_field_attrs: std::collections::HashMap::new(),
                exact_layouts: std::collections::HashMap::new(),
                struct_ids: std::collections::HashMap::new(),
                unsafe_fn_stubs: Vec::new(),
                fun_decl_identity_aliases: Vec::new(),
                foreign_opaque_method_externals: Vec::new(),
                atomic_load_decls: Vec::new(),
                fnptr_field_families: Vec::new(),
                inherited_trait_defaults: Vec::new(),
                struct_layouts: Default::default(),
                residual_fn_catalog: Vec::new(),
            });
            front::mir::harden_duplicate_leaf_metadata(
                &mut program.struct_fields,
                &mut program.struct_origins,
                &mut program.enum_variant_by_discriminant,
                Some(&program.struct_ids),
            );
            program
                .struct_fields
                .promote_cross_crate_object_headed_layouts();
            program.harvested_hints = hints;
            program.immutable_fields = immutable_fields;
            program.freeze_classes = freeze_classes;
            program.raw_alloc_flavor_structs = raw_alloc_flavor_structs;
            program.elidable_result_tuples = elidable_result_tuples;
            program.unsafe_fn_stubs = unsafe_fn_stubs;
            program.fun_decl_identity_aliases = fun_decl_identity_aliases;
            program.foreign_opaque_method_externals = foreign_opaque_method_externals;
            program.fnptr_field_families = fnptr_field_families;
            program.struct_fields.nullable_fnptr_fields = nullable_fnptr_fields;
            program.residual_fn_catalog = residual_fn_catalog;
            program.inherited_trait_defaults = inherited_trait_defaults;
            // Headers and locals are already projected. Drop the artefact
            // mmaps before `find_all_graphs` / two-phase so those phases do
            // not retain ~1.5 GiB of file-backed RSS. A still-unbuilt
            // `LazyGraph` re-reads its FunDecl JSON range from the file.
            graph_bodies.release_mapped_backings();
            majit_ir::descr::register_fn_ptr_alias_spellings(fn_ptr_aliases.spellings());
            return (
                program,
                gc_struct_ids,
                eval_override_graphs,
                repr_transparent,
                field0_parents,
                SymbolicTargetDeclIndexes::from_rows(
                    symbolic_decl_rows,
                    identity_borrow_adt_paths,
                    fat_layout_adt_paths,
                ),
            );
        }
    }
    let _ = (
        module_paths,
        static_addrs,
        jitdriver_receiver_roots,
        rewritten_origportals,
        explicit_llbc_paths,
        funcobj_declarations,
        lowering_skips,
        &mut *prof,
    );
    // The MIR front-end is the only graph builder.  Reaching this
    // point means neither an explicit path set nor
    // `MAJIT_MIR_FRONTEND_LLBC` supplied an LLBC source. Surface the
    // misconfiguration immediately.
    panic!(
        "no LLBC source resolved.\n\
         Pass explicit LLBC paths to the analyzer, or set \
         `MAJIT_MIR_FRONTEND_LLBC` to an OS path-list \
         (`;`-separated on Windows, `:` elsewhere) explicitly."
    );
}

#[derive(Clone)]
struct CollectedSymbolicDecl {
    path: String,
    artifact: String,
    /// `def_id` of the host artefact's `FunDecl`, which is the id a graph's
    /// identity holds. A target declaration gets it from
    /// [`bind_target_rows_to_host_decls`].
    def_id: Option<u64>,
    /// Set on a target declaration only.
    site: Option<FunDeclSite>,
    decl: pipeline::SymbolicTargetDecl,
    is_local: bool,
    /// [`output_record_runs_drop`] of the declared output.
    output_runs_drop: bool,
}

/// The item a `FunDecl` declares: its crate artefact, path and source span.
/// The host and the target extraction of one crate number their
/// declarations separately, so a `def_id` of one names an unrelated item in
/// the other.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct FunDeclSite {
    artifact: String,
    path: String,
    file: String,
    beg: (u64, u64),
    end: (u64, u64),
}

#[cfg(feature = "mir-frontend")]
impl FunDeclSite {
    fn of(llbc: &majit_charon_reader::Llbc, fd: &majit_charon_reader::FunDecl) -> Option<Self> {
        let span = llbc.span_data(&fd.item_meta.span)?;
        Some(Self {
            artifact: llbc.crate_name().to_string(),
            path: fd.item_meta.name_path(),
            file: llbc.file_path(u64::from(span.file_id))?.to_string(),
            beg: (u64::from(span.beg.line), u64::from(span.beg.col)),
            end: (u64::from(span.end.line), u64::from(span.end.col)),
        })
    }
}

/// Give each target declaration the `def_id` of the host declaration of the
/// same item. `lltype.getfunctionptr(graph)` binds the graph's own callable,
/// so a site that several declarations share on either side stays unbound.
#[cfg(feature = "mir-frontend")]
fn bind_target_rows_to_host_decls(
    rows: &mut [CollectedSymbolicDecl],
    mut host_decls: Vec<(FunDeclSite, u64)>,
) {
    host_decls.sort();
    let mut by_site: Vec<usize> = (0..rows.len())
        .filter(|&row| rows[row].site.is_some())
        .collect();
    by_site.sort_by(|&a, &b| rows[a].site.cmp(&rows[b].site));
    let bound: Vec<(usize, u64)> = by_site
        .chunk_by(|&a, &b| rows[a].site == rows[b].site)
        .filter_map(|group| {
            let &[row] = group else {
                return None;
            };
            let site = rows[row].site.as_ref()?;
            let first = host_decls.partition_point(|(host, _)| host < site);
            let mut hosts = host_decls[first..]
                .iter()
                .take_while(|(host, _)| host == site);
            let (_, def_id) = hosts.next()?;
            hosts.next().is_none().then_some((row, *def_id))
        })
        .collect();
    for (row, def_id) in bound {
        rows[row].def_id = Some(def_id);
    }
}

/// Prefer a harvested `register_external!` marker (`extfunc.py`
/// `register_external`) over a unique local when several artefacts name
/// the same path. Duplicate registrations across artefacts are rejected
/// (`extregistry.py` `AutoRegisteringType._register`).
fn pick_merged_symbolic_decl_idx(group: &[(u32, bool, bool)]) -> Option<u32> {
    if group.len() == 1 {
        return Some(group[0].0);
    }
    if let Some((idx, _, _)) = group
        .iter()
        .copied()
        .find(|(_, _, registered_external)| *registered_external)
    {
        return Some(idx);
    }
    let mut locals = group.iter().copied().filter(|(_, is_local, _)| *is_local);
    if let Some((local_idx, _, _)) = locals.next()
        && locals.next().is_none()
    {
        return Some(local_idx);
    }
    None
}

/// `extregistry.py` `AutoRegisteringType._register` raises `ValueError`
/// on a duplicate. Same-owner rows are the same registration (one marker
/// per artefact is enforced by the harvester).
fn reject_duplicate_register_external_owners<'a>(
    path: &str,
    owners: impl IntoIterator<Item = Option<&'a str>>,
) {
    let mut first: Option<Option<&str>> = None;
    for owner in owners {
        match first {
            None => first = Some(owner),
            Some(existing) if existing != owner => {
                let a = existing.unwrap_or("");
                let b = owner.unwrap_or("");
                panic!(
                    "register_external: `{path}` is registered by both `{a}` and `{b}` \
                     (extregistry duplicate)"
                );
            }
            Some(_) => {}
        }
    }
}

struct SymbolicTargetDeclIndexes {
    artifacts: Vec<String>,
    /// `(path, decl, output_runs_drop)` of each [`CollectedSymbolicDecl`].
    entries: Vec<(String, pipeline::SymbolicTargetDecl, bool)>,
    /// `(artifact_idx, FunDecl.def_id, entry_idx)` sorted by `(artifacts[artifact_idx], def_id)`.
    by_id: Vec<(u16, u64, u32)>,
    /// `entry_idx` sorted by `entries[entry_idx].0`, keeping unique paths (or unique local).
    by_path: Vec<u32>,
    /// `name_path()` of every ADT whose `&T` the front end lowers as
    /// identity on T's payload word. Used to rewrite a generic `&TypeVar`
    /// after joining the monomorph's `instance_args`.
    identity_borrow_adt_paths: std::collections::BTreeSet<String>,
    /// `name_path()` of every non-GC ADT carrying a fat pointer (`&Wtf8`,
    /// `&[T]`, `*const dyn Trait`, etc.) so generic `TypeVar` / `&TypeVar`
    /// formals instantiated with one are rejected as `arg-fat-layout`.
    fat_layout_adt_paths: std::collections::BTreeSet<String>,
}

impl SymbolicTargetDeclIndexes {
    #[cfg(test)]
    fn empty() -> Self {
        Self {
            artifacts: Vec::new(),
            entries: Vec::new(),
            by_id: Vec::new(),
            by_path: Vec::new(),
            identity_borrow_adt_paths: std::collections::BTreeSet::new(),
            fat_layout_adt_paths: std::collections::BTreeSet::new(),
        }
    }

    fn from_rows(
        mut rows: Vec<CollectedSymbolicDecl>,
        identity_borrow_adt_paths: std::collections::BTreeSet<String>,
        fat_layout_adt_paths: std::collections::BTreeSet<String>,
    ) -> Self {
        rows.sort_by(|a, b| {
            a.artifact
                .cmp(&b.artifact)
                .then(a.def_id.cmp(&b.def_id))
                .then(a.path.cmp(&b.path))
        });
        rows.dedup_by(|a, b| {
            a.def_id.is_some() && a.artifact == b.artifact && a.def_id == b.def_id
        });
        let mut artifacts: Vec<String> = Vec::new();
        let mut entries: Vec<(String, pipeline::SymbolicTargetDecl, bool)> =
            Vec::with_capacity(rows.len());
        let mut by_id: Vec<(u16, u64, u32)> = Vec::with_capacity(rows.len());
        let mut path_rows: Vec<(u32, bool, bool)> = Vec::with_capacity(rows.len());
        for row in rows {
            let artifact_idx = artifacts
                .iter()
                .position(|existing| existing == &row.artifact)
                .unwrap_or_else(|| {
                    artifacts.push(row.artifact);
                    artifacts.len() - 1
                });
            let entry_idx = u32::try_from(entries.len()).expect("too many symbolic target decls");
            let registered_external = row.decl.registered_external;
            entries.push((row.path, row.decl, row.output_runs_drop));
            if let Some(def_id) = row.def_id {
                by_id.push((
                    u16::try_from(artifact_idx).expect("too many LLBC artifacts"),
                    def_id,
                    entry_idx,
                ));
            }
            path_rows.push((entry_idx, row.is_local, registered_external));
        }
        by_id.sort_by(|a, b| {
            artifacts[a.0 as usize]
                .as_str()
                .cmp(artifacts[b.0 as usize].as_str())
                .then(a.1.cmp(&b.1))
        });
        path_rows.sort_by(|a, b| entries[a.0 as usize].0.cmp(&entries[b.0 as usize].0));
        let mut by_path = Vec::with_capacity(path_rows.len());
        let mut rest = path_rows.into_iter().peekable();
        while let Some((idx, is_local, registered_external)) = rest.next() {
            let path = entries[idx as usize].0.as_str();
            let mut group = vec![(idx, is_local, registered_external)];
            while rest
                .peek()
                .is_some_and(|&(next_idx, _, _)| entries[next_idx as usize].0.as_str() == path)
            {
                group.push(rest.next().expect("peeked"));
            }
            reject_duplicate_register_external_owners(
                path,
                group.iter().filter_map(|&(idx, _, _)| {
                    entries[idx as usize]
                        .1
                        .registered_external_owner
                        .is_some()
                        .then(|| entries[idx as usize].1.registered_external_owner.as_deref())
                }),
            );
            if let Some(picked) = pick_merged_symbolic_decl_idx(&group) {
                by_path.push(picked);
            }
        }
        Self {
            artifacts,
            entries,
            by_id,
            by_path,
            identity_borrow_adt_paths,
            fat_layout_adt_paths,
        }
    }

    fn lookup_by_id(
        &self,
        artifact: &str,
        def_id: u64,
    ) -> Option<(&str, &pipeline::SymbolicTargetDecl, bool)> {
        self.by_id
            .binary_search_by(|&(artifact_idx, existing_id, _)| {
                self.artifacts[artifact_idx as usize]
                    .as_str()
                    .cmp(artifact)
                    .then(existing_id.cmp(&def_id))
            })
            .ok()
            .map(|i| {
                let entry = &self.entries[self.by_id[i].2 as usize];
                (entry.0.as_str(), &entry.1, entry.2)
            })
    }

    fn lookup_by_path(&self, path: &str) -> Option<(&str, &pipeline::SymbolicTargetDecl, bool)> {
        let found: Vec<usize> = match self
            .by_path
            .binary_search_by(|&idx| self.entries[idx as usize].0.as_str().cmp(path))
        {
            Ok(i) => vec![i],
            Err(_) => crate::local_crates::local_crate_roots()
                .iter()
                .filter_map(|root| {
                    let candidate = format!("{root}::{path}");
                    self.by_path
                        .binary_search_by(|&idx| {
                            self.entries[idx as usize]
                                .0
                                .as_str()
                                .cmp(candidate.as_str())
                        })
                        .ok()
                })
                .collect(),
        };
        match found.as_slice() {
            [i] => {
                let entry = &self.entries[self.by_path[*i] as usize];
                (entry.0.as_str(), &entry.1, entry.2).into()
            }
            _ => None,
        }
    }
}

fn copy_path_fallback_decl_identity(
    identity: &mut GraphIdentity,
    decl: &pipeline::SymbolicTargetDecl,
) {
    if identity.owner_source_file.is_none() {
        identity.owner_source_file = decl.owner_source_file.clone();
    }
    if identity.owner_module_path.is_none() {
        identity.owner_module_path = decl.owner_module_path.clone();
    }
}

/// `extfunc.py` `register_external`: a registered function is always a
/// graphless external funcptr (`ExternalFunctionRepr.get_funcptr`).
/// `registered_external` is set only on the artefact that holds the marker;
/// a call from another artefact joins its own unmarked foreign row by id.
fn prefer_registered_external_decl<'a>(
    decls: &'a SymbolicTargetDeclIndexes,
    hit: (&'a str, &'a pipeline::SymbolicTargetDecl, bool),
) -> (&'a str, &'a pipeline::SymbolicTargetDecl, bool) {
    if !hit.1.is_local
        && !hit.1.registered_external
        && let Some(path_hit) = decls.lookup_by_path(hit.0)
        && path_hit.1.registered_external
        && path_hit.1.inputs == hit.1.inputs
        && path_hit.1.output == hit.1.output
    {
        return path_hit;
    }
    hit
}

fn symbolic_fnaddr_targets_from(
    paths: &[(i64, String)],
    call_control: &call::CallControl,
    decls: &SymbolicTargetDeclIndexes,
) -> Vec<pipeline::SymbolicFnaddrTarget> {
    paths
        .iter()
        .map(|(_, symbol)| {
            if let Some(signature) = call_control.fn_ptr_stub_signature(symbol) {
                return codewriter::fnaddr_publication::fn_ptr_stub_target(
                    symbol.clone(),
                    &signature,
                    call_control.symbolic_signature_for_path(symbol),
                );
            }
            // A function's own entry is the same graph's declaration.
            let native_base = majit_ir::helper_fnaddr::native_entry_base(symbol);
            let path = native_base.unwrap_or(symbol);
            let call_path = crate::parse::CallPath::from_segments(path.split("::"));
            let call_path = call_control.resolve_symbolic_fnaddr_path(&call_path);
            let lowered = call_control.symbolic_signature_for_path(path);
            let graph = call_control.function_graphs().get(&call_path);
            let graphless_calls = match graph {
                Some(_) => call::GraphlessCalls::None,
                None => call_control.graphless_calls_for_path(path),
            };
            let mut abi_by_path_fallback = false;
            let abi = if let Some(signature) = lowered.as_ref() {
                Some(call::lowered_signature_abi(signature))
            } else {
                match call_control.calldescr_abi_for_path(&call_path).or_else(|| {
                    let jitcode = call_control.jitcodes().get(&call_path)?;
                    let calldescr = jitcode.calldescr.get()?;
                    Some(call::calldescr_abi_string(
                        &calldescr.arg_classes,
                        calldescr.result_type,
                    ))
                }) {
                    Some(abi) => {
                        abi_by_path_fallback = true;
                        Some(abi)
                    }
                    None => None,
                }
            };
            let exception_transformed = lowered
                .as_ref()
                .map(|signature| signature.exception_transformed)
                .or_else(|| graph.as_ref().map(|graph| graph.exceptiontransformed))
                .unwrap_or(false);
            let mut identity = call_control.symbolic_identity_for_path(path);
            // `getfunctionptr(graph)`: join on artefact + FunDecl.def_id.
            // Display-path equality is a counted diagnostic fallback.
            let mut decl_by_path_fallback = false;
            let hit = if let Some(def_id) = identity
                .decl
                .filter(|_| !identity.owner_artifact.is_empty())
            {
                match decls.lookup_by_id(&identity.owner_artifact, def_id) {
                    Some(hit) => Some(prefer_registered_external_decl(decls, hit)),
                    None => {
                        let hit = decls.lookup_by_path(path);
                        decl_by_path_fallback = hit.is_some();
                        hit
                    }
                }
            } else {
                let hit = decls.lookup_by_path(path);
                decl_by_path_fallback = hit.is_some();
                hit
            };
            // `call.py getcalldescr` raises when a call differs from the
            // callee's `FUNC`. The calls state that `FUNC` for a function an
            // adapter is generated for. A front-end marker (`__dyn_call`)
            // joins no declaration: `getcalldescr` reads `FUNC` off each
            // op's own `args[0]`. A foreign item gets no adapter.
            if let call::GraphlessCalls::Disagree(calls) = &graphless_calls
                && hit.is_some_and(|(decl_path, decl, _)| {
                    decl.is_local
                        || decl.registered_external
                        || decl_path
                            .split("::")
                            .next()
                            .is_some_and(local_crates::is_local_crate_root)
                })
            {
                panic!(
                    "getcalldescr: two calls of `{path}`, which has no graph, disagree on \
                     its signature: {:?} and {:?}",
                    calls[0], calls[1]
                );
            }
            // The adapter hands a record back as a GC shell and lets the
            // native value go undropped. A record with a destructor holds
            // something the destructor returns: a buffer export, a
            // `RootScope`, a shadow stack slot in the caller's bracket,
            // which the adapter's own bracket pops. A graphless callee that
            // returns one keeps its symbolic address. For a callee with a
            // graph, `record_result_is_drop_unowned` decides.
            let abi = abi.filter(|_| graph.is_some() || !hit.is_some_and(|hit| hit.2));
            let (decl_path, decl) = hit.map(|hit| (hit.0, hit.1)).unzip();
            // `front::mir` (`is_items_block_base_ptr_add`) collapses
            // `.add(*_ITEMS_OFFSET)` in these accessors so the translated
            // graph returns the block header pointer for downstream
            // `getarrayitem_gc` / `setarrayitem_gc` descrs. Calling the
            // unmodified native Rust function instead returns
            // `block + offset` and shifts blackhole array accesses by one
            // element (`blackhole.py` `bhimpl_inline_call_r_r`).
            let (decl_path, decl) = match (decl_path, decl) {
                (Some(decl_path), Some(decl))
                    if !front::mir::graph_is_items_block_base_accessor(path)
                        && !front::mir::graph_is_items_block_base_accessor(decl_path) =>
                {
                    (Some(decl_path.to_string()), Some(decl))
                }
                _ => {
                    decl_by_path_fallback = false;
                    (None, None)
                }
            };
            // A copy that takes a parent pointer cannot call its declaration
            // either, unless `interior_args` knows how to reach the field.
            let interior_args = call_control.interior_args(&call_path);
            let (decl_path, decl) = if interior_args.is_some() {
                (decl_path, decl)
            } else {
                decl_by_path_fallback = false;
                (None, None)
            };
            // The joined FunDecl is the same graph. Path-fallback must
            // still carry its source file / module (`CallControl.get_jitcode`
            // / `lltype.getfunctionptr`).
            if decl_by_path_fallback && let Some(decl) = decl {
                copy_path_fallback_decl_identity(&mut identity, decl);
            }
            // FunDecl inputs stay generic (`&Q`). Bound[0, i] indexes the
            // Instantiated `generics.types` list that `instance_args` spells
            // (`substituted_signature` / `instance_args_of_fun_decl`).
            let decl = decl.map(|orig| {
                let mut d = orig.clone();
                specialize_identity_borrow_typevars(
                    &mut d,
                    &identity.instance_args,
                    identity.instance_type_argc,
                    &decls.identity_borrow_adt_paths,
                    &decls.fat_layout_adt_paths,
                );
                d
            });
            // `lltype.getfunctionptr(graph)` exposes the graph's own
            // inputargs. The MIR front end stamps an exclusive GC-handle
            // borrow as the synthetic `MutRef<T>` input class; preserve that
            // already-decided ABI for pyre's runtime adapter generator.
            // A body that did not lower keeps its funcobj header; read the
            // declared inputs from it, as `call.py get_jitcode_calldescr` reads
            // `FUNC.ARGS` (`header_calldescr_abi`).
            let declared_cells = graph
                .clone()
                .or_else(|| call_control.function_graphs().funcobj_header(&call_path))
                .map(|graph| fnaddr_cell_args(&graph))
                .unwrap_or_default();
            let cell_args = match (&graphless_calls, &decl) {
                // No inputargs to read: the calls say which arguments they
                // pass as cells.
                (call::GraphlessCalls::Agree(call), Some(decl))
                    if declared_cells.is_empty() && !call.abi.cell_args.is_empty() =>
                {
                    (0..decl.inputs.len())
                        .map(|index| call.abi.cell_args.contains(&index))
                        .collect()
                }
                _ => declared_cells,
            };
            pipeline::SymbolicFnaddrTarget {
                path: path.to_string(),
                native_entry: native_base.is_some(),
                abi,
                lowered,
                exception_transformed,
                decl,
                decl_path,
                cell_args,
                interior_args: interior_args.unwrap_or_default(),
                identity,
                decl_by_path_fallback,
                abi_by_path_fallback,
                fn_ptr: None,
            }
        })
        .collect()
}

/// One `MutRef` cell flag per parameter of `graph`: the second word of a
/// two-word parameter and the return-length slot are inputargs of their own.
fn fnaddr_cell_args(graph: &crate::model::FunctionGraph) -> Vec<bool> {
    graph
        .block(graph.startblock)
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            crate::model::OpKind::Input {
                ty,
                class_root,
                param: Some(param),
                ..
            } if !matches!(ty, crate::model::ValueType::Void)
                && !matches!(
                    param,
                    crate::model::InputParam::Length(_)
                        | crate::model::InputParam::TaggedOptionDisc(_)
                        | crate::model::InputParam::ReturnLen
                ) =>
            {
                Some(
                    class_root
                        .as_deref()
                        .is_some_and(crate::front::mir::is_mut_ref_cell_name),
                )
            }
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod symbolic_fnaddr_cell_args_tests {
    use super::*;
    use crate::model::{InputParam, LazyGraph};

    #[test]
    fn fnaddr_cell_args_from_funcobj_header_when_body_did_not_lower() {
        let mut header = FunctionGraph::new("normalize_exception");
        header
            .block_mut(header.startblock)
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Input {
                    name: "self".into(),
                    ty: ValueType::Ref(None),
                    class_root: Some("MutRef<PyError>".into()),
                    param: Some(InputParam::Whole(0)),
                },
            });
        header
            .block_mut(header.startblock)
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Input {
                    name: "space".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: Some(InputParam::Whole(1)),
                },
            });
        let path = "error::PyError::normalize_exception";
        let mut call_control = call::CallControl::new();
        call_control.register_function_graph(
            CallPath::from_segments(path.split("::")),
            call::GraphSource::Lazy {
                graph: LazyGraph::deferred(header, || None),
                transform: call::GraphTransform::default(),
            },
        );
        let decls = SymbolicTargetDeclIndexes::empty();
        let targets = symbolic_fnaddr_targets_from(&[(0, path.to_string())], &call_control, &decls);
        assert_eq!(targets[0].cell_args, vec![true, false]);
    }
}

/// Pair `<crate>.ullbc` with `<crate>.{TARGET}.layouts.ullbc`. Each
/// artefact reads only its own sidecar; Deduplicated layout ids stay on
/// the sidecar's tables. Sidecar files in `paths` are loaded as
/// declaration manifests and are not paired with a nested sidecar.
#[cfg(feature = "mir-frontend")]
fn attach_own_layout_sidecar(llbc: &mut majit_charon_reader::Llbc, path: &str) {
    let target = std::env::var("TARGET").unwrap_or_default();
    let host = std::env::var("HOST").unwrap_or_default();
    if !layout::is_cross_target(&target, &host) {
        return;
    }
    if path.ends_with(".layouts.ullbc") {
        return;
    }
    let Some(stem) = std::path::Path::new(path)
        .file_stem()
        .and_then(|stem| stem.to_str())
    else {
        return;
    };
    let sidecar_name = layout::layout_sidecar_filename(stem, &target);
    let sidecar_path = std::path::Path::new(path).with_file_name(&sidecar_name);
    if !sidecar_path.is_file() {
        return;
    }
    let sidecar = majit_charon_reader::Llbc::load(&sidecar_path)
        .unwrap_or_else(|e| panic!("Step 4.4 cutover: load {}: {e}", sidecar_path.display()));
    llbc.attach_layout_sidecar(sidecar);
}

/// The functions a cross build reads from the host artefacts and the target
/// program does not have (`cfg(windows)`, `cfg(not(target_arch = "wasm32"))`).
///
/// An indirect call's family lists them, but no call on the target reaches
/// one, so they add no effect to it. A graph is refused to the ones whose
/// types have no target layout, and `GraphAnalyzer.analyze` answers
/// `top_result()` for a function without a graph.
#[cfg(feature = "mir-frontend")]
#[derive(Default)]
struct HostOnlyFunctions {
    host: std::collections::BTreeSet<String>,
    target: std::collections::HashSet<String>,
}

#[cfg(feature = "mir-frontend")]
impl HostOnlyFunctions {
    /// Paths are spelled the way `harvest_hints_from_llbcs` keys a function.
    fn absorb(&mut self, llbc: &majit_charon_reader::Llbc) {
        if let Some(rows) = llbc.target_fun_decls() {
            self.target.extend(
                rows.iter()
                    .flatten()
                    .map(|fd| fd.item_meta.name_path_stripped().to_string()),
            );
        } else {
            self.host.extend(
                llbc.iter_fun_decls()
                    .filter(|fd| fd.item_meta.is_local)
                    .map(|fd| fd.item_meta.name_path_stripped().to_string()),
            );
        }
    }

    /// `<Impl>` stands for every impl of a module, so a path through it does
    /// not name one function and is left out.
    fn finish(self) -> impl Iterator<Item = String> {
        let Self { host, target } = self;
        host.into_iter()
            .filter(move |path| !path.contains('<') && !target.contains(path))
    }
}

#[cfg(all(test, feature = "mir-frontend"))]
fn collect_symbolic_target_decls(
    llbc: &majit_charon_reader::Llbc,
    out: &mut Vec<CollectedSymbolicDecl>,
    use_target_declarations: bool,
) {
    let empty = std::collections::HashSet::new();
    collect_symbolic_target_decls_with_gc(llbc, out, use_target_declarations, &empty);
}

#[cfg(feature = "mir-frontend")]
fn collect_symbolic_target_decls_with_gc(
    llbc: &majit_charon_reader::Llbc,
    out: &mut Vec<CollectedSymbolicDecl>,
    use_target_declarations: bool,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) {
    // rtyper RPythonTyper.getcallable / lltype.getfunctionptr and codewriter
    // CallControl.get_jitcode_calldescr bind the graph's actual callable.
    // Cross builds must never authorize a host-only declaration.
    let declarations: Vec<_> = if use_target_declarations {
        llbc.target_fun_decls()
            .into_iter()
            .flatten()
            .filter_map(Option::as_ref)
            .collect()
    } else {
        llbc.iter_fun_decls().collect()
    };
    // Owner TypeDecl public flags, keyed by name_path. Inherent methods
    // on a private type cannot be named as Type::method from another crate.
    let mut type_public: Vec<(String, bool)> = llbc
        .iter_type_decls()
        .map(|td| (td.item_meta.name_path(), td.item_meta.attr_info.public))
        .collect();
    type_public.sort_by(|a, b| a.0.cmp(&b.0));
    let copy_owners = explicit_copy_owners(llbc);
    let mut user_drops = memory::gctransform::liveness::UserDropQuery::new(llbc);
    // `extfunc.py` `register_external` / `lltype.functionptr`: a harvested
    // `_register_external_function_` marker records this artefact as owner
    // (local or foreign). Publication (`registered_external`) stays foreign-only.
    #[cfg(any(test, feature = "mir-frontend"))]
    let registered_external_set = crate::front::mir::registered_external_fn_set_of(llbc);
    let artifact = llbc.crate_name().to_string();
    for fd in declarations {
        let path = inherent_method_decl_path(llbc, fd, &type_public)
            .unwrap_or_else(|| fd.item_meta.name_path());
        let mut decl = symbolic_target_decl_from(fd, llbc, &copy_owners, gc_struct_ids);
        #[cfg(any(test, feature = "mir-frontend"))]
        {
            let registered = crate::front::llbc_hints::fun_decl_has_registered_external(
                fd,
                &registered_external_set,
            );
            decl.registered_external_owner = registered.then(|| artifact.clone());
            decl.registered_external = registered && !fd.item_meta.is_local;
        }
        out.push(CollectedSymbolicDecl {
            path,
            artifact: artifact.clone(),
            def_id: (!use_target_declarations).then_some(fd.def_id),
            site: use_target_declarations
                .then(|| FunDeclSite::of(llbc, fd))
                .flatten(),
            decl,
            is_local: fd.item_meta.is_local,
            output_runs_drop: output_record_runs_drop(
                tyref_json(&fd.signature.output, llbc),
                llbc,
                &mut user_drops,
                0,
            ),
        });
    }
}
#[cfg(all(test, feature = "mir-frontend"))]
mod target_fnaddr_manifest_tests {
    use super::*;
    use crate::test_support::mir_json;

    fn declaration(leaf: &str, output: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "def_id": 0,
            "item_meta": mir_json::item_meta(
                serde_json::json!({"data": {
                    "file_id": 0,
                    "beg": {"line": 1, "col": 0},
                    "end": {"line": 1, "col": 1}
                }}),
                serde_json::json!([{"Ident": ["example_runtime", 0]}, {"Ident": [leaf, 0]}]),
                true,
            ),
            "signature": mir_json::signature(serde_json::json!([]), &output),
            "body": null,
        })
    }

    fn artifact(manifest: bool) -> majit_charon_reader::Llbc {
        let mut translated = serde_json::json!({
            "crate_name": "example_runtime",
            "fun_decls": [
                declaration("portable", serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}})),
                declaration("unix_only", serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}}))
            ]
        });
        if manifest {
            translated["target_fun_decls_version"] = serde_json::json!(2);
            translated["target_decl_dedup"] = serde_json::json!([{"Value": [91, "Bool"]}]);
            translated["target_fun_decls"] = serde_json::json!([
                null,
                declaration("portable", serde_json::json!({"Deduplicated": 91}))
            ]);
        }
        let bytes = serde_json::to_vec(&serde_json::json!({
            "charon_version": "test",
            "has_errors": false,
            "translated": translated
        }))
        .unwrap();
        majit_charon_reader::Llbc::from_slice(&bytes).unwrap()
    }

    #[test]
    fn target_manifest_excludes_host_only_names_and_uses_target_signature() {
        let llbc = artifact(true);
        assert_eq!(llbc.iter_fun_decls().count(), 2);
        assert_eq!(llbc.target_fun_decls().unwrap().len(), 2);
        assert!(llbc.target_fun_decls().unwrap()[0].is_none());
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, true);
        let rows = unique_symbolic_target_decls(rows);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, "example_runtime::portable");
        assert!(matches!(rows[0].1.output, pipeline::TyShape::Bool));
        assert!(
            llbc.target_fun_decls().unwrap()[1]
                .as_ref()
                .unwrap()
                .body
                .is_none()
        );
    }

    /// A graph's identity holds the host `def_id`. The sidecar numbers its
    /// declarations itself, so the row at that index is another function.
    #[test]
    fn a_target_row_joins_the_host_decl_of_the_same_item() {
        let at = |mut decl: serde_json::Value, def_id: u64, line: u64| {
            decl["def_id"] = def_id.into();
            let span = &mut decl["item_meta"]["span"]["data"];
            span["beg"]["line"] = line.into();
            span["end"]["line"] = line.into();
            decl
        };
        let named = |leaf: &str| declaration(leaf, serde_json::json!({"Scalar": "Bool"}));
        let load = |file_id: u64, extra: serde_json::Value| {
            let mut translated = serde_json::json!({
                "crate_name": "example_runtime",
                "files": [{"id": file_id, "name": {"Local": "example/src/lib.rs"}}],
                "fun_decls": []
            });
            translated
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let bytes = serde_json::to_vec(&serde_json::json!({
                "charon_version": "test", "has_errors": false, "translated": translated
            }))
            .unwrap();
            majit_charon_reader::Llbc::from_slice(&bytes).unwrap()
        };
        let host = load(
            0,
            serde_json::json!({"fun_decls": [
                at(named("unix_only"), 0, 1),
                at(named("portable"), 1, 5),
                at(named("expanded"), 2, 9),
                at(named("expanded"), 3, 9)
            ]}),
        );
        let sidecar = load(
            0,
            serde_json::json!({
                "target_fun_decls_version": 2,
                "target_decl_dedup": [],
                "target_fun_decls": [
                    at(named("portable"), 0, 5),
                    at(named("wasm_only"), 1, 7),
                    at(named("expanded"), 2, 9)
                ]
            }),
        );
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&sidecar, &mut rows, true);
        assert_eq!(rows.len(), 3);
        let host_decls = host
            .iter_fun_decls()
            .map(|fd| (FunDeclSite::of(&host, fd).expect("site"), fd.def_id))
            .collect();
        bind_target_rows_to_host_decls(&mut rows, host_decls);
        let decls = SymbolicTargetDeclIndexes::from_rows(
            rows,
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        let joined = |def_id| {
            decls
                .lookup_by_id("example_runtime", def_id)
                .map(|hit| hit.0)
        };
        assert_eq!(joined(0), None, "`unix_only` has no target declaration");
        assert_eq!(joined(1), Some("example_runtime::portable"));
        assert_eq!(joined(2), None, "two host declarations share the site");
        assert_eq!(joined(3), None);
        assert!(decls.lookup_by_path("example_runtime::wasm_only").is_some());
    }

    #[test]
    fn native_manifest_collection_is_unchanged() {
        let llbc = artifact(true);
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, false);
        let rows = unique_symbolic_target_decls(rows);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, "example_runtime::portable");
        assert_eq!(rows[1].0, "example_runtime::unix_only");
        assert!(matches!(
            rows[0].1.output,
            pipeline::TyShape::Int {
                signed: true,
                bits: 64,
                pointer_sized: false
            }
        ));
    }

    #[test]
    fn a_function_the_target_manifest_lacks_is_host_only() {
        for host_first in [true, false] {
            let mut functions = HostOnlyFunctions::default();
            functions.absorb(&artifact(!host_first));
            functions.absorb(&artifact(host_first));
            assert_eq!(functions.finish().collect::<Vec<_>>(), ["unix_only"]);
        }
    }

    #[test]
    fn cross_collection_never_falls_back_to_host_declarations() {
        let llbc = artifact(false);
        assert!(llbc.target_fun_decls().is_none());
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, true);
        assert!(rows.is_empty());
    }

    #[test]
    fn inherent_method_key_excludes_trait_impl_methods() {
        let span = serde_json::json!({"data": {
            "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
        }});
        let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
        let meta = |name: Vec<serde_json::Value>| mir_json::item_meta(span.clone(), &name, true);
        let owner_adt = serde_json::json!({
            "Adt": {"id": 0, "builtin": null, "generics": {"types": [], "const_generics": []}}
        });
        let owner_value = serde_json::json!({"Value": [0, owner_adt.clone()]});
        let inherent_impl = serde_json::json!({"Impl": {"Ty": {
            "skip_binder": owner_value.clone(),
            "kind": "InherentImplBlock"
        }}});
        let trait_impl = serde_json::json!({"Impl": {
            "Ty": {"skip_binder": owner_value, "kind": "TraitImpl"},
            "Trait": 0
        }});
        let method = |def_id: u64, impl_seg: serde_json::Value| {
            serde_json::json!({
                "def_id": def_id,
                "item_meta": meta(vec![
                    ident("example_runtime"),
                    impl_seg,
                    ident("foo"),
                ]),
                "signature": {"is_unsafe": false, "inputs": [], "output": {"Scalar": {"Integer": {"Signed": "I64"}}}},
                "body": null
            })
        };
        let bytes = serde_json::to_vec(&serde_json::json!({
            "charon_version": "test",
            "has_errors": false,
            "translated": {
                "crate_name": "example_runtime",
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": meta(vec![ident("example_runtime"), ident("Owner")]),
                    "kind": {"Struct": []}
                }],
                "fun_decls": [method(0, inherent_impl), method(1, trait_impl)]
            }
        }))
        .unwrap();
        let llbc = majit_charon_reader::Llbc::from_slice(&bytes).unwrap();
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, false);
        let rows = unique_symbolic_target_decls(rows);
        let inherent = rows
            .iter()
            .find(|(path, _)| path == "example_runtime::Owner::foo");
        let trait_row = rows
            .iter()
            .find(|(path, _)| path.contains("<Impl>") || path.contains("Trait"));
        assert!(
            inherent.is_some(),
            "inherent Type::method key missing: {rows:?}"
        );
        assert!(
            trait_row.is_some(),
            "trait-impl name_path missing: {rows:?}"
        );
        assert_eq!(rows.len(), 2, "both rows must remain: {rows:?}");
        assert_ne!(inherent.unwrap().0, trait_row.unwrap().0);
    }

    #[test]
    fn graph_identity_stamps_method_generic_instance_and_residual_fundecl() {
        let span = serde_json::json!({"data": {
            "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
        }});
        let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
        let meta = |name: Vec<serde_json::Value>| mir_json::item_meta(span.clone(), &name, true);
        let owner_adt = serde_json::json!({
            "Adt": {"id": 0, "builtin": null, "generics": {"types": [], "const_generics": []}}
        });
        let inherent_impl = serde_json::json!({"Impl": {"Ty": {
            "skip_binder": {"Value": [0, owner_adt]},
            "kind": "InherentImplBlock"
        }}});
        let instantiated = serde_json::json!({"Instantiated": {
            "params": {},
            "skip_binder": {"types": [{"Scalar": "I64"}], "const_generics": []},
            "kind": "Other"
        }});
        let method = serde_json::json!({
            "def_id": 0,
            "item_meta": meta(vec![
                ident("example_runtime"),
                inherent_impl,
                ident("foo"),
            ]),
            "signature": {"is_unsafe": false, "inputs": [], "output": {"Scalar": {"Integer": {"Signed": "I64"}}}},
            "body": null
        });
        let generic_instance = serde_json::json!({
            "def_id": 1,
            "item_meta": meta(vec![
                ident("example_runtime"),
                ident("generic_fn"),
                instantiated,
            ]),
            "generics": {"types": [{"TypeVar": 0}], "const_generics": [], "trait_clauses": []},
            "signature": {"is_unsafe": false, "inputs": [], "output": {"Scalar": {"Integer": {"Signed": "I64"}}}},
            "body": null
        });
        let residual = serde_json::json!({
            "def_id": 2,
            "item_meta": meta(vec![
                ident("example_runtime"),
                ident("residual_callee"),
            ]),
            "signature": {"is_unsafe": false, "inputs": [], "output": {"Scalar": {"Integer": {"Signed": "I64"}}}},
            "body": null
        });
        let bytes = serde_json::to_vec(&serde_json::json!({
            "charon_version": "test",
            "has_errors": false,
            "translated": {
                "crate_name": "example_runtime",
                "files": [{"id": 0, "name": "src/lib.rs"}],
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": meta(vec![ident("example_runtime"), ident("Owner")]),
                    "kind": {"Struct": []}
                }],
                "fun_decls": [method, generic_instance, residual]
            }
        }))
        .unwrap();
        let llbc = majit_charon_reader::Llbc::from_slice(&bytes).unwrap();
        let method_fd = llbc.fn_by_id(0).expect("method FunDecl");
        let generic_fd = llbc.fn_by_id(1).expect("generic instance FunDecl");
        let residual_fd = llbc.fn_by_id(2).expect("residual FunDecl");
        let method_identity = crate::front::mir::graph_identity_of_fun_decl(&llbc, method_fd);
        let generic_identity = crate::front::mir::graph_identity_of_fun_decl(&llbc, generic_fd);
        let residual_identity = crate::front::mir::graph_identity_of_fun_decl(&llbc, residual_fd);
        assert_eq!(method_identity.decl, Some(0));
        assert_eq!(generic_identity.decl, Some(1));
        assert_eq!(residual_identity.decl, Some(2));
        assert_eq!(method_identity.owner_artifact, "example_runtime");
        assert!(
            !generic_identity.instance_args.is_empty(),
            "generic instance must carry concrete args: {generic_identity:?}"
        );

        let method_path =
            crate::parse::CallPath::from_segments(["example_runtime", "Owner", "foo"]);
        let generic_path = crate::parse::CallPath::from_segments(["example_runtime", "generic_fn"]);
        let residual_path =
            crate::parse::CallPath::from_segments(["example_runtime", "residual_callee"]);
        let mut cc = call::CallControl::new();
        cc.register_function_graph(
            method_path.clone(),
            FunctionGraph::new("foo").with_graph_identity(method_identity.clone()),
        );
        cc.register_function_graph(
            generic_path.clone(),
            FunctionGraph::new("generic_fn").with_graph_identity(generic_identity.clone()),
        );
        let _ = cc.get_jitcode(&method_path);
        let _ = cc.get_jitcode(&generic_path);
        let residual_target = CallTarget::function_path(["example_runtime", "residual_callee"])
            .with_fun_decl_id(2)
            .with_graph_identity(residual_identity.clone());
        let _ = cc.fnaddr_binding_for_target(&residual_target);

        let mut collected = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut collected, false);
        let decls = SymbolicTargetDeclIndexes::from_rows(
            collected,
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        let snapshot = call::symbolic_fnaddr_paths_snapshot();
        let wanted = [
            method_path.canonical_key(),
            generic_path.canonical_key(),
            residual_path.canonical_key(),
        ];
        let paths: Vec<(i64, String)> = snapshot
            .into_iter()
            .filter(|(_, path)| {
                wanted
                    .iter()
                    .any(|want| path == want || path.contains(want))
            })
            .collect();
        let targets = symbolic_fnaddr_targets_from(&paths, &cc, &decls);
        let method_row = targets
            .iter()
            .find(|row| row.path == method_path.canonical_key() || row.path.contains("Owner::foo"))
            .expect("method target");
        let generic_row = targets
            .iter()
            .find(|row| row.path == generic_path.canonical_key() || row.path.contains("generic_fn"))
            .expect("generic instance target");
        let residual_row = targets
            .iter()
            .find(|row| {
                row.path == residual_path.canonical_key() || row.path.contains("residual_callee")
            })
            .expect("residual FunDecl target");
        assert_eq!(method_row.identity.decl, Some(0));
        assert!(!method_row.identity.owner_artifact.is_empty());
        assert_eq!(generic_row.identity.decl, Some(1));
        assert!(
            !generic_row.identity.instance_args.is_empty(),
            "generic instance identity args: {:?}",
            generic_row.identity.instance_args
        );
        assert_eq!(
            (
                residual_row.identity.owner_artifact.as_str(),
                residual_row.identity.decl,
                residual_row.identity.instance_args.as_slice(),
            ),
            (
                residual_identity.owner_artifact.as_str(),
                residual_identity.decl,
                residual_identity.instance_args.as_slice(),
            )
        );
        assert!(method_row.decl.is_some(), "method decl by identity");
        assert!(
            generic_row.decl.is_some(),
            "generic instance decl by identity"
        );
        assert!(
            residual_row.decl.is_some(),
            "residual FunDecl decl by identity"
        );
        assert!(!method_row.decl_by_path_fallback);
        assert!(!generic_row.decl_by_path_fallback);
        assert!(!residual_row.decl_by_path_fallback);
    }

    #[test]
    fn path_fallback_join_copies_fundecl_source_identity() {
        let span = serde_json::json!({"data": {
            "file_id": 0, "beg": {"line": 128, "col": 0}, "end": {"line": 134, "col": 1}
        }});
        let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
        let bytes = serde_json::to_vec(&serde_json::json!({
            "charon_version": "test",
            "has_errors": false,
            "translated": {
                "crate_name": "example_runtime",
                "files": [{"id": 0, "name": "pyre/pyre-object/src/buffer.rs"}],
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": mir_json::item_meta(
                        &span,
                        serde_json::json!([
                            ident("example_runtime"),
                            ident("buffer"),
                            ident("has_external_buffer_layout")
                        ]),
                        true,
                    ),
                    "signature": mir_json::signature(serde_json::json!([]), "Bool"),
                    "body": null,
                }],
            },
        }))
        .unwrap();
        let llbc = majit_charon_reader::Llbc::from_slice(&bytes).unwrap();
        let fd = llbc.fn_by_id(0).expect("FunDecl");
        let stamped = crate::front::mir::graph_identity_of_fun_decl(&llbc, fd);
        assert_eq!(
            stamped.owner_source_file.as_deref(),
            Some("pyre/pyre-object/src/buffer.rs")
        );
        assert_eq!(
            stamped.owner_module_path.as_deref(),
            Some(["example_runtime".to_string(), "buffer".to_string()].as_slice())
        );

        let cc = call::CallControl::new();
        let residual_target =
            CallTarget::function_path(["example_runtime", "buffer", "has_external_buffer_layout"]);
        let _ = cc.fnaddr_binding_for_target(&residual_target);

        let mut collected = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut collected, false);
        let decls = SymbolicTargetDeclIndexes::from_rows(
            collected,
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        let snapshot = call::symbolic_fnaddr_paths_snapshot();
        let want = "example_runtime::buffer::has_external_buffer_layout";
        let paths: Vec<(i64, String)> = snapshot
            .into_iter()
            .filter(|(_, path)| path == want || path.ends_with(want))
            .collect();
        let targets = symbolic_fnaddr_targets_from(&paths, &cc, &decls);
        let row = targets
            .iter()
            .find(|row| row.path == want || row.path.ends_with(want))
            .expect("path-fallback target");
        assert!(row.decl_by_path_fallback, "join must miss artefact+def_id");
        assert_eq!(
            row.identity.owner_source_file.as_deref(),
            Some("pyre/pyre-object/src/buffer.rs"),
            "path-fallback copies FunDecl source: {:?}",
            row.identity
        );
        assert_eq!(
            row.identity.owner_module_path.as_deref(),
            Some(["example_runtime".to_string(), "buffer".to_string()].as_slice())
        );
    }

    #[test]
    fn graph_identity_uses_module_item_meta_when_span_has_no_file() {
        let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
        let module_span = serde_json::json!({"data": {
            "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
        }});
        let bytes = serde_json::to_vec(&serde_json::json!({
            "charon_version": "test",
            "has_errors": false,
            "translated": {
                "crate_name": "example_runtime",
                "files": [{"id": 0, "name": "pyre/pyre-object/src/buffer.rs"}],
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": mir_json::item_meta(
                        &module_span,
                        serde_json::json!([ident("example_runtime"), ident("buffer")]),
                        true,
                    ),
                    "kind": {"Struct": []},
                }],
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": mir_json::item_meta(
                        serde_json::json!({"Deduplicated": 99}),
                        serde_json::json!([
                            ident("example_runtime"),
                            ident("buffer"),
                            ident("has_external_buffer_layout")
                        ]),
                        true,
                    ),
                    "signature": mir_json::signature(serde_json::json!([]), "Bool"),
                    "body": null,
                }],
            },
        }))
        .unwrap();
        let llbc = majit_charon_reader::Llbc::from_slice(&bytes).unwrap();
        let fd = llbc.fn_by_id(0).expect("FunDecl");
        let identity = crate::front::mir::graph_identity_of_fun_decl(&llbc, fd);
        assert!(
            llbc.span_data(&fd.item_meta.span).is_none(),
            "FunDecl span must lack a file"
        );
        assert_eq!(
            identity.owner_source_file.as_deref(),
            Some("pyre/pyre-object/src/buffer.rs"),
            "module TypeDecl item_meta supplies the file: {identity:?}"
        );
        assert_eq!(
            identity.owner_module_path.as_deref(),
            Some(["example_runtime".to_string(), "buffer".to_string()].as_slice())
        );
    }

    #[test]
    fn lowered_signature_stamps_residual_only_and_synthetic_helper() {
        let mut cc = call::CallControl::new();

        let mut helper = FunctionGraph::new("c2b_synthetic_helper");
        helper.identity.synthetic = Some("__majit_c2b_synthetic_helper".into());
        helper.identity.owner_artifact = "example_runtime".into();
        let arg = helper.alloc_value_var_with_type(crate::ConcreteType::Signed);
        helper.push_inputarg_var(helper.startblock, arg.clone());
        helper.push_op_with_result_var(
            helper.startblock,
            OpKind::Input {
                name: "n".into(),
                ty: ValueType::Int,
                class_root: None,
                param: Some(crate::model::InputParam::Whole(0)),
            },
            arg,
        );
        helper.set_return(helper.startblock, None);
        let helper_path = crate::parse::CallPath::from_segments(["__majit_c2b_synthetic_helper"]);
        cc.register_function_graph(helper_path.clone(), helper.with_return_type("i64"));
        let _ = cc.get_jitcode(&helper_path);

        let mut caller = FunctionGraph::new("c2b_residual_caller");
        let arg_i = caller.alloc_value_var_with_type(crate::ConcreteType::Signed);
        let arg_r = caller.alloc_value_var_with_type(crate::ConcreteType::GcRef);
        caller.push_inputarg_var(caller.startblock, arg_i.clone());
        caller.push_inputarg_var(caller.startblock, arg_r.clone());
        let residual_target = CallTarget::function_path(["__majit_c2b_residual_only"]);
        let result = caller.alloc_value_var_with_type(crate::ConcreteType::Signed);
        caller.push_op_with_result_var(
            caller.startblock,
            OpKind::Call {
                target: residual_target,
                args: vec![
                    crate::model::LinkArg::Value(arg_i),
                    crate::model::LinkArg::Value(arg_r),
                ],
                result_ty: ValueType::Int,
            },
            result.clone(),
        );
        caller.set_return(caller.startblock, Some(result));
        let config = crate::jtransform::GraphTransformConfig::default();
        let _ = crate::jtransform::Transformer::new(&config)
            .with_callcontrol(&mut cc)
            .transform(&caller);

        let snapshot = call::symbolic_fnaddr_paths_snapshot();
        let wanted = ["__majit_c2b_synthetic_helper", "__majit_c2b_residual_only"];
        let paths: Vec<(i64, String)> = snapshot
            .into_iter()
            .filter(|(_, path)| {
                wanted
                    .iter()
                    .any(|want| path == want || path.ends_with(want))
            })
            .collect();
        let decls = SymbolicTargetDeclIndexes::empty();
        let targets = symbolic_fnaddr_targets_from(&paths, &cc, &decls);
        let helper_row = targets
            .iter()
            .find(|row| row.path.contains("__majit_c2b_synthetic_helper"))
            .expect("synthetic helper target");
        let residual_row = targets
            .iter()
            .find(|row| row.path.contains("__majit_c2b_residual_only"))
            .expect("residual-only target");

        let helper_sig = helper_row
            .lowered
            .as_ref()
            .expect("synthetic helper LoweredSignature");
        assert_eq!(helper_sig.args, vec!['i']);
        assert_eq!(helper_sig.result, 'i');
        assert!(!helper_sig.exception_transformed);
        assert_eq!(
            helper_sig.source_params.as_deref(),
            Some([crate::model::SourceParamSlot::Word { class: 'i' }].as_slice())
        );
        assert_eq!(helper_row.abi.as_deref(), Some("w>w"));
        assert!(!helper_row.abi_by_path_fallback);

        let residual_sig = residual_row
            .lowered
            .as_ref()
            .expect("residual-only LoweredSignature");
        assert_eq!(residual_sig.args, vec!['i', 'r']);
        assert_eq!(residual_sig.result, 'i');
        assert!(residual_sig.source_params.is_none());
        assert_eq!(residual_row.abi.as_deref(), Some("ww>w"));
        assert!(!residual_row.abi_by_path_fallback);
    }

    /// A residual call that names one instance of a generic function mints
    /// that instance's own `getfunctionptr(graph)`. The row keeps the
    /// calldescr and the instance's identity, so an adapter can be planned.
    #[test]
    fn residual_generic_instance_keeps_signature_and_identity() {
        let mut cc = call::CallControl::new();
        let identity = crate::model::GraphIdentity {
            owner_artifact: "example_runtime".into(),
            decl: Some(41),
            instance_args: vec!["example_runtime::Key".into(), "()".into()],
            instance_type_argc: 2,
            ..Default::default()
        };
        let target = CallTarget::function_path(["example_runtime", "resize_generic_instance"])
            .with_graph_identity(identity.clone())
            .with_generic_rust_args(identity.instance_args.clone());

        let mut caller = FunctionGraph::new("resize_generic_caller");
        let table = caller.alloc_value_var_with_type(crate::ConcreteType::GcRef);
        caller.push_inputarg_var(caller.startblock, table.clone());
        caller.push_op_var(
            caller.startblock,
            OpKind::Call {
                target,
                args: vec![crate::model::LinkArg::Value(table)],
                result_ty: ValueType::Void,
            },
            false,
        );
        caller.set_return(caller.startblock, None);
        let config = crate::jtransform::GraphTransformConfig::default();
        let _ = crate::jtransform::Transformer::new(&config)
            .with_callcontrol(&mut cc)
            .transform(&caller);

        let paths: Vec<(i64, String)> = call::symbolic_fnaddr_paths_snapshot()
            .into_iter()
            .filter(|(_, path)| path.contains("resize_generic_instance::<"))
            .collect();
        let targets =
            symbolic_fnaddr_targets_from(&paths, &cc, &SymbolicTargetDeclIndexes::empty());
        let [row] = targets.as_slice() else {
            panic!("one row for the instance, got {targets:?}");
        };
        assert_eq!(row.abi.as_deref(), Some("w>v"));
        assert!(!row.abi_by_path_fallback);
        assert_eq!(row.identity.instance_args, identity.instance_args);
        assert_eq!(row.identity.decl, identity.decl);
    }

    #[test]
    #[should_panic(expected = "invalid target function declaration manifest")]
    fn unsupported_manifest_version_is_rejected() {
        let bytes = serde_json::to_vec(&serde_json::json!({
            "charon_version": "test",
            "has_errors": false,
            "translated": {
                "crate_name": "example_runtime",
                "fun_decls": [],
                "target_fun_decls_version": 3,
                "target_fun_decls": []
            }
        }))
        .unwrap();
        let llbc = majit_charon_reader::Llbc::from_slice(&bytes).unwrap();
        let _ = llbc.target_fun_decls();
    }

    fn foreign_is_decimal_llbc(funcptr_marker: Option<&str>) -> majit_charon_reader::Llbc {
        foreign_is_decimal_llbc_for(
            "fixture",
            funcptr_marker,
            serde_json::json!({"Scalar": "Bool"}),
        )
    }

    fn item_meta(path: &[&str], is_local: bool) -> serde_json::Value {
        mir_json::item_meta(
            serde_json::json!({"data": {
                "file_id": 0,
                "beg": {"line": 1, "col": 0},
                "end": {"line": 1, "col": 1}
            }}),
            path.iter()
                .map(|segment| serde_json::json!({"Ident": [segment, 0]}))
                .collect::<Vec<_>>(),
            is_local,
        )
    }

    fn opaque_fun(
        def_id: u64,
        path: &[&str],
        is_local: bool,
        output: serde_json::Value,
    ) -> serde_json::Value {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": item_meta(path, is_local),
            "signature": mir_json::signature(serde_json::json!([{"Scalar": "Char"}]), &output),
            "body": "Opaque",
        })
    }

    fn foreign_is_decimal_llbc_for(
        crate_name: &str,
        funcptr_marker: Option<&str>,
        output: serde_json::Value,
    ) -> majit_charon_reader::Llbc {
        fun_decl_llbc_for(
            crate_name,
            &["rustpython_unicode", "classify", "is_decimal"],
            false,
            funcptr_marker,
            output,
            &[],
        )
    }

    fn fun_decl_llbc_for(
        crate_name: &str,
        fun_path: &[&str],
        fun_is_local: bool,
        funcptr_marker: Option<&str>,
        output: serde_json::Value,
        extra_funs: &[serde_json::Value],
    ) -> majit_charon_reader::Llbc {
        let empty_generics = mir_json::no_generics();
        let span = serde_json::json!({"data": {
            "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
        }});
        let fun = opaque_fun(0, fun_path, fun_is_local, output);
        let Some(funcptr_marker) = funcptr_marker else {
            let mut fun_decls = vec![fun];
            fun_decls.extend(extra_funs.iter().cloned());
            let bytes = serde_json::to_vec(&mir_json::krate(
                &crate_name,
                serde_json::json!({"fun_decls": fun_decls}),
            ))
            .unwrap();
            return majit_charon_reader::Llbc::from_slice(&bytes).unwrap();
        };
        let fn_ty = serde_json::json!({
            "FnDef": {
                "kind": {"Fun": 0},
                "generics": empty_generics.clone()
            }
        });
        let unit_ptr = serde_json::json!({"RawPtr": [{"Tuple": []}, "Const"]});
        let init = serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta(&[crate_name, "init_elidable_x"], true),
            "signature": mir_json::signature(serde_json::json!([]), unit_ptr.clone()),
            "src": {"GlobalInitializer": {"id": 0}},
            "body": mir_json::unstructured(
                span.clone(),
                0,
                serde_json::json!([{
                            "index": 0,
                            "name": null,
                            "span": span.clone(),
                            "ty": fn_ty.clone()
                        }]),
                serde_json::json!([{
                        "statements": [{
                            "kind": {"Assign": [
                                {"kind": {"Local": 0}, "ty": fn_ty.clone()},
                                {"Use": [{"Const": [{
                                    "FnDef": {
                                        "kind": {"Fun": 0},
                                        "generics": empty_generics.clone()
                                    }
                                }, fn_ty.clone()]}, "No"]}
                            ]},
                            "span": span.clone()
                        }],
                        "terminator": {"span": span, "kind": "Return"}
                    }]),
            ),
        });
        let global = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta(&[crate_name, funcptr_marker], true),
            "global_kind": "NamedConst",
            "ty": unit_ptr.clone(),
            "value": {"Value": [0, [{"Call": [
                {"kind": {"Fun": 1}, "generics": empty_generics},
                []
            ]}, unit_ptr]]}
        });
        let mut fun_decls = vec![fun, init];
        fun_decls.extend(extra_funs.iter().cloned());
        let bytes = serde_json::to_vec(&mir_json::krate(
            &crate_name,
            serde_json::json!({"fun_decls": fun_decls, "global_decls": [global]}),
        ))
        .unwrap();
        majit_charon_reader::Llbc::from_slice(&bytes).unwrap()
    }

    fn registered_row(path: &str) -> Option<(String, pipeline::SymbolicTargetDecl)> {
        let llbc = foreign_is_decimal_llbc(Some("_register_external_function_x"));
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, false);
        unique_symbolic_target_decls(rows)
            .into_iter()
            .find(|(p, _)| p == path)
    }

    #[test]
    fn marked_foreign_fun_decl_is_registered_external_with_fixture_owner() {
        let (path, decl) = registered_row("rustpython_unicode::classify::is_decimal")
            .expect("foreign FunDecl row");
        assert_eq!(path, "rustpython_unicode::classify::is_decimal");
        assert!(!decl.is_local);
        assert!(decl.registered_external);
        assert_eq!(decl.registered_external_owner.as_deref(), Some("fixture"));
    }

    #[test]
    fn unmarked_foreign_fun_decl_is_not_registered_external() {
        let llbc = foreign_is_decimal_llbc(None);
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, false);
        let decl = unique_symbolic_target_decls(rows)
            .into_iter()
            .find(|(path, _)| path == "rustpython_unicode::classify::is_decimal")
            .expect("foreign FunDecl row")
            .1;
        assert!(!decl.is_local);
        assert!(!decl.registered_external);
        assert_eq!(decl.registered_external_owner, None);
    }

    #[test]
    fn elidable_only_foreign_fun_decl_is_not_registered_external() {
        let llbc = foreign_is_decimal_llbc(Some("_callable_elidable_function_x"));
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, false);
        let decl = unique_symbolic_target_decls(rows)
            .into_iter()
            .find(|(path, _)| path == "rustpython_unicode::classify::is_decimal")
            .expect("foreign FunDecl row")
            .1;
        assert!(!decl.is_local);
        assert!(!decl.registered_external);
        assert_eq!(decl.registered_external_owner, None);
    }

    #[test]
    fn merge_keeps_registered_external_from_first_marked_artefact() {
        fn decl(registered: bool, owner: Option<&str>) -> pipeline::SymbolicTargetDecl {
            pipeline::SymbolicTargetDecl {
                public: true,
                is_local: false,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![pipeline::TyShape::Char],
                inputs_copy: Vec::new(),
                output: pipeline::TyShape::Bool,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: None,
                owner_module_path: None,
                registered_external: registered,
                registered_external_owner: owner.map(str::to_string),
                leaves_caller_roots: false,
            }
        }
        let path = "rustpython_unicode::classify::is_decimal";
        let rows = vec![
            CollectedSymbolicDecl {
                path: path.to_string(),
                artifact: "aaa_other".to_string(),
                def_id: Some(0),
                site: None,
                decl: decl(false, None),
                is_local: false,
                output_runs_drop: false,
            },
            CollectedSymbolicDecl {
                path: path.to_string(),
                artifact: "zzz_holder".to_string(),
                def_id: Some(1),
                site: None,
                decl: decl(true, Some("zzz_holder")),
                is_local: false,
                output_runs_drop: false,
            },
        ];
        let unique = unique_symbolic_target_decls(rows.clone());
        assert_eq!(unique.len(), 1);
        assert!(unique[0].1.registered_external);
        assert_eq!(
            unique[0].1.registered_external_owner.as_deref(),
            Some("zzz_holder")
        );
        let indexes = SymbolicTargetDeclIndexes::from_rows(
            rows,
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        let hit = indexes.lookup_by_path(path).expect("merged path");
        assert!(hit.1.registered_external);
        assert_eq!(
            hit.1.registered_external_owner.as_deref(),
            Some("zzz_holder")
        );
    }

    #[test]
    fn id_hit_prefers_registered_external_row_of_matching_path() {
        let path = "rustpython_unicode::classify::is_decimal";
        let bool_out = serde_json::json!({"Scalar": "Bool"});
        let llbc_a = foreign_is_decimal_llbc_for(
            "A",
            Some("_register_external_function_x"),
            bool_out.clone(),
        );
        let llbc_b = foreign_is_decimal_llbc_for("B", None, bool_out);
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc_a, &mut rows, false);
        collect_symbolic_target_decls(&llbc_b, &mut rows, false);
        let decls = SymbolicTargetDeclIndexes::from_rows(
            rows,
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        let id_hit = decls.lookup_by_id("B", 0).expect("B id-hit");
        assert_eq!(id_hit.0, path);
        assert!(!id_hit.1.registered_external);
        let preferred = prefer_registered_external_decl(&decls, id_hit);
        assert!(preferred.1.registered_external);
        assert_eq!(preferred.1.registered_external_owner.as_deref(), Some("A"));

        let llbc_b_mismatch = foreign_is_decimal_llbc_for(
            "B",
            None,
            serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U32"}}}),
        );
        let mut mismatch_rows = Vec::new();
        collect_symbolic_target_decls(&llbc_a, &mut mismatch_rows, false);
        collect_symbolic_target_decls(&llbc_b_mismatch, &mut mismatch_rows, false);
        let mismatch_decls = SymbolicTargetDeclIndexes::from_rows(
            mismatch_rows,
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        let mismatch_hit = mismatch_decls
            .lookup_by_id("B", 0)
            .expect("B mismatch id-hit");
        let kept = prefer_registered_external_decl(&mismatch_decls, mismatch_hit);
        assert!(!kept.1.registered_external);
        assert_eq!(kept.1.registered_external_owner, None);
        assert_eq!(
            kept.1.output,
            pipeline::TyShape::Int {
                signed: false,
                bits: 32,
                pointer_sized: false
            }
        );
    }

    #[test]
    #[should_panic(expected = "registered by both")]
    fn from_rows_rejects_register_external_duplicate_across_artefacts() {
        let bool_out = serde_json::json!({"Scalar": "Bool"});
        let llbc_a = foreign_is_decimal_llbc_for(
            "A",
            Some("_register_external_function_x"),
            bool_out.clone(),
        );
        let llbc_b =
            foreign_is_decimal_llbc_for("B", Some("_register_external_function_x"), bool_out);
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc_a, &mut rows, false);
        collect_symbolic_target_decls(&llbc_b, &mut rows, false);
        let _ = SymbolicTargetDeclIndexes::from_rows(
            rows,
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
    }

    #[test]
    #[should_panic(expected = "registered by both")]
    fn unique_symbolic_target_decls_rejects_register_external_duplicate_across_artefacts() {
        let bool_out = serde_json::json!({"Scalar": "Bool"});
        let llbc_a = foreign_is_decimal_llbc_for(
            "A",
            Some("_register_external_function_x"),
            bool_out.clone(),
        );
        let llbc_b =
            foreign_is_decimal_llbc_for("B", Some("_register_external_function_x"), bool_out);
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc_a, &mut rows, false);
        collect_symbolic_target_decls(&llbc_b, &mut rows, false);
        let _ = unique_symbolic_target_decls(rows);
    }

    #[test]
    fn unmarked_foreign_stripped_path_is_not_registered_external() {
        let bool_out = serde_json::json!({"Scalar": "Bool"});
        let other = opaque_fun(
            2,
            &["other", "rustpython_unicode", "classify", "is_decimal"],
            false,
            bool_out.clone(),
        );
        let llbc = fun_decl_llbc_for(
            "fixture",
            &["rustpython_unicode", "classify", "is_decimal"],
            false,
            Some("_register_external_function_x"),
            bool_out,
            &[other],
        );
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, false);
        let unique = unique_symbolic_target_decls(rows);
        let marked = unique
            .iter()
            .find(|(path, _)| path == "rustpython_unicode::classify::is_decimal")
            .expect("marked foreign FunDecl row");
        let unmarked = unique
            .iter()
            .find(|(path, _)| path == "other::rustpython_unicode::classify::is_decimal")
            .expect("unmarked foreign FunDecl row");
        assert!(marked.1.registered_external);
        assert_eq!(
            marked.1.registered_external_owner.as_deref(),
            Some("fixture")
        );
        assert!(!unmarked.1.registered_external);
        assert_eq!(unmarked.1.registered_external_owner, None);
    }

    /// Artefact `fixture` registering foreign
    /// `rustpython_unicode::classify::is_decimal` beside the unmarked local
    /// `fixture::rustpython_unicode::classify::is_decimal`.
    fn foreign_registration_beside_local_same_stripped_path_llbc() -> majit_charon_reader::Llbc {
        let bool_out = serde_json::json!({"Scalar": "Bool"});
        let local = opaque_fun(
            2,
            &["fixture", "rustpython_unicode", "classify", "is_decimal"],
            true,
            bool_out.clone(),
        );
        fun_decl_llbc_for(
            "fixture",
            &["rustpython_unicode", "classify", "is_decimal"],
            false,
            Some("_register_external_function_x"),
            bool_out,
            &[local],
        )
    }

    #[test]
    fn foreign_registration_does_not_own_local_fn_with_same_stripped_path() {
        let llbc = foreign_registration_beside_local_same_stripped_path_llbc();
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, false);
        let row = |path: &str| {
            rows.iter()
                .find(|row| row.path == path)
                .unwrap_or_else(|| panic!("no row for {path}"))
        };
        let local = row("fixture::rustpython_unicode::classify::is_decimal");
        assert!(local.is_local);
        assert_eq!(local.decl.registered_external_owner, None);
        assert!(!local.decl.registered_external);
        let foreign = row("rustpython_unicode::classify::is_decimal");
        assert!(!foreign.is_local);
        assert!(foreign.decl.registered_external);
        assert_eq!(
            foreign.decl.registered_external_owner.as_deref(),
            Some("fixture")
        );
    }

    #[test]
    fn same_suffix_registrations_in_two_artefacts_are_distinct() {
        let llbc_a = foreign_registration_beside_local_same_stripped_path_llbc();
        let llbc_b = fun_decl_llbc_for(
            "B",
            &["fixture", "rustpython_unicode", "classify", "is_decimal"],
            false,
            Some("_register_external_function_x"),
            serde_json::json!({"Scalar": "Bool"}),
            &[],
        );
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc_a, &mut rows, false);
        collect_symbolic_target_decls(&llbc_b, &mut rows, false);
        let indexes = SymbolicTargetDeclIndexes::from_rows(
            rows,
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
        let owner = |path: &str| {
            indexes
                .by_path
                .iter()
                .map(|&idx| &indexes.entries[idx as usize])
                .find(|(p, _, _)| p == path)
                .unwrap_or_else(|| panic!("no entry for {path}"))
                .1
                .registered_external_owner
                .as_deref()
        };
        assert_eq!(
            owner("rustpython_unicode::classify::is_decimal"),
            Some("fixture")
        );
        assert_eq!(
            owner("fixture::rustpython_unicode::classify::is_decimal"),
            Some("B")
        );
    }

    #[test]
    #[should_panic(expected = "registered by both")]
    fn from_rows_rejects_local_and_foreign_register_external_duplicate() {
        let bool_out = serde_json::json!({"Scalar": "Bool"});
        let llbc_a = fun_decl_llbc_for(
            "A",
            &["a", "f"],
            true,
            Some("_register_external_function_x"),
            bool_out.clone(),
            &[],
        );
        let llbc_b = fun_decl_llbc_for(
            "B",
            &["a", "f"],
            false,
            Some("_register_external_function_x"),
            bool_out,
            &[],
        );
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc_a, &mut rows, false);
        collect_symbolic_target_decls(&llbc_b, &mut rows, false);
        let _ = SymbolicTargetDeclIndexes::from_rows(
            rows,
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        );
    }
}

/// Crate-qualified `Type::method` path when the owner ADT is public.
/// `name_path` renders the Impl segment as `<Impl>`; graphs and adapters
/// spell `Owner::leaf` (`CallPath::for_impl_method`, `getfunctionptr(graph)`).
#[cfg(feature = "mir-frontend")]
fn inherent_method_decl_path(
    llbc: &majit_charon_reader::Llbc,
    fd: &majit_charon_reader::FunDecl,
    type_public: &[(String, bool)],
) -> Option<String> {
    // Trait-impl and trait-default methods keep `name_path()` (`<Impl>` /
    // trait-qualified). `getfunctionptr` binds one graph per callable.
    if fd.item_meta.trait_impl_id().is_some() || fd.is_trait_default() {
        return None;
    }
    let (owner, leaf) = crate::front::mir::impl_method_owner_for_fundecl(llbc, fd)?;
    let root = match fd.item_meta.name.first() {
        Some(majit_charon_reader::ullbc::NameSeg::Ident { ident: (root, _) }) => root.as_str(),
        _ => return None,
    };
    let type_path = format!("{root}::{owner}");
    let public = match type_public.binary_search_by(|(p, _)| p.as_str().cmp(type_path.as_str())) {
        Ok(i) => type_public[i].1,
        Err(_) => false,
    };
    if !public {
        return None;
    }
    Some(format!("{root}::{owner}::{leaf}"))
}

#[cfg(all(test, feature = "mir-frontend"))]
fn unique_symbolic_target_decls(
    rows: Vec<CollectedSymbolicDecl>,
) -> Vec<(String, pipeline::SymbolicTargetDecl)> {
    let mut rows: Vec<(String, pipeline::SymbolicTargetDecl, bool, String)> = rows
        .into_iter()
        .map(|row| (row.path, row.decl, row.is_local, row.artifact))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0).then(a.3.cmp(&b.3)));
    let mut out = Vec::new();
    let mut rest = rows.into_iter().peekable();
    while let Some((path, decl, is_local, _)) = rest.next() {
        let mut group = vec![(decl, is_local)];
        while rest.peek().is_some_and(|(p, _, _, _)| *p == path) {
            let (_, next_decl, next_local, _) = rest.next().expect("peeked");
            group.push((next_decl, next_local));
        }
        if group.len() == 1 {
            let (decl, _) = group.pop().expect("one row");
            out.push((path, decl));
            continue;
        }
        reject_duplicate_register_external_owners(
            &path,
            group.iter().filter_map(|(decl, _)| {
                decl.registered_external_owner
                    .is_some()
                    .then(|| decl.registered_external_owner.as_deref())
            }),
        );
        if let Some((decl, _)) = group
            .iter()
            .find(|(decl, _)| decl.registered_external)
            .cloned()
        {
            out.push((path, decl));
            continue;
        }
        let mut locals = group.into_iter().filter(|(_, local)| *local);
        if let Some((local_decl, _)) = locals.next()
            && locals.next().is_none()
        {
            out.push((path, local_decl));
        }
    }
    out
}

#[cfg(feature = "mir-frontend")]
fn symbolic_target_decl_from(
    fd: &majit_charon_reader::FunDecl,
    llbc: &majit_charon_reader::Llbc,
    copy_owners: &std::collections::BTreeSet<u64>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> pipeline::SymbolicTargetDecl {
    let mut name_rev = fd.item_meta.template_name().rev();
    let _leaf = name_rev.next();
    let is_method = name_rev.next().is_some_and(|seg| seg.is_impl());
    let impl_meta = crate::front::clause_spec::fnaddr_impl_meta(fd, llbc);
    let identity = crate::front::mir::graph_identity_of_fun_decl(llbc, fd);
    let n = fd.signature.inputs.len();
    let tagged = crate::front::mir::tagged_formals_from_dont_look_inside_trampoline(llbc, fd, n);
    let inputs: Vec<pipeline::TyShape> = fd
        .signature
        .inputs
        .iter()
        .enumerate()
        .map(|(i, ty)| {
            let shape = ty_shape_of(ty, llbc, gc_struct_ids);
            if tagged.get(i).copied().unwrap_or(false) {
                wrap_collapsed_raw_ptr_as_tagged_option(shape)
            } else {
                shape
            }
        })
        .collect();
    let inputs_copy: Vec<bool> = fd
        .signature
        .inputs
        .iter()
        .map(|ty| tyref_is_copy(ty, llbc, copy_owners))
        .collect();
    pipeline::SymbolicTargetDecl {
        public: fd.item_meta.attr_info.public,
        is_local: fd.item_meta.is_local,
        is_generic: crate::front::clause_spec::decl_is_generic(fd),
        is_method,
        is_unsafe: fd.signature.is_unsafe,
        inputs,
        inputs_copy,
        output: ty_shape_of(&fd.signature.output, llbc, gc_struct_ids),
        impl_self_ty: impl_meta.impl_self_ty,
        impl_trait: impl_meta.impl_trait,
        impl_type_argc: impl_meta.impl_type_argc,
        owner_source_file: identity.owner_source_file,
        owner_module_path: identity.owner_module_path,
        registered_external: false,
        registered_external_owner: None,
        leaves_caller_roots: {
            let identity = crate::front::mir::scope_owner_identity(llbc, fd);
            llbc.is_stack_leaves_above_fn(&identity) || llbc.is_stack_returns_index_fn(&identity)
        },
    }
}

/// ADT def ids with a Charon `Copy` impl (derive or explicit). Missing
/// trait decls are not Copy: only positive evidence counts.
#[cfg(feature = "mir-frontend")]
fn explicit_copy_owners(llbc: &majit_charon_reader::Llbc) -> std::collections::BTreeSet<u64> {
    let mut owners = std::collections::BTreeSet::new();
    for row in llbc.trait_impls_raw() {
        let Some(impl_trait) = row.get("impl_trait") else {
            continue;
        };
        let Some(decl) = impl_trait
            .get("id")
            .and_then(serde_json::Value::as_u64)
            .and_then(|trait_id| llbc.trait_by_id(trait_id))
        else {
            continue;
        };
        let path = decl.item_meta.name_path_str();
        if path != "core::marker::Copy" && !path.ends_with("::marker::Copy") {
            continue;
        }
        let Some(def_id) = impl_trait
            .get("generics")
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
            .and_then(|owner| copy_impl_self_def_id(llbc, owner))
        else {
            continue;
        };
        owners.insert(def_id);
    }
    owners
}

#[cfg(feature = "mir-frontend")]
fn copy_impl_self_def_id(llbc: &majit_charon_reader::Llbc, ty: &serde_json::Value) -> Option<u64> {
    if let Some(pair) = ty.get("Value").and_then(serde_json::Value::as_array)
        && let Some(body) = pair.get(1)
    {
        return copy_adt_nominal_def_id(body.get("Adt").unwrap_or(body));
    }
    if let Some(id) = ty.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return llbc.dedup_to_adt_def_id(id);
    }
    copy_adt_nominal_def_id(ty.get("Adt").unwrap_or(ty))
}

#[cfg(feature = "mir-frontend")]
fn copy_adt_nominal_def_id(adt: &serde_json::Value) -> Option<u64> {
    let adt = adt.get("Adt").unwrap_or(adt);
    match adt.get("builtin").and_then(serde_json::Value::as_str) {
        None | Some("Box") => adt.get("id").and_then(serde_json::Value::as_u64),
        Some(_) => None,
    }
}

#[cfg(feature = "mir-frontend")]
fn tyref_is_copy(
    ty: &majit_charon_reader::ullbc::TyRef,
    llbc: &majit_charon_reader::Llbc,
    copy_owners: &std::collections::BTreeSet<u64>,
) -> bool {
    ty_json_is_copy(tyref_json(ty, llbc), llbc, copy_owners, 0)
}

/// Whether a returned `value` is, or carries in an `Option` / `Result` /
/// tuple, a record whose drop glue can run a `Drop` impl.
///
/// `ResultConversion::RtypedInstance` copies such a record's fields into a
/// GC shell. The containers with a conversion of their own (`String`,
/// `Vec`, `Wtf8Buf`) are not records and do not count. Nor does a
/// `FrameBox`: `ResultConversion::FrameInstance` releases the handle and
/// hands back the frame it owned, and no shell takes one as a payload.
#[cfg(feature = "mir-frontend")]
fn output_record_runs_drop(
    value: Option<&serde_json::Value>,
    llbc: &majit_charon_reader::Llbc,
    user_drops: &mut memory::gctransform::liveness::UserDropQuery<'_>,
    depth: usize,
) -> bool {
    let Some(value) = value.and_then(|value| json_ty_peel(value, llbc, depth)) else {
        return false;
    };
    let parts = match ty_shape_from_json(Some(value), llbc, depth) {
        shape if codewriter::fnaddr_publication::is_record_adt(&shape) => {
            return !codewriter::fnaddr_publication::is_frame_box_adt(&shape)
                && user_drops.may_run(value);
        }
        pipeline::TyShape::Tuple { .. } => value
            .get("Tuple")
            .or_else(|| value.get("Adt")?.get("generics")?.get("types")),
        pipeline::TyShape::Adt { path, .. }
            if matches!(
                path.as_str(),
                "core::option::Option" | "core::result::Result"
            ) =>
        {
            value
                .get("Adt")
                .and_then(|adt| adt.get("generics")?.get("types"))
        }
        _ => None,
    };
    parts
        .and_then(serde_json::Value::as_array)
        .is_some_and(|parts| {
            parts
                .iter()
                .any(|part| output_record_runs_drop(Some(part), llbc, user_drops, depth + 1))
        })
}

#[cfg(feature = "mir-frontend")]
fn ty_json_is_copy(
    value: Option<&serde_json::Value>,
    llbc: &majit_charon_reader::Llbc,
    copy_owners: &std::collections::BTreeSet<u64>,
    depth: usize,
) -> bool {
    let Some(value) = value else {
        return false;
    };
    if depth > 24 {
        return false;
    }
    if let Some(atom) = value.as_str() {
        return ty_literal_is_copy(atom);
    }
    let Some(obj) = value.as_object() else {
        return false;
    };
    if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return ty_json_is_copy(llbc.dedup_body(id), llbc, copy_owners, depth + 1);
    }
    if let Some(arr) = obj
        .get("Value")
        .or_else(|| obj.get("HashConsedValue"))
        .and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return ty_json_is_copy(Some(&arr[1]), llbc, copy_owners, depth + 1);
    }
    if let Some(scalar) = obj.get("Scalar").or_else(|| obj.get("Literal")) {
        return ty_scalar_is_copy(scalar);
    }
    if let Some(r) = obj.get("Ref") {
        return ty_ref_is_copy(r);
    }
    if obj.get("RawPtr").is_some() {
        return true;
    }
    if let Some(items) = obj.get("Tuple").and_then(serde_json::Value::as_array) {
        return !items.is_empty()
            && items
                .iter()
                .all(|item| ty_json_is_copy(Some(item), llbc, copy_owners, depth + 1));
    }
    if obj.get("Slice").is_some() {
        return false;
    }
    if let Some(items) = obj.get("Array").and_then(serde_json::Value::as_array) {
        return items
            .first()
            .is_some_and(|item| ty_json_is_copy(Some(item), llbc, copy_owners, depth + 1));
    }
    if obj.contains_key("FnPtr") {
        return true;
    }
    if obj.contains_key("DynTrait") || obj.contains_key("TraitType") {
        return false;
    }
    if let Some(adt) = obj.get("Adt").and_then(serde_json::Value::as_object) {
        return adt_json_is_copy(adt, llbc, copy_owners, depth);
    }
    false
}

#[cfg(feature = "mir-frontend")]
fn ty_literal_is_copy(atom: &str) -> bool {
    !matches!(atom, "Str" | "Never")
}

#[cfg(feature = "mir-frontend")]
fn ty_scalar_is_copy(scalar: &serde_json::Value) -> bool {
    if let Some(atom) = scalar.as_str() {
        return ty_literal_is_copy(atom);
    }
    scalar.as_object().is_some()
}

#[cfg(feature = "mir-frontend")]
fn ty_ref_is_copy(r: &serde_json::Value) -> bool {
    let Some(arr) = r.as_array() else {
        return false;
    };
    !arr.get(2)
        .and_then(serde_json::Value::as_str)
        .is_some_and(|kind| kind.eq_ignore_ascii_case("Mut"))
}

#[cfg(feature = "mir-frontend")]
fn adt_json_is_copy(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &majit_charon_reader::Llbc,
    copy_owners: &std::collections::BTreeSet<u64>,
    depth: usize,
) -> bool {
    let args_copy = |types: &[serde_json::Value]| {
        types
            .iter()
            .all(|ty| ty_json_is_copy(Some(ty), llbc, copy_owners, depth + 1))
    };
    let type_args: &[serde_json::Value] = adt
        .get("generics")
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    match adt.get("builtin").and_then(serde_json::Value::as_str) {
        Some("Tuple") => !type_args.is_empty() && args_copy(type_args),
        Some("Array") => type_args
            .first()
            .is_some_and(|ty| ty_json_is_copy(Some(ty), llbc, copy_owners, depth + 1)),
        Some(_) => false,
        None => {
            let Some(def_id) = adt.get("id").and_then(serde_json::Value::as_u64) else {
                return false;
            };
            let path = llbc
                .type_by_id(def_id)
                .map(|td| td.item_meta.name_path())
                .unwrap_or_default();
            let payloads_copy = args_copy(type_args);
            if path == "core::option::Option"
                || path == "core::result::Result"
                || path.ends_with("::option::Option")
                || path.ends_with("::result::Result")
            {
                return payloads_copy;
            }
            copy_owners.contains(&def_id) && payloads_copy
        }
    }
}

#[cfg(feature = "mir-frontend")]
fn wrap_collapsed_raw_ptr_as_tagged_option(shape: pipeline::TyShape) -> pipeline::TyShape {
    if matches!(&shape, pipeline::TyShape::RawPtr { sized: true, .. }) {
        pipeline::TyShape::adt("core::option::Option", vec![shape])
    } else {
        shape
    }
}

fn ty_shape_of(
    ty: &majit_charon_reader::ullbc::TyRef,
    llbc: &majit_charon_reader::Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> pipeline::TyShape {
    ty_shape_from_json_with_gc(tyref_json(ty, llbc), llbc, 0, gc_struct_ids)
}

/// Declared `FUNC` of the function-pointer type `ty`. `None` when `ty` is not a
/// function pointer or takes C varargs.
pub(crate) fn fn_ptr_signature_of(
    ty: &majit_charon_reader::ullbc::TyRef,
    llbc: &majit_charon_reader::Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    error_carrier: ErrorCarrierSpec<'_>,
) -> Option<pipeline::FnPtrSignature> {
    let mut node = tyref_json(ty, llbc)?;
    let func = loop {
        let obj = node.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            node = llbc.dedup_body(id)?;
        } else if let Some(pair) = obj
            .get("Value")
            .or_else(|| obj.get("HashConsedValue"))
            .and_then(serde_json::Value::as_array)
        {
            node = pair.get(1)?;
        } else {
            break obj.get("FnPtr")?.get("skip_binder")?;
        }
    };
    if func.get("is_variadic").and_then(serde_json::Value::as_bool) != Some(false) {
        return None;
    }
    let shape = |ty| ty_shape_from_json_with_gc(Some(ty), llbc, 0, gc_struct_ids);
    let output = func.get("output")?;
    let output_ref: majit_charon_reader::ullbc::TyRef =
        serde_json::from_value(output.clone()).ok()?;
    Some(pipeline::FnPtrSignature {
        abi: func.get("abi")?.as_str()?.to_string(),
        is_unsafe: func.get("is_unsafe")?.as_bool()?,
        inputs: func.get("inputs")?.as_array()?.iter().map(shape).collect(),
        output: fn_ptr_output_shape(&output_ref, llbc, gc_struct_ids),
        exception_transformed: front::result_exc::tyref_is_result_of_carrier(
            &output_ref,
            llbc,
            error_carrier,
        ),
    })
}

/// Result type of a function pointer. A fieldless enum is lowered as its
/// discriminant, which the native ABI returns in the width of the tag.
fn fn_ptr_output_shape(
    ty: &majit_charon_reader::ullbc::TyRef,
    llbc: &majit_charon_reader::Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> pipeline::TyShape {
    match front::mir::fieldless_enum_path(ty, llbc) {
        Some(path) => pipeline::TyShape::FieldlessEnum { path },
        None => ty_shape_of(ty, llbc, gc_struct_ids),
    }
}

/// `FUNC` of a bodyless trait method called through its vtable slot, from the
/// types the call passes and receives.
pub(crate) fn dyn_method_signature_of(
    inputs: &[Option<majit_charon_reader::ullbc::TyRef>],
    output: &majit_charon_reader::ullbc::TyRef,
    llbc: &majit_charon_reader::Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    error_carrier: ErrorCarrierSpec<'_>,
) -> Option<pipeline::FnPtrSignature> {
    let inputs = inputs
        .iter()
        .map(|ty| Some(ty_shape_of(ty.as_ref()?, llbc, gc_struct_ids)))
        .collect::<Option<Vec<_>>>()?;
    Some(with_thin_receiver(pipeline::FnPtrSignature {
        abi: "Rust".to_string(),
        is_unsafe: false,
        inputs,
        output: fn_ptr_output_shape(output, llbc, gc_struct_ids),
        exception_transformed: front::result_exc::tyref_is_result_of_carrier(
            output,
            llbc,
            error_carrier,
        ),
    }))
}

/// A vtable slot holds the method shim: its receiver is the data word of the
/// fat `dyn` pointer the method type names.
pub(crate) fn with_thin_receiver(
    mut signature: pipeline::FnPtrSignature,
) -> pipeline::FnPtrSignature {
    if let Some(
        receiver @ (pipeline::TyShape::Ref { sized: false, .. }
        | pipeline::TyShape::RawPtr { sized: false, .. }),
    ) = signature.inputs.first_mut()
    {
        *receiver = pipeline::TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(pipeline::TyShape::Unit),
        };
    }
    signature
}

fn tyref_json<'a>(
    ty: &'a majit_charon_reader::ullbc::TyRef,
    llbc: &'a majit_charon_reader::Llbc,
) -> Option<&'a serde_json::Value> {
    match ty {
        majit_charon_reader::ullbc::TyRef::Inline { value: (_, v) } => Some(v),
        majit_charon_reader::ullbc::TyRef::Other(v) => Some(v),
        majit_charon_reader::ullbc::TyRef::Dedup { id } => llbc.dedup_body(*id),
    }
}

fn ty_shape_from_json(
    value: Option<&serde_json::Value>,
    llbc: &majit_charon_reader::Llbc,
    depth: usize,
) -> pipeline::TyShape {
    let empty = std::collections::HashSet::new();
    ty_shape_from_json_with_gc(value, llbc, depth, &empty)
}

fn ty_shape_from_json_with_gc(
    value: Option<&serde_json::Value>,
    llbc: &majit_charon_reader::Llbc,
    depth: usize,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> pipeline::TyShape {
    let Some(value) = value else {
        return pipeline::TyShape::Other;
    };
    if depth > 24 {
        return pipeline::TyShape::Other;
    }
    if let Some(atom) = value.as_str() {
        return ty_shape_from_literal(atom, llbc);
    }
    let Some(obj) = value.as_object() else {
        return pipeline::TyShape::Other;
    };
    if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return ty_shape_from_json_with_gc(llbc.dedup_body(id), llbc, depth + 1, gc_struct_ids);
    }
    if let Some(arr) = obj
        .get("Value")
        .or_else(|| obj.get("HashConsedValue"))
        .and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return ty_shape_from_json_with_gc(Some(&arr[1]), llbc, depth + 1, gc_struct_ids);
    }
    if let Some(scalar) = obj.get("Scalar").or_else(|| obj.get("Literal")) {
        return ty_shape_from_scalar(scalar, llbc);
    }
    if let Some(r) = obj.get("Ref") {
        return ty_shape_from_ref(r, llbc, depth, gc_struct_ids);
    }
    if let Some(rp) = obj.get("RawPtr") {
        return ty_shape_from_raw_ptr(rp, llbc, depth, gc_struct_ids);
    }
    if let Some(items) = obj.get("Tuple").and_then(serde_json::Value::as_array) {
        return if items.is_empty() {
            pipeline::TyShape::Unit
        } else {
            pipeline::TyShape::Tuple {
                elems: items
                    .iter()
                    .map(|item| {
                        ty_shape_from_json_with_gc(Some(item), llbc, depth + 1, gc_struct_ids)
                    })
                    .collect(),
            }
        };
    }
    if let Some(items) = obj.get("Slice").and_then(serde_json::Value::as_array) {
        let elem = items
            .first()
            .map(|item| ty_shape_from_json_with_gc(Some(item), llbc, depth + 1, gc_struct_ids))
            .unwrap_or(pipeline::TyShape::Other);
        return pipeline::TyShape::Slice {
            elem: Box::new(elem),
        };
    }
    if let Some(items) = obj.get("Array").and_then(serde_json::Value::as_array) {
        let elem = items
            .first()
            .map(|item| ty_shape_from_json_with_gc(Some(item), llbc, depth + 1, gc_struct_ids))
            .unwrap_or(pipeline::TyShape::Other);
        return pipeline::TyShape::Array {
            elem: Box::new(elem),
        };
    }
    if obj.contains_key("DynTrait") {
        return pipeline::TyShape::Dyn;
    }
    if obj.contains_key("FnPtr") {
        // `history.py` `getkind`: raw `Ptr(FuncType)` is `"int"`.
        return pipeline::TyShape::FnPtr;
    }
    if obj.contains_key("TraitType") {
        return pipeline::TyShape::Other;
    }
    if let Some(var) = obj.get("TypeVar") {
        return ty_shape_from_typevar(var);
    }
    if let Some(adt) = obj.get("Adt").and_then(serde_json::Value::as_object) {
        return ty_shape_from_adt(adt, llbc, depth, gc_struct_ids);
    }
    pipeline::TyShape::Other
}

fn ty_shape_from_scalar(
    scalar: &serde_json::Value,
    llbc: &majit_charon_reader::Llbc,
) -> pipeline::TyShape {
    if let Some(atom) = scalar.as_str() {
        return ty_shape_from_literal(atom, llbc);
    }
    let Some(obj) = scalar.as_object() else {
        return pipeline::TyShape::Other;
    };
    if let Some(int) = obj.get("Integer").and_then(serde_json::Value::as_object) {
        if let Some(kind) = int.get("Signed").and_then(serde_json::Value::as_str) {
            return int_shape(kind, true, pointer_bits(llbc));
        }
        if let Some(kind) = int.get("Unsigned").and_then(serde_json::Value::as_str) {
            return int_shape(kind, false, pointer_bits(llbc));
        }
    }
    if let Some(float) = obj.get("Float").and_then(serde_json::Value::as_str) {
        return float_shape(float);
    }
    pipeline::TyShape::Other
}

fn ty_shape_from_literal(atom: &str, llbc: &majit_charon_reader::Llbc) -> pipeline::TyShape {
    match atom {
        "Bool" => pipeline::TyShape::Bool,
        "Char" => pipeline::TyShape::Char,
        other => {
            let int = int_shape(other, true, pointer_bits(llbc));
            if matches!(int, pipeline::TyShape::Other) {
                float_shape(other)
            } else {
                int
            }
        }
    }
}

fn int_shape(kind: &str, signed_hint: bool, ptr_bits: u32) -> pipeline::TyShape {
    let lower = kind.to_ascii_lowercase();
    let (signed, width) = if let Some(rest) = lower.strip_prefix('i') {
        (true, rest)
    } else if let Some(rest) = lower.strip_prefix('u') {
        (false, rest)
    } else {
        (signed_hint, lower.as_str())
    };
    let pointer_sized = width == "size";
    let bits = if pointer_sized {
        ptr_bits
    } else if let Ok(n) = width.parse::<u32>() {
        n
    } else {
        return pipeline::TyShape::Other;
    };
    pipeline::TyShape::Int {
        signed,
        bits,
        pointer_sized,
    }
}

fn float_shape(kind: &str) -> pipeline::TyShape {
    let bits = match kind {
        "F16" | "f16" => 16,
        "F32" | "f32" => 32,
        "F64" | "f64" => 64,
        "F128" | "f128" => 128,
        _ => return pipeline::TyShape::Other,
    };
    pipeline::TyShape::Float { bits }
}

fn pointer_bits(llbc: &majit_charon_reader::Llbc) -> u32 {
    llbc.target_pointer_size()
        .map(|bytes| u32::from(bytes) * 8)
        .unwrap_or(8 * std::mem::size_of::<usize>() as u32)
}

fn ty_shape_from_ref(
    r: &serde_json::Value,
    llbc: &majit_charon_reader::Llbc,
    depth: usize,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> pipeline::TyShape {
    let Some(arr) = r.as_array() else {
        return pipeline::TyShape::Other;
    };
    let Some(inner) = arr.get(1) else {
        return pipeline::TyShape::Other;
    };
    let mutable = arr
        .get(2)
        .and_then(serde_json::Value::as_str)
        .is_some_and(|kind| kind.eq_ignore_ascii_case("Mut"));
    let sized = !json_ty_is_unsized(inner, llbc, depth + 1);
    if sized {
        // One `Ref` peel: `*const T` stays an address (`ty_shape_from_raw_ptr`).
        let inner_shape = ty_shape_from_json_with_gc(Some(inner), llbc, depth + 1, gc_struct_ids);
        if let Some(path) =
            identity_borrow_pointee_adt_path(inner, &inner_shape, llbc, gc_struct_ids)
        {
            return pipeline::TyShape::BorrowedScalarAdt { mutable, path };
        }
        return pipeline::TyShape::Ref {
            mutable,
            sized: true,
            pointee: Box::new(inner_shape),
        };
    }
    // Unsized: keep slice/str/dyn classification as a full `TyShape` pointee
    // (`lltype.py` `Ptr.TO`).
    pipeline::TyShape::Ref {
        mutable,
        sized: false,
        pointee: Box::new(ty_shape_from_json_with_gc(
            Some(inner),
            llbc,
            depth + 1,
            gc_struct_ids,
        )),
    }
}

/// Depth-0 `TypeVar` index: Bound[0, i], Free i, or a bare integer.
fn ty_shape_from_typevar(var: &serde_json::Value) -> pipeline::TyShape {
    if let Some(index) = var.as_u64() {
        return pipeline::TyShape::TypeVar {
            index: index as usize,
        };
    }
    if let Some(bound) = var.get("Bound").and_then(serde_json::Value::as_array) {
        if bound.first().and_then(serde_json::Value::as_u64) == Some(0)
            && let Some(index) = bound.get(1).and_then(serde_json::Value::as_u64)
        {
            return pipeline::TyShape::TypeVar {
                index: index as usize,
            };
        }
        return pipeline::TyShape::Other;
    }
    if let Some(index) = var.get("Free").and_then(serde_json::Value::as_u64) {
        return pipeline::TyShape::TypeVar {
            index: index as usize,
        };
    }
    pipeline::TyShape::Other
}

fn is_identity_borrow_primitive_scalar(arg: &str) -> bool {
    matches!(
        arg,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "bool"
            | "char"
    )
}

/// Rewrite a sized `&TypeVar` / `&mut TypeVar` to [`TyShape::BorrowedScalarAdt`]
/// when `instance_args[i]` is an identity-lowered ADT or primitive scalar,
/// mark `TypeVar` / `&TypeVar` formals instantiated with a fat-layout ADT
/// as `unsized_pointee_field: true` so `ty_has_fat_native_layout` rejects them,
/// and substitute a by-value `TypeVar` whose instance arg is a generic ADT
/// (`RDict<…>`) so a residual `__inst_` graph can plan an adapter
/// (`getfunctionptr(graph)`). A leaf instance (`String`, `&str`) is `impl
/// Trait` monomorphization: the source item has no type parameters, so a
/// turbofish would be E0107.
/// Bound[0, i] is the Instantiated `generics.types` index (`substituted_signature`).
fn specialize_identity_borrow_typevars(
    decl: &mut pipeline::SymbolicTargetDecl,
    instance_args: &[String],
    instance_type_argc: usize,
    identity_paths: &std::collections::BTreeSet<String>,
    fat_layout_paths: &std::collections::BTreeSet<String>,
) {
    if instance_type_argc == 0 {
        return;
    }
    let type_args = &instance_args[..instance_type_argc.min(instance_args.len())];
    for input in &mut decl.inputs {
        match input {
            pipeline::TyShape::Ref {
                sized: true,
                mutable,
                pointee,
            } => {
                let pipeline::TyShape::TypeVar { index } = pointee.as_ref() else {
                    continue;
                };
                let Some(arg) = type_args.get(*index) else {
                    continue;
                };
                let path = if is_identity_borrow_primitive_scalar(arg) {
                    Some(arg.clone())
                } else {
                    identity_borrow_instance_arg_path(arg, identity_paths)
                };
                if let Some(path) = path {
                    *input = pipeline::TyShape::BorrowedScalarAdt {
                        mutable: *mutable,
                        path,
                    };
                } else if let Some(path) = identity_borrow_instance_arg_path(arg, fat_layout_paths)
                {
                    **pointee = pipeline::TyShape::Adt {
                        path,
                        args: Vec::new(),
                        unsized_pointee_field: true,
                    };
                }
            }
            pipeline::TyShape::TypeVar { index } => {
                let Some(arg) = type_args.get(*index) else {
                    continue;
                };
                if let Some(path) = identity_borrow_instance_arg_path(arg, fat_layout_paths) {
                    *input = pipeline::TyShape::Adt {
                        path,
                        args: Vec::new(),
                        unsized_pointee_field: true,
                    };
                } else {
                    let spelled =
                        crate::codewriter::fnaddr_publication::ty_shape_from_instance_arg(arg);
                    if matches!(&spelled, pipeline::TyShape::Adt { args, .. } if !args.is_empty()) {
                        *input = spelled;
                    }
                }
            }
            _ => {}
        }
    }
}

/// `spec_type_name` of an ADT is `name_path()` plus optional angle args
/// (`spec_adt`). Identity paths are TypeDecl `name_path()` values.
fn identity_borrow_instance_arg_path(
    arg: &str,
    identity_paths: &std::collections::BTreeSet<String>,
) -> Option<String> {
    if identity_paths.contains(arg) {
        return Some(arg.to_string());
    }
    let head = arg.split('<').next()?;
    if head != arg && identity_paths.contains(head) {
        Some(head.to_string())
    } else {
        None
    }
}

#[cfg(feature = "mir-frontend")]
fn collect_identity_borrow_adt_paths(
    llbc: &majit_charon_reader::Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    out: &mut std::collections::BTreeSet<String>,
) {
    for td in llbc.iter_type_decls() {
        if let Some(path) = identity_borrow_adt_decl_path(td, llbc, gc_struct_ids) {
            out.insert(path);
        }
    }
}

#[cfg(feature = "mir-frontend")]
fn collect_fat_layout_adt_paths(
    llbc: &majit_charon_reader::Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    out: &mut std::collections::BTreeSet<String>,
) {
    for td in llbc.iter_type_decls() {
        let path = td.item_meta.name_path();
        if front::mir::spelling_path_is_declared_gc(gc_struct_ids, &path) {
            continue;
        }
        if decl_has_unsized_pointee_field(td, llbc, &[]) {
            out.insert(path);
        }
    }
}

/// `T` of `&T` / `&mut T` when the front end lowers that borrow as identity
/// on T's payload word. Reuses `is_root_scope_class_root`,
/// `type_decl_is_fieldless_enum`, `type_decl_borrow_is_its_integer`,
/// `transparent_scalar_inner_value_for_path`, and
/// `transparent_nonzst_field`. Publication has no `tombstoned`; a RawPtr
/// unique field is the transparent GC-pointer wrapper, while a handle that
/// interns as its own class stores NonNull/Adt
/// (`transparent_deref_target_class`).
fn identity_borrow_pointee_adt_path(
    inner: &serde_json::Value,
    inner_shape: &pipeline::TyShape,
    llbc: &majit_charon_reader::Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<String> {
    let pipeline::TyShape::Adt { path, .. } = inner_shape else {
        return None;
    };
    if crate::front::mir::frame_anchor::is_anchor_path(path) {
        return None;
    }
    if crate::front::mir::is_root_scope_class_root(path) {
        return Some(path.clone());
    }
    identity_borrow_adt_decl_path(json_adt_type_decl(inner, llbc)?, llbc, gc_struct_ids)
}

fn identity_borrow_adt_decl_path(
    decl: &majit_charon_reader::ullbc::TypeDecl,
    llbc: &majit_charon_reader::Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<String> {
    let path = decl.item_meta.name_path();
    if crate::front::mir::frame_anchor::is_anchor_path(&path) {
        return None;
    }
    if crate::front::mir::is_root_scope_class_root(&path) {
        return Some(path);
    }
    if crate::front::mir::type_decl_is_fieldless_enum(decl, llbc) {
        return Some(path);
    }
    if crate::front::mir::type_decl_stores_interior_mut_cell(decl, llbc) {
        return None;
    }
    if crate::front::mir::type_decl_borrow_is_its_integer(decl, llbc, gc_struct_ids) {
        return Some(path);
    }
    if crate::front::mir::transparent_scalar_inner_value_for_path(&path, llbc).is_some() {
        return Some(path);
    }
    let (index, _) = crate::front::mir::transparent_nonzst_field(decl, llbc)?;
    let majit_charon_reader::ullbc::TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let field = fields.get(index)?;
    let field_node = crate::front::mir::tyref_node(&field.ty, llbc)?;
    let field_node =
        crate::front::mir::strip_ty_indirections(field_node, llbc).unwrap_or(field_node);
    if field_node.get("Scalar").is_some() || field_node.get("RawPtr").is_some() {
        Some(path)
    } else {
        None
    }
}

/// Pointee ADT of one `Ref`. A second `Ref` / a `RawPtr` is a real address.
fn json_adt_type_decl<'a>(
    mut v: &'a serde_json::Value,
    llbc: &'a majit_charon_reader::Llbc,
) -> Option<&'a majit_charon_reader::ullbc::TypeDecl> {
    for _ in 0..24 {
        let obj = v.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            v = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj
            .get("Value")
            .or_else(|| obj.get("HashConsedValue"))
            .and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            v = &arr[1];
            continue;
        }
        if obj.get("Ref").is_some() || obj.get("RawPtr").is_some() {
            return None;
        }
        let adt = obj.get("Adt")?.as_object()?;
        let id = crate::front::mir::type_decl_ref_adt_id(adt)?;
        return llbc.type_by_id(id);
    }
    None
}

fn ty_shape_from_raw_ptr(
    rp: &serde_json::Value,
    llbc: &majit_charon_reader::Llbc,
    depth: usize,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> pipeline::TyShape {
    let Some(arr) = rp.as_array() else {
        return pipeline::TyShape::Other;
    };
    let Some(inner) = arr.get(0) else {
        return pipeline::TyShape::Other;
    };
    let mutable = arr
        .get(1)
        .and_then(serde_json::Value::as_str)
        .is_some_and(|kind| kind.eq_ignore_ascii_case("Mut"));
    let sized = !json_ty_is_unsized(inner, llbc, depth + 1);
    let pointee = Box::new(ty_shape_from_json_with_gc(
        Some(inner),
        llbc,
        depth + 1,
        gc_struct_ids,
    ));
    pipeline::TyShape::RawPtr {
        mutable,
        sized,
        pointee,
    }
}

fn json_ty_is_unsized(
    value: &serde_json::Value,
    llbc: &majit_charon_reader::Llbc,
    depth: usize,
) -> bool {
    if depth > 24 {
        return false;
    }
    if let Some(id) = value
        .get("Deduplicated")
        .and_then(serde_json::Value::as_u64)
    {
        return llbc
            .dedup_body(id)
            .is_some_and(|body| json_ty_is_unsized(body, llbc, depth + 1));
    }
    if let Some(arr) = value
        .get("Value")
        .or_else(|| value.get("HashConsedValue"))
        .and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return json_ty_is_unsized(&arr[1], llbc, depth + 1);
    }
    if value.get("Slice").is_some() || value.get("DynTrait").is_some() {
        return true;
    }
    let Some(adt) = value.get("Adt").and_then(serde_json::Value::as_object) else {
        return false;
    };
    if adt
        .get("builtin")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|builtin| builtin == "Str" || builtin == "Slice")
    {
        return true;
    }
    // Nominal ADT: Charon `TypeDecl.ptr_metadata`. `"None"` (or a missing
    // key, deserialized as Null) is a thin pointer; `"Length"`, `{VTable}`,
    // `{InheritFrom}` is a DST. `Wtf8` is a Length newtype around `[u8]`.
    let Some(id) = adt.get("id").and_then(serde_json::Value::as_u64) else {
        return false;
    };
    llbc.type_by_id(id)
        .is_some_and(|decl| adt_ptr_metadata_is_unsized(&decl.ptr_metadata))
}

fn adt_ptr_metadata_is_unsized(meta: &serde_json::Value) -> bool {
    match meta {
        serde_json::Value::Null => false,
        serde_json::Value::String(s) if s == "None" => false,
        _ => true,
    }
}

fn ty_shape_from_adt(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &majit_charon_reader::Llbc,
    depth: usize,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> pipeline::TyShape {
    let args = adt_type_args(adt, llbc, depth, gc_struct_ids);
    match adt.get("builtin").and_then(serde_json::Value::as_str) {
        Some("Tuple") => {
            return if args.is_empty() {
                pipeline::TyShape::Unit
            } else {
                pipeline::TyShape::Tuple { elems: args }
            };
        }
        Some("Str") => return pipeline::TyShape::Str,
        Some("Slice") => {
            return match args.into_iter().next() {
                Some(elem) => pipeline::TyShape::Slice {
                    elem: Box::new(elem),
                },
                None => pipeline::TyShape::Other,
            };
        }
        Some("Array") => {
            return match args.into_iter().next() {
                Some(elem) => pipeline::TyShape::Array {
                    elem: Box::new(elem),
                },
                None => pipeline::TyShape::Other,
            };
        }
        Some(_) => return pipeline::TyShape::Other,
        None => {}
    }
    let path = if let Some(def_id) = adt.get("id").and_then(serde_json::Value::as_u64) {
        if let Some(td) = llbc.type_by_id(def_id) {
            if let majit_charon_reader::ullbc::TypeDeclKind::Alias(aliased) = &td.kind {
                let inner = aliased.get("aliased_ty").unwrap_or(aliased);
                return ty_shape_from_json_with_gc(Some(inner), llbc, depth + 1, gc_struct_ids);
            }
            Some(td.item_meta.name_path())
        } else {
            None
        }
    } else if let Some(path) = adt
        .get("id")
        .and_then(|id| id.get("Path"))
        .and_then(serde_json::Value::as_str)
    {
        Some(path.to_string())
    } else {
        None
    };
    let is_declared_gc = path
        .as_deref()
        .is_some_and(|p| front::mir::spelling_path_is_declared_gc(gc_struct_ids, p));
    let decl_unsized = if is_declared_gc {
        // Declared `GcType` structs (`malloc_typed` / `malloc_typed_stable`,
        // e.g. `ExecutionContext`) live in their exact native Rust layout,
        // never as a 1-word synthetic rtyped GC box.
        false
    } else {
        match adt.get("id").and_then(serde_json::Value::as_u64) {
            Some(id) => llbc
                .type_by_id(id)
                .is_some_and(|decl| decl_has_unsized_pointee_field(decl, llbc, &args)),
            None => false,
        }
    };
    let unsized_pointee_field = decl_unsized || args.iter().any(ty_shape_is_unsized_or_fat_ptr);
    match path {
        Some(path) => pipeline::TyShape::Adt {
            path,
            args,
            unsized_pointee_field,
        },
        None => pipeline::TyShape::Other,
    }
}

fn ty_shape_is_unsized_or_fat_ptr(ty: &pipeline::TyShape) -> bool {
    match ty {
        pipeline::TyShape::Str | pipeline::TyShape::Slice { .. } | pipeline::TyShape::Dyn => true,
        pipeline::TyShape::Ref { sized: false, .. }
        | pipeline::TyShape::RawPtr { sized: false, .. } => true,
        pipeline::TyShape::Tuple { elems } => elems.iter().any(ty_shape_is_unsized_or_fat_ptr),
        _ => false,
    }
}

fn ty_shape_carries_fat_by_value(ty: &pipeline::TyShape) -> bool {
    match ty {
        pipeline::TyShape::Adt {
            unsized_pointee_field: true,
            ..
        } => true,
        pipeline::TyShape::Tuple { elems } => elems.iter().any(ty_shape_carries_fat_by_value),
        _ => false,
    }
}

fn pointer_wrapper_leaf(path: &str) -> bool {
    matches!(
        path.rsplit("::").next().unwrap_or(path),
        "Box" | "Arc" | "Rc" | "Unique" | "NonNull" | "Cow" | "Weak" | "Pin"
    )
}

fn json_ty_peel<'a>(
    value: &'a serde_json::Value,
    llbc: &'a majit_charon_reader::Llbc,
    depth: usize,
) -> Option<&'a serde_json::Value> {
    if depth > 24 {
        return None;
    }
    if let Some(id) = value
        .get("Deduplicated")
        .and_then(serde_json::Value::as_u64)
    {
        return json_ty_peel(llbc.dedup_body(id)?, llbc, depth + 1);
    }
    if let Some(arr) = value
        .get("Value")
        .or_else(|| value.get("HashConsedValue"))
        .and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return json_ty_peel(&arr[1], llbc, depth + 1);
    }
    Some(value)
}

fn json_typevar_index(value: &serde_json::Value) -> Option<usize> {
    let var = value.get("TypeVar")?;
    if let Some(index) = var.as_u64() {
        return Some(index as usize);
    }
    if let Some(bound) = var.get("Bound").and_then(serde_json::Value::as_array) {
        if bound.first().and_then(serde_json::Value::as_u64) == Some(0) {
            return bound
                .get(1)
                .and_then(serde_json::Value::as_u64)
                .map(|index| index as usize);
        }
        return None;
    }
    var.get("Free")
        .and_then(serde_json::Value::as_u64)
        .map(|index| index as usize)
}

fn json_ref_or_ptr_pointee(value: &serde_json::Value) -> Option<&serde_json::Value> {
    if let Some(arr) = value.get("Ref").and_then(serde_json::Value::as_array) {
        return arr.get(1);
    }
    value
        .get("RawPtr")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
}

fn json_value_is_fat_ptr(
    value: &serde_json::Value,
    llbc: &majit_charon_reader::Llbc,
    depth: usize,
) -> bool {
    let Some(value) = json_ty_peel(value, llbc, depth) else {
        return false;
    };
    if let Some(pointee) = json_ref_or_ptr_pointee(value) {
        return json_ty_is_unsized(pointee, llbc, depth + 1);
    }
    let Some(adt) = value.get("Adt").and_then(serde_json::Value::as_object) else {
        return false;
    };
    if !adt_is_pointer_wrapper(adt, llbc) {
        return false;
    }
    let empty = std::collections::HashSet::new();
    adt_type_args(adt, llbc, depth, &empty)
        .iter()
        .any(ty_shape_is_unsized_or_fat_ptr)
}

fn adt_is_pointer_wrapper(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &majit_charon_reader::Llbc,
) -> bool {
    if let Some(id) = adt.get("id").and_then(serde_json::Value::as_u64)
        && let Some(decl) = llbc.type_by_id(id)
    {
        if matches!(
            &decl.src,
            majit_charon_reader::ullbc::TypeDeclSrc::Builtin(Some(name))
                if pointer_wrapper_leaf(name)
        ) {
            return true;
        }
        return pointer_wrapper_leaf(&decl.item_meta.name_path());
    }
    adt.get("id")
        .and_then(|id| id.get("Path"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(pointer_wrapper_leaf)
}

fn decl_has_unsized_pointee_field(
    decl: &majit_charon_reader::ullbc::TypeDecl,
    llbc: &majit_charon_reader::Llbc,
    subst: &[pipeline::TyShape],
) -> bool {
    let key = (decl.def_id, subst.to_vec());
    {
        let memo = front::mir::unsized_pointee_field_memo(llbc);
        let guard = memo.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(&hit) = guard.get(&key) {
            return hit;
        }
    }
    // Result is memoized per (decl id, substitution). The walk starts at
    // depth 0 so the stored bit does not depend on the caller's depth.
    // A re-entrant miss of the same key reads the in-progress `false`, the
    // same cut `seen` uses. Nested `_seen` walks share the parent's `seen` and bypass the memo.
    {
        let memo = front::mir::unsized_pointee_field_memo(llbc);
        let mut guard = memo.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.insert(key.clone(), false);
    }
    let mut seen = Vec::new();
    let result = decl_has_unsized_pointee_field_seen(decl, llbc, subst, 0, &mut seen);
    {
        let memo = front::mir::unsized_pointee_field_memo(llbc);
        let mut guard = memo.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.insert(key, result);
    }
    result
}

fn decl_has_unsized_pointee_field_seen(
    decl: &majit_charon_reader::ullbc::TypeDecl,
    llbc: &majit_charon_reader::Llbc,
    subst: &[pipeline::TyShape],
    depth: usize,
    seen: &mut Vec<u64>,
) -> bool {
    if depth > 24 || seen.contains(&decl.def_id) {
        return false;
    }
    seen.push(decl.def_id);
    let fields: Vec<&majit_charon_reader::ullbc::FieldDecl> = match &decl.kind {
        majit_charon_reader::ullbc::TypeDeclKind::Struct(fields)
        | majit_charon_reader::ullbc::TypeDeclKind::Union(fields) => fields.iter().collect(),
        majit_charon_reader::ullbc::TypeDeclKind::Enum(variants) => variants
            .iter()
            .flat_map(|variant| variant.fields.iter())
            .collect(),
        _ => return false,
    };
    fields.iter().any(|field| {
        let Some(node) = tyref_json(&field.ty, llbc) else {
            return false;
        };
        json_field_carries_fat_layout(node, llbc, subst, depth + 1, seen)
    })
}

fn json_field_carries_fat_layout(
    value: &serde_json::Value,
    llbc: &majit_charon_reader::Llbc,
    subst: &[pipeline::TyShape],
    depth: usize,
    seen: &mut Vec<u64>,
) -> bool {
    if depth > 24 {
        return false;
    }
    let Some(value) = json_ty_peel(value, llbc, depth) else {
        return false;
    };
    if let Some(index) = json_typevar_index(value) {
        return subst.get(index).is_some_and(|ty| {
            ty_shape_is_unsized_or_fat_ptr(ty) || ty_shape_carries_fat_by_value(ty)
        });
    }
    if let Some(pointee) = json_ref_or_ptr_pointee(value) {
        let Some(pointee) = json_ty_peel(pointee, llbc, depth) else {
            return false;
        };
        if let Some(index) = json_typevar_index(pointee) {
            return subst.get(index).is_some_and(ty_shape_is_unsized_or_fat_ptr);
        }
        if json_ty_is_unsized(pointee, llbc, depth + 1) {
            return true;
        }
    } else if json_value_is_fat_ptr(value, llbc, depth) {
        return true;
    }
    let Some(adt) = value.get("Adt").and_then(serde_json::Value::as_object) else {
        return false;
    };
    if adt_is_pointer_wrapper(adt, llbc) {
        let empty = std::collections::HashSet::new();
        return adt_type_args(adt, llbc, depth, &empty)
            .iter()
            .any(ty_shape_is_unsized_or_fat_ptr);
    }
    if let Some(id) = adt.get("id").and_then(serde_json::Value::as_u64)
        && let Some(nested) = llbc.type_by_id(id)
    {
        let empty = std::collections::HashSet::new();
        let nested_args = adt_type_args(adt, llbc, depth, &empty);
        if nested_args.iter().any(ty_shape_carries_fat_by_value)
            || nested_args.iter().any(ty_shape_is_unsized_or_fat_ptr)
        {
            return true;
        }
        return decl_has_unsized_pointee_field_seen(nested, llbc, &nested_args, depth + 1, seen);
    }
    ty_shape_carries_fat_by_value(&ty_shape_from_json(Some(value), llbc, depth + 1))
}

fn adt_type_args(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &majit_charon_reader::Llbc,
    depth: usize,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Vec<pipeline::TyShape> {
    let map_types = |types: &[serde_json::Value]| {
        types
            .iter()
            .map(|ty| ty_shape_from_json_with_gc(Some(ty), llbc, depth + 1, gc_struct_ids))
            .collect()
    };
    if let Some(types) = adt
        .get("generics")
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)
        && !types.is_empty()
    {
        return map_types(types);
    }
    if let Some(types) = adt
        .get("id")
        .and_then(serde_json::Value::as_u64)
        .and_then(|id| llbc.type_by_id(id))
        .and_then(|td| td.item_meta.instantiation())
        .and_then(|inst| inst.get("types"))
        .and_then(serde_json::Value::as_array)
    {
        return map_types(types);
    }
    Vec::new()
}

#[cfg(all(test, feature = "mir-frontend"))]
mod ty_shape_tests {
    use super::ty_shape_from_json;
    use crate::pipeline::TyShape;
    use crate::test_support::mir_json;
    use serde_json::{Value, json};

    const NONNULL: &str = "core::ptr::non_null::NonNull";
    const OPTION: &str = "core::option::Option";

    fn llbc_from_json(v: Value) -> majit_charon_reader::Llbc {
        let bytes = serde_json::to_vec(&v).expect("fixture serializes");
        majit_charon_reader::Llbc::from_slice(&bytes).expect("fixture parses")
    }

    fn empty_llbc() -> majit_charon_reader::Llbc {
        llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": { "crate_name": "c", "fun_decls": [] }
        }))
    }

    fn type_decl(id: u64, name: &str, ptr_metadata: Value) -> Value {
        json!({
            "def_id": id,
            "item_meta": mir_json::item_meta(
                json!({"data": {
                    "file_id": 0,
                    "beg": {"line": 1, "col": 0},
                    "end": {"line": 1, "col": 1}
                }}),
                json!([{"Ident": [name, 0]}]),
                true,
            ),
            "kind": {"Struct": []},
            "ptr_metadata": ptr_metadata,
        })
    }

    fn llbc_with_decl(id: u64, name: &str, ptr_metadata: Value) -> majit_charon_reader::Llbc {
        llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [],
                "type_decls": [type_decl(id, name, ptr_metadata)]
            }
        }))
    }

    fn shape_of(ty: Value) -> TyShape {
        ty_shape_from_json(Some(&ty), &empty_llbc(), 0)
    }

    fn int_ty(signed: bool, kind: &str) -> Value {
        if signed {
            json!({"Scalar": {"Integer": {"Signed": kind}}})
        } else {
            json!({"Scalar": {"Integer": {"Unsigned": kind}}})
        }
    }

    fn raw_ptr(pointee: Value) -> Value {
        json!({"RawPtr": [pointee, "Shared"]})
    }

    fn ref_ty(inner: Value) -> Value {
        json!({"Ref": ["Erased", inner, "Shared"]})
    }

    fn path_adt(path: &str, args: Vec<Value>) -> Value {
        json!({"Adt": {"id": {"Path": path}, "generics": {"types": args}}})
    }

    #[test]
    fn ty_shape_from_json_fn_ptr_is_fnptr() {
        assert!(matches!(
            shape_of(json!({"FnPtr": {"inputs": [], "output": {"Tuple": []}}})),
            TyShape::FnPtr
        ));
        assert!(matches!(
            shape_of(json!({"FnPtr": {"skip_binder": {
                "inputs": [],
                "output": {"Tuple": []}
            }}})),
            TyShape::FnPtr
        ));
    }

    #[test]
    fn ty_shape_int_widths_include_i64_and_128() {
        assert!(matches!(
            shape_of(int_ty(true, "I64")),
            TyShape::Int {
                signed: true,
                bits: 64,
                pointer_sized: false
            }
        ));
        assert!(matches!(
            shape_of(int_ty(true, "I128")),
            TyShape::Int {
                signed: true,
                bits: 128,
                pointer_sized: false
            }
        ));
        assert!(matches!(
            shape_of(int_ty(false, "U128")),
            TyShape::Int {
                signed: false,
                bits: 128,
                pointer_sized: false
            }
        ));
    }

    fn llbc_with_pointer_size(bytes: u8) -> majit_charon_reader::Llbc {
        llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [],
                "target_information": [{
                    "key": "fixture-target",
                    "value": {
                        "target_pointer_size": bytes,
                        "is_little_endian": true
                    }
                }]
            }
        }))
    }

    /// The width of `usize` on the artefact's target does not make it the
    /// fixed-width type of that width.
    #[test]
    fn ty_shape_keeps_pointer_sized_ints_apart_from_fixed_width_ones() {
        for (pointer_bytes, fixed) in [(8u8, ["U64", "I64"]), (4, ["U32", "I32"])] {
            let llbc = llbc_with_pointer_size(pointer_bytes);
            let shapes: Vec<TyShape> = [
                (false, "Usize"),
                (false, fixed[0]),
                (true, "Isize"),
                (true, fixed[1]),
            ]
            .into_iter()
            .map(|(signed, kind)| {
                let shape = ty_shape_from_json(Some(&int_ty(signed, kind)), &llbc, 0);
                assert_eq!(
                    crate::codewriter::fnaddr_publication::intern_owner_of(&TyShape::Tuple {
                        elems: vec![shape.clone()],
                    }),
                    Some(format!("Tuple<{}>", kind.to_ascii_lowercase()))
                );
                assert!(
                    matches!(shape, TyShape::Int { bits, .. } if bits == u32::from(pointer_bytes) * 8),
                    "{shape:?}"
                );
                shape
            })
            .collect();
            for (i, a) in shapes.iter().enumerate() {
                for b in &shapes[i + 1..] {
                    assert_ne!(a, b);
                }
            }
        }
    }

    #[test]
    fn ty_shape_from_ref_records_the_pointee() {
        match shape_of(ref_ty(path_adt("pyre_interpreter::error::PyError", vec![]))) {
            TyShape::Ref { pointee, .. } => assert!(matches!(
                           *pointee,
                           TyShape::Adt { path, args,
            .. }
                               if path == "pyre_interpreter::error::PyError" && args.is_empty()
                       )),
            other => panic!("expected Ref, got {other:?}"),
        }
        match shape_of(ref_ty(int_ty(false, "U8"))) {
            TyShape::Ref { pointee, .. } => assert!(matches!(
                *pointee,
                TyShape::Int {
                    signed: false,
                    bits: 8,
                    pointer_sized: false
                }
            )),
            other => panic!("expected Ref, got {other:?}"),
        }
    }

    #[test]
    fn ty_shape_from_raw_ptr_records_pointee_sizedness() {
        assert!(matches!(
            shape_of(raw_ptr(int_ty(false, "U8"))),
            TyShape::RawPtr {
                mutable: false,
                sized: true,
                ..
            }
        ));
        assert!(matches!(
            shape_of(raw_ptr(json!({"Slice": [int_ty(false, "U8")]}))),
            TyShape::RawPtr {
                mutable: false,
                sized: false,
                ..
            }
        ));
        assert!(matches!(
            shape_of(raw_ptr(json!({"Adt": {"builtin": "Str"}}))),
            TyShape::RawPtr {
                mutable: false,
                sized: false,
                ..
            }
        ));
        assert!(matches!(
            shape_of(raw_ptr(json!({"DynTrait": {}}))),
            TyShape::RawPtr {
                mutable: false,
                sized: false,
                ..
            }
        ));
    }

    fn shared_ref(pointee: Value) -> Value {
        json!({"Ref": ["_", pointee, "Shared"]})
    }

    #[test]
    fn ty_shape_from_ref_records_unsized_pointee_kind() {
        assert!(matches!(
            shape_of(shared_ref(json!({"Slice": [int_ty(false, "U64")]}))),
            TyShape::Ref {
                mutable: false,
                sized: false,
                pointee,
            } if matches!(
                pointee.as_ref(),
                TyShape::Slice { elem }
                    if matches!(
                        elem.as_ref(),
                        TyShape::Int {
                            signed: false,
                            bits: 64,
                            pointer_sized: false
                        }
                    )
            )
        ));
        assert!(matches!(
            shape_of(shared_ref(json!({"Adt": {"builtin": "Str"}}))),
            TyShape::Ref {
                mutable: false,
                sized: false,
                pointee,
            } if matches!(pointee.as_ref(), TyShape::Str)
        ));
        assert!(matches!(
            shape_of(shared_ref(json!({"DynTrait": {}}))),
            TyShape::Ref {
                mutable: false,
                sized: false,
                pointee,
            } if matches!(pointee.as_ref(), TyShape::Dyn)
        ));
        let wtf8 = llbc_with_decl(0, "Wtf8", json!("Length"));
        // Length metadata is a DST: `ty_shape_from_ref` keeps a fat `Ref`
        // (`json_ty_is_unsized`). Identity-borrow classification is the
        // sized arm only, so `&Wtf8` is not `BorrowedScalarAdt`.
        assert!(matches!(
                   ty_shape_from_json(
                       Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Shared"]})),
                       &wtf8,
                       0
                   ),
                   TyShape::Ref {
                       mutable: false,
                       sized: false,
                       pointee,
                   } if matches!(
                       pointee.as_ref(),
                       TyShape::Adt { path, args,
        .. } if path == "Wtf8" && args.is_empty()
                   )
               ));
    }

    /// `rint.py` `IntegerRepr` has no field: the graph of a `Hasher` method
    /// receives the hash value, so its adapter rebuilds the hasher from that
    /// word instead of reading an address out of it.
    #[test]
    fn a_hasher_receiver_is_its_payload_word() {
        let llbc = crate::test_support::load_ullbc(crate::runtime_names::artifacts::OBJECT_ULLBC);
        let no_gc = std::collections::HashSet::new();
        let copy_owners = std::collections::BTreeSet::new();
        let mut seen = std::collections::BTreeSet::new();
        for fd in llbc.iter_fun_decls() {
            let path = fd.item_meta.name_path();
            let Some(method) = ["finish", "write_i64"]
                .into_iter()
                .find(|method| path == format!("pyre_object::dictmultiobject::<Impl>::{method}"))
            else {
                continue;
            };
            let decl = super::symbolic_target_decl_from(fd, llbc, &copy_owners, &no_gc);
            let TyShape::BorrowedScalarAdt { mutable, path } = &decl.inputs[0] else {
                panic!("{path}: {:?}", decl.inputs[0]);
            };
            assert_eq!(*mutable, method == "write_i64", "{path}::{method}");
            seen.insert(format!("{path}::{method}"));
        }
        let expected = ["IntKeyHasher", "ObjectKeyHasher", "StrKeyHasher"]
            .into_iter()
            .flat_map(|hasher| {
                ["finish", "write_i64"]
                    .map(|method| format!("pyre_object::dictmultiobject::{hasher}::{method}"))
            })
            .collect();
        assert_eq!(seen, expected);
    }

    #[test]
    fn ty_shape_from_ref_of_rootscope_is_borrowed_scalar_adt() {
        let llbc = llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "pyre_object",
                "fun_decls": [],
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": mir_json::item_meta(
                        json!({"data": {
                            "file_id": 0,
                            "beg": {"line": 1, "col": 0},
                            "end": {"line": 1, "col": 1}
                        }}),
                        mir_json::idents(&["pyre_object", "gc_roots", "RootScope"]),
                        true,
                    ),
                    "kind": {"Struct": []},
                    "ptr_metadata": "None",
                }],
            },
        }));
        let shared = ty_shape_from_json(
            Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Shared"]})),
            &llbc,
            0,
        );
        assert!(
            matches!(
                shared,
                TyShape::BorrowedScalarAdt { mutable: false, ref path }
                    if path == "pyre_object::gc_roots::RootScope"
            ),
            "{shared:?}"
        );
        let exclusive = ty_shape_from_json(
            Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Mut"]})),
            &llbc,
            0,
        );
        assert!(
            matches!(
                exclusive,
                TyShape::BorrowedScalarAdt { mutable: true, ref path }
                    if path == "pyre_object::gc_roots::RootScope"
            ),
            "{exclusive:?}"
        );
        let other = llbc_with_decl(0, "Thin", json!("None"));
        assert!(matches!(
                   ty_shape_from_json(
                       Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Shared"]})),
                       &other,
                       0
                   ),
                   TyShape::Ref {
                       mutable: false,
                       sized: true,
                       pointee,
                   } if matches!(
                       pointee.as_ref(),
                       TyShape::Adt { path, args,
        .. } if path == "Thin" && args.is_empty()
                   )
               ));
    }

    fn ident_path(segs: &[&str]) -> Value {
        json!(
            segs.iter()
                .map(|seg| json!({"Ident": [seg, 0]}))
                .collect::<Vec<_>>()
        )
    }

    fn item_meta_named(name: Value) -> Value {
        mir_json::item_meta(
            json!({"data": {
                "file_id": 0,
                "beg": {"line": 1, "col": 0},
                "end": {"line": 1, "col": 1}
            }}),
            &name,
            true,
        )
    }

    fn transparent_word_layout() -> Value {
        json!([{
            "key": "fixture-target",
            "value": {
                "size": 8,
                "align": 8,
                "variant_layouts": [{"field_offsets": [0]}],
                "repr": {"repr_algo": "Rust", "transparent": true}
            }
        }])
    }

    #[test]
    fn ty_shape_from_ref_of_transparent_gc_wrapper_is_borrowed_scalar_adt() {
        let llbc = llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "fun_decls": [],
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": item_meta_named(ident_path(&["fixture", "ObjectKey"])),
                    "kind": {"Struct": [{
                        "name": null,
                        "is_positional": true,
                        "ty": {"RawPtr": [
                            {"Scalar": {"Integer": {"Unsigned": "U8"}}},
                            "Mut"
                        ]},
                        "attr_info": null
                    }]},
                    "layout": transparent_word_layout(),
                    "ptr_metadata": "None"
                }]
            }
        }));
        let shared = ty_shape_from_json(
            Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Shared"]})),
            &llbc,
            0,
        );
        assert!(
            matches!(
                shared,
                TyShape::BorrowedScalarAdt { mutable: false, ref path }
                    if path == "fixture::ObjectKey"
            ),
            "{shared:?}"
        );
        let exclusive = ty_shape_from_json(
            Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Mut"]})),
            &llbc,
            0,
        );
        assert!(
            matches!(
                exclusive,
                TyShape::BorrowedScalarAdt { mutable: true, ref path }
                    if path == "fixture::ObjectKey"
            ),
            "{exclusive:?}"
        );
        assert!(matches!(
            ty_shape_from_json(
                Some(&json!({"RawPtr": [{"Adt": {"id": 0}}, "Shared"]})),
                &llbc,
                0
            ),
            TyShape::RawPtr {
                mutable: false,
                sized: true,
                ..
            }
        ));
    }

    /// `finish(&self)` of a hasher receives the hasher word from the jitcode,
    /// so an adapter that reads its register as an address dereferences a
    /// digest.
    #[test]
    fn ty_shape_from_ref_of_plain_integer_newtype_is_borrowed_scalar_adt() {
        let newtype_of = |ty: Value| {
            llbc_from_json(json!({
                "charon_version": "t",
                "has_errors": false,
                "translated": {
                    "crate_name": "fixture",
                    "fun_decls": [],
                    "type_decls": [{
                        "def_id": 0,
                        "item_meta": item_meta_named(ident_path(&["fixture", "KeyHasher"])),
                        "kind": {"Struct": [{
                            "name": null,
                            "is_positional": true,
                            "ty": ty,
                            "attr_info": null
                        }]},
                        "layout": json!([{
                            "key": "fixture-target",
                            "value": {
                                "size": 8,
                                "align": 8,
                                "variant_layouts": [{"field_offsets": [0]}],
                                "repr": {"repr_algo": "Rust", "transparent": false}
                            }
                        }]),
                        "ptr_metadata": "None"
                    }]
                }
            }))
        };
        let integer = newtype_of(json!({"Scalar": {"Integer": {"Unsigned": "U64"}}}));
        for (kind, want_mutable) in [("Shared", false), ("Mut", true)] {
            let shape = ty_shape_from_json(
                Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, kind]})),
                &integer,
                0,
            );
            assert!(
                matches!(
                    shape,
                    TyShape::BorrowedScalarAdt { mutable, ref path }
                        if mutable == want_mutable && path == "fixture::KeyHasher"
                ),
                "{shape:?}"
            );
        }
        // A float payload has no integer representation: the borrow stays an
        // address.
        let float = newtype_of(json!({"Scalar": {"Float": "F64"}}));
        assert!(matches!(
            ty_shape_from_json(
                Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Shared"]})),
                &float,
                0,
            ),
            TyShape::Ref { sized: true, .. }
        ));
    }

    /// `TypeIdCell::get(&self)` receives the address of the static cell, so
    /// an adapter that rebuilds the cell from its register would answer the
    /// low half of that address. A pointer to an object that holds a cell is
    /// still the pointer word.
    #[test]
    fn ty_shape_from_ref_of_a_cell_wrapper_stays_an_address() {
        let decl = |id: u64, path: &[&str], ty: Value| {
            json!({
                "def_id": id,
                "item_meta": item_meta_named(ident_path(path)),
                "kind": {"Struct": [{
                    "name": null,
                    "is_positional": true,
                    "ty": ty,
                    "attr_info": null
                }]},
                "layout": json!([{
                    "key": "fixture-target",
                    "value": {
                        "size": 8,
                        "align": 8,
                        "variant_layouts": [{"field_offsets": [0]}],
                        "repr": {"repr_algo": "Rust", "transparent": true}
                    }
                }]),
                "ptr_metadata": "None"
            })
        };
        let word = json!({"Scalar": {"Integer": {"Unsigned": "U64"}}});
        let adt = |id: u64| json!({"Adt": {"id": id}});
        let llbc = llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "fun_decls": [],
                "type_decls": [
                    decl(0, &["core", "sync", "atomic", "AtomicU64"], word),
                    decl(1, &["fixture", "TypeIdCell"], adt(0)),
                    decl(2, &["fixture", "Object"], adt(0)),
                    decl(3, &["fixture", "ObjectKey"], json!({"RawPtr": [adt(2), "Mut"]})),
                ]
            }
        }));
        let borrow_of =
            |id: u64| ty_shape_from_json(Some(&json!({"Ref": ["_", adt(id), "Shared"]})), &llbc, 0);
        for cell in [0, 1] {
            let shape = borrow_of(cell);
            assert!(
                matches!(shape, TyShape::Ref { sized: true, .. }),
                "{shape:?}"
            );
        }
        let key = borrow_of(3);
        assert!(
            matches!(
                key,
                TyShape::BorrowedScalarAdt { mutable: false, ref path }
                    if path == "fixture::ObjectKey"
            ),
            "{key:?}"
        );
    }

    #[test]
    fn ty_shape_from_ref_of_fieldless_enum_is_borrowed_scalar_adt() {
        let llbc = llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "fun_decls": [],
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": item_meta_named(ident_path(&["fixture", "FieldlessEnum"])),
                    "kind": {"Enum": [
                        {"name": "A", "fields": [], "discriminant": 0, "attr_info": null},
                        {"name": "B", "fields": [], "discriminant": 1, "attr_info": null}
                    ]},
                    "ptr_metadata": "None"
                }]
            }
        }));
        let shared = ty_shape_from_json(
            Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Shared"]})),
            &llbc,
            0,
        );
        assert!(
            matches!(
                shared,
                TyShape::BorrowedScalarAdt { mutable: false, ref path }
                    if path == "fixture::FieldlessEnum"
            ),
            "{shared:?}"
        );
        let exclusive = ty_shape_from_json(
            Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Mut"]})),
            &llbc,
            0,
        );
        assert!(
            matches!(
                exclusive,
                TyShape::BorrowedScalarAdt { mutable: true, ref path }
                    if path == "fixture::FieldlessEnum"
            ),
            "{exclusive:?}"
        );
        assert!(matches!(
            ty_shape_from_json(
                Some(&json!({"RawPtr": [{"Adt": {"id": 0}}, "Shared"]})),
                &llbc,
                0
            ),
            TyShape::RawPtr {
                mutable: false,
                sized: true,
                ..
            }
        ));
    }

    #[test]
    fn ty_shape_from_ref_of_transparent_adt_field_wrapper_stays_address() {
        let llbc = llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "fun_decls": [],
                "type_decls": [
                    {
                        "def_id": 0,
                        "item_meta": item_meta_named(ident_path(&["fixture", "Handle"])),
                        "kind": {"Struct": [{
                            "name": null,
                            "is_positional": true,
                            "ty": {"Adt": {"id": 1}},
                            "attr_info": null
                        }]},
                        "layout": transparent_word_layout(),
                        "ptr_metadata": "None"
                    },
                    {
                        "def_id": 1,
                        "item_meta": item_meta_named(ident_path(&["core", "ptr", "non_null", "NonNull"])),
                        "kind": {"Struct": []},
                        "ptr_metadata": "None"
                    }
                ]
            }
        }));
        let shared = ty_shape_from_json(
            Some(&json!({"Ref": ["_", {"Adt": {"id": 0}}, "Shared"]})),
            &llbc,
            0,
        );
        assert!(
            matches!(
                           shared,
                           TyShape::Ref {
                               mutable: false,
                               sized: true,
                               ref pointee,
                           } if matches!(
                               pointee.as_ref(),
                               TyShape::Adt { path, args,
            .. }
                                   if path == "fixture::Handle" && args.is_empty()
                           )
                       ),
            "{shared:?}"
        );
    }

    #[test]
    fn ty_shape_from_adt_keeps_a_nominal_dst_path() {
        let dst = llbc_with_decl(0, "Dst", json!("Length"));
        let thin = llbc_with_decl(0, "Thin", json!("None"));
        assert!(matches!(
                   ty_shape_from_json(Some(&json!({"Adt": {"id": 0}})), &dst, 0),
                   TyShape::Adt { path, args,
        .. }
                       if path == "Dst" && args.is_empty()
               ));
        assert!(matches!(
                   ty_shape_from_json(Some(&json!({"Adt": {"id": 0}})), &thin, 0),
                   TyShape::Adt { path, args,
        .. }
                       if path == "Thin" && args.is_empty()
               ));
    }

    fn struct_field(ty: Value) -> Value {
        json!({
            "name": null,
            "is_positional": true,
            "ty": ty,
            "attr_info": null
        })
    }

    fn named_struct_decl(id: u64, segs: &[&str], fields: Vec<Value>, ptr_metadata: Value) -> Value {
        json!({
            "def_id": id,
            "item_meta": item_meta_named(ident_path(segs)),
            "kind": {"Struct": fields},
            "ptr_metadata": ptr_metadata
        })
    }

    #[test]
    fn ty_shape_from_adt_sets_unsized_pointee_field_bit() {
        let llbc = llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "fun_decls": [],
                "type_decls": [
                    named_struct_decl(0, &["fixture", "Wtf8"], vec![
                        struct_field(json!({"Adt": {"builtin": "Slice", "generics": {"types": [
                            {"Scalar": {"Integer": {"Unsigned": "U8"}}}
                        ]}}}))
                    ], json!("Length")),
                    named_struct_decl(1, &["fixture", "HolderStr"], vec![
                        struct_field(json!({"Ref": ["_", {"Adt": {"builtin": "Str"}}, "Shared"]}))
                    ], json!("None")),
                    named_struct_decl(2, &["fixture", "HolderSlice"], vec![
                        struct_field(json!({"Ref": ["_", {"Slice": [{"Scalar": {"Integer": {"Unsigned": "U8"}}}]}, "Shared"]}))
                    ], json!("None")),
                    named_struct_decl(3, &["fixture", "HolderWtf8"], vec![
                        struct_field(json!({"Ref": ["_", {"Adt": {"id": 0}}, "Shared"]}))
                    ], json!("None")),
                    named_struct_decl(4, &["fixture", "HolderU64"], vec![
                        struct_field(json!({"Ref": ["_", {"Scalar": {"Integer": {"Unsigned": "U64"}}}, "Shared"]}))
                    ], json!("None")),
                    named_struct_decl(5, &["fixture", "HolderRaw"], vec![
                        struct_field(json!({"RawPtr": [{"Scalar": {"Integer": {"Unsigned": "U8"}}}, "Mut"]}))
                    ], json!("None")),
                    named_struct_decl(6, &["fixture", "Wrapper"], vec![
                        struct_field(json!({"Adt": {"id": 3}}))
                    ], json!("None"))
                ]
            }
        }));
        let bit = |id: u64| match ty_shape_from_json(Some(&json!({"Adt": {"id": id}})), &llbc, 0) {
            TyShape::Adt {
                unsized_pointee_field,
                ..
            } => unsized_pointee_field,
            other => panic!("expected Adt, got {other:?}"),
        };
        assert!(bit(1), "struct holding &str");
        assert!(bit(2), "struct holding &[u8]");
        assert!(bit(3), "struct holding &Wtf8-like DST");
        assert!(!bit(4), "struct holding &u64");
        assert!(!bit(5), "struct holding *mut T");
        assert!(bit(6), "by-value wrapper around fat-field ADT");
        assert!(!bit(0), "DST itself is not a fat-pointer field owner");
    }

    #[test]
    fn ty_shape_declared_gc_struct_is_exempt_from_unsized_pointee_field() {
        let llbc = llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "fun_decls": [],
                "type_decls": [
                    named_struct_decl(0, &["fixture", "HolderDyn"], vec![
                        struct_field(json!({"RawPtr": [{"DynTrait": {}}, "Mut"]}))
                    ], json!("None"))
                ]
            }
        }));
        let ty_node = json!({"Adt": {"id": 0}});
        let plain_bit = match ty_shape_from_json(Some(&ty_node), &llbc, 0) {
            TyShape::Adt {
                unsized_pointee_field,
                ..
            } => unsized_pointee_field,
            other => panic!("expected Adt, got {other:?}"),
        };
        assert!(plain_bit, "non-GC ADT with *mut dyn Trait field is fat");

        let mut gc_struct_ids = std::collections::HashSet::new();
        gc_struct_ids.insert(majit_ir::descr::StructId::from_canonical(
            "fixture::HolderDyn",
        ));
        let gc_bit =
            match super::ty_shape_from_json_with_gc(Some(&ty_node), &llbc, 0, &gc_struct_ids) {
                TyShape::Adt {
                    unsized_pointee_field,
                    ..
                } => unsized_pointee_field,
                other => panic!("expected Adt, got {other:?}"),
            };
        assert!(!gc_bit, "declared GcType ADT lives in native layout");
    }

    #[test]
    fn ty_shape_from_json_records_typevar_index() {
        assert!(matches!(
            shape_of(json!({"TypeVar": {"Bound": [0, 3]}})),
            TyShape::TypeVar { index: 3 }
        ));
        assert!(matches!(
            shape_of(json!({"TypeVar": {"Free": 1}})),
            TyShape::TypeVar { index: 1 }
        ));
        assert!(matches!(
            shape_of(json!({"TypeVar": 0})),
            TyShape::TypeVar { index: 0 }
        ));
        assert!(matches!(
            shape_of(json!({"TypeVar": {"Bound": [1, 0]}})),
            TyShape::Other
        ));
        assert!(matches!(
            shape_of(json!({"Ref": ["_", {"TypeVar": {"Bound": [0, 3]}}, "Shared"]})),
            TyShape::Ref {
                mutable: false,
                sized: true,
                pointee,
            } if matches!(pointee.as_ref(), TyShape::TypeVar { index: 3 })
        ));
        assert!(matches!(
            shape_of(json!({"RawPtr": [{"TypeVar": {"Bound": [0, 3]}}, "Shared"]})),
            TyShape::RawPtr {
                mutable: false,
                sized: true,
                pointee,
            } if matches!(pointee.as_ref(), TyShape::TypeVar { index: 3 })
        ));
    }

    #[test]
    fn specialize_identity_borrow_typevars_uses_the_typevar_index() {
        fn decl_with_q() -> crate::pipeline::SymbolicTargetDecl {
            crate::pipeline::SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: true,
                is_method: true,
                is_unsafe: false,
                inputs: vec![TyShape::Ref {
                    mutable: false,
                    sized: true,
                    pointee: Box::new(TyShape::TypeVar { index: 3 }),
                }],
                inputs_copy: vec![true],
                output: TyShape::Other,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 3,
                owner_source_file: None,
                owner_module_path: None,
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }
        }
        let mut paths = std::collections::BTreeSet::new();
        paths.insert("fixture::BytesKey".into());
        paths.insert("fixture::ObjectKey".into());
        let instance_args = [
            "fixture::BytesKey",
            "*mut fixture::Cell",
            "core::hash::BuildHasherDefault<fixture::Hasher>",
            "fixture::ObjectKey",
        ]
        .map(str::to_string);
        let empty_fat = std::collections::BTreeSet::new();
        let mut decl = decl_with_q();
        super::specialize_identity_borrow_typevars(
            &mut decl,
            &instance_args,
            4,
            &paths,
            &empty_fat,
        );
        assert!(
            matches!(
                &decl.inputs[0],
                TyShape::BorrowedScalarAdt { mutable: false, path }
                    if path == "fixture::ObjectKey"
            ),
            "{:?}",
            decl.inputs[0]
        );

        let str_args = [
            "fixture::ObjectKey",
            "*mut fixture::Cell",
            "core::hash::BuildHasherDefault<fixture::Hasher>",
            "fixture::StrLookupKey",
        ]
        .map(str::to_string);
        let mut decl = decl_with_q();
        super::specialize_identity_borrow_typevars(&mut decl, &str_args, 4, &paths, &empty_fat);
        assert!(
            matches!(
                &decl.inputs[0],
                TyShape::Ref {
                    sized: true,
                    pointee,
                    ..
                } if matches!(pointee.as_ref(), TyShape::TypeVar { index: 3 })
            ),
            "Q is not identity-lowered: {:?}",
            decl.inputs[0]
        );

        let prim_args = [
            "i64",
            "*mut pyre_object::pyobject::PyObject",
            "core::hash::BuildHasherDefault<pyre_object::dictmultiobject::IntKeyHasher>",
            "i64",
        ]
        .map(str::to_string);
        let empty_paths = std::collections::BTreeSet::new();
        let mut prim_decl = decl_with_q();
        super::specialize_identity_borrow_typevars(
            &mut prim_decl,
            &prim_args,
            4,
            &empty_paths,
            &empty_fat,
        );
        assert!(
            matches!(
                &prim_decl.inputs[0],
                TyShape::BorrowedScalarAdt { mutable: false, path }
                    if path == "i64"
            ),
            "primitive scalar &TypeVar must specialize: {:?}",
            prim_decl.inputs[0]
        );

        let mut fat_paths = std::collections::BTreeSet::new();
        fat_paths.insert("pyre_object::celldict::Wtf8Chars".into());
        let wtf8_args = [
            "pyre_object::celldict::StrKey",
            "*mut pyre_object::pyobject::PyObject",
            "core::hash::BuildHasherDefault<pyre_object::dictmultiobject::StrKeyHasher>",
            "pyre_object::celldict::Wtf8Chars",
        ]
        .map(str::to_string);
        let mut fat_ref_decl = decl_with_q();
        super::specialize_identity_borrow_typevars(
            &mut fat_ref_decl,
            &wtf8_args,
            4,
            &empty_paths,
            &fat_paths,
        );
        assert!(
            matches!(
                &fat_ref_decl.inputs[0],
                TyShape::Ref {
                    sized: true,
                    pointee,
                    ..
                } if matches!(
                    pointee.as_ref(),
                    TyShape::Adt {
                        path,
                        unsized_pointee_field: true,
                        ..
                    } if path == "pyre_object::celldict::Wtf8Chars"
                )
            ),
            "fat-layout &TypeVar must specialize to unsized_pointee_field=true: {:?}",
            fat_ref_decl.inputs[0]
        );
        assert!(
            crate::codewriter::fnaddr_publication::ty_has_fat_native_layout(
                &fat_ref_decl.inputs[0]
            )
        );
    }

    #[test]
    fn specialize_by_value_typevar_substitutes_instance_arg() {
        let mut decl = crate::pipeline::SymbolicTargetDecl {
            public: true,
            is_local: true,
            is_generic: true,
            is_method: false,
            is_unsafe: false,
            inputs: vec![
                TyShape::TypeVar { index: 0 },
                TyShape::Int {
                    signed: false,
                    bits: 32,
                    pointer_sized: false,
                },
            ],
            inputs_copy: vec![false, true],
            output: TyShape::Other,
            impl_self_ty: None,
            impl_trait: None,
            impl_type_argc: 0,
            owner_source_file: None,
            owner_module_path: None,
            leaves_caller_roots: false,
            registered_external: false,
            registered_external_owner: None,
        };
        let instance_args = [
            "pyre_object::rordereddict::RDict<pyre_object::dictmultiobject::ObjectKey,(),pyre_object::dictmultiobject::ObjectKeyBuildHasher>"
                .to_string(),
        ];
        let empty = std::collections::BTreeSet::new();
        super::specialize_identity_borrow_typevars(&mut decl, &instance_args, 1, &empty, &empty);
        match &decl.inputs[0] {
            TyShape::Adt { path, args, .. } => {
                assert_eq!(path, "pyre_object::rordereddict::RDict");
                assert_eq!(args.len(), 3, "{args:?}");
                assert!(matches!(args[1], TyShape::Unit), "{args:?}");
            }
            other => panic!("by-value TypeVar must specialize: {other:?}"),
        }
        assert!(matches!(
            decl.inputs[1],
            TyShape::Int {
                signed: false,
                bits: 32,
                pointer_sized: false,
            }
        ));
    }

    #[test]
    fn specialize_by_value_typevar_keeps_leaf_impl_trait_instance() {
        let mut decl = crate::pipeline::SymbolicTargetDecl {
            public: true,
            is_local: true,
            is_generic: true,
            is_method: true,
            is_unsafe: false,
            inputs: vec![TyShape::TypeVar { index: 0 }],
            inputs_copy: vec![false],
            output: TyShape::Other,
            impl_self_ty: None,
            impl_trait: None,
            impl_type_argc: 0,
            owner_source_file: None,
            owner_module_path: None,
            leaves_caller_roots: false,
            registered_external: false,
            registered_external_owner: None,
        };
        let instance_args = ["alloc::string::String".to_string()];
        let empty = std::collections::BTreeSet::new();
        super::specialize_identity_borrow_typevars(&mut decl, &instance_args, 1, &empty, &empty);
        assert!(
            matches!(decl.inputs[0], TyShape::TypeVar { index: 0 }),
            "leaf impl-Trait instance must stay TypeVar: {:?}",
            decl.inputs[0]
        );
    }

    #[test]
    fn ty_shape_nonnull_and_option_args_preserve_pointee_shape() {
        let sized = path_adt(NONNULL, vec![int_ty(false, "U8")]);
        assert!(matches!(
                   shape_of(sized.clone()),
                   TyShape::Adt { path, args,
        .. }
                       if path == NONNULL
                           && matches!(
                               args.as_slice(),
                               [TyShape::Int {
                                   signed: false,
                                   bits: 8,
                                   pointer_sized: false
                               }]
                           )
               ));
        assert!(matches!(
                   shape_of(path_adt(OPTION, vec![sized])),
                   TyShape::Adt { path, args,
        .. }
                       if path == OPTION
                           && matches!(
                               args.as_slice(),
                               [TyShape::Adt { path: inner, args: inner_args,
        .. }]
                                   if inner == NONNULL
                                       && matches!(
                                           inner_args.as_slice(),
                                           [TyShape::Int {
                                               signed: false,
                                               bits: 8,
                                               pointer_sized: false
                                           }]
                                       )
                           )
               ));

        let slice = json!({"Slice": [int_ty(false, "U8")]});
        let unsized_nn = path_adt(NONNULL, vec![slice.clone()]);
        assert!(matches!(
                   shape_of(unsized_nn.clone()),
                   TyShape::Adt { path, args,
        .. }
                       if path == NONNULL
                           && matches!(
                               args.as_slice(),
                               [TyShape::Slice { elem }]
                                   if matches!(
                                       elem.as_ref(),
                                       TyShape::Int {
                                           signed: false,
                                           bits: 8,
                                           pointer_sized: false
                                       }
                                   )
                           )
               ));
        assert!(matches!(
                   shape_of(path_adt(OPTION, vec![unsized_nn])),
                   TyShape::Adt { path, args,
        .. }
                       if path == OPTION
                           && matches!(
                               args.as_slice(),
                               [TyShape::Adt { path: inner, args: inner_args,
        .. }]
                                   if inner == NONNULL
                                       && matches!(inner_args.as_slice(), [TyShape::Slice { .. }])
                           )
               ));

        let dst = llbc_with_decl(0, "Dst", json!("Length"));
        let nn_dst = json!({
            "Adt": {
                "id": {"Path": NONNULL},
                "generics": {"types": [{"Adt": {"id": 0}}]}
            }
        });
        assert!(matches!(
                   ty_shape_from_json(Some(&nn_dst), &dst, 0),
                   TyShape::Adt { path, args,
        .. }
                       if path == NONNULL
                           && matches!(
                               args.as_slice(),
                               [TyShape::Adt { path: inner, .. }] if inner == "Dst"
                           )
               ));
    }

    #[test]
    fn ty_shape_peels_pointer_alias_inside_option() {
        // `type_by_id` indexes `type_decls` by slot, so the alias is
        // slot 0 and the pointee is slot 1 (`Llbc::type_by_id`).
        let alias = json!({
            "def_id": 0,
            "item_meta": mir_json::item_meta(
                json!({"data": {
                    "file_id": 0,
                    "beg": {"line": 1, "col": 0},
                    "end": {"line": 1, "col": 1}
                }}),
                mir_json::idents(&["pyre_object", "pyobject", "PyObjectRef"]),
                true,
            ),
            "kind": {"Alias": {"aliased_ty": {"RawPtr": [{"Adt": {"id": 1}}, "Mut"]}}},
            "ptr_metadata": "None",
        });
        let object = type_decl(1, "PyObject", json!("None"));
        let bytes = serde_json::to_vec(&json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [],
                "type_decls": [alias, object]
            }
        }))
        .expect("fixture serializes");
        let llbc = majit_charon_reader::Llbc::from_slice(&bytes).expect("fixture parses");
        let option_of_alias = path_adt(OPTION, vec![json!({"Adt": {"id": 0}})]);
        let shape = ty_shape_from_json(Some(&option_of_alias), &llbc, 0);
        assert!(
            matches!(
                           &shape,
                           TyShape::Adt { path, args,
            .. }
                               if path == OPTION
                                   && matches!(
                                       args.as_slice(),
                                       [TyShape::RawPtr { sized: true, .. }]
                                   )
                       ),
            "Option<PyObjectRef> peels to Option of RawPtr, got {shape:?}"
        );
    }

    #[test]
    fn wrap_collapsed_raw_ptr_as_tagged_option_is_option_of_rawptr() {
        let shape = TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(TyShape::Other),
        };
        let wrapped = super::wrap_collapsed_raw_ptr_as_tagged_option(shape);
        assert!(
            matches!(
                           &wrapped,
                           TyShape::Adt { path, args,
            .. }
                               if path == OPTION
                                   && matches!(
                                       args.as_slice(),
                                       [TyShape::RawPtr { sized: true, .. }]
                                   )
                       ),
            "collapsed RawPtr becomes Option of RawPtr, got {wrapped:?}"
        );
    }

    #[test]
    fn charon_vec_two_arg_raw_ptr_elem_is_list() {
        // Live `w_tuple_items_copy_as_vec` shape: FunDecl output
        // `Deduplicated 350` whose first *type* `Value` is `Vec<T, Global>`
        // after a layout `Constant` reused the same id. T is
        // `Deduplicated 245` = sized `RawPtr` of the object ADT.
        let mut type_decls = vec![serde_json::Value::Null; 347];
        type_decls[254] = type_decl(254, "PyObject", json!("None"));
        type_decls[343] = json!({
            "def_id": 343,
            "item_meta": mir_json::item_meta(
                json!({"data": {
                    "file_id": 0,
                    "beg": {"line": 1, "col": 0},
                    "end": {"line": 1, "col": 1}
                }}),
                mir_json::idents(&["alloc", "vec", "Vec"]),
                false,
            ),
            "kind": "Opaque",
            "ptr_metadata": "None",
        });
        type_decls[346] = type_decl(346, "Global", json!("None"));
        let llbc = llbc_from_json(json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "pyre_object",
                "fun_decls": [],
                "type_decls": type_decls
            },
            "pad": [
                {"Value": [350, {"Constant": {"Value": [185, [{"Integer": {"Unsigned": ["Usize", "1"]}}, {"Deduplicated": 9}]]}}]},
                {"Value": [186, {"Adt": {"id": 254, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}, "builtin": null}}]},
                {"Value": [245, {"RawPtr": [{"Deduplicated": 186}, "Mut"]}]},
                {"Value": [2, {"Adt": {"id": 346, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}, "builtin": null}}]},
                {"Value": [350, {"Adt": {"id": 343, "generics": {"regions": [], "types": [{"Deduplicated": 245}, {"Deduplicated": 2}], "const_generics": [], "trait_refs": []}, "builtin": null}}]}
            ]
        }));
        let shape = ty_shape_from_json(Some(&json!({"Deduplicated": 350})), &llbc, 0);
        assert!(
            matches!(
                           &shape,
                           TyShape::Adt { path, args,
            .. }
                               if path == "alloc::vec::Vec"
                                   && matches!(
                                       args.first(),
                                       Some(TyShape::RawPtr { sized: true, .. })
                                   )
                       ),
            "Vec<*mut PyObject, Global> shape: {shape:?}"
        );
    }
}

#[cfg(all(test, feature = "mir-frontend"))]
mod fnaddr_copy_tests {
    use super::*;
    use crate::test_support::mir_json;
    use serde_json::json;

    fn item_meta(path: &[&str]) -> serde_json::Value {
        mir_json::item_meta(
            json!({"data": {
                "file_id": 0,
                "beg": {"line": 1, "col": 0},
                "end": {"line": 1, "col": 1}
            }}),
            path.iter()
                .map(|s| json!({"Ident": [s, 0]}))
                .collect::<Vec<_>>(),
            true,
        )
    }

    fn fun_decl(leaf: &str, input: serde_json::Value) -> serde_json::Value {
        json!({
            "def_id": 0,
            "item_meta": item_meta(&["example_runtime", leaf]),
            "signature": {"is_unsafe": false, "inputs": [input], "output": {"Scalar": {"Integer": {"Signed": "I64"}}}},
            "body": null
        })
    }

    fn collect_inputs_copy(
        type_decls: serde_json::Value,
        trait_decls: serde_json::Value,
        trait_impls: serde_json::Value,
        input: serde_json::Value,
    ) -> Vec<bool> {
        let bytes = serde_json::to_vec(&json!({
            "charon_version": "test",
            "has_errors": false,
            "translated": {
                "crate_name": "example_runtime",
                "fun_decls": [fun_decl("take", input)],
                "type_decls": type_decls,
                "trait_decls": trait_decls,
                "trait_impls": trait_impls
            }
        }))
        .unwrap();
        let llbc = majit_charon_reader::Llbc::from_slice(&bytes).unwrap();
        let mut rows = Vec::new();
        collect_symbolic_target_decls(&llbc, &mut rows, false);
        rows.into_iter()
            .find(|row| row.path.ends_with("::take"))
            .expect("take")
            .decl
            .inputs_copy
    }

    #[test]
    fn charon_copy_impl_marks_adt_input_copy() {
        let type_decls = json!([
            {
                "def_id": 0,
                "item_meta": item_meta(&["example_runtime", "ObjectKey"]),
                "kind": {"Struct": []},
                "ptr_metadata": "None"
            }
        ]);
        let trait_decls = json!([
            {
                "def_id": 0,
                "item_meta": item_meta(&["core", "marker", "Copy"])
            }
        ]);
        let trait_impls = json!([{
            "impl_trait": {
                "id": 0,
                "generics": {"types": [{"Value": [1, {"Adt": {"id": 0, "builtin": null}}]}]}
            }
        }]);
        let input = json!({"Adt": {"id": 0, "generics": {"types": []}, "builtin": null}});
        assert_eq!(
            collect_inputs_copy(type_decls, trait_decls, trait_impls, input),
            vec![true]
        );
    }

    /// `Result<Lease, PyError>` whose `Lease` record has, or holds a field
    /// with, a `Drop` impl.
    #[test]
    fn a_returned_record_with_a_drop_impl_is_marked() {
        fn output_runs_drop(drop_owner: Option<u64>, payload: u64) -> bool {
            let adt = |id: u64, types: serde_json::Value| json!({"Adt": {"id": id, "generics": {"types": types}, "builtin": null}});
            let decl = |id: u64, path: &[&str], kind: serde_json::Value| {
                json!({
                    "def_id": id,
                    "item_meta": item_meta(path),
                    "kind": kind,
                    "ptr_metadata": "None"
                })
            };
            let field = |ty: serde_json::Value| {
                json!({
                    "span": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "name": "field",
                    "ty": ty
                })
            };
            let trait_impls = match drop_owner {
                Some(owner) => json!([{
                    "impl_trait": {
                        "id": 0,
                        "generics": {"types": [{"Value": [1, adt(owner, json!([]))]}]}
                    }
                }]),
                None => json!([]),
            };
            let mut take = fun_decl("take", json!({"Scalar": {"Integer": {"Signed": "I64"}}}));
            take["signature"]["output"] =
                adt(0, json!([adt(payload, json!([])), adt(4, json!([]))]));
            let bytes = serde_json::to_vec(&json!({
                "charon_version": "test",
                "has_errors": false,
                "translated": {
                    "crate_name": "example_runtime",
                    "fun_decls": [take],
                    "type_decls": [
                        decl(0, &["core", "result", "Result"], json!({"Enum": []})),
                        decl(1, &["example_runtime", "Lease"], json!({"Struct": []})),
                        decl(
                            2,
                            &["example_runtime", "Holder"],
                            json!({"Struct": [field(adt(1, json!([])))]})
                        ),
                        decl(3, &["alloc", "string", "String"], json!({"Struct": []})),
                        decl(4, &["pyre_interpreter", "error", "PyError"], json!({"Struct": []})),
                        decl(5, &["pyre_interpreter", "pyframe", "FrameBox"], json!({"Struct": []}))
                    ],
                    "trait_decls": [{
                        "def_id": 0,
                        "item_meta": item_meta(&["core", "ops", "drop", "Drop"])
                    }],
                    "trait_impls": trait_impls
                }
            }))
            .unwrap();
            let llbc = majit_charon_reader::Llbc::from_slice(&bytes).unwrap();
            let mut rows = Vec::new();
            collect_symbolic_target_decls(&llbc, &mut rows, false);
            rows.into_iter()
                .find(|row| row.path.ends_with("::take"))
                .expect("take")
                .output_runs_drop
        }
        assert!(output_runs_drop(Some(1), 1), "the record's own impl");
        assert!(output_runs_drop(Some(1), 2), "a field's impl");
        assert!(!output_runs_drop(None, 1), "no impl");
        assert!(!output_runs_drop(Some(4), 1), "the error is not a record");
        assert!(
            !output_runs_drop(Some(3), 3),
            "an owned string has a conversion of its own"
        );
        assert!(
            !output_runs_drop(Some(5), 5),
            "a frame handle has a conversion of its own"
        );
    }

    /// `graphanalyze.py` `DependencyTracker`: two types that hold each other
    /// get one answer, whichever is asked first. `Node` holds an `Edge` list
    /// and the only destructor; `Edge` holds a `Node` list.
    #[test]
    fn types_of_a_cycle_share_the_drop_answer() {
        let adt = |id: u64, types: serde_json::Value| json!({"Adt": {"id": id, "generics": {"types": types}, "builtin": null}});
        let node = json!({"Value": [11, adt(1, json!([]))]});
        let edge = json!({"Value": [12, adt(2, json!([]))]});
        let decl = |id: u64, name: &str, kind: serde_json::Value| {
            json!({
                "def_id": id,
                "item_meta": item_meta(&["example_runtime", name]),
                "kind": kind,
                "ptr_metadata": "None"
            })
        };
        let field = |ty: serde_json::Value| {
            json!({
                "span": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "name": "field",
                "ty": ty
            })
        };
        let bytes = serde_json::to_vec(&json!({
            "charon_version": "test",
            "has_errors": false,
            "translated": {
                "crate_name": "example_runtime",
                "fun_decls": [],
                "type_decls": [
                    decl(0, "List", json!("Opaque")),
                    decl(1, "Node", json!({"Struct": [
                        field(adt(0, json!([edge]))),
                        field(adt(3, json!([])))
                    ]})),
                    decl(2, "Edge", json!({"Struct": [field(adt(0, json!([node])))]})),
                    decl(3, "Leaf", json!({"Struct": []})),
                ],
                "trait_decls": [{
                    "def_id": 0,
                    "item_meta": item_meta(&["core", "ops", "drop", "Drop"])
                }],
                "trait_impls": [{
                    "impl_trait": {
                        "id": 0,
                        "generics": {"types": [{"Value": [13, adt(3, json!([]))]}]}
                    }
                }]
            }
        }))
        .unwrap();
        let llbc = majit_charon_reader::Llbc::from_slice(&bytes).unwrap();
        for order in [[&node, &edge], [&edge, &node]] {
            let mut query = memory::gctransform::liveness::UserDropQuery::new(&llbc);
            assert_eq!(order.map(|ty| query.may_run(ty)), [true, true]);
        }
    }

    #[test]
    fn missing_copy_impl_is_not_copy() {
        let type_decls = json!([
            {
                "def_id": 0,
                "item_meta": item_meta(&["example_runtime", "SetUpdateError"]),
                "kind": {"Enum": []},
                "ptr_metadata": "None"
            }
        ]);
        let input = json!({"Adt": {"id": 0, "generics": {"types": []}, "builtin": null}});
        assert_eq!(
            collect_inputs_copy(type_decls, json!([]), json!([]), input),
            vec![false]
        );
    }

    #[test]
    fn option_of_copy_payload_is_copy_without_core_impl() {
        let mut type_decls = vec![serde_json::Value::Null; 2];
        type_decls[1] = json!({
            "def_id": 1,
            "item_meta": item_meta(&["core", "option", "Option"]),
            "kind": "Opaque",
            "ptr_metadata": "None"
        });
        let input = json!({
            "Adt": {
                "id": 1,
                "generics": {"types": [{"Scalar": {"Integer": {"Unsigned": "Usize"}}}]},
                "builtin": null
            }
        });
        assert_eq!(
            collect_inputs_copy(json!(type_decls), json!([]), json!([]), input),
            vec![true]
        );
    }
}

/// `make_virtualizable_infos` constructor closure type — mirrors the
/// upstream `VirtualizableInfo(self, VTYPEPTR)` call (warmspot.py).
/// `(jd_idx, vtypeptr_token, cpu) -> Option<handle>`.  Hosts that own a
/// runtime `VirtualizableInfo` impl supply the constructor here.  `cpu`
/// is the `CallControl` analog of `self` in that constructor, used for
/// `cpu.arraydescrof`.
pub type VirtualizableInfoFactory<'a> = dyn Fn(usize, &str, &call::CallControl) -> Option<std::sync::Arc<dyn call::VirtualizableInfoHandle>>
    + 'a;

/// Optional binding table from macro-generated helper path
/// (`module_path!()::helper_name`) to the compiled trace-call address.
///
/// `#[jit_module]::__majit_helper_trace_fnaddrs()` produces this shape.
/// `analyze_pipeline_from_module_paths` strips the crate-name prefix and binds
/// both canonical aliases (`helpers::foo` and `crate::helpers::foo`) on
/// `CallControl` before `get_jitcode()` / `jtransform` query fnaddrs.
pub type FnAddrBindings<'a> = [(&'a str, i64)];

/// Structured binding table for impl-method helpers.  Each entry is
/// `(module_path_with_crate, impl_type_as_written, method_name, fnaddr)`.
/// The codewriter applies the
/// `CallControl::register_macro_impl_helper_trace_fnaddr` qualification
/// rule — bare types get the module prefix (minus crate
/// name) prepended, qualified types are kept verbatim — before storing
/// the canonical `[impl_type_joined, method]` 2-segment CallPath.
///
/// `#[jit_module]::__majit_helper_impl_trace_fnaddrs()` produces this
/// shape and `analyze_pipeline_from_module_paths` feeds it through
/// `CallControl::register_macro_impl_helper_trace_fnaddr`.
pub type ImplFnAddrBindings<'a> = [(&'a str, &'a str, &'a str, i64)];

/// Identity of the interpreter's fallible-return carrier — the `E` of the
/// `Result<T, E>` that [`front::result_exc`] lowers into exception edges.
///
/// That pass is otherwise carrier-agnostic graph surgery; these four fields
/// are the whole of what names one interpreter's error type.  The consumer
/// supplies its own the way `PipelineConfig::register_trait_families` takes
/// a consumer's trait names.  There is no default identity to fall back on:
/// see the [`Default`] impl.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorCarrierSpec<'a> {
    /// Qualified ADT path of `E`, compared after peeling
    /// [`Self::carrier_wrappers`].
    pub carrier_path: &'a str,
    /// Classdef of the raised object: the handle's `Deref::Target`.
    /// Empty: the handle [`Self::carrier_path`] is itself the class.
    /// Result matching still uses [`Self::carrier_path`].
    pub carrier_class: &'a str,
    /// ADT paths to peel off `E` before that compare, each read through the
    /// wrapper's own first type argument.  Applied outermost-first and at
    /// most once per entry, so `&["alloc::boxed::Box"]` takes
    /// `Box<InterpError>` to `InterpError`.  Empty for a bare carrier.
    pub carrier_wrappers: &'a [&'a str],
    /// Free function materialising a raised carrier into the runtime
    /// exception value (`BH_LAST_EXC_VALUE`'s domain), emitted by the
    /// codewriter at every raise of the carrier
    /// (`codewriter::error_carrier_edges`).  `None` when the carrier already
    /// *is* one such value — a single owned word needs no materialisation
    /// and the raise stores it unchanged.
    pub to_exc_object: Option<&'a [&'a str]>,
    /// The inverse, `(receiver_root, method)`, emitted where a handler
    /// catches the carrier.  `None` for the same reason and with the same
    /// effect as on [`Self::to_exc_object`].
    pub from_exc_object: Option<(&'a str, &'a str)>,
}

/// No carrier declared.
///
/// This layer ships none: naming one interpreter's error type here is the
/// thing the spec exists to undo, and it is also the boundary this subtree
/// keeps against a consumer's object model. A pipeline that has not named a
/// carrier has no `Result` to lower, so an empty `carrier_path` matches no
/// ADT and [`front::result_exc`] leaves every graph alone — the same outcome
/// as running with the pass switched off, rather than a silently different
/// interpreter's shape.
impl Default for ErrorCarrierSpec<'_> {
    fn default() -> Self {
        Self {
            carrier_path: "",
            carrier_class: "",
            carrier_wrappers: &[],
            to_exc_object: None,
            from_exc_object: None,
        }
    }
}

impl ErrorCarrierSpec<'_> {
    /// Classdef key of the raised object. [`Self::carrier_class`] when
    /// named, otherwise the handle [`Self::carrier_path`].
    pub fn classdef_path(&self) -> &str {
        if self.carrier_class.is_empty() {
            self.carrier_path
        } else {
            self.carrier_class
        }
    }
}

/// Owned mirror of [`ErrorCarrierSpec`], for a holder that outlives the
/// caller frame the spec borrows from: a demanded body has to lower with the
/// spec the whole-program pass used, and the codewriter's representation of
/// the carrier's exception edges reads it after the front has returned.
#[derive(Debug, Default, Clone)]
pub struct OwnedErrorCarrierSpec {
    pub carrier_path: String,
    pub carrier_class: String,
    pub carrier_wrappers: Vec<String>,
    pub to_exc_object: Option<Vec<String>>,
    pub from_exc_object: Option<(String, String)>,
}

impl OwnedErrorCarrierSpec {
    pub fn own(spec: ErrorCarrierSpec<'_>) -> Self {
        let own_path = |segments: &[&str]| -> Vec<String> {
            segments.iter().map(|s| (*s).to_string()).collect()
        };
        Self {
            carrier_path: spec.carrier_path.to_string(),
            carrier_class: spec.carrier_class.to_string(),
            carrier_wrappers: own_path(spec.carrier_wrappers),
            to_exc_object: spec.to_exc_object.map(own_path),
            from_exc_object: spec
                .from_exc_object
                .map(|(receiver, method)| (receiver.to_string(), method.to_string())),
        }
    }
}

/// The value bank a [`ScalarFieldStore`] writes.
///
/// Only the two scalar banks are spellable: this boundary exists for a field
/// the callee borrows as a Rust `&mut` primitive, and a reference is not one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarBank {
    Int,
    Float,
}

/// A consumer function whose whole effect is one scalar field store —
/// `(target, value) -> ()`, writing `value` into one field of the object
/// `target` points at.
///
/// The lowering cannot reach such a store by descending into the callee: the
/// body borrows a Rust `&mut i64` / `&mut f64` into the field, and a pointer
/// to a primitive has no low-level repr here, while rebuilding the container
/// around it would allocate over a field that is inline. So the consumer
/// names the boundary and the call lowers to the `setfield_gc_<bank>` the
/// body performs.
///
/// Declared here rather than matched by name inside the lowering for the
/// reason [`ErrorCarrierSpec`] gives: naming one interpreter's functions in
/// this layer is what the spec exists to undo. This layer ships none.
#[derive(Debug, Clone, Copy)]
pub struct ScalarFieldStore<'a> {
    /// The function's qualified path, spelled as `item_meta.name_path()`
    /// does — the same string the callee-side gates compare against.
    pub function_path: &'a str,
    /// Crate-stripped owner root of the written field: the
    /// variant-qualified `module::Enum::Variant` for a variant payload, or
    /// `module::Struct` for a plain field. The same key the layout pass
    /// installs, so the emitted descr matches the one a `target.field = v`
    /// assignment in the consumer's own source would carry.
    pub owner_root: &'a str,
    /// The field's name within that owner, `__pos_<N>` for a positional one.
    pub field: &'a str,
    /// Which bank the stored scalar belongs to.
    pub bank: ScalarBank,
}

/// One constant argument of a `specialize:memo` MemoTable row
/// (`specialize.py` `MemoTable(funcdesc, args, value)`). Encoder
/// spellings are injective across kinds: `s<len>:<str>`, `i<decimal>`,
/// `b0`/`b1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoArg<'a> {
    Str(&'a str),
    Int(i128),
    Bool(bool),
}

/// Meaning of a `HostStaticAddrs::refs` row. A static resolves to exactly
/// one of the two, decided by this kind, never by which lowering rule
/// matches first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StaticRefKind {
    /// The row value is the payload the cell holds (`OnceLock` /
    /// `FnPtrCell`); `get_or_init` on it aliases that payload.
    #[default]
    Payload,
    /// The row value is the object's own address (the cell/static
    /// identity). A memo receiver uses this kind.
    Identity,
}

/// One `HostStaticAddrs::memo` row: `(callee, receiver, args, result,
/// encoded pairing name)`. Callee is the FunDecl hint key the
/// `specialize:memo` hint is attached to.
pub type MemoRow<'a> = (&'a str, &'a str, &'a [MemoArg<'a>], i64, &'a str);

/// Host-supplied addresses of prebuilt object-space singletons that pyre
/// source carries through the flowgraph as opaque `LOAD_GLOBAL`
/// constants (the static `PyType` pointers and dict-strategy refs).
///
/// `majit-translate` is the `rpython/` translation layer and must not
/// import the `pyre-object` object space; the driver
/// (`pyre-jit-trace/build.rs`, via `pyre_interpreter::jit_static_*_addrs()`)
/// supplies these prebuilt-instance addresses across the translation
/// boundary, exactly as `rpython/jit` receives `Constant(GCREF)` from the
/// host instead of importing `pypy/objspace`.  Resolved in the same
/// build-script process that runs the translator, so the addresses match
/// a direct `&pyre_object::X` read at the codewriter call site.
///
/// `pytypes` are recorded as `ValueType::Int`, `refs` as
/// `ValueType::Ref(None)`, matching the front-end `KnownStaticsCatalogue`
/// classification.  Empty (the `Default`) for test / legacy entry points
/// that lower fixtures not referencing these singletons.
#[derive(Debug, Clone, Copy, Default)]
pub struct HostStaticAddrs<'a> {
    pub pytypes: &'a [(&'a str, i64)],
    /// The same class singletons as [`Self::pytypes`], keyed by the Rust
    /// path of the TYPE that owns each one rather than by the path of the
    /// static holding it.
    ///
    /// `#[pyre_class]` emits one `PyType` address under two names: the
    /// static, and the `PyreClassPyTypeOf::PYTYPE` associated const.
    /// Charon renders the second `<module>::<Impl>::PYTYPE`, and that
    /// rendering is not injective — every trait impl in a module flattens
    /// onto it — so no key in `pytypes` can name one of them without also
    /// naming its siblings. The reader resolves that family through the
    /// impl's identity instead (`ItemMeta::trait_impl_id` -> the impl's
    /// `Self` type -> that ADT's path) and looks the answer up here, which
    /// is why this bucket exists rather than more `pytypes` rows.
    ///
    /// This key is injective: a Rust type has one path. That matters
    /// beyond this lookup, because it is also the linkage symbol
    /// `runtime_fnaddr_patch::patch_static_addr_constants` re-pairs across
    /// the build/run boundary — the one place a name is unavoidable, and
    /// where `rpython/translator/gensupp.py`'s `NameManager.uniquename`
    /// holds upstream to the same requirement by numbering collisions.
    pub pytypes_by_struct: &'a [(&'a str, i64)],
    pub refs: &'a [(&'a str, i64)],
    /// Parallel to [`Self::refs`]: `Identity` vs `Payload` for a refs
    /// key. A key absent from this slice is [`StaticRefKind::Payload`].
    /// Empty (the `Default`) leaves every refs row Payload.
    pub ref_kinds: &'a [(&'a str, StaticRefKind)],
    /// Precomputed `MemoTable` rows: `(callee hint key, receiver static
    /// key, constant key arguments, result address, encoded pairing
    /// name)` (`specialize.py` `MemoTable`). The host supplies the
    /// encoded name; this crate does not re-encode. Empty (the
    /// `Default`) registers none.
    pub memo: &'a [MemoRow<'a>],
    /// Immutable size `const`s baked as their compile-time value
    /// (`ValueType::Int` `ConstInt`), keyed by crate-stripped
    /// `module::NAME`.  Distinct from `refs`: the value, not the address.
    pub int_values: &'a [(&'a str, i64)],
    /// Which `Result<T, E>` the exception-link lowering owns.  Carried here
    /// because this struct already reaches both `front::result_exc`
    /// consumers — the callee gate in
    /// `lower_unstructured_with_static_addrs_and_attrs` and the caller
    /// capture on `Lowering` — so no consumer grows a parameter for it.
    pub error_carrier: ErrorCarrierSpec<'a>,
    /// Boundaries the consumer declares as one scalar field store each.
    /// Empty (the `Default`) declares none, which leaves every call to be
    /// lowered by descending into its callee as usual.
    pub scalar_field_stores: &'a [ScalarFieldStore<'a>],
    /// Driver-supplied `specialize:memo` evaluator (`specialize.py memo`
    /// `func(*args)`). `majit-translate` does not import the interpreter;
    /// `pyre-jit-trace` prepass fills this from the live host.
    pub memo_host_call: Option<&'a crate::flowspace::model::HostCall>,
    /// Funcobj identities evaluated by `memo_host_call`, supplied by the driver.
    pub memo_host_call_keys: &'a [crate::parse::CallPath],
    /// Live pointer of a freeze nested field, `(parent, attr, child)`
    /// (`description.py` `FrozenDesc` `getattr(pyobj, attr)`). Empty
    /// (the `Default`) intern no nested field eagerly.
    pub ptr_fields: &'a [(i64, &'a str, i64)],
}

impl HostStaticAddrs<'_> {
    /// Encoded memo names are unique, and an encoded memo name is not a
    /// refs key: the build→runtime address pairing
    /// (`runtime_fnaddr_patch.rs` `runtime_static_addr_by_name` /
    /// `STATIC_ADDR_CORRESPONDENCE` / `UNPAIRED_BUILD_ADDRS`, prepass
    /// `static_ref_bindings.bin`, the `make_jitcodes` intern refs in
    /// lib.rs) names a memo row by that encoded name. A receiver may
    /// appear in both refs (Identity) and memo.
    pub(crate) fn check_memo_table_invariants(&self) -> Result<(), String> {
        let mut seen_names: Vec<&str> = Vec::new();
        for (_, _, _, _, name) in self.memo {
            if seen_names.contains(name) {
                return Err(format!(
                    "HostStaticAddrs: encoded memo name {name} appears in more than one memo row"
                ));
            }
            seen_names.push(*name);
            if self.refs.iter().any(|(ref_key, _)| ref_key == name) {
                return Err(format!(
                    "HostStaticAddrs: encoded memo name {name} is also a refs key"
                ));
            }
        }
        Ok(())
    }

    pub fn ref_kind_for_key(&self, key: &str) -> StaticRefKind {
        self.ref_kinds
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, kind)| *kind)
            .unwrap_or(StaticRefKind::Payload)
    }

    pub fn ref_kind_for_addr(&self, addr: i64) -> Option<StaticRefKind> {
        let key = self.refs.iter().find(|(_, a)| *a == addr)?.0;
        Some(self.ref_kind_for_key(key))
    }
}

/// Intern names for `make_jitcodes`: refs rows (Identity receiver
/// included), then each memo row under its host-supplied encoded
/// pairing name.
pub(crate) fn intern_ref_rows_for_jitcodes<'a>(
    refs: &'a [(&'a str, i64)],
    memo: &'a [MemoRow<'a>],
) -> Vec<(&'a str, i64)> {
    let mut intern_refs = refs.to_vec();
    intern_refs.extend(memo.iter().map(|(_, _, _, addr, name)| (*name, *addr)));
    intern_refs
}

/// Multi-file analysis with explicit per-source module paths.
///
/// `module_paths[i]` is the crate-stripped module path of the i-th
/// analyzed source file (e.g. `"intobject"` for
/// `pyre_object/src/intobject.rs`).  The graph surface itself comes
/// from the Charon-extracted LLBC set; the `module_paths` slice drives
/// per-file lexical resolution. Source text is not
/// consumed — callers pass paths only.
///
/// An empty `module_paths[i]` keeps simple-name registration only —
/// runtime convergence is then handled solely by the
/// `build_object_descr_group_with_def_path` dual-publish.
pub fn analyze_multiple_pipeline_with_modules(
    module_paths: &[&str],
    config: &AnalyzeConfig,
    layout_provider: Option<&dyn layout::LayoutProvider>,
    vinfo_factory: &VirtualizableInfoFactory<'_>,
    fnaddr_bindings: &FnAddrBindings<'_>,
    static_addrs: HostStaticAddrs<'_>,
) -> pipeline::ProgramPipelineResult {
    analyze_pipeline_from_module_paths(
        module_paths,
        None,
        &[],
        config,
        layout_provider,
        vinfo_factory,
        fnaddr_bindings,
        &[],
        static_addrs,
        None,
    )
}

/// Multi-file analysis with an explicit, ordered LLBC input set.
///
/// Consumer build scripts should prefer this entry point over the legacy
/// `MAJIT_MIR_FRONTEND_LLBC` compatibility environment variable. The supplied
/// paths are the complete translation input and never fall back to the
/// environment variable.
///
/// `policy` is the target's `jitpolicy` (`driver.py task_pyjitpl_lltype`
/// hands `self.jitpolicy` to `apply_jit`); `None` is `JitPolicy()`.
pub fn analyze_multiple_pipeline_from_llbc_with_modules(
    llbc_paths: &[&str],
    module_paths: &[&str],
    config: &AnalyzeConfig,
    layout_provider: Option<&dyn layout::LayoutProvider>,
    vinfo_factory: &VirtualizableInfoFactory<'_>,
    fnaddr_bindings: &FnAddrBindings<'_>,
    static_addrs: HostStaticAddrs<'_>,
    policy: Option<&mut dyn policy::JitPolicy>,
) -> pipeline::ProgramPipelineResult {
    assert!(
        !llbc_paths.is_empty(),
        "explicit LLBC analysis requires at least one input artifact"
    );
    analyze_pipeline_from_module_paths(
        module_paths,
        Some(llbc_paths),
        &[],
        config,
        layout_provider,
        vinfo_factory,
        fnaddr_bindings,
        &[],
        static_addrs,
        policy,
    )
}

/// A registration of the funcobj `graph` that stamps the source return type
/// (`funcptr._obj.TO.RESULT`) and then `hints` onto its copy of the graph.
fn lazy_graph_source(
    graph: &model::LazyGraph,
    return_type: &Option<String>,
    return_class_root: &Option<String>,
    return_can_be_none: bool,
    hints: &[String],
) -> call::GraphSource {
    call::GraphSource::Lazy {
        graph: graph.clone(),
        transform: call::GraphTransform {
            return_type: return_type.clone(),
            return_class_root: return_class_root.clone(),
            return_can_be_none,
            return_result_layout: graph.header().return_result_layout,
            hints: hints.to_vec(),
        },
    }
}

/// Register a free-function graph under one alias path.  Panics if the
/// same alias is already mapped to a different `func.name` — this is
/// the parity guard against silent cross-crate name-tail collisions.
/// Same-name re-registration (e.g. a function reachable through more
/// than one well-known crate alias) is treated as idempotent.
/// `graph` is shared, not copied, across the ~`4 + 2 * alias crate roots`
/// spellings [`free_function_alias_paths`] produces for one funcobj —
/// `bookkeeper.getdesc` binds every alias to the same graph object, and a
/// per-alias deep copy of `FunctionGraph.blocks` multiplied the whole
/// free-function graph set by the alias count.
fn unique_call_path(func: &front::semantic::SemanticFunction) -> Option<crate::parse::CallPath> {
    if func.call_segments.is_empty() {
        None
    } else {
        Some(crate::parse::CallPath::from_segments(
            func.call_segments.iter().cloned(),
        ))
    }
}

fn unique_call_source(func: &front::semantic::SemanticFunction) -> &str {
    func.funcobj_identity.as_deref().unwrap_or(&func.name)
}

/// Identity `CallPath` of each funcobj, keyed by that funcobj's `GraphKey`.
/// Registration aliases this path onto the harvest key it just bound
/// (`Bookkeeper.getdesc` from the function object, not from a caller).
fn unique_call_path_by_graph_key(
    functions: &[front::semantic::SemanticFunction],
) -> std::collections::HashMap<crate::model::GraphKey, crate::parse::CallPath> {
    let mut map = std::collections::HashMap::new();
    for func in functions {
        let Some(path) = unique_call_path(func) else {
            continue;
        };
        map.entry(func.lazy_graph().graph_key()).or_insert(path);
    }
    map
}

/// Bind `unique` as an alias of the harvest path this funcobj was just
/// registered under. No-op when `unique` already names this funcobj, when
/// `registered` names a different funcobj, or when `unique` is the harvest
/// path itself. An identity that already names a different GraphKey is a
/// FunDecl-identity collision (`bookkeeper.py Bookkeeper.getdesc`).
fn alias_unique_call_path(
    call_control: &mut call::CallControl,
    unique: Option<&crate::parse::CallPath>,
    registered: &crate::parse::CallPath,
    expected_key: &crate::model::GraphKey,
) {
    let Some(unique) = unique else {
        return;
    };
    if unique == registered {
        return;
    }
    let graphs = call_control.function_graphs_mut();
    if let Some(occupant) = graphs.key_for(unique) {
        if occupant != *expected_key {
            panic!(
                "FunDecl identity {} already names GraphKey {occupant:?}, \
                 expected {expected_key:?} (bookkeeper.py Bookkeeper.getdesc: \
                 two function objects must not share a desc)",
                unique.display_name()
            );
        }
        return;
    }
    let Some(key) = graphs.key_for(registered) else {
        return;
    };
    if key != *expected_key {
        return;
    }
    graphs.share_path(unique.clone(), registered);
    graphs.mark_canonical_path(registered);
}

/// Harvest/display path this funcobj was registered under: trait-impl
/// identity or inherent `for_impl_method`, using `func.name` (the spec
/// leaf on specialized copies).
fn harvest_registration_path(
    func: &front::semantic::SemanticFunction,
) -> Option<crate::parse::CallPath> {
    if !func.harvest_segments.is_empty() {
        return Some(crate::parse::CallPath::from_segments(
            func.harvest_segments.iter().cloned(),
        ));
    }
    if let Some(identity) = func.trait_impl_identity.as_deref() {
        let owner = match func.self_ty_root.as_deref() {
            Some(owner) => owner,
            None if !func.module_path.is_empty() => func.module_path.as_str(),
            None => return None,
        };
        return Some(crate::parse::CallPath::from_segments(
            crate::front::mir::trait_impl_identity_path(owner, identity, &func.name),
        ));
    }
    func.self_ty_root
        .as_deref()
        .map(|owner| crate::parse::CallPath::for_impl_method(owner, func.name.as_str()))
}

/// DISPLAY harvest spellings of this funcobj: the surviving copy's
/// `spec_segments` plus occupancy aliases later artefacts stamped
/// (`Bookkeeper.getdesc`).
fn harvest_call_paths(func: &front::semantic::SemanticFunction) -> Vec<crate::parse::CallPath> {
    let mut paths = Vec::new();
    if let Some(harvest) = harvest_registration_path(func) {
        paths.push(harvest);
    }
    for segs in &func.harvest_aliases {
        if segs.is_empty() {
            continue;
        }
        let path = crate::parse::CallPath::from_segments(segs.iter().cloned());
        if !paths.contains(&path) {
            paths.push(path);
        }
    }
    paths
}

fn register_function_graph_alias(
    graphs: &mut indexmap::IndexMap<crate::parse::CallPath, call::GraphSource>,
    sources: &mut std::collections::HashMap<crate::parse::CallPath, String>,
    path: crate::parse::CallPath,
    source_name: &str,
    graph: &call::GraphSource,
) {
    if let Some(prev) = sources.get(&path) {
        assert!(
            prev == source_name,
            "function-graph alias collision at {}: previously registered by {prev:?}, now {source_name:?}; \
             cross-crate name-tail aliasing must not silently route to a different graph",
            path.canonical_key(),
        );
        return;
    }
    sources.insert(path.clone(), source_name.to_string());
    graphs.insert(path, graph.clone());
}

/// Register each `(name, source)` from
/// [`pipeline::PipelineConfig::builtin_graphs`].
///
/// `support.py` `builtin_func_for_spec` / `inline_calls_to` key the helper
/// graph on the single-segment impl name (`setup_extra_builtin`).
/// `register_function_graph_alias` keeps the first free function that owns
/// that leaf, and the hint re-registration overwrites the call-control
/// entry, so this runs after that pass. The seed lookup in
/// `CallControl::find_all_graphs_bfs` and the route-(a) `function_path`
/// are that one segment; nothing looks up `crate::name` for these helpers.
/// Residual fnaddr lookup of the seed name follows the shared `GraphKey`
/// (`CallControl::lookup_function_fnaddr`); the host publishes the source
/// path once (`support.py` `_ll_1_ll_math_ll_math_sqrt = ll_math.ll_math_sqrt`).
fn pin_builtin_graphs(
    graphs: &indexmap::IndexMap<crate::parse::CallPath, call::GraphSource>,
    bindings: &[(String, crate::parse::CallPath)],
    call_control: &mut call::CallControl,
) {
    for (name, source) in bindings {
        let Some(graph) = graphs.get(source) else {
            continue;
        };
        call_control.register_function_graph(
            crate::parse::CallPath::from_segments([name.as_str()]),
            graph.clone(),
        );
    }
}

/// Compute the full alias spelling set for a free function lifted
/// from a Rust source.  Mirrors the graph-alias loop in
/// [`analyze_pipeline_from_module_paths`] so call-site lookups that key on
/// these spellings (function_graphs,
/// elidable/loopinvariant/cannot_collect/oopspec targets) all see
/// the same FunctionPath set.  Without this, a module-qualified call
/// site finds the graph alias but misses the elidable/loopinvariant
/// hint registered only under the bare name.
///
/// `name` is the `SemanticFunction.name` (already module-prefixed
/// when the function lives inside a `mod foo { fn bar() }` block);
/// `source_module` is the file's crate-stripped path (populated by
/// `front::mir` from the module portion of Charon's `name_path()`).
fn free_function_alias_paths(
    name: &str,
    source_module: &str,
    foreign_callables: &[(String, String)],
) -> Vec<crate::parse::CallPath> {
    let segments: Vec<&str> = name.split("::").collect();
    let mut paths = Vec::new();
    paths.push(crate::parse::CallPath::from_segments(
        segments.iter().copied(),
    ));
    let mut crate_segs = vec!["crate"];
    crate_segs.extend(segments.iter().copied());
    paths.push(crate::parse::CallPath::from_segments(crate_segs));
    let crate_roots = crate::local_crates::local_crate_roots();
    for crate_alias in &crate_roots {
        let mut alias_segs = vec![crate_alias.as_str()];
        alias_segs.extend(segments.iter().copied());
        paths.push(crate::parse::CallPath::from_segments(alias_segs));
    }
    let name_segs_prefix: Vec<&str> = name.split("::").collect();
    let mod_segs_prefix: Vec<&str> = source_module.split("::").collect();
    // The starts_with check is meant to skip the module-qualified loop
    // when `name` already carries the module prefix (e.g. a nested
    // `mod foo { fn bar() }` whose `sf.name` is set to "foo::bar"
    // by `front::mir`).  Without
    // the length-strict guard, a function whose bare leaf happens to
    // equal its containing module's name (`pyre-interpreter/src/
    // stack_check.rs` `pub fn stack_check`) collides — its single-
    // segment name "stack_check" `starts_with` ["stack_check"] is
    // true, so the loop is skipped and the
    // `["module", "name"]` / `["crate", "module", "name"]` / aliased
    // spellings never get registered, leaving every call site that
    // writes `crate::stack_check::stack_check` looking for an
    // unregistered path.  Require `name` to be STRICTLY LONGER than
    // `module` to count as already-prefixed.
    let name_already_prefixed = name_segs_prefix.len() > mod_segs_prefix.len()
        && name_segs_prefix.starts_with(&mod_segs_prefix);
    if !source_module.is_empty() && !name_already_prefixed {
        let module_segs: Vec<&str> = source_module.split("::").collect();
        let mut module_qualified_segs: Vec<&str> = module_segs.clone();
        module_qualified_segs.extend(segments.iter().copied());
        paths.push(crate::parse::CallPath::from_segments(
            module_qualified_segs.iter().copied(),
        ));
        let mut crate_module_segs = vec!["crate"];
        crate_module_segs.extend(module_qualified_segs.iter().copied());
        paths.push(crate::parse::CallPath::from_segments(
            crate_module_segs.iter().copied(),
        ));
        for crate_alias in &crate_roots {
            let mut alias_segs = vec![crate_alias.as_str()];
            alias_segs.extend(module_qualified_segs.iter().copied());
            paths.push(crate::parse::CallPath::from_segments(
                alias_segs.iter().copied(),
            ));
        }
    }
    // A harvested foreign FunDecl registers the crate-qualified spelling
    // of that callable only (`Bookkeeper.getdesc`). Harvesting one `core`
    // body does not prefix every free function with `core::`.
    let harvest = if source_module.is_empty() || name_already_prefixed {
        name.to_string()
    } else {
        format!("{source_module}::{name}")
    };
    for (crate_root, stripped) in foreign_callables {
        if stripped != &harvest {
            continue;
        }
        let mut alias_segs = vec![crate_root.as_str()];
        alias_segs.extend(harvest.split("::"));
        paths.push(crate::parse::CallPath::from_segments(alias_segs));
    }
    paths
}

/// Owner segment of a harvested method path: a Rust type name, or
/// Charon's `<Impl>` / `<Trait>` rendering of a non-Ident name segment.
fn harvest_owner_is_type_or_impl(owner: &str) -> bool {
    owner.starts_with(|c: char| c.is_uppercase()) || owner.starts_with('<')
}

/// Stamp harvested decorator hints onto funcobjs that never appear in
/// `program.functions` (no body, or the body did not lower).
///
/// RPython binds `_elidable_function_` / `oopspec` / the GC-transformer
/// hints on the funcobj either way: `guess_call_kind` reads `func.oopspec`
/// (`call.py`), `getcalldescr` reads `_elidable_function_` for
/// `EF_ELIDABLE_*`, and a missing `cannot_raise` makes `getcalldescr`
/// record `GUARD_NO_EXCEPTION`. An un-lowered `#[elidable_promote]`
/// original (`_orig_*_unlikely_name`) is the residual `call_pure` the
/// wrapper looks into; skipping `"elidable"` here left that residual as
/// `CallR` instead of `CallPureR`.
fn apply_harvested_funcobj_hints(
    call_control: &mut crate::call::CallControl,
    harvested_hints: &std::collections::HashMap<String, Vec<String>>,
) {
    use crate::codewriter::call::DecoratorAttr;
    for (path_str, hints) in harvested_hints {
        // `specialize:memo` is annotator policy (`func._annspecialcase_`),
        // not a JIT `DecoratorAttr`. Body-less funcobjs still need
        // `GraphFunc.annspecialcase` (`Bookkeeper.newfuncdesc`).
        let has_decorator = hints.iter().any(|h| DecoratorAttr::from_hint(h).is_some());
        let has_memo = hints.iter().any(|h| h == "specialize:memo");
        if !has_decorator && !has_memo {
            continue;
        }
        let segs: Vec<&str> = path_str.split("::").collect();
        let Some((name, module_segs)) = segs.split_last() else {
            continue;
        };
        // `Type::method` is not a free function. Aliasing it as bare
        // `method` would share the GraphStore row with an unrelated
        // `module::method` (e.g. `RootStackGuard::get` vs
        // `baseobjspace::get`). Charon renders inherent impls as
        // `<Impl>` (`ItemMeta::render_name_path`), which is not
        // uppercase; `rbigint::<Impl>::invert` is `@jit.elidable`
        // (`RBigInt.invert`) and must not stamp `_elidable_function_`
        // onto `descroperation::invert`. `call.py` getattr is on the
        // method funcobj; `policy.py _reject_function` /
        // `look_inside_graph` then residualizes the wrong graph and
        // `graphs_from` never enters `_int_invert`.
        let paths = if module_segs
            .last()
            .is_some_and(|s| harvest_owner_is_type_or_impl(s))
        {
            vec![crate::parse::CallPath::from_segments(segs.iter().copied())]
        } else {
            let module = module_segs.join("::");
            free_function_alias_paths(
                name,
                &module,
                &call_control.struct_fields().foreign_callables,
            )
        };
        for p in &paths {
            if has_decorator {
                call_control.mark_decorator_hints(p, hints);
            }
            if has_memo {
                call_control.mark_specialize_memo(p);
            }
        }
    }
}

/// `MAJIT_PROFILE_PIPELINE=1` phase profiler: elapsed wall time, the process
/// CPU time the phase consumed (comparable across runs on a loaded machine,
/// where wall time is not), plus the process high-water RSS at each mark, so
/// a phase's contribution to the translation prepass's peak footprint is
/// visible next to its cost in time.
pub struct PhaseProfiler {
    enabled: bool,
    start: std::time::Instant,
    last: std::time::Instant,
    last_cpu: f64,
}

impl PhaseProfiler {
    pub fn new() -> Self {
        let now = std::time::Instant::now();
        Self {
            enabled: std::env::var_os("MAJIT_PROFILE_PIPELINE").is_some(),
            start: now,
            last: now,
            last_cpu: process_cpu_secs(),
        }
    }

    pub fn mark(&mut self, name: &str) {
        if !self.enabled {
            return;
        }
        let now = std::time::Instant::now();
        let cpu = process_cpu_secs();
        const GB: f64 = (1u64 << 30) as f64;
        eprintln!(
            "[MAJIT_PROFILE_PIPELINE] {:>9.3}s  {:>9.3}s  cpu {:>8.3}s  live {:>6.2}GB  peak {:>6.2}GB  {name}",
            (now - self.start).as_secs_f64(),
            (now - self.last).as_secs_f64(),
            cpu - self.last_cpu,
            live_rss_bytes() as f64 / GB,
            peak_rss_bytes() as f64 / GB,
        );
        self.last = now;
        self.last_cpu = cpu;
    }

    /// Emit a free-form line under the same gate as [`Self::mark`], for
    /// per-phase input sizes that explain a phase's cost. Takes a closure so
    /// counting the sizes costs nothing when the profiler is off.
    pub fn note(&self, message: impl FnOnce() -> String) {
        if self.enabled {
            eprintln!("[MAJIT_PROFILE_PIPELINE] {}", message());
        }
    }
}

impl Default for PhaseProfiler {
    fn default() -> Self {
        Self::new()
    }
}

/// `getrusage(RUSAGE_SELF).ru_maxrss` — the process high-water RSS. Monotonic,
/// so the difference between two marks is what the span between them added to
/// the peak. macOS reports bytes, Linux kilobytes.
#[cfg(unix)]
pub fn peak_rss_bytes() -> u64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return 0;
    }
    let raw = usage.ru_maxrss as u64;
    if cfg!(target_os = "macos") {
        raw
    } else {
        raw * 1024
    }
}

#[cfg(not(unix))]
pub fn peak_rss_bytes() -> u64 {
    0
}

/// `getrusage(RUSAGE_SELF)` user plus system time of the process, in seconds.
#[cfg(unix)]
fn process_cpu_secs() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return 0.0;
    }
    let secs = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 / 1e6;
    secs(usage.ru_utime) + secs(usage.ru_stime)
}

#[cfg(not(unix))]
fn process_cpu_secs() -> f64 {
    0.0
}

/// Current resident set size. Unlike [`peak_rss_bytes`] this falls back when a
/// phase releases memory, so the pair separates "this phase allocated N" from
/// "this phase retains N". Shells out to `ps` because the in-process query is
/// per-platform (`proc_pidinfo` on macOS, `/proc/self/statm` on Linux) and the
/// profiler samples fewer than a dozen times per run.
#[cfg(unix)]
fn live_rss_bytes() -> u64 {
    let output = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p"])
        .arg(std::process::id().to_string())
        .output();
    let Ok(output) = output else { return 0 };
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse::<u64>()
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

#[cfg(not(unix))]
fn live_rss_bytes() -> u64 {
    0
}

/// Give every `struct_fields` spelling of a declared struct the same
/// `_immutable_fields_` entry list.
///
/// `rclass.py _parse_field_list` reads the declaration off the class
/// object, which has one identity. Pyre's registry keys layouts by name and
/// carries several names for one struct — the bare leaf (`PyType`) and the
/// crate-qualified path (`pyre_object::pyobject::PyType`) — while the harvester
/// registers only the leaf and the crate-stripped path. Since layouts are
/// stored per [`majit_ir::descr::StructId`], an undeclared spelling could
/// overwrite the declared one's layout and silently drop `is_immutable`, and
/// which spelling won depended on `HashMap` iteration order, so the
/// declaration took effect on some builds and not others.
///
/// Declared keys are visited in sorted order so that a struct reachable under
/// several declared spellings resolves to the same entry list on every run.
fn expand_immutable_fields_to_all_spellings(
    declared: &std::collections::HashMap<String, Vec<(String, model::ImmutableRank)>>,
    struct_fields: &front::StructFieldRegistry,
) -> std::collections::HashMap<String, Vec<(String, model::ImmutableRank)>> {
    let mut by_struct_id: std::collections::HashMap<
        majit_ir::descr::StructId,
        &Vec<(String, model::ImmutableRank)>,
    > = std::collections::HashMap::new();
    let mut declared_names: Vec<&String> = declared.keys().collect();
    declared_names.sort();
    for name in declared_names {
        let entries = &declared[name];
        if let Some(sid) = majit_ir::descr::struct_template_id_for_name(name) {
            by_struct_id.entry(sid).or_insert(entries);
        }
        // A marker const next to a foreign struct is keyed by the const's
        // bare leaf (`_immutable_fields_UnverifiedCodeObject` → `UnverifiedCodeObject`). The
        // field-read `owner_root` is the defining path
        // (`bytecode::UnverifiedCodeObject`). `rclass.py _parse_field_list` reads
        // `_immutable_fields_` off the class object; `canonical_struct_name`
        // is that class's intern key once `STRUCT_ORIGIN_REGISTRY` is live.
        let canon = majit_ir::descr::canonical_struct_name(name);
        if canon != *name
            && let Some(sid) = majit_ir::descr::struct_template_id_for_name(&canon)
        {
            by_struct_id.entry(sid).or_insert(entries);
        }
    }
    let mut out = declared.clone();
    for name in declared.keys() {
        let canon = majit_ir::descr::canonical_struct_name(name);
        if canon != *name {
            out.entry(canon).or_insert_with(|| declared[name].clone());
        }
    }
    for name in struct_fields.fields.keys() {
        if out.contains_key(name) {
            continue;
        }
        let Some(entries) = majit_ir::descr::struct_template_id_for_name(name)
            .and_then(|sid| by_struct_id.get(&sid))
        else {
            continue;
        };
        out.insert(name.clone(), (*entries).clone());
    }
    out
}

fn struct_layout_census_enabled() -> bool {
    std::env::var_os("MAJIT_STRUCT_LAYOUT_CENSUS")
        .is_some_and(|value| value == std::ffi::OsStr::new("1"))
}

/// Count distinct struct *identities* per bare leaf for unique trait-impl
/// devirtualization.
///
/// RPython's bookkeeper keys classes by the class object itself, so several
/// lookup spellings for one class never make it ambiguous.  The LLBC metadata
/// deliberately publishes full-crate, crate-relative, and bare aliases for
/// one Rust type; count their shared [`majit_ir::descr::StructId`] once.  A
/// qualified spelling whose identity is missing remains fail-closed by using
/// its own path-derived id.  The small per-leaf `Vec` mirrors identity lookup
/// without introducing an unordered side set.
///
/// The caller drops any unique-impl entry whose owner collapses to a leaf
/// this reports more than once: such an entry could seed the receiver with
/// the OTHER same-named class.  Multiple lookup aliases of one `StructId`
/// are one RPython class object and must not make that class ambiguous.
fn distinct_struct_identities_by_leaf(
    program: &front::SemanticProgram,
) -> std::collections::HashMap<String, Vec<majit_ir::descr::StructId>> {
    let mut by_leaf: std::collections::HashMap<String, Vec<majit_ir::descr::StructId>> =
        std::collections::HashMap::new();
    for key in program.struct_fields.fields.keys() {
        let Some((_, leaf)) = key.rsplit_once("::") else {
            continue;
        };
        let identity = program
            .struct_ids
            .get(key)
            .copied()
            .flatten()
            .unwrap_or_else(|| majit_ir::descr::StructId::from_canonical(key));
        let identities = by_leaf.entry(leaf.to_string()).or_default();
        if !identities.contains(&identity) {
            identities.push(identity);
        }
    }
    by_leaf
}

type TraitImplOwners = std::collections::HashMap<String, std::collections::BTreeSet<String>>;

type TraitMethodOverrides<'a> =
    std::collections::HashMap<(&'a str, &'a str), (&'a str, &'a front::semantic::SemanticFunction)>;

/// Struct identity of one impl-owner spelling.
///
/// `struct_ids` stores `None` for a bare leaf two modules share; that
/// spelling is not one class.  A qualified spelling with no registry
/// entry keeps its own path-derived id, so it cannot be merged into a
/// different class that happens to use the same leaf.
fn struct_id_for_trait_owner(
    program: &front::SemanticProgram,
    owner: &str,
    leaf_identities: &std::collections::HashMap<String, Vec<majit_ir::descr::StructId>>,
) -> Option<majit_ir::descr::StructId> {
    match program.struct_ids.get(owner) {
        Some(Some(id)) => return Some(*id),
        Some(None) => return None,
        None => {}
    }
    let leaf = owner.rsplit("::").next().unwrap_or(owner);
    let identities = leaf_identities.get(leaf);
    if !owner.contains("::") && identities.is_some_and(|ids| ids.len() > 1) {
        return None;
    }
    if let Some(id) = identities.and_then(|ids| (ids.len() == 1).then_some(ids[0])) {
        return Some(id);
    }
    Some(majit_ir::descr::StructId::from_canonical(owner))
}

/// One [`majit_ir::descr::StructId`] when every owner spelling names that
/// class, otherwise `None` (no impl, or two classes).
fn collapse_owner_identities(
    program: &front::SemanticProgram,
    owners: &[&str],
    leaf_identities: &std::collections::HashMap<String, Vec<majit_ir::descr::StructId>>,
) -> Option<majit_ir::descr::StructId> {
    if owners.is_empty() {
        return None;
    }
    let mut ids = Vec::new();
    for owner in owners {
        let id = struct_id_for_trait_owner(program, owner, leaf_identities)?;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    if ids.len() == 1 { Some(ids[0]) } else { None }
}

/// Record one concrete `impl Trait for Type` method on the override maps.
///
/// The key is `(trait leaf, method name)`.  Owner strings are not part of
/// the key: several lookup spellings of one class last-win the same
/// method, and [`unique_trait_default_override`] decides whether those
/// spellings are one [`majit_ir::descr::StructId`].
fn index_concrete_trait_method<'a>(
    func: &'a front::semantic::SemanticFunction,
    trait_concrete_impl_types: &mut std::collections::HashMap<&'a str, Vec<&'a str>>,
    trait_method_overrides: &mut TraitMethodOverrides<'a>,
) {
    let (Some(owner), Some(trait_leaf)) =
        (func.self_ty_root.as_deref(), func.trait_root.as_deref())
    else {
        return;
    };
    let types = trait_concrete_impl_types.entry(trait_leaf).or_default();
    if !types.contains(&owner) {
        types.push(owner);
    }
    trait_method_overrides.insert((trait_leaf, func.name.as_str()), (owner, func));
}

/// The unique concrete override of a trait default, when every owner
/// spelling of that trait is one struct identity and that identity
/// implements this method.
///
/// `classdesc.py lookup` walks the receiver's MRO and a concrete method
/// shadows the base-class (trait-default) body.  A generic
/// `<E: Trait>` call site lowers to `[<Trait>, <method>]`.  Lookup
/// aliases of one class are one RPython class object, so they must not
/// keep the default.  Two struct identities leave the receiver ambiguous
/// and keep the default (indirect-call family).  A method the unique
/// identity does not override also keeps the default.
fn unique_trait_default_override<'a>(
    program: &front::SemanticProgram,
    leaf_identities: &std::collections::HashMap<String, Vec<majit_ir::descr::StructId>>,
    is_default: bool,
    trait_leaf: &str,
    method_name: &str,
    trait_method_overrides: &'a TraitMethodOverrides<'a>,
    trait_concrete_impl_types: &std::collections::HashMap<&str, Vec<&str>>,
) -> Option<(&'a str, &'a front::semantic::SemanticFunction)> {
    if !is_default {
        return None;
    }
    let owners = trait_concrete_impl_types.get(trait_leaf)?;
    let impl_id = collapse_owner_identities(program, owners, leaf_identities)?;
    let (owner, func) = trait_method_overrides
        .get(&(trait_leaf, method_name))
        .copied()?;
    let owner_id = struct_id_for_trait_owner(program, owner, leaf_identities)?;
    if owner_id != impl_id {
        return None;
    }
    Some((owner, func))
}

/// Graph registered on `[<Trait>, <method>]` for one trait-default body.
///
/// The unique identity's override replaces the default.  `lookup_impl_method`
/// may miss when an inherent method shares the name; the override's own
/// graph is that method, so it is the fallback.
fn resolved_trait_default_graph(
    lookup: &front::semantic::MirGraphLookup<'_>,
    method_name: &str,
    default_graph: &model::LazyGraph,
    default_return: &Option<String>,
    devirt: Option<(&str, &front::semantic::SemanticFunction)>,
) -> call::GraphSource {
    let (source, ret) = match devirt {
        Some((impl_type, info)) => (
            lookup
                .lookup_impl_method(impl_type, method_name)
                .unwrap_or_else(|| info.lazy_graph()),
            &info.return_type,
        ),
        None => (default_graph, default_return),
    };
    let (class_root, can_be_none) = match devirt {
        Some((_, info)) => (&info.return_class_root, info.return_can_be_none),
        None => (&None, false),
    };
    lazy_graph_source(source, ret, class_root, can_be_none, &[])
}

/// Bind `[<Trait>, <method>]` for every trait default in `program`.
///
/// CallKind::Trait lowers to that direct path.  The pseudo-type path
/// `[<default methods of Trait>, <method>]` stays the base-class body
/// for impls that do not override the method.
fn bind_trait_default_direct_paths(
    program: &front::SemanticProgram,
    call_control: &mut call::CallControl,
    leaf_identities: &std::collections::HashMap<String, Vec<majit_ir::descr::StructId>>,
) {
    let lookup = front::semantic::MirGraphLookup::from_program(program);
    let mut trait_concrete_impl_types: std::collections::HashMap<&str, Vec<&str>> =
        std::collections::HashMap::new();
    let mut trait_method_overrides: TraitMethodOverrides<'_> = std::collections::HashMap::new();
    for func in &program.functions {
        index_concrete_trait_method(
            func,
            &mut trait_concrete_impl_types,
            &mut trait_method_overrides,
        );
    }
    for func in &program.functions {
        let (None, Some(trait_leaf)) = (func.self_ty_root.as_deref(), func.trait_root.as_deref())
        else {
            continue;
        };
        let devirt = unique_trait_default_override(
            program,
            leaf_identities,
            true,
            trait_leaf,
            func.name.as_str(),
            &trait_method_overrides,
            &trait_concrete_impl_types,
        );
        let direct = resolved_trait_default_graph(
            &lookup,
            func.name.as_str(),
            func.lazy_graph(),
            &func.return_type,
            devirt,
        );
        call_control.register_function_graph(
            crate::parse::CallPath::from_segments([trait_leaf, func.name.as_str()]),
            direct,
        );
    }
}

/// Resolve a trait's sole concrete owner to the struct root used by the
/// annotator, preserving class identity across the LLBC registry's aliases.
fn unique_trait_impl_roots(
    program: &front::SemanticProgram,
    trait_impl_owners: TraitImplOwners,
) -> std::collections::HashMap<String, String> {
    let struct_leaf_identities = distinct_struct_identities_by_leaf(program);
    trait_impl_owners
        .into_iter()
        .filter_map(|(trait_qualified, owners)| {
            // Collapse lookup aliases to one StructId before the uniqueness
            // test.  Two spellings of one class are one RPython class object.
            let owner_refs: Vec<&str> = owners.iter().map(String::as_str).collect();
            let owner_id =
                collapse_owner_identities(program, &owner_refs, &struct_leaf_identities)?;
            // RPython carries the class / lltype object, so every spelling of
            // one identity reaches one descriptor cache entry.  The Rust
            // pipeline still transports a string at this seam; choose the
            // fully crate-qualified registry spelling deterministically so a
            // method owner such as `option::Option` and its SizeDescr owner
            // `core::option::Option` cannot split one field object by name.
            let canonical_owner = program
                .struct_fields
                .fields
                .keys()
                .filter(|candidate| {
                    program.struct_ids.get(*candidate).copied().flatten() == Some(owner_id)
                })
                .max_by(|left, right| {
                    left.matches("::")
                        .count()
                        .cmp(&right.matches("::").count())
                        .then_with(|| left.len().cmp(&right.len()))
                        .then_with(|| right.cmp(left))
                })
                .cloned()?;
            Some((trait_qualified, canonical_owner))
        })
        .collect()
}

/// Generate only explicit helper roots for a macro-owned portal. Unlike the
/// full portal API this does not manufacture JIT-driver metadata. This is a
/// Rust consumer adapter; it uses the same codewriter graph transformation.
/// Host bindings and static/error-carrier metadata are supplied by the consumer
/// just as for portal analysis, including callees reached only from a helper.
pub fn analyze_helper_pipeline_with_modules(
    module_paths: &[&str],
    helper_roots: &[CallPath],
    config: &AnalyzeConfig,
    fnaddr_bindings: &FnAddrBindings<'_>,
    impl_fnaddr_bindings: &ImplFnAddrBindings<'_>,
    static_addrs: HostStaticAddrs<'_>,
) -> pipeline::ProgramPipelineResult {
    assert!(
        !helper_roots.is_empty(),
        "helper analysis requires explicit roots"
    );
    assert!(
        config.pipeline.jit_drivers.is_empty(),
        "helper analysis has no portal"
    );
    analyze_pipeline_from_module_paths(
        module_paths,
        None,
        helper_roots,
        config,
        None,
        &|_, _, _| None,
        fnaddr_bindings,
        impl_fnaddr_bindings,
        static_addrs,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
)]
fn analyze_pipeline_from_module_paths(
    module_paths: &[&str],
    explicit_llbc_paths: Option<&[&str]>,
    helper_roots: &[CallPath],
    config: &AnalyzeConfig,
    layout_provider: Option<&dyn layout::LayoutProvider>,
    vinfo_factory: &VirtualizableInfoFactory<'_>,
    fnaddr_bindings: &FnAddrBindings<'_>,
    impl_fnaddr_bindings: &ImplFnAddrBindings<'_>,
    static_addrs: HostStaticAddrs<'_>,
    policy: Option<&mut dyn policy::JitPolicy>,
) -> pipeline::ProgramPipelineResult {
    // Dump the decline census when this run ends — on the normal return
    // AND on the unwind, since a pipeline that panics on an undigestible
    // shape is exactly the run whose silent refusals a reader needs.
    // Silent unless `MAJIT_DECLINE_LOG` / `PYRE_MIR_FRONTEND_DEBUG` is
    // set, so default output is unchanged.
    let _decline_census = decline::CensusScope::new("analyze_pipeline");
    let mut prof = PhaseProfiler::new();
    macro_rules! mark_phase {
        ($name:literal) => {
            prof.mark($name)
        };
    }
    mark_phase!("entry");
    // `FORCE_ATTRIBUTES_INTO_CLASSES` is seeded from the LLBC-sourced
    // `program.struct_field_attrs` further below, once `program` is
    // built.
    // RPython `translator/translator.py buildflowgraph` — FlowingError
    // propagates out and translation halts.  Pyre's top-level analyzer
    // requires a complete program; a FlowingError here means a user-
    // facing source file contains a construct we cannot yet lower, and
    // the correct response is to abort loudly so the coverage audit
    // surfaces the unsupported expression rather than silently dropping
    // a graph.
    // When the `mir-frontend` feature is enabled, route the production
    // SemanticProgram build through the MIR-driven
    // `front::mir::build_semantic_program_from_llbcs` path.  The LLBC
    // source is a Charon-extracted .ullbc snapshot (produced by
    // `scripts/extract-llbc.py`), supplied explicitly by the consumer or
    // located via `MAJIT_MIR_FRONTEND_LLBC`.
    mark_phase!("known_statics + struct_field_attrs populated");
    // The funcobjs the front end declares apart from `program.functions`,
    // registered by `CallControl` on lookup. A clause specialization is
    // another graph of its generic funcobj (`description.py
    // FunctionDesc.cachedgraph(key)`), reached only from the call sites
    // that name it: it is declared under that one path, with no alias
    // spelling, class member or indirect-call family row of its own.
    let funcobj_declarations = call::FuncObjDeclarations::default();
    let lowering_skips = front::mir::LoweringSkips::default();
    // `rlib/jit.py`'s `hint` entry reads `classdesc.get_param('_virtualizable_')`
    // off the class before it mints `access_directly`. Pyre has no `ClassDesc`
    // at that point, so the declaration arrives with the config — and it is
    // already there: every `VirtualizableFieldDescriptor` the consumer builds
    // carries the `owner_root` that declares it and the field it lists. Derive
    // the registry from that
    // rather than taking a second, out-of-band declaration, so the set the
    // front end reads is a property of THIS invocation's config instead of
    // whatever the thread was last told. A config that declares no owner
    // leaves the set empty, which fails closed at the minter's class test.
    crate::virtualizable_decl::register_virtualizable_declarations(
        crate::virtualizable_decl::declarations_from_config(&config.pipeline.transform),
    );
    let rewritten_origportals: Vec<String> = config
        .pipeline
        .jit_drivers
        .iter()
        .filter(|spec| spec.split_portal && spec.portal_runner.is_some())
        .map(|spec| spec.portal.canonical_key())
        .collect();
    let (
        mut program,
        declared_gc,
        eval_override_graphs,
        repr_transparent,
        field0_parents,
        symbolic_target_decl_index,
    ) = build_semantic_program_via_active_frontend(
        module_paths,
        static_addrs,
        &config.pipeline.transform.jitdriver_receiver_roots,
        &rewritten_origportals,
        explicit_llbc_paths,
        &funcobj_declarations,
        &lowering_skips,
        &mut prof,
    );
    // Publish the `(bare struct leaf → defining crate-relative module
    // path)` map into the process-global `STRUCT_ORIGIN_REGISTRY` so the
    // later `codewriter` `canonical_struct_name` `path_hash` sites
    // resolve bare struct tokens to their qualified canonical form (PyPy
    // `bookkeeper.getdesc(TYPE)` analog).  Derived from the LLBC
    // `iter_type_decls()` name paths in
    // `front::mir::derive_program_metadata`; any leaf absent from the map
    // still resolves through the runtime's simple-name dual-publish slot.
    majit_ir::descr::register_struct_origins(program.struct_origins.clone());
    // Seed the name → StructId resolver so the layout consumers that only
    // hold a string (`llmemory::FieldOffset`'s `st._name`, a nested
    // field's rendered type) can reach the identity-keyed layout maps.
    majit_ir::descr::register_struct_ids(program.struct_ids.clone());
    // Tier-3: seed `FORCE_ATTRIBUTES_INTO_CLASSES` (classdesc.py)
    // from the LLBC-sourced `program.struct_field_attrs` so
    // `ClassDesc::_init_classdef` pre-fills `ClassDef.attrs` before the
    // annotator's `attrs_populated` narrowing gate
    // (`flowspace_adapter.rs::derive_subject_inputcells`).  Replaces the
    // syn `pre_register_struct_fields_from_file` walk.
    // `struct_field_attrs` is the Charon `derive_program_metadata`
    // projection, keyed by the crate-stripped qualified item path
    // (`intobject::W_IntObject`).  Register each entry under that single
    // canonical key only.  The consumer reads by `cls.qualname()` (the
    // bare struct leaf) and canonicalises it through the
    // `STRUCT_ORIGIN_REGISTRY` (`canonical_struct_name`) before lookup,
    // so no bare-leaf alias is needed — dropping it keeps a leaf shared
    // by distinct modules (e.g. two `FrameBlock`s with different field
    // shapes) from clobbering each other.  Iterate in sorted key order
    // for build determinism.
    {
        let mut entries: Vec<_> = program.struct_field_attrs.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        for (qualified, fields) in entries {
            let layout_pairs: Option<Vec<(String, String)>> =
                program.struct_fields.fields.get(qualified).map(|rows| {
                    rows.iter()
                        .map(|row| (row.name.clone(), row.ty.clone()))
                        .collect()
                });
            crate::annotator::classdesc::register_struct_fields_with_layout_and_registry(
                qualified,
                fields,
                layout_pairs.as_deref(),
                &program.struct_fields,
            );
        }
    }
    mark_phase!("build_semantic_program_from_parsed_files");
    // A clause specialization is another graph of its generic funcobj
    // (`description.py FunctionDesc.cachedgraph(key)`), reached only from
    // the call sites that name it: it is declared under that one path, with
    // no alias spelling, class member or indirect-call family row of its
    // own.
    prof.note(|| {
        // Counts the bodies built so far; the note builds none.
        let built = || {
            program
                .functions
                .iter()
                .map(|f| f.lazy_graph())
                .filter(|graph| graph.is_built())
                .filter_map(|graph| graph.get())
        };
        format!(
            "  program: {} functions ({} built: {} blocks, {} ops), {} struct_fields, {} type layouts",
            program.functions.len(),
            built().count(),
            built().map(|g| g.blocks.len()).sum::<usize>(),
            built()
                .flat_map(|g| g.blocks.iter())
                .map(|b| b.operations.len())
                .sum::<usize>(),
            program.struct_fields.fields.len(),
            program.exact_layouts.len(),
        )
    });
    // The rtyper synthesises a resizable-list `GcStruct("list", ("length",
    // Signed), ("items", Ptr(GcArray(ITEM))), hints={'list': True})`
    // (`translator/rtyper/rlist.rs`).  Because it is synthesised by
    // the rtyper — not a Rust source type Charon extracts — it never appears
    // in `program.struct_fields`, so `fielddescrof`/`compute_struct_size`
    // return None/0 for owner "list" and any `new(descr)` keyed on it would
    // trip the `bh_size_spec_from_callcontrol().unwrap_or_else(panic!)` in
    // `codewriter/assembler.rs`.  Register the {length, items} shape here,
    // before both the `set_struct_fields` snapshot and the
    // `struct_layouts` loop below, so both see it.  Offsets accumulate
    // by field order via `get_type_flag`: `i64`→(Signed,8) and a leading-`&`
    // spelling→(Pointer,Ref,8), giving length@0, items@8, struct size 16 — the
    // natural word-sized GcStruct layout the backend's `build_ll_newlist`
    // malloc uses (length-first, items-second, both word-sized;
    // `rlist.rs`).  `.entry().or_insert_with` leaves a real "list"
    // entry untouched if one ever exists.  The `items` type is a bare pointer
    // spelling: the field only has to classify as `(Pointer, Ref, word)`, and
    // the real element type is inert here — it lives on the op's `item_ty`
    // (the `new_array_clear` / `newlist_clear` arraydescr), never in this
    // struct layout, since the resized list header is element-uniform.
    program
        .struct_fields
        .fields
        .entry("list".to_string())
        .or_insert_with(|| {
            vec![
                crate::front::semantic::FieldRow::named("length", "i64"),
                crate::front::semantic::FieldRow::named("items", "&()"),
            ]
        });
    // `Ptr._interior_ptr_type_with_index` builds
    // `GcStruct("Interior", ("ptr", Ptr(ARRAY)), ("index", Signed),
    // hints={'interior_ptr_type': True})`. `rtype_getitem`
    // (`rptr.py` `pairtype(PtrRepr, IntegerRepr)`) mallocs that object.
    // It is not a Charon TypeDecl. This seed is the byte shape when the
    // op carries no concrete STRUCT (`bh_size_spec_from_callcontrol`).
    // `interior_struct_id` / `StructId::instantiate` is the descr key
    // when the result lltype is present (`descr.py` `get_size_descr`).
    // `ptr` is a GCREF word (`&()` classifies as `(Pointer, Ref, word)`);
    // `index` is Signed.
    program
        .struct_fields
        .fields
        .entry("Interior".to_string())
        .or_insert_with(|| {
            vec![
                crate::front::semantic::FieldRow::named("ptr", "&()"),
                crate::front::semantic::FieldRow::named("index", "i64"),
            ]
        });
    let mut canonical_trait_impls = Vec::new();
    let mut canonical_inherent_methods = Vec::new();
    // `(trait_leaf, trait_qualified, method_name, owner, return_type,
    // hints)` for every concrete trait-impl method — input to the
    // single-impl devirtualization pass below.  `trait_qualified` is
    // the trait's full `name_path()`; the leaf keys the
    // direct-path-binding bookkeeping (matching `canonical_trait_impls`
    // spelling), the qualified path keys the unique-impl map.
    #[allow(clippy::type_complexity)]
    let mut concrete_trait_methods: Vec<(
        String,
        String,
        String,
        String,
        Option<String>,
        Vec<String>,
        crate::model::LazyGraph,
        Option<u64>,
    )> = Vec::new();
    let mut canonical_function_graphs: indexmap::IndexMap<
        crate::parse::CallPath,
        call::GraphSource,
    > = indexmap::IndexMap::new();
    // `bookkeeper.py getdesc` / `newfuncdesc` keys on the host
    // function-object identity, so two unrelated `crate_a::helper` and
    // `crate_b::helper` resolve to distinct `FunctionDesc` instances.
    // The call registry is keyed on `CallPath` segment strings, and the
    // alias expansion below intentionally registers each free function under
    // every crate root in the loaded LLBC set. Without a
    // collision check the second registration silently overwrites the
    // first when two source crates happen to define a function with
    // the same tail segments, so the call resolver may then route to
    // the wrong graph.  `canonical_function_alias_source` records the
    // canonical `func.name` that won each alias slot so a later
    // mismatched registration panics with a diagnostic instead of
    // silently aliasing across crates.
    let mut canonical_function_alias_source: std::collections::HashMap<
        crate::parse::CallPath,
        String,
    > = std::collections::HashMap::new();

    // Source impl-method registration from the MIR-lowered
    // `program.functions`.  Each `SemanticFunction` carries
    // `self_ty_root` / `trait_root` populated to the exact registration
    // keys the downstream loops below consume, so those loops are
    // agnostic to where the `canonical_*` vectors come from.
    //
    // `program.functions` is a superset of every graph-carrying
    // method the source surface defines.  Trait methods with no
    // graph are intentional non-JIT targets — `#[cfg(test)]` impls,
    // `into_py` on primitive receivers Charon cannot key to an ADT,
    // residual `PyreBlackholeAllocator::*` allocator hooks, std-trait
    // impls (`Drop`/`From`/`PartialEq`/…), and `BoxEnv` default bodies
    // MIR does not lower.  They carry no graph (so the BFS never
    // reaches them) and their `return_types` are redundant with the
    // CFG-scan result kind (`graph_result_kind` = `getkind(FUNC.RESULT)`,
    // `codewriter.rs`) — the calldescr builder reads the declared
    // type only as an `i↔r` tiebreak and `debug_assert`s it against the
    // CFG kind; no impl method diverges, so omitting the side-table
    // entries is a no-op for call-descriptor typing.
    //
    // `mir_graph_lookup` is consulted by the registration loops below
    // (trait-default vs concrete-impl graph fetch).
    let mir_graph_lookup = front::semantic::MirGraphLookup::from_program(&program);
    // `classdesc.py lookup` MRO walk for generic trait dispatch:
    // a concrete override shadows the trait default.  `front::mir`
    // lowers `CallKind::Trait` (a call through a generic `<E: Trait>`
    // receiver) to the direct path `[<Trait>, <method>]`, and the
    // registration loop below binds that path for BFS discovery and
    // `get_jitcode` resolution.  Collect each trait's concrete impl
    // types and per-method overrides so the direct-path registration
    // can prefer the unique override: with exactly one concrete impl
    // in the analyzed program the annotator binds the receiver to
    // that instantiation, so the MRO finds the override before the
    // default body.  With several concrete impl types the receiver
    // stays ambiguous and the default-body registration is kept
    // (indirect-call family territory).
    let mut trait_concrete_impl_types: std::collections::HashMap<&str, Vec<&str>> =
        std::collections::HashMap::new();
    let mut trait_method_overrides: std::collections::HashMap<
        (&str, &str),
        (&str, &front::semantic::SemanticFunction),
    > = std::collections::HashMap::new();
    // `method-call-expr`: an inherent method occupies `for_impl_method`.
    // A same-named trait-impl on that owner is a different function object
    // (`CallControl.graphs_from` / `Bookkeeper.getdesc`) and must not
    // last-writer-win onto that key; it already has the identity path
    // registered below.
    let inherent_method_keys: std::collections::HashSet<(String, String)> = program
        .functions
        .iter()
        .filter_map(
            |func| match (&func.self_ty_root, &func.trait_impl_identity) {
                (Some(owner), None) => Some((owner.clone(), func.name.clone())),
                _ => None,
            },
        )
        .collect();
    for func in &program.functions {
        match (&func.self_ty_root, &func.trait_root) {
            // Concrete trait-impl method: `impl Trait for Type { fn m }`.
            // rustc's method-call rule (Reference, "Method-call
            // expressions") picks an inherent method before any trait
            // method of the same name, so this row is NOT registered at
            // owner-leaf when the owner has an inherent of this leaf
            // (`register_trait_impl_method` / vacant-only alias). The
            // trait identity feeds two complementary direct-path
            // consumers: the `concrete_trait_methods` loop below binds
            // the unique impl when the trait method has NO default body,
            // and the `trait_method_overrides` lookup inside the
            // default-body registration prefers the unique override over
            // the default (`classdesc.py` — a concrete override shadows
            // the trait default in the MRO walk).
            (Some(owner), Some(trait_leaf)) => {
                concrete_trait_methods.push((
                    trait_leaf.clone(),
                    func.trait_qualified
                        .clone()
                        .unwrap_or_else(|| trait_leaf.clone()),
                    func.name.clone(),
                    owner.clone(),
                    func.return_type.clone(),
                    func.hints.clone(),
                    func.lazy_graph().clone(),
                    func.trait_impl_id,
                ));
                index_concrete_trait_method(
                    func,
                    &mut trait_concrete_impl_types,
                    &mut trait_method_overrides,
                );
                if !inherent_method_keys.contains(&(owner.clone(), func.name.clone())) {
                    canonical_inherent_methods.push(parse::InherentMethodInfo {
                        for_type: owner.clone(),
                        self_ty_root: Some(owner.clone()),
                        name: func.name.clone(),
                        graph: func.lazy_graph().clone(),
                        return_type: func.return_type.clone(),
                        hints: func.hints.clone(),
                    });
                }
            }
            // Trait default-body: `trait T { fn m { … } }`.  The pseudo
            // `for_type` matches the extractor's sentinel so the loop's
            // `is_default` branch and the `call.rs` resolve-method
            // filters keep distinguishing default from concrete impl.
            (None, Some(trait_leaf)) => {
                canonical_trait_impls.push(TraitImplInfo {
                    trait_name: trait_leaf.clone(),
                    for_type: format!("<default methods of {}>", trait_leaf),
                    self_ty_root: None,
                    methods: vec![MethodInfo {
                        name: func.name.clone(),
                        graph: Some(func.lazy_graph().clone()),
                        return_type: func.return_type.clone(),
                        hints: func.hints.clone(),
                    }],
                });
            }
            // Inherent method: `impl Type { fn m }`. A non-local trait
            // impl (`Drop` / `PartialEq`) also lands here because
            // `trait_root` is None; skip it when an inherent of the
            // same owner and leaf already occupies `for_impl_method`.
            (Some(owner), None) => {
                let skip_colliding_trait_impl = func.trait_impl_identity.is_some()
                    && inherent_method_keys.contains(&(owner.clone(), func.name.clone()));
                if !skip_colliding_trait_impl {
                    canonical_inherent_methods.push(parse::InherentMethodInfo {
                        for_type: owner.clone(),
                        self_ty_root: Some(owner.clone()),
                        name: func.name.clone(),
                        graph: func.lazy_graph().clone(),
                        return_type: func.return_type.clone(),
                        hints: func.hints.clone(),
                    });
                }
            }
            // Free function — registered by the dedicated loop below.
            (None, None) => {}
        }
    }
    prof.mark("  classify methods into side tables");
    // RPython: use the rtyped graphs (with concretetype info) for all analysis.
    // Use program.functions' graphs which were built with full struct_fields
    // context, NOT re-parsed graphs (which lose array_type_id etc.).
    // One graph object per free function, shared by every alias spelling
    // and by the hint registration below: upstream's aliases name the same
    // Python graph object.
    let mut free_function_graphs: Vec<Option<call::GraphSource>> =
        vec![None; program.functions.len()];
    // Harvest aliases every local crate root. A unique CallPath keeps the
    // crate Ident, so a harvest prefix of crate A must not occupy crate B's
    // unique path (`rstring::bloom` in majit-rlib vs pyre-object).
    let unique_paths: std::collections::HashSet<crate::parse::CallPath> = program
        .functions
        .iter()
        .filter_map(unique_call_path)
        .collect();
    let unique_by_graph_key = unique_call_path_by_graph_key(&program.functions);
    for (index, func) in program.functions.iter().enumerate() {
        if func.self_ty_root.is_none() {
            // Stamp the source return type onto the graph so the JIT
            // codewriter signature validator reads `FUNC.RESULT`
            // directly off the callee graph (RPython
            // `funcptr._obj.TO.RESULT`).
            let graph = lazy_graph_source(
                func.lazy_graph(),
                &func.return_type,
                &func.return_class_root,
                func.return_can_be_none,
                &func.hints,
            );
            free_function_graphs[index] = Some(graph.clone());
            // Free function: register under every canonical alias
            // spelling computed by `free_function_alias_paths` — bare
            // segments, `crate::` prefix, local-crate prefixes,
            // harvested foreign-body crate prefixes, and the same set
            // re-prefixed with `func.module_path` (the file's
            // crate-stripped module path).  The hint registration loop
            // below uses the same helper so call sites that hit a
            // module-qualified spelling find both the graph and its
            // elidable/loopinvariant/oopspec hints.
            for path in free_function_alias_paths(
                &func.name,
                &func.module_path,
                &program.struct_fields.foreign_callables,
            ) {
                if unique_paths.contains(&path) {
                    continue;
                }
                register_function_graph_alias(
                    &mut canonical_function_graphs,
                    &mut canonical_function_alias_source,
                    path,
                    &func.name,
                    &graph,
                );
            }
            // Primitive inherent occupancy (`trait_impl_identity` with no
            // TypeDecl) keys call sites on harvest `trait_impl_identity_path`.
            // Bind that spelling before the unique walk occupies GraphKey.
            for harvest in harvest_call_paths(func) {
                if unique_paths.contains(&harvest) {
                    continue;
                }
                register_function_graph_alias(
                    &mut canonical_function_graphs,
                    &mut canonical_function_alias_source,
                    harvest,
                    &func.name,
                    &graph,
                );
            }
        }
        // Free functions share one graph across harvest aliases and the
        // unique walk. Methods are registered later; a LazyGraph minted
        // here would occupy the GraphKey first and leave harvest
        // `trait_impl_identity_path` unbound (`insert_lazy`), so
        // AccessDirect copies land on a leaf-named FunctionDesc that is
        // not a `find_all_graphs` candidate.
        if let Some(path) = unique_call_path(func)
            && let Some(graph) = &free_function_graphs[index]
        {
            register_function_graph_alias(
                &mut canonical_function_graphs,
                &mut canonical_function_alias_source,
                path,
                unique_call_source(func),
                graph,
            );
        }
    }
    prof.mark("  free-fn graph aliases");

    // ── Build CallControl (RPython call.py) ──
    // Populate with all discovered function graphs and trait impl methods.
    let mut call_control = call::CallControl::with_struct_layouts(program.struct_layouts.clone());
    call_control.set_eval_override_graphs(
        eval_override_graphs
            .into_iter()
            .map(|path| crate::parse::CallPath::from_segments(path.split("::")))
            .collect(),
    );
    if let Some(hook) = static_addrs.memo_host_call {
        call_control.set_memo_host_call(
            static_addrs.memo_host_call_keys.to_vec(),
            Some(hook.clone()),
        );
    }
    call_control.set_prebuilt_ptr_fields(
        static_addrs
            .ptr_fields
            .iter()
            .map(|(parent, field, child)| (*parent, (*field).to_string(), *child))
            .collect(),
    );
    call_control.use_funcobj_declarations(funcobj_declarations);
    // RPython: known struct types for get_type_flag(ARRAY.OF) → FLAG_STRUCT.
    call_control.set_known_struct_names(program.known_struct_names.clone());
    // RPython: struct field types for op.args[0].concretetype resolution.
    call_control.set_struct_fields(program.struct_fields.clone());
    call_control.set_error_carrier(OwnedErrorCarrierSpec::own(static_addrs.error_carrier));
    // Enum `discriminant → variant` tables for the `__discriminant`
    // getattr's discriminant→variant narrowing knowntypedata.
    call_control.set_enum_variant_by_discriminant(program.enum_variant_by_discriminant.clone());
    // RPython: symbolic.get_field_token / get_size — resolve struct layouts
    // through the LayoutProvider. If no provider is given, use the heuristic
    // (type-string-based approximation of #[repr(C)] layout).
    // `_immutable_fields_` is declared on the class (`rclass.py _parse_field_list`
    // reads it off the class object, which has exactly one identity), but
    // `struct_fields` carries several spellings of the same struct —
    // `PyType` and `pyre_object::pyobject::PyType` both resolve to one
    // `StructId`. The layout loop below stores a single layout per
    // `StructId`, so the spelling `HashMap` iteration happens to reach last
    // decides whether that layout carries `is_immutable`. Give every
    // spelling of a declared struct the declaration first.
    let immutable_fields =
        expand_immutable_fields_to_all_spellings(&program.immutable_fields, &program.struct_fields);
    let heuristic;
    let provider: &dyn layout::LayoutProvider = match layout_provider {
        Some(p) => p,
        None => {
            let pair_fields = layout::provider_pair_fields(&program.struct_fields);
            heuristic = layout::HeuristicLayoutProvider::from_struct_fields(
                &pair_fields,
                &program.known_struct_names,
                &immutable_fields,
                &program.raw_alloc_flavor_structs,
            );
            &heuristic
        }
    };
    // RPython: per-class `_immutable_fields_` declaration. Drives
    // `FieldDescr.is_pure` for the heuristic-fallback path inside
    // `all_interiorfielddescrs` (the layout-provider path already carries
    // `is_immutable` on `StructFieldLayout`).
    call_control.immutable_fields_by_struct = immutable_fields;
    call_control.freeze_classes = program.freeze_classes.clone();
    call_control.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
    call_control.elidable_result_tuples = program.elidable_result_tuples.clone();
    call_control.exception_class_hints = program.exception_class_hints.clone();
    call_control.field0_parents = field0_parents;
    // Historical `unsafe_fn_stubs` carrier for every annotator-only residual
    // declaration: unsafe path aliases, `dont_look_inside` functions, and
    // marked allocation constructors.  Each adds the FunctionDesc-equivalent
    // key/signature the annotator needs, never a JitCode body — see
    // `CallControl::unsafe_fn_stubs`.  Sourced from Charon and populated on the
    // SemanticProgram in `build_semantic_program_via_active_frontend`.
    call_control.unsafe_fn_stubs = program.unsafe_fn_stubs.clone();
    call_control.fun_decl_identity_aliases = program.fun_decl_identity_aliases.clone();
    call_control.atomic_load_decls = program.atomic_load_decls.clone();
    // `rpython.rtyper.extregistry.register_external` parity for the four
    // shadow-stack operations `eval::FrameAnchor` reaches.  `majit_gc` is not
    // one of the crates lowered by `scripts/extract-llbc.py` (see the
    // canmallocgc census below), so these safe free functions have neither a
    // graph nor an unsafe-declaration stub.  Leaving them undeclared poisons
    // `FrameAnchor::from_raw`'s CallRegistry entry, which in turn rejects
    // every frame getset gateway before the codewriter can remove its
    // `jit_force_virtualizable` marker.
    //
    // These entries use the existing annotator-only stub carrier: it supplies
    // the declared signature/result shell but never adds a codewriter graph.
    // The matching runtime addresses are published by
    // `pyre_interpreter::jit_trace_fnaddrs`, exactly like an RPython
    // `register_external` declaration is paired with its linker symbol.
    use crate::flowspace::argument::Signature;
    call_control.unsafe_fn_stubs.extend([
        (
            vec!["majit_gc".into(), "shadow_stack".into(), "push".into()],
            Signature::new(vec!["gcref".into()], None, None),
            // `shadow_stack::push` returns the native-word stack index
            // (`usize`).  Stub results use the front end's canonical semantic
            // tokens (`dont_look_inside_return_token` maps `Unsigned` to
            // `u64`), not literal Rust type spellings.  RPython's
            // shadow-stack top/depth is likewise a non-negative machine word;
            // using the signed `i64` token makes `FrameAnchor.depth` merge
            // `SomeInteger` with `r_uint` at its readers.
            Some("u64".into()),
            None,
            None,
            None,
            None,
        ),
        (
            vec!["majit_gc".into(), "shadow_stack".into(), "get".into()],
            Signature::new(vec!["depth".into()], None, None),
            Some("gcref".into()),
            None,
            None,
            None,
            None,
        ),
        (
            vec![
                "majit_gc".into(),
                "shadow_stack".into(),
                "try_pop_to".into(),
            ],
            Signature::new(vec!["depth".into()], None, None),
            // Returns `()`. Stamp `"()"` so `register_unsafe_fn_stubs` does
            // not skip the spec (`residual_return_annotation(None)` is unknown).
            Some("()".into()),
            None,
            None,
            None,
            None,
        ),
        (
            vec!["majit_gc".into(), "shadow_stack".into(), "pop_to".into()],
            Signature::new(vec!["depth".into()], None, None),
            Some("()".into()),
            None,
            None,
            None,
            None,
        ),
        // Fixed frame slots for a local live across several collecting calls.
        // `gc_save_root` / `gc_restore_root` write one index; `push_roots` /
        // `pop_roots` only bump the LIFO shadow stack around a single call.
        // `majit_gc` is not lowered, so the four operations arrive as calls
        // with no graph — the same `register_external` carrier as `push`.
        (
            vec![
                "majit_gc".into(),
                "shadow_stack".into(),
                "acquire_owner_root".into(),
            ],
            Signature::new(vec!["root".into()], None, None),
            Some("u64".into()),
            None,
            None,
            None,
            None,
        ),
        (
            vec![
                "majit_gc".into(),
                "shadow_stack".into(),
                "release_owner_root".into(),
            ],
            Signature::new(vec!["index".into()], None, None),
            // Returns `()`. Stamp `"()"` so `register_unsafe_fn_stubs` does
            // not skip the spec (`residual_return_annotation(None)` is unknown).
            Some("()".into()),
            None,
            None,
            None,
            None,
        ),
        (
            vec![
                "majit_gc".into(),
                "shadow_stack".into(),
                "get_owner_root".into(),
            ],
            Signature::new(vec!["index".into()], None, None),
            Some("gcref".into()),
            None,
            None,
            None,
            None,
        ),
        (
            vec![
                "majit_gc".into(),
                "shadow_stack".into(),
                "set_owner_root".into(),
            ],
            Signature::new(vec!["index".into(), "root".into()], None, None),
            // Returns `()`. Stamp `"()"` so `register_unsafe_fn_stubs` does
            // not skip the spec (`residual_return_annotation(None)` is unknown).
            Some("()".into()),
            None,
            None,
            None,
            None,
        ),
        // `framework.py` keeps the GC as a prebuilt constant, so a nursery
        // request always has a route. This query is the port's stand-in and
        // lives in unlowered `majit_gc`; declare the bool result here.
        (
            vec!["majit_gc".into(), "gc_allocator_installed".into()],
            Signature::new(vec![], None, None),
            Some("bool".into()),
            None,
            None,
            None,
            None,
        ),
        // `gc_rawrefcount_enabled` is the port's query for whether
        // `rawrefcount.init` has run, which `pyobject.py as_pyobj` does
        // not need upstream. `gc_rawrefcount_next_finalize` and
        // `gc_rawrefcount_next_garbage` are the port's finalizer and cycle
        // queues beside `next_dead`. The seven upstream
        // wrappers (`from_obj`, `to_obj`, `create_link_pypy`,
        // `create_link_pyobj`, `mark_deallocating`, `next_dead`, `init`)
        // go through the ExtRegistryEntry shape
        // (`rawrefcount.py Entry.specialize_call`) to the
        // `gc_rawrefcount_*` llops. Mirror addresses on these
        // remaining stubs are native words (`u64`, as for
        // `shadow_stack::push`).
        (
            vec!["majit_gc".into(), "gc_rawrefcount_enabled".into()],
            Signature::new(vec![], None, None),
            Some("bool".into()),
            None,
            None,
            None,
            None,
        ),
        (
            vec!["majit_gc".into(), "gc_rawrefcount_next_finalize".into()],
            Signature::new(vec![], None, None),
            Some("u64".into()),
            None,
            None,
            None,
            None,
        ),
        (
            vec!["majit_gc".into(), "gc_rawrefcount_next_garbage".into()],
            Signature::new(vec![], None, None),
            Some("u64".into()),
            None,
            None,
            None,
            None,
        ),
        // `rffi.aroundstate.before` (`_RPyGilRelease`).  The helper lives
        // in unlowered `majit_gc`; the residual returns the opaque
        // `BlockingGuard` (`ref` token) and Drop reacquires.
        (
            vec![
                "majit_gc".into(),
                "gc_sync".into(),
                "before_external_block".into(),
            ],
            Signature::new(vec![], None, None),
            Some("ref".into()),
            None,
            None,
            None,
            None,
        ),
        // `executioncontext.py enter` writes `f_backref` through this
        // diagnostic store probe. `majit_gc` is not extracted, so the
        // call arrives with no graph — the same `register_external`
        // carrier as `shadow_stack::push`. Leaving it undeclared
        // poisons `ExecutionContext::enter` and every `eval_frame_*`
        // caller (`CallRegistry` / `bh_probe_note_gc_store`).
        //
        // `register_unsafe_fn_stubs` skips a spec whose FUNC.RESULT
        // token is missing (`residual_return_annotation(None)` is
        // unknown, not unit). The probe returns `()`; stamp `"()"` so
        // the residual shells as `s_None`.
        (
            vec!["majit_gc".into(), "bh_probe_note_gc_store".into()],
            Signature::new(
                vec!["obj".into(), "offset".into(), "site".into()],
                None,
                None,
            ),
            Some("()".into()),
            None,
            None,
            None,
            None,
        ),
    ]);
    // Parallel carrier for foreign opaque-ADT method externals
    // (`<BigInt as Add>::add`, …) — `populate_call_registry_from_call_graphs`
    // registers each as an opaque external so the residual `FunctionPath`
    // form resolves; see `cutover::register_foreign_opaque_method_externals`.
    call_control.foreign_opaque_method_externals = program.foreign_opaque_method_externals.clone();
    // Diagnostic-only spelling census. Do not sort the production loop or
    // alter its last-writer-wins behaviour: this pass measures whether two
    // registry spellings that resolve to one StructId produce different
    // layouts before choosing the canonical producer. The side table groups
    // equal layouts instead of comparing every spelling pair, keeping the
    // census linear in the number of spellings times the (small) number of
    // distinct layouts.
    let census_struct_layouts = struct_layout_census_enabled();
    let mut struct_layout_variants: std::collections::HashMap<
        majit_ir::descr::StructId,
        Vec<(StructLayout, Vec<String>)>,
    > = std::collections::HashMap::new();
    // Populate CallControl with layouts from the provider.  Where Charon
    // resolved an exact layout (`program.exact_layouts`), use the true Rust
    // offsets and total size — `#[repr(Rust)]` reorders/repacks fields, so
    // the heuristic's `#[repr(C)]` approximation can disagree with the real
    // allocation. For enum-variant keys the exact offsets are tag-inclusive,
    // so the variant payload resolves at its real position. Per-field type
    // classification stays as `get_type_flag` computed it. An unknown
    // spelling is `FLAG_STRUCT` only when the declared type's own size is
    // known and wider than a word (`descr.py` `get_type_flag` /
    // `get_field_descr`); padding is not that size. Immutability rank stays
    // as the provider computed it. Byte offsets and the struct size come
    // from the Charon layout.
    prof.mark("  call_control setup");
    // `descr.py` `get_field_descr(STRUCT, fieldname)` keys on the lltype
    // STRUCT object. Exact Charon layouts are installed by that identity
    // first, including monomorphizations whose name spelling the merge
    // withdrew. Remaining names (templates, instantiations without a
    // Charon row) keep a heuristic layout so size/offset queries do not
    // fall through to the C-order accumulator.
    for entry in crate::layout::program_struct_layouts(
        &program.struct_fields,
        &program.exact_layouts,
        provider,
    ) {
        let crate::layout::ProgramStructLayout {
            spelling: struct_name,
            sid,
            exact,
            mut layout,
        } = entry;
        if let Some(align) = exact.as_ref().and_then(|item| {
            item.align
                .or_else(|| item.host.as_ref().map(|host| host.align))
        }) {
            layout.align = align as usize;
        }
        if let Some(host) = exact.as_ref().and_then(|item| item.host.clone()) {
            layout.host = Some(host);
        }
        // `DeclaredGcFacts` seeds `GcType` / field-0.
        layout.gckind = program.struct_fields.layout_gckind(
            &struct_name,
            &layout,
            crate::front::mir::struct_id_is_declared_gc(&declared_gc, sid, &struct_name),
            &program.raw_alloc_flavor_structs,
        );
        layout.repr_transparent =
            crate::front::mir::struct_id_is_repr_transparent(&repr_transparent, sid, &struct_name);
        if census_struct_layouts {
            let variants = struct_layout_variants.entry(sid).or_default();
            if let Some((_, spellings)) = variants.iter_mut().find(|(observed, _)| {
                observed.size == layout.size && observed.fields == layout.fields
            }) {
                spellings.push(struct_name.clone());
            } else {
                variants.push((layout.clone(), vec![struct_name.clone()]));
            }
        }
        call_control.set_struct_layout(sid, layout);
    }
    call_control.set_declared_gc_struct_ids(declared_gc);
    if census_struct_layouts {
        let struct_id_count = struct_layout_variants.len();
        let aliased_struct_ids = struct_layout_variants
            .values()
            .filter(|variants| variants.iter().map(|(_, names)| names.len()).sum::<usize>() > 1)
            .count();
        let mut conflicts: Vec<_> = struct_layout_variants
            .iter_mut()
            .filter(|(_, variants)| variants.len() > 1)
            .collect();
        conflicts.sort_by_key(|(sid, _)| **sid);
        for (sid, variants) in &mut conflicts {
            for (_, spellings) in variants.iter_mut() {
                spellings.sort();
            }
            variants.sort_by(|(_, left), (_, right)| left[0].cmp(&right[0]));
            let spelling_count = variants
                .iter()
                .map(|(_, spellings)| spellings.len())
                .sum::<usize>();
            eprintln!(
                "MAJIT_STRUCT_LAYOUT_CENSUS conflict sid={sid:?} \
                 spellings={spelling_count} layout_variants={}",
                variants.len(),
            );
            for (index, (layout, spellings)) in variants.iter().enumerate() {
                eprintln!(
                    "MAJIT_STRUCT_LAYOUT_CENSUS variant sid={sid:?} index={index} \
                     spelling_count={} spellings={spellings:?} layout={layout:?}",
                    spellings.len(),
                );
            }
        }
        eprintln!(
            "MAJIT_STRUCT_LAYOUT_CENSUS summary struct_ids={} \
             aliased_struct_ids={aliased_struct_ids} conflicting_struct_ids={}",
            struct_id_count,
            conflicts.len(),
        );
    }
    // Register graphs collected above (free functions only — trait
    // methods are handled separately via register_trait_method).
    prof.mark("  struct layouts");
    for (path, graph) in &canonical_function_graphs {
        // Each alias re-presents the shared graph so
        // `insert_function_graph_indexed` can fold that spelling's pending
        // external-funcobj effects onto the one stored graph; `GraphStore`
        // keys on the funcobj, so the copy is transient.
        call_control.register_function_graph(path.clone(), graph.clone());
    }
    prof.mark("  register_function_graph (free fns)");
    // RPython `CallControl.graphs_from` obtains the graph from the concrete
    // function pointer, distinguishing same-named methods from distinct trait
    // impls. The string-keyed Rust registry needs that identity explicitly:
    // `impl From<bool> for Dynamic` and `impl From<FnPtr> for Dynamic` both
    // otherwise collapse onto `[types, dynamic, Dynamic, from]`. The impl's
    // trait ref and Self type is already carried on the SemanticFunction;
    // register the exact path that `front::mir::blanket_into_devirt` emits.
    for func in &program.functions {
        let Some(identity) = func.trait_impl_identity.as_deref() else {
            continue;
        };
        // ADT `Self` uses `self_ty_root`. Primitive `Self` (`PartialOrd`
        // for `char` / `i64`) has no TypeDecl; `spec_segments` keys that
        // graph on `module_path` plus this identity.
        let owner = match &func.self_ty_root {
            Some(owner) => owner.as_str(),
            None if !func.module_path.is_empty() => func.module_path.as_str(),
            None => continue,
        };
        let path = crate::parse::CallPath::from_segments(
            crate::front::mir::trait_impl_identity_path(owner, identity, &func.name),
        );
        let graph = lazy_graph_source(
            func.lazy_graph(),
            &func.return_type,
            &func.return_class_root,
            func.return_can_be_none,
            &func.hints,
        );
        call_control.register_function_graph(path.clone(), graph.clone());
        // Identity walk with this funcobj's leaf (spec copies include
        // `__spec_*`) aliases the same graph (`Bookkeeper.getdesc`).
        if let Some(unique) = unique_call_path(func)
            && unique != path
        {
            call_control.register_function_graph(unique, graph);
        }
    }
    prof.mark("  register concrete trait-impl identities");
    // `rpbc.py FunctionReprBase.call`: the `c_graphs` constant is the full
    // `row_of_graphs.values()` PBC family, including concrete overrides of a
    // required trait method.  Concrete impl graphs stay on the
    // receiver-driven inherent-method registration path below (so
    // name-based method lookup is unchanged), but their graph identities
    // must also populate the independent indirect-call family row. The
    // member is the function object's registry key — a trait-impl identity
    // path when the impl has one — so a colliding inherent of the same
    // leaf does not occupy the family (`Bookkeeper.getdesc`).
    for func in &program.functions {
        let (Some(owner), Some(trait_leaf)) = (&func.self_ty_root, &func.trait_root) else {
            continue;
        };
        let path = match func.trait_impl_identity.as_deref() {
            Some(identity) => crate::parse::CallPath::from_segments(
                crate::front::mir::trait_impl_identity_path(owner, identity, &func.name),
            ),
            None => crate::parse::CallPath::for_impl_method(owner, &func.name),
        };
        call_control.register_trait_family_path(&func.name, trait_leaf, path);
    }
    prof.mark("  register concrete indirect-call families");
    for (struct_path, field, path) in &program.fnptr_field_families {
        call_control.register_fnptr_field_family_path(
            struct_path,
            field,
            crate::parse::CallPath::from_segments(path.split("::")),
        );
    }
    prof.mark("  register fnptr-field indirect-call families");
    // Re-register free functions with their RPython-equivalent hints
    // (`elidable`, `loop_invariant`, `unroll_safe`, `jit_look_inside`)
    // so `JitPolicy::look_inside_graph` sees the same metadata RPython
    // reads off `func._jit_*_` / `_elidable_function_`.
    //
    // RPython parity: hints live on `graph.func` and survive alias
    // routing because the call path resolves to a single function
    // object identity (`policy.py:48` / `call.py:126`). This port keys hints
    // on `CallPath` segments, so every spelling the graph alias loop
    // registered above (`free_function_alias_paths`: bare + `crate::` +
    // each loaded LLBC crate root + the
    // `source_module`-prefixed variants thereof) must carry the same
    // hint set.  Missing the source-module-qualified aliases silently
    // disables `_jit_look_inside_` etc. for module-qualified callers,
    // which `CallControl::find_all_graphs` looks up by callee path.
    for (func, graph) in program.functions.iter().zip(&free_function_graphs) {
        if func.self_ty_root.is_some() || func.hints.is_empty() {
            continue;
        }
        let Some(graph) = graph else {
            continue;
        };
        for path in free_function_alias_paths(
            &func.name,
            &func.module_path,
            &program.struct_fields.foreign_callables,
        ) {
            if unique_paths.contains(&path) {
                continue;
            }
            call_control.register_function_graph_with_hints(
                path,
                graph.clone(),
                func.hints.clone(),
            );
        }
        if let Some(path) = unique_call_path(func) {
            call_control.register_function_graph_with_hints(
                path,
                graph.clone(),
                func.hints.clone(),
            );
        }
    }
    // releases the LazyGraph handles: a slot that holds the only handle builds without a second copy
    drop(free_function_graphs);
    pin_builtin_graphs(
        &canonical_function_graphs,
        &config.pipeline.builtin_graphs,
        &mut call_control,
    );
    drop(canonical_function_graphs);
    // The registration loop below prefers the graph from
    // `mir_graph_lookup` over the one already carried in
    // `canonical_trait_impls` / `canonical_inherent_methods`.  Both
    // come from `program.functions`, so the lookup is a defensive
    // re-fetch keyed on the registration path — cheap, and it keeps a
    // single source of truth for the trait-default vs concrete-impl
    // distinction.
    // `[<Trait>, <method>]` is the CallKind::Trait direct path.  Bind it
    // before hint stamping so the override graph, not the raising default,
    // is what those hints attach to.
    let leaf_identities = distinct_struct_identities_by_leaf(&program);
    bind_trait_default_direct_paths(&program, &mut call_control, &leaf_identities);
    for impl_info in &canonical_trait_impls {
        let impl_type = impl_info
            .self_ty_root
            .as_deref()
            .unwrap_or(&impl_info.for_type);
        // RPython parity: `trait_root=Some(trait_name)` for real trait impls,
        // `None` for inherent impls (impl SomeType { ... } without `for Trait`).
        // `parse.rs` always writes `trait_name`; a sentinel empty string
        // from the inherent branch (see parse.rs) needs special-casing.
        let trait_root = if impl_info.trait_name.is_empty() {
            None
        } else {
            Some(impl_info.trait_name.as_str())
        };
        let is_default = impl_info.for_type.starts_with("<default methods of ");
        for method in &impl_info.methods {
            // `classdesc.py lookup` MRO: on the generic-dispatch
            // direct path `[<Trait>, <method>]`, the unique concrete
            // override shadows the trait default body.  `None` for
            // concrete-impl entries, defaults without an override, and
            // traits with several concrete impl types (the receiver
            // stays ambiguous — indirect-call family territory keeps
            // the default).
            let devirt: Option<(&str, &front::semantic::SemanticFunction)> =
                unique_trait_default_override(
                    &program,
                    &leaf_identities,
                    is_default,
                    impl_info.trait_name.as_str(),
                    method.name.as_str(),
                    &trait_method_overrides,
                    &trait_concrete_impl_types,
                );
            // Hints for the direct path follow the graph registered
            // there (RPython binds hints to graph identity).
            let direct_hints: &Vec<String> = match devirt {
                Some((_, override_info)) => &override_info.hints,
                None => &method.hints,
            };
            // Read the MIR-built graph from `program.functions`.
            // `method.graph` (`Option`) remains as a residual fallback
            // for the handful of MIR-uncovered entries, though every
            // method registered above carries a graph so the fallback
            // is effectively unreached.
            let mir_graph: Option<&model::LazyGraph> = if is_default {
                mir_graph_lookup.lookup_trait_default(&impl_info.trait_name, &method.name)
            } else {
                mir_graph_lookup.lookup_impl_method(impl_type, &method.name)
            };
            let graph_source: Option<&model::LazyGraph> = mir_graph.or(method.graph.as_ref());
            if let Some(graph) = graph_source {
                // Stamp the source return type onto the graph itself so
                // the JIT codewriter signature validator reads
                // `FUNC.RESULT` directly off the callee graph
                // (RPython `funcptr._obj.TO.RESULT`).
                let expected_key = graph.graph_key();
                let unique = unique_by_graph_key.get(&expected_key).cloned();
                let graph = lazy_graph_source(graph, &method.return_type, &None, false, &[]);
                call_control.register_trait_method(&method.name, trait_root, impl_type, graph);
                let harvest =
                    crate::parse::CallPath::for_impl_method(impl_type, method.name.as_str());
                alias_unique_call_path(&mut call_control, unique.as_ref(), &harvest, &expected_key);
                // The pseudo-type path `[<default methods of Trait>, <method>]`
                // is the base-class body.  `[<Trait>, <method>]` is bound by
                // `bind_trait_default_direct_paths` (`classdesc.py` `lookup`,
                // the CallKind::Trait path).
            }
            let path = crate::parse::CallPath::for_impl_method(impl_type, method.name.as_str());
            // Mirror RPython `func._elidable_function_` / `func._jit_*_`:
            // `register_trait_method` registers the graph without hints, so
            // the BFS would see hint-less SemanticFunctions for trait methods
            // and inline elidable methods that should remain residual.
            // `register_function_hints_for` stamps the hints onto the
            // already-registered graph (`graph.hints`) keyed on the same
            // `[impl_type, method_name]` path the BFS reads.
            if !method.hints.is_empty() {
                call_control.register_function_hints_for(path.clone(), method.hints.clone());
            }
            // Default-method bodies also register under `[trait_name,
            // method_name]` (see the `register_function_graph(direct_path,
            // direct_graph)` branch above); mirror the hint registration
            // so the BFS reaches the same `_reject_function("elidable")`
            // verdict regardless of which path it walks.  `direct_hints`
            // follows the graph registered there — the override's when
            // the direct path was devirtualized.
            if is_default && !direct_hints.is_empty() {
                let direct_path = crate::parse::CallPath::from_segments([
                    impl_info.trait_name.as_str(),
                    method.name.as_str(),
                ]);
                call_control.register_function_hints_for(direct_path, direct_hints.clone());
            }
            // RPython: hints bound to graph identity.
            for hint in &method.hints {
                if call_control.mark_aroundstate_hint(path.clone(), hint) {
                    continue;
                }
                match hint.as_str() {
                    "elidable" => call_control.mark_elidable(path.clone()),
                    "elidable_cannot_raise" => {
                        call_control.mark_cannot_raise_assertion(path.clone())
                    }
                    "cannot_raise" => call_control.mark_cannot_raise_assertion(path.clone()),
                    "may_force" => call_control.mark_may_force_assertion(path.clone()),
                    "elidable_or_memerror" => {
                        call_control.mark_memerror_only_assertion(path.clone())
                    }
                    "loopinvariant" => call_control.mark_loopinvariant(path.clone()),
                    "close_stack" => call_control.mark_close_stack(path.clone()),
                    "cannot_collect" => call_control.mark_cannot_collect(path.clone()),
                    "gc_effects" => call_control.mark_external_gc_effects(path.clone()),
                    "no_gc_effects" => call_control.mark_no_random_effects_on_gcobjs(path.clone()),
                    "funcptr_canraise_false" => {
                        call_control.mark_external_cannot_raise(path.clone())
                    }
                    _ => {}
                }
            }
            if is_default {
                let dp = crate::parse::CallPath::from_segments([
                    impl_info.trait_name.as_str(),
                    method.name.as_str(),
                ]);
                for hint in direct_hints {
                    match hint.as_str() {
                        "elidable" => call_control.mark_elidable(dp.clone()),
                        "elidable_cannot_raise" => {
                            call_control.mark_cannot_raise_assertion(dp.clone())
                        }
                        "cannot_raise" => call_control.mark_cannot_raise_assertion(dp.clone()),
                        "may_force" => call_control.mark_may_force_assertion(dp.clone()),
                        "elidable_or_memerror" => {
                            call_control.mark_memerror_only_assertion(dp.clone())
                        }
                        "loopinvariant" => call_control.mark_loopinvariant(dp.clone()),
                        _ => {}
                    }
                }
            }
        }
    }
    prof.mark("  trait-impl registration");
    // Single-impl devirtualization for REQUIRED trait methods.  A call
    // site `<Trait>::<method>(receiver, …)` lowers to
    // `CallTarget::FunctionPath { segments: [<Trait>, <method>], fun_decl_id: None }`
    // (`front/mir.rs` `call_target_segments` `CallKind::Trait` arm).
    // Default bodies registered that direct path in the loop above; a
    // required method (declaration only, no default body) left it
    // unregistered, so the registry lift failed with "not registered
    // in CallRegistry" and poisoned every caller.  RPython
    // resolves the call on the receiver's class
    // (`classdesc.py lookup` MRO walk); when exactly one class
    // implements the method in the closed LLBC world, that walk has a
    // single possible answer — bind the direct path to it.  Two or
    // more impls (or a default body, already covered) stay off this
    // path so ambiguous dispatch keeps failing loud until
    // receiver-driven resolution lands.
    let mut default_trait_methods: std::collections::HashSet<(String, String)> =
        std::collections::HashSet::new();
    for impl_info in &canonical_trait_impls {
        if impl_info.trait_name.is_empty()
            || !impl_info.for_type.starts_with("<default methods of ")
        {
            continue;
        }
        for method in &impl_info.methods {
            default_trait_methods.insert((impl_info.trait_name.clone(), method.name.clone()));
        }
    }
    drop(canonical_trait_impls);
    let mut concrete_impl_counts: std::collections::HashMap<(String, String), usize> =
        std::collections::HashMap::new();
    for (trait_leaf, _, method_name, _, _, _, _, _) in &concrete_trait_methods {
        *concrete_impl_counts
            .entry((trait_leaf.clone(), method_name.clone()))
            .or_insert(0) += 1;
    }
    // Trait → owner of its only concrete impl, for the dual-gate
    // bookkeeper's generic-receiver classdef seeding
    // (`derive_subject_inputcells` resolves a bound-trait `class_root`
    // through this map).  Unlike the direct-path registration below,
    // this is annotation-only metadata — it pulls no graph bodies into
    // callers.
    let mut trait_impl_owners: TraitImplOwners = std::collections::HashMap::new();
    for (_, trait_qualified, _, owner, _, _, _, _) in &concrete_trait_methods {
        // Keyed by the trait's qualified `name_path()` — two distinct
        // traits sharing a leaf name must not pool their impl owners
        // (`tyref_generic_trait_bound_root` resolves bound-trait
        // receivers through this map by the same qualified path).
        trait_impl_owners
            .entry(trait_qualified.clone())
            .or_default()
            .insert(owner.clone());
    }
    // Opt-in receiver-driven dispatch families (receiver-dispatch configuration): a consumer
    // names `>=2`-impl trait qualified paths
    // whose `dyn Trait` receivers should annotate to a base ClassDef
    // linking the impl subclasses, so a method getattr on the receiver
    // resolves the impl MethodDesc family.  Built from `trait_impl_owners`
    // (before it is consumed below) and forwarded through `CallControl`
    // to `dual_gate_registry`, which mints each family before the
    // class-method seeding.
    //
    // Per-family builder shared by the config and auto-population paths.
    // Concrete owners retain their qualified type identity: two unrelated
    // `Port` structs must become two distinct subclasses, just as RPython
    // keys classes by object identity rather than by the final name segment.
    let make_registration = |trait_qualified: &str,
                             owners: &std::collections::BTreeSet<String>|
     -> Option<call::TraitFamilyRegistration> {
        let impl_roots = owners.iter().cloned().collect();
        Some(call::TraitFamilyRegistration {
            base_root: trait_qualified.to_string(),
            impl_roots,
        })
    };
    // Config-named families first (empty in pyre production).  Preserves
    // the prior spelling-mismatch diagnostic on the `None` arm.
    let mut trait_family_registrations: Vec<call::TraitFamilyRegistration> = config
        .pipeline
        .register_trait_families
        .iter()
        .filter_map(
            |trait_qualified| match trait_impl_owners.get(trait_qualified) {
                Some(owners) => make_registration(trait_qualified, owners),
                None => {
                    // Config validation: a named family that matches no
                    // harvested trait is almost always a spelling mismatch
                    // (the key is the trait's full `name_path()`).  List the
                    // available multi-impl trait paths so the consumer can
                    // correct it.
                    let candidates: Vec<&String> = trait_impl_owners
                        .iter()
                        .filter(|(_, owners)| owners.len() >= 2)
                        .map(|(path, _)| path)
                        .collect();
                    eprintln!(
                        "register_trait_families: no harvested trait matches {trait_qualified:?}; \
                 known multi-impl trait paths: {candidates:?}"
                    );
                    None
                }
            },
        )
        .collect();
    // Auto-population (receiver-dispatch configuration): register EVERY `>=2`-impl trait so its
    // inline `dyn Trait` receiver (lowered to `IndirectCall { family_key }`) narrows
    // to the family base ClassDef.  Union with the config list (dedup by
    // base_root), never replacing it, so an existing configuration stays
    // valid. Minting base/impl subclass classdefs and lowering the indirect
    // call are one decision. Implementations retain their qualified owner
    // paths, so same-leaf types from different modules remain distinct
    // subclasses of their respective trait families.
    {
        let already: std::collections::HashSet<&str> = trait_family_registrations
            .iter()
            .map(|r| r.base_root.as_str())
            .collect();
        let mut auto: Vec<call::TraitFamilyRegistration> = trait_impl_owners
            .iter()
            .filter(|(trait_qualified, owners)| {
                owners.len() >= 2 && !already.contains(trait_qualified.as_str())
            })
            .filter_map(|(trait_qualified, owners)| make_registration(trait_qualified, owners))
            .collect();
        // Deterministic mint order (BTreeMap iteration on `trait_impl_owners`
        // is already sorted, but sort defensively since a HashMap seeded it).
        auto.sort_by(|a, b| a.base_root.cmp(&b.base_root));
        trait_family_registrations.extend(auto);
    }
    call_control.set_trait_family_registrations(trait_family_registrations);
    let trait_unique_impls = unique_trait_impl_roots(&program, trait_impl_owners);
    call_control.set_trait_unique_impls(trait_unique_impls);
    for (trait_leaf, _, method_name, _owner, return_type, hints, graph, _) in
        &concrete_trait_methods
    {
        let key = (trait_leaf.clone(), method_name.clone());
        if concrete_impl_counts.get(&key) != Some(&1) || default_trait_methods.contains(&key) {
            continue;
        }
        // Use this trait-impl method's own graph rather than
        // `lookup_impl_method(owner, method_name)`: when the impl owner
        // also has a same-named *inherent* method (e.g. `PyFrame` has both
        // the inherent `peek_at` and `<PyFrame as SharedOpcodeHandler>::
        // peek_at`), the two collide on the `(owner, name)` key and the
        // lookup resolves to `Err(())` (ambiguous), silently dropping the
        // single-impl devirtualization.  The carried graph is unambiguous.
        let direct_path =
            crate::parse::CallPath::from_segments([trait_leaf.as_str(), method_name.as_str()]);
        // Same uniqueness as `bind_unique_alias_proposals`: a spelling
        // already naming a funcobj is a different pyobj
        // (`bookkeeper.py Bookkeeper.getdesc`).
        if call_control.function_graphs().names_funcobj(&direct_path) {
            continue;
        }
        let expected_key = graph.graph_key();
        let unique = unique_by_graph_key.get(&expected_key).cloned();
        let graph = lazy_graph_source(graph, return_type, &None, false, &[]);
        call_control.register_function_graph(direct_path.clone(), graph);
        alias_unique_call_path(
            &mut call_control,
            unique.as_ref(),
            &direct_path,
            &expected_key,
        );
        // Mirror the default-direct hint registration above so the
        // BFS reaches the same `_reject_function` verdict on this
        // path as on `[impl_type, method]`.
        if !hints.is_empty() {
            call_control.register_function_hints_for(direct_path.clone(), hints.clone());
        }
        for hint in hints {
            match hint.as_str() {
                "elidable" => call_control.mark_elidable(direct_path.clone()),
                "elidable_cannot_raise" => {
                    call_control.mark_cannot_raise_assertion(direct_path.clone())
                }
                "cannot_raise" => call_control.mark_cannot_raise_assertion(direct_path.clone()),
                "may_force" => call_control.mark_may_force_assertion(direct_path.clone()),
                "elidable_or_memerror" => {
                    call_control.mark_memerror_only_assertion(direct_path.clone())
                }
                "loopinvariant" => call_control.mark_loopinvariant(direct_path.clone()),
                _ => {}
            }
        }
    }
    drop(concrete_trait_methods);
    // RPython: direct_call → funcobj.graph — inherent methods are resolved
    // by direct graph linkage, not name-based trait method lookup.
    // Register only in function_graphs under qualified path (Type::method).
    // rustc method-call rule: this owner-leaf bind replaces a trait-impl
    // that occupied the slot first (`register_trait_impl_method` is
    // vacant-only). `method_info.graph` is this inherent's body even when
    // `lookup_impl_method` is ambiguous against a same-leaf trait-impl.
    for method_info in &canonical_inherent_methods {
        let impl_type = method_info
            .self_ty_root
            .as_deref()
            .unwrap_or(&method_info.for_type);
        let path = crate::parse::CallPath::for_impl_method(impl_type, method_info.name.as_str());
        // Read the MIR-built graph; `method_info.graph` is the
        // residual fallback for the handful of MIR-uncovered entries,
        // and for a same-leaf trait-impl that makes the lookup
        // ambiguous.
        let graph: &model::LazyGraph = mir_graph_lookup
            .lookup_impl_method(impl_type, &method_info.name)
            .unwrap_or(&method_info.graph);
        let expected_key = graph.graph_key();
        let unique = unique_by_graph_key.get(&expected_key).cloned();
        // Pair the graph with the method's hints so the BFS-driven
        // `look_inside_graph` synthesises a `SemanticFunction` whose
        // `_reject_function("elidable")` mirrors RPython's
        // `getattr(func, "_elidable_function_", False)`.  Without this
        // the BFS sees impl methods as hint-less and inlines elidable
        // methods (e.g. `PyFrame::nlocals`) that should remain residual.
        // Stamp the source return type onto the graph so the JIT
        // codewriter signature validator reads `FUNC.RESULT` directly off
        // the callee graph (`funcptr._obj.TO.RESULT`), matching the
        // free-function and trait-method registration paths above.
        let graph = lazy_graph_source(graph, &method_info.return_type, &None, false, &[]);
        if method_info.hints.is_empty() {
            call_control.register_function_graph(path.clone(), graph);
        } else {
            call_control.register_function_graph_with_hints(
                path.clone(),
                graph,
                method_info.hints.clone(),
            );
        }
        alias_unique_call_path(&mut call_control, unique.as_ref(), &path, &expected_key);
        // RPython: hints bound to graph identity.
        for hint in &method_info.hints {
            if call_control.mark_aroundstate_hint(path.clone(), hint) {
                continue;
            }
            match hint.as_str() {
                "elidable" => call_control.mark_elidable(path.clone()),
                "elidable_cannot_raise" => call_control.mark_cannot_raise_assertion(path.clone()),
                "cannot_raise" => call_control.mark_cannot_raise_assertion(path.clone()),
                "may_force" => call_control.mark_may_force_assertion(path.clone()),
                "elidable_or_memerror" => call_control.mark_memerror_only_assertion(path.clone()),
                "loopinvariant" => call_control.mark_loopinvariant(path.clone()),
                "close_stack" => call_control.mark_close_stack(path.clone()),
                "cannot_collect" => call_control.mark_cannot_collect(path.clone()),
                "gc_effects" => call_control.mark_external_gc_effects(path.clone()),
                "no_gc_effects" => call_control.mark_no_random_effects_on_gcobjs(path.clone()),
                "funcptr_canraise_false" => call_control.mark_external_cannot_raise(path.clone()),
                _ => {}
            }
        }
    }
    drop(canonical_inherent_methods);
    drop(mir_graph_lookup);
    prof.mark("  concrete-trait + inherent method registration");
    // Permanent census: a trait-impl whose (self_ty_root, name) matches
    // an inherent is a different pyobj (`bookkeeper.py Bookkeeper.getdesc`).
    // Charon's `<Impl>` token is not injective on that pair.
    if crate::translator::rtyper::cutover::rtyper_verbose_enabled() {
        for func in &program.functions {
            let Some(identity) = func.trait_impl_identity.as_deref() else {
                continue;
            };
            let Some(owner) = func.self_ty_root.as_deref() else {
                continue;
            };
            if !inherent_method_keys.contains(&(owner.to_string(), func.name.clone())) {
                continue;
            }
            let trait_label = func.trait_root.as_deref().unwrap_or(identity);
            let identity_path =
                crate::front::mir::trait_impl_identity_path(owner, identity, &func.name).join("::");
            eprintln!(
                "[MAJIT_FRONT inherent-trait collision] {owner}::{} trait={trait_label} identity={identity_path}",
                func.name
            );
        }
    }
    // `warmspot.py check_access_directly_sanity`: every spelling of one
    // trait-impl funcobj shares one GraphKey (`bookkeeper.py
    // Bookkeeper.getdesc`). Charon's `<Impl>` token, `for_impl_method`,
    // and the unsplit owner hint are those spellings. Pass 1 skips
    // declared graphs, so `describe_declared_funcobj` reuses via
    // `existing_graphstore_entry` only when GraphStore aliases them.
    // A colliding inherent of the same (owner, name) is a different
    // pyobj — skip owner and `<Impl>` spellings; only the identity path
    // stays on share. The only extra proposal is the trait-root spelling
    // `[trait_root, leaf]`, which the inherent does not share; it joins
    // the ambiguity census so two impls of one trait leave it unbound
    // (`bookkeeper.py Bookkeeper.getdesc`).
    for func in &program.functions {
        let Some(identity) = func.trait_impl_identity.as_deref() else {
            continue;
        };
        let has_colliding_inherent = func.self_ty_root.as_ref().is_some_and(|owner| {
            inherent_method_keys.contains(&(owner.clone(), func.name.clone()))
        });
        call_control
            .function_graphs_mut()
            .share_trait_impl_funcobj_aliases(
                func.self_ty_root.as_deref(),
                &func.module_path,
                identity,
                &func.name,
                has_colliding_inherent,
                func.trait_root.as_deref(),
            );
    }
    {
        let mut proposals = Vec::new();
        for func in &program.functions {
            let Some(identity) = func.trait_impl_identity.as_deref() else {
                continue;
            };
            let has_colliding_inherent = func.self_ty_root.as_ref().is_some_and(|owner| {
                inherent_method_keys.contains(&(owner.clone(), func.name.clone()))
            });
            proposals.extend(
                call_control
                    .function_graphs()
                    .collect_trait_impl_alias_proposals(
                        func.self_ty_root.as_deref(),
                        &func.module_path,
                        identity,
                        &func.name,
                        has_colliding_inherent,
                        func.trait_root.as_deref(),
                    ),
            );
        }
        call_control
            .function_graphs_mut()
            .bind_unique_alias_proposals(proposals);
    }
    // Identity path is an alias of the harvest funcobj already in the
    // store (`Bookkeeper.getdesc`). Bind unique onto harvest only when
    // harvest already names this funcobj's GraphKey (`alias_unique_call_path`).
    for func in &program.functions {
        let unique = unique_call_path(func);
        let expected_key = func.lazy_graph().graph_key();
        for harvest in harvest_call_paths(func) {
            alias_unique_call_path(&mut call_control, unique.as_ref(), &harvest, &expected_key);
        }
    }
    // DISPLAY/harvest is the `get_jitcode` / `getfunctionptr` key
    // (`call.py CallControl.get_jitcode`). Stamp it after every alias is
    // bound so a HashMap-order first-bound crate prefix cannot become the
    // jitcodes key.
    for func in &program.functions {
        if let Some(harvest) = harvest_registration_path(func) {
            call_control
                .function_graphs_mut()
                .mark_canonical_path(&harvest);
        }
    }
    prof.mark("  trait-impl + unique + canonical aliases");
    // Residual `__inst_` DISPLAY is the FunDecl identity spelling
    // (`FunctionDesc.cachedgraph` / `getfunctionptr(graph)`), never the
    // bare-leaf alias `free_function_alias_paths` bound first.
    for func in &program.functions {
        let Some(identity) = unique_call_path(func) else {
            continue;
        };
        if !identity
            .segments
            .last()
            .is_some_and(|leaf| leaf.contains("__inst_"))
        {
            continue;
        }
        let graphs = call_control.function_graphs_mut();
        if graphs.key_for(&identity).is_none() {
            if let Some(harvest) = harvest_registration_path(func) {
                graphs.share_path(identity.clone(), &harvest);
            } else {
                continue;
            }
        }
        graphs.mark_residual_inst_canonical_path(&identity);
    }
    // Residual FunDecls collected as signature-only stubs. Each
    // producer has the FunDecl: bind identity onto its own harvest
    // when harvest is free. A harvest occupant is another funcobj
    // (`Bookkeeper.getdesc`); do not infer from call-site harvest.
    call_control.publish_residual_fun_decl_identities();
    for &(full_path, fnaddr) in fnaddr_bindings {
        call_control.register_macro_helper_trace_fnaddr(full_path, fnaddr);
    }
    for &(module_path_with_crate, impl_type_as_written, method, fnaddr) in impl_fnaddr_bindings {
        call_control.register_macro_impl_helper_trace_fnaddr(
            module_path_with_crate,
            impl_type_as_written,
            method,
            fnaddr,
        );
    }
    majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
        let addr = desc.get() as i64;
        if addr == 0 {
            return;
        }
        let Some((module_path_with_crate, impl_type_as_written, method)) =
            desc.impl_fnaddr_binding()
        else {
            return;
        };
        call_control.register_macro_impl_helper_trace_fnaddr(
            module_path_with_crate,
            impl_type_as_written,
            method,
            addr,
        );
    });
    majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
        call_control.attach_helper_fnaddr_abi(desc.get() as i64, desc.abi);
    });
    prof.mark("  residual identities + fnaddr bindings");
    // RPython: GC transformer sets _gctransformer_hint_close_stack_,
    // _gctransformer_hint_cannot_collect_ on functions, and
    // random_effects_on_gcobjs on external function objects.
    // In majit, detect these from #[jit_close_stack], #[jit_cannot_collect],
    // #[jit_gc_effects] attributes on functions in the parsed source.
    // RPython: hints are bound to the function/graph object, not the name.
    // Register under ALL canonical paths so any call-site lookup finds them.
    for func in &program.functions {
        if func.hints.is_empty() {
            continue;
        }
        // Build all canonical paths for this function.  Free functions
        // must use the same alias spelling set as the graph-alias loop
        // above so a module-qualified call site finds both the graph
        // AND the hints (elidable/loopinvariant/cannot_collect/oopspec).
        let mut paths = if let Some(ref owner) = func.self_ty_root {
            // impl method: ["owner", "method"]. A colliding trait-impl
            // keeps only the identity path so its hints do not stamp the
            // inherent's two-segment spelling.
            let skip_two_segment = func.trait_impl_identity.is_some()
                && inherent_method_keys.contains(&(owner.clone(), func.name.clone()));
            let mut paths = Vec::new();
            if !skip_two_segment {
                paths.push(crate::parse::CallPath::from_segments([
                    owner.as_str(),
                    func.name.as_str(),
                ]));
            }
            if let Some(identity) = func.trait_impl_identity.as_deref() {
                paths.push(crate::parse::CallPath::from_segments(
                    crate::front::mir::trait_impl_identity_path(owner, identity, &func.name),
                ));
            }
            paths
        } else {
            // Same alias-spelling set as the graph-registration loop
            // above so every spelling the call-site might canonicalise
            // to also finds the `#[oopspec]` / `#[loop_invariant]` /
            // `#[cannot_collect]` / elidable hint.
            free_function_alias_paths(
                &func.name,
                &func.module_path,
                &program.struct_fields.foreign_callables,
            )
        };
        paths.retain(|path| !unique_paths.contains(path));
        if let Some(path) = unique_call_path(func) {
            paths.push(path);
        }
        for path in &paths {
            call_control.mark_decorator_hints(path, &func.hints);
        }
    }
    // A helper may never appear in `program.functions` (no body, or the
    // body did not lower) and still be the target of a residual call.
    // Decorator attrs live on the funcobj either way (`call.py`
    // `guess_call_kind` / `getcalldescr`).
    apply_harvested_funcobj_hints(&mut call_control, &program.harvested_hints);
    let function_count = program.functions.len();
    let inherited_trait_defaults = std::mem::take(&mut program.inherited_trait_defaults);
    let residual_fn_catalog = std::mem::take(&mut program.residual_fn_catalog);
    drop(trait_concrete_impl_types);
    drop(trait_method_overrides);
    drop(leaf_identities);
    drop(program);
    drop(canonical_function_alias_source);
    drop(inherent_method_keys);
    drop(unique_paths);
    drop(unique_by_graph_key);
    drop(struct_layout_variants);
    drop(default_trait_methods);
    drop(concrete_impl_counts);
    drop(repr_transparent);
    drop(rewritten_origportals);
    trim_host_allocator();
    prof.mark("  decorator + harvested hints");

    // RPython: setup_jitdriver(jitdriver_sd) — register every explicit
    // portal and its green/red layout. Portal binding and graph discovery
    // are independent of any interpreter dispatch representation.
    // Helper-only analysis (`helper_roots` non-empty) has no portal.
    if helper_roots.is_empty() {
        register_configured_jitdrivers(
            &mut call_control,
            &config.pipeline.jit_drivers,
            &config.pipeline.transform.jitdriver_receiver_roots,
        );
    }
    prof.mark("  register_configured_jitdrivers");
    // call.py seeds inline_calls_to helper graphs so residual opcode
    // callees join the BFS; a helper-only pipeline still accepts them.
    for path in &config.pipeline.helper_graphs {
        call_control.register_helper_graph(path.clone());
    }
    // `lower_error_carrier_edges` inserts `to_exc_object(carrier)` at each
    // carrier raise after this BFS, so no source graph calls it.  Seed it
    // like an `inline_calls_to` helper so the inserted call is a regular
    // call of its graph (`call.py` `CallControl.find_all_graphs`).
    if let Some(segments) = call_control.error_carrier().to_exc_object.clone() {
        call_control.register_helper_graph(parse::CallPath::from_segments(segments));
    }
    // warmspot.py WarmRunnerDesc.make_virtualizable_infos —
    // assigns each registered driver's virtualizable metadata only after the
    // complete driver set exists.
    call_control.make_virtualizable_infos(|jd_idx, vtypeptr_token, cpu| {
        vinfo_factory(jd_idx, vtypeptr_token, cpu)
    });
    // Register oopspecs for jit.* builtin functions.
    // rlib/jit.py: these functions carry @oopspec("jit.*") decorators;
    // the codewriter converts calls to them into dedicated opcodes.
    for (func_name, spec) in &[
        // rlib/jit.py — @oopspec("jit.*") decorated functions
        ("isconstant", "jit.isconstant"),
        ("isvirtual", "jit.isvirtual"),
        ("current_trace_length", "jit.current_trace_length"),
        ("jit_debug", "jit.debug"),
        ("assert_green", "jit.assert_green"),
        // NOTE: conditional_call!/conditional_call_elidable!/record_known_result!
        // are handled by jitcode_lower (proc-macro level), not here.
        // They are macro_rules! that the codewriter AST parser does not expand.
        // `jit.force_virtual` is `support.py _ll_1_jit_force_virtual`; the
        // interpreter residual is `executioncontext::force_vref` and is
        // marked below, not as `jit::force_virtual`.
    ] {
        // Register under common call-site path patterns.
        for path in [
            parse::CallPath::from_segments(["jit", func_name]),
            parse::CallPath::from_segments(["crate", "jit", func_name]),
            parse::CallPath::from_segments(["majit_metainterp", "jit", func_name]),
            parse::CallPath::from_segments(["majit_rlib", "jit", func_name]),
        ] {
            call_control.mark_oopspec(path, spec.to_string());
        }
    }
    // rlist.py — `@jit.oopspec("newlist_clear(count)")` on
    // `_ll_alloc_and_clear`.  The helper graph is minted by the rtyper
    // (`rtype_alloc_and_set`), so there is no source-level `#[oopspec]`
    // attribute for the walker above to harvest.  Attach the spec here,
    // keyed on the minted graph's NAME — the codewriter derives the
    // CallPath from the funcptr's graph name (`target_to_path`), so a
    // `direct_call` to the clear helper lowers to `new_array_clear`
    // instead of residualizing.  `alloc_and_set_sub_names` mints a
    // per-layout clear helper (`_ll_alloc_and_clear` resized,
    // `_ll_fixed_alloc_and_clear` fixed) so the `(name, args, ret)` helper
    // cache stays disjoint; both names must carry the spec.
    for clear_name in ["_ll_alloc_and_clear", "_ll_fixed_alloc_and_clear"] {
        call_control.mark_oopspec(
            parse::CallPath::from_segments([clear_name]),
            "newlist_clear(count)".to_string(),
        );
    }
    // `rlist.py` `listeq_unroll_case` calls `jit.isvirtual`. The helper
    // graph is minted as `_ll_listeq_isvirtual_{fixed,resized}` and
    // `direct_call`s `majit_rlib::jit::isvirtual` (`NonConstant(False)`
    // interpreter fallback lives in that intrinsic). The oopspec is on
    // `rlib/jit.py` `isvirtual`; this mark also rewrites a call of the
    // helper name itself when BFS does not look inside.
    for isvirtual_name in ["_ll_listeq_isvirtual_fixed", "_ll_listeq_isvirtual_resized"] {
        call_control.mark_oopspec(
            parse::CallPath::from_segments([isvirtual_name]),
            "jit.isvirtual".to_string(),
        );
    }

    // `LLHelpers.ll_str2unicode` owns
    // `@jit.oopspec("str.str2unicode(str)")` in `rstr.py`.  Pyre's rtyper
    // synthesizes that helper graph (`build_ll_str2unicode_helper_graph`), so
    // it has no source-level Rust attribute for the hint harvester above to
    // see. Attach the upstream function-owned oopspec to the synthesized
    // graph name, just as the neighboring synthesized list and builder
    // helpers receive theirs.
    call_control.mark_oopspec(
        parse::CallPath::from_segments(["ll_str2unicode"]),
        "str.str2unicode(str)".to_string(),
    );

    // `rutf8.first_non_ascii_char` owns `@jit.elidable` in `rutf8.py` and
    // no oopspec.  The helper graphs are minted in the rich model
    // (`build_ll_minmax_graph` / `minmax_path`) because the `is_ascii`
    // rewrite runs on the front spine before prepass; `mark_elidable` is
    // the harvested `#[majit_macros::elidable]` stamp
    // (`func._elidable_function_`, `call.py`).
    front::slice_ascii::register_first_non_ascii_char_helpers(&mut call_control);

    // `rstr.py` `LLHelpers.ll_join_chars` — look-inside copy of a list of
    // chars into a `STR`. Minted in the rich model because the Vec<u8> →
    // shared `&[u8]` rewrite runs on the front spine before prepass.
    front::join_chars::register_ll_join_chars_helper(&mut call_control);
    // Inverse: `STR` → list of unsigned (`Vec<u8>`). `list(str)` yields
    // `Char`; a `Vec<u8>` item is `r_uint` (`ord` of each char).
    front::join_chars::register_ll_str2uintlist_helper(&mut call_control);
    // `rffi.py` `charpsize2str` — look-inside window → STR copy
    // (`rstr.py` `mallocstr` analogue plus the raw-to-string copy).
    // Minted in the rich model because the Wtf8-from-bytes Ok window
    // rewrite runs on the front spine before prepass.
    front::join_chars::register_ll_charpsize2str_helper(&mut call_control);
    // Dest-list sibling: window → unsigned list (`rffi.py`
    // `charpsize2str` as `[0] * size` then indexed `setitem`). Minted
    // because `<[u8]>::to_vec` of a window rewrites on the front spine
    // before prepass.
    front::join_chars::register_ll_charpsize2uintlist_helper(&mut call_control);
    // `unicodeobject.py` `_index_to_byte` without index storage:
    // `Wtf8CodePoints::nth` walks with `rutf8.py` `next_codepoint_pos`
    // / `codepoint_at_pos`. Minted because the rewrite runs on the
    // front spine before prepass.
    front::wtf8_nth::register_ll_wtf8_nth_helper(&mut call_control);

    // `ll_math.sqrt_nonneg` assigns
    // `sqrt_nonneg.oopspec = "math.sqrt_nonneg(x)"` after the function
    // definition. The interpreter owner is `sqrt_nonneg` in
    // `descroperation.rs`, which also carries `#[oopspec]` / `#[elidable]`
    // so the harvester registers every alias path. This bare-name mark is
    // the owner-side spelling `target_to_path` resolves for that callee;
    // `_handle_math_sqrt_call` then asks for `EF_ELIDABLE_CANNOT_RAISE`.
    call_control.mark_oopspec(
        parse::CallPath::from_segments(["sqrt_nonneg"]),
        "math.sqrt_nonneg(x)".to_string(),
    );

    // `support.py _ll_1_jit_force_virtual` owns
    // `@oopspec("jit.force_virtual(inst)")`. The interpreter residual is
    // `executioncontext::force_vref` (`virtualref.py
    // force_virtual_if_necessary`), which also carries `#[oopspec]` so
    // the harvester registers every alias path. This bare-name mark is
    // the owner-side spelling `target_to_path` resolves for that callee;
    // `_handle_jit_call` then asks for `OS_JIT_FORCE_VIRTUAL`.
    call_control.mark_oopspec(
        parse::CallPath::from_segments(["force_vref"]),
        "jit.force_virtual(inst)".to_string(),
    );
    call_control.mark_oopspec_argnames(
        parse::CallPath::from_segments(["force_vref"]),
        vec!["inst".to_string()],
    );

    // rbuilder.py `ll_shrink_final` calls `rgc.ll_shrink_array(buf, size)`,
    // whose `@jit.oopspec("rgc.ll_shrink_array")` is minted by the rtyper
    // (`rtype_builder_build`'s nested `ll_shrink_array` helper) with a stub
    // body, so there is no source-level `#[oopspec]` for the walker to
    // harvest.  Attach the spec here, keyed on the minted graph's NAME — the
    // codewriter's `_handle_rgc_call` then lowers the `direct_call` to a
    // `ShrinkArray` residual with a trailing `-live-` instead of tracing the
    // stub body.
    call_control.mark_oopspec(
        parse::CallPath::from_segments(["ll_shrink_array"]),
        "rgc.ll_shrink_array".to_string(),
    );

    // rgc.py `@jit.oopspec('list.ll_arraymove(array, source_start,
    // dest_start, length)')`. The rtyper mints this generic helper graph,
    // so its decorator cannot be harvested from a Rust source item above.
    call_control.mark_oopspec(
        parse::CallPath::from_segments(["ll_arraymove"]),
        "list.ll_arraymove(array, source_start, dest_start, length)".to_string(),
    );
    // rgc.py `@jit.oopspec('list.ll_arraycopy(source, dest, source_start,
    // dest_start, length)')`.  The rtyper and the rich-spine getslice
    // helpers both mint a `direct_call` of this name, so the decorator
    // cannot be harvested from a Rust source item above.
    call_control.mark_oopspec(
        parse::CallPath::from_segments(["ll_arraycopy"]),
        "list.ll_arraycopy(source, dest, source_start, dest_start, length)".to_string(),
    );
    // `rlist.py` `@jit.oopspec('list.delslice_startonly(l, start)')` on
    // `ll_listdelslice_startonly`. `look_inside_iff` moves the spec onto
    // the trampoline (`rlib/jit.py`). `_handle_list_call` has no
    // `do_resizable_list_delslice_*`; a marked oopspec residualizes.
    call_control.mark_oopspec(
        parse::CallPath::from_segments(["ll_listdelslice_startonly_trampoline"]),
        "list.delslice_startonly(l, start)".to_string(),
    );
    // `rlist.py` `ll_listdelslice_startstop.oopspec =
    // 'list.delslice_startstop(l, start, stop)'`. Same residual path.
    call_control.mark_oopspec(
        parse::CallPath::from_segments(["ll_listdelslice_startstop"]),
        "list.delslice_startstop(l, start, stop)".to_string(),
    );

    // `collectanalyze.py analyze_simple_operation` answers True for the
    // allocation operations — `malloc` / `malloc_varsize` with `flavor='gc'`,
    // and any LLOp declared `canmallocgc=True`.  Upstream sees them because
    // they are operations in a graph it lowered.  `majit_gc` is not among the
    // crates `scripts/extract-llbc.py` lowers, so the same allocations arrive
    // here as calls to a callee with no graph, and `analyze_can_collect`'s
    // no-graph arm has nothing to read.  Nothing in a non-lowered crate's
    // source can carry a declaration across, so it is written here — the same
    // place upstream writes the one declaration it cannot derive either
    // (`random_effects_on_gcobjs=True` at the `llexternal` callsite,
    // `_rffi_stacklet.py`).
    //
    // `mark_canmallocgc`, not `mark_external_gc_effects`: random effects
    // additionally answer `RandomEffectsAnalyzer` True, which upstream never
    // does for an allocation (`effectinfo.py`) and which would make
    // every elidable caller of a bigint allocator a contradiction
    // (`assert not (elidable_function and random_effects_on_gcobjs)`,
    // `rffi.py`).
    //
    // Every entry below reaches a collection on its slow path: the
    // `*_collecting_*` allocators run a minor collection when the nursery
    // cannot satisfy the request, and the `collect_*` entries are requested
    // collections outright (`lloperation.py` marks both `gc__collect`
    // and `gc__collect_step` `canmallocgc=True`).  Their non-collecting twins
    // (`alloc_fast_nursery_typed`, `alloc_nursery_headerless_no_collect`, …)
    // are deliberately absent: they spill to old-gen instead of collecting.
    for gc_entry in [
        "alloc_nursery_collecting_typed",
        "alloc_nursery_collecting_typed_rooted",
        "alloc_fast_nursery_collecting_typed_rooted",
        "alloc_fast_nursery_collecting_typed_roots",
        "standalone_alloc_nursery_collecting_typed_rooted",
        "standalone_alloc_fast_nursery_collecting_typed_rooted",
        "standalone_alloc_fast_nursery_collecting_typed_roots",
        "collect_full",
        "collect_step",
        "collect_oldgen_nonmoving",
        "maybe_collect_for_external_malloc",
    ] {
        call_control.mark_canmallocgc(parse::CallPath::from_segments(["majit_gc", gc_entry]));
    }
    prof.mark("  virtualizable infos + oopspecs");
    // warmspot.py `WarmRunnerDesc.__init__`: `if policy is None: policy =
    // JitPolicy()`.
    let mut default_policy;
    let policy: &mut dyn policy::JitPolicy = match policy {
        Some(policy) => policy,
        None => {
            default_policy = policy::DefaultJitPolicy::new();
            &mut default_policy
        }
    };
    // warmspot.py copies cpu.supports_* onto the policy before the BFS.
    // Both 64-bit CPUs support floats. longlong is the 32-bit CPU flag.
    // singlefloats stay off: f32 arithmetic has no cast_singlefloat_to_float
    // wrapper, so an accepted f32 graph would lower over the integer-bank
    // bit pattern.
    policy.state_mut().set_supports_floats(true);
    policy
        .state_mut()
        .set_supports_longlong(crate::codewriter::longlong::supports_longlong());
    policy.state_mut().set_supports_singlefloats(false);
    if helper_roots.is_empty() {
        call_control.find_all_graphs(policy);
    } else {
        call_control.find_helper_graphs(policy, helper_roots);
    }
    policy
        .state()
        .dump_unsafe_loops_to_udir()
        .expect("dump_unsafe_loops");
    call_control.release_clean_mmap_pages();
    trim_host_allocator();
    prof.mark("  find_all_graphs");
    prof.note(|| {
        // Two different populations are each legitimately "the universe" the
        // closure could be read against, and they differ by ~4x:
        // `program.functions` is what was lowered into this program, while
        // `function_graphs` is the eagerly-lowered registry that
        // `candidate_graph_count`'s own doc names.  Print both absolutes with
        // the field each comes from — a bare quotient leaves the reader to
        // supply the denominator, and picking the other one yields a number
        // that is arithmetically correct and means something else entirely.
        format!(
            "  portal closure: {} candidate graphs; denominators: \
             {} lowered functions (program.functions), \
             {} registered graphs (function_graphs)",
            call_control.candidate_graph_count(),
            function_count,
            call_control.function_graphs().len(),
        )
    });

    // The canonical jitcode emitter below is the production analysis
    // path; `ProgramPipelineResult.functions` / `total_*` remain diagnostic fields.
    let mut pipeline = pipeline::ProgramPipelineResult {
        functions: Vec::new(),
        jit_drivers: Vec::new(),
        jitcodes: Vec::new(),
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
        total_blocks: 0,
        total_ops: 0,
        total_vable_rewrites: 0,
        minted_exception_classes: Vec::new(),
    };

    mark_phase!("call_control + canonical_trait_impls + register graphs");
    call_control.set_exc_pytype_rows(
        static_addrs
            .pytypes
            .iter()
            .map(|(key, addr)| ((*key).to_string(), *addr))
            .collect(),
    );
    let intern_refs = intern_ref_rows_for_jitcodes(static_addrs.refs, static_addrs.memo);
    let (jitcodes, indirectcalltarget_indices, insns, descrs, all_liveness, callinfo_rows) =
        make_jitcodes(
            &config.pipeline,
            &mut call_control,
            &mut prof,
            static_addrs.pytypes,
            static_addrs.pytypes_by_struct,
            &intern_refs,
        );
    mark_phase!("make_jitcodes");
    // warmspot.py `WarmRunnerDesc.finish` after `make_jitcodes`: unique
    // `vinfo.finish()` then `replace_force_virtualizable_with_call` over
    // remaining residual force ops. Looked-inside copies are already
    // deleted by `rewrite_op_jit_force_virtualizable`.
    call_control.finish();
    // Every body the pipeline builds is built by now.
    front::mir::report_lowering_skips(&lowering_skips);
    // callee census: how many callees the six `getcalldescr` analyzers answer as
    // upstream's declared-external arm without a declaration behind them.
    // Off by default — it is a whole extra walk of the registered universe,
    // and it reports a population, not a defect.
    if std::env::var_os("MAJIT_CALLEE_CENSUS").is_some_and(|v| v == "1") {
        eprint!("{}", call_control.unknown_callee_census());
        // the unused-override check's falsifier. `call_target_matches_loose` reports a
        // non-match by returning `false`, so an override entry that names a
        // spelling no call site carries is silently never consulted. Printed
        // beside the census because that is where the spellings it must
        // reproduce are read from.
        for line in codewriter::jtransform::call_effect_override_census(
            &config.pipeline.transform.call_effects,
        ) {
            eprintln!("[callee census] {line}");
        }
    }
    pipeline.jit_drivers = call_control
        .jitdrivers_sd()
        .iter()
        .map(|driver| pipeline::CompiledJitDriver {
            portal: driver.portal_graph.clone(),
            portal_runner: driver.portal_runner.clone(),
            main_jitcode_index: driver
                .mainjitcode
                .as_ref()
                .expect("configured JIT driver must have a main JitCode")
                .index(),
            greens: driver.greens.clone(),
            reds: driver.reds.clone(),
            // The graph-derived kinds jtransform recorded at the merge point,
            // not the declaration on `green_kinds` / `red_kinds`: those are
            // optional and a driver may leave them empty.
            green_args_spec: driver.green_args_spec.clone(),
            red_args_types: driver.red_args_types.clone(),
            red_marker_positions: driver.red_marker_positions.clone(),
            virtualizables: driver.virtualizables.clone(),
        })
        .collect();
    pipeline.jitcodes = jitcodes;
    pipeline.symbolic_fnaddr_paths = call::symbolic_fnaddr_paths_snapshot();
    pipeline.symbolic_fnaddr_targets = symbolic_fnaddr_targets_from(
        &pipeline.symbolic_fnaddr_paths,
        &call_control,
        &symbolic_target_decl_index,
    );
    drop(symbolic_target_decl_index);
    call_control.release_unbuilt_graph_builders();
    trim_host_allocator();
    pipeline.indirectcalltarget_indices = indirectcalltarget_indices;
    // Mirror of `CallControl::jitcodes` (RPython `call.py self.jitcodes`)
    // captured before `call_control` is dropped. Needed because consumers
    // that look up a JitCode by graph identity cannot reconstruct the key
    // from the alloc-ordered `pipeline.jitcodes` vector alone.
    pipeline.jitcodes_by_path = call_control.jitcodes().clone();
    // GraphStore aliases of each canonical jitcodes key. Frozen into
    // `JitCodeIndex.alias_groups` so `pathed_jitcode` can resolve any
    // spelling of the one graph (`call.py CallControl.get_jitcode` keys
    // by graph object). `CallControl.jitcodes` itself stays one harvest key.
    {
        let graphs = call_control.function_graphs();
        let mut alias_groups = vec![Vec::new(); pipeline.jitcodes.len()];
        for (canonical, jitcode) in &pipeline.jitcodes_by_path {
            let idx = jitcode.index();
            if idx >= alias_groups.len() {
                continue;
            }
            alias_groups[idx] = graphs
                .alias_paths(canonical)
                .into_iter()
                .filter(|alias| alias != canonical)
                .collect();
        }
        pipeline.jitcode_alias_paths = alias_groups;
    }
    pipeline.inherited_trait_defaults = inherited_trait_defaults;
    pipeline.insns = insns;
    pipeline.descrs = descrs;
    // Snapshotted in `make_jitcodes` from the assembler's shared `all_liveness`
    // table (the target of `pyjitpl.py:2264 self.liveness_info =
    // "".join(asm.all_liveness)`) so the runtime can resolve the `BC_LIVE`
    // offsets baked into `JitCode.code`.
    pipeline.all_liveness = all_liveness;
    pipeline.callinfo_rows = callinfo_rows;
    // Taken after `make_jitcodes`, when every `EffectInfo` has been built and
    // so every raw-set member has passed through its `get_*_descr` mint site.
    // The equivalent of what `descr.py setup_descrs` would have picked up
    // for free had the analyzer and the runtime shared one gccache.
    pipeline.ei_descr_mints = majit_ir::descr::ei_descr_mints_snapshot();
    // The hints still on `call_control` are the hierarchies
    // `mint_exception_class_hierarchies` recorded. Flatten them before
    // `call_control` is dropped so the prepass can emit one static per
    // class without carrying the host arcs across serde.
    pipeline.minted_exception_classes =
        front::llbc_hints::minted_exception_class_rows(&call_control.exception_class_hints);
    assembler::attach_minted_exception_raw_owned_drops(
        &call_control,
        &mut pipeline.minted_exception_classes,
    );
    pipeline.residual_shim_targets = call_control.residual_shim_targets(&residual_fn_catalog);

    pipeline
}

/// RPython `CodeWriter.setup_jitdriver` validation and registration.
fn register_configured_jitdrivers(
    call_control: &mut call::CallControl,
    specs: &[pipeline::JitDriverSpec],
    driver_roots: &[String],
) {
    assert!(
        !specs.is_empty(),
        "full JitCode analysis requires at least one explicit JIT driver"
    );
    // `warmspot.py split_graph_and_record_jitdriver` records a driver per
    // merge point it finds; a marker of any other driver is not rewritten.
    let mut receiver_roots: Vec<String> = Vec::new();
    for (index, spec) in specs.iter().enumerate() {
        assert!(
            !spec.portal.segments.is_empty(),
            "JIT driver {index} has an empty portal CallPath"
        );
        assert!(
            spec.red_types.is_empty() || spec.red_types.len() == spec.reds.len(),
            "JIT driver `{}` has {} red types for {} reds",
            spec.portal.canonical_key(),
            spec.red_types.len(),
            spec.reds.len(),
        );
        let portal_graph = call_control.function_graphs().get(&spec.portal);
        assert!(
            portal_graph.is_some(),
            "configured JIT driver portal `{}` does not resolve to an exact graph; \
             configure its qualified CallPath rather than a leaf-name alias",
            spec.portal.canonical_key(),
        );
        let portal_graph = portal_graph.unwrap();
        assert!(
            !specs[..index].iter().any(|previous| {
                call_control
                    .function_graphs()
                    .get(&previous.portal)
                    .is_some_and(|previous_graph| {
                        std::rc::Rc::ptr_eq(&previous_graph, &portal_graph)
                    })
            }),
            "duplicate JIT driver portal graph for `{}`; aliases of one graph \
             must share one JitDriverStaticData",
            spec.portal.canonical_key(),
        );
        if let Some((block, index)) =
            crate::codewriter::support::find_jit_merge_point(&portal_graph, driver_roots)
            && let crate::model::OpKind::Call {
                target:
                    crate::model::CallTarget::Method {
                        receiver_root: Some(root),
                        ..
                    },
                ..
            } = &portal_graph.block(block).operations[index].kind
            && !receiver_roots.contains(root)
        {
            receiver_roots.push(root.clone());
        }
    }
    call_control.set_jitdriver_receiver_roots(receiver_roots);
    let mut split_portal_roots: Vec<crate::parse::CallPath> = specs
        .iter()
        .filter(|spec| spec.split_portal)
        .map(|spec| spec.portal.clone())
        .collect();
    if !split_portal_roots.is_empty() {
        // `warmspot.py split_graph_and_record_jitdriver` copies each portal
        // after the annotator has already flagged merge-point reds. Run the
        // annotator analog once across all original split-portal graphs so
        // inherit reads converged `access_directly_call_results`
        // (`annrpython.py recursivecall`) without re-walking shared callees per
        // driver. Reversing preserves first-driver-first `todo.pop()` order.
        split_portal_roots.reverse();
        call_control.annotate_access_directly(&split_portal_roots);
    }
    for (index, spec) in specs.iter().enumerate() {
        // `warmspot.py find_portals` runs
        // `support.autodetect_jit_markers_redvars(graph)` on the original
        // (`op.args.extend(reds_v)`), then `split_graph_and_record_jitdriver`
        // copies it so original and portal share greens + autodetected reds.
        // `rewrite_jit_merge_points` later turns origportalgraph's marker
        // into `return portal_runner(*greens, *reds)` with that `jd.numreds`.
        // `spec.reds` is empty when `reds='auto'`.
        let mut numreds = spec.reds.len();
        let mut extra_declared: Vec<crate::model::ValueType> = Vec::new();
        let mut autored_positions: Option<Option<Vec<u32>>> = None;
        let mut seed_red_kinds = spec.red_kinds.clone();
        let portal_path = if !spec.split_portal {
            spec.portal.clone()
        } else {
            // `warmspot.py find_portals` mutates the original marker before
            // `copygraph`, so the portal copy and `rewrite_jit_merge_point`
            // (`jd._jit_merge_point_in`) see the same greens+reds.
            numreds = {
                let original = call_control
                    .function_graphs_mut()
                    .get_mut(&spec.portal)
                    .expect("portal graph remains after annotate_access_directly");
                if spec.autoreds {
                    let (marker_block, marker_index) =
                        crate::codewriter::support::find_jit_merge_point(original, driver_roots)
                            .expect("no jit_merge_point found in configured portal graph");
                    let greens = match &original
                        .block(marker_block)
                        .operations
                        .get(marker_index)
                        .expect("find_jit_merge_point returned a live marker")
                        .kind
                    {
                        crate::model::OpKind::Call { args, .. } => args
                            .iter()
                            .skip(1)
                            .take(spec.greens.len())
                            .filter_map(|a| a.as_variable().cloned())
                            .collect::<Vec<_>>(),
                        _ => panic!("jit_merge_point must be a call"),
                    };
                    let reds = crate::codewriter::jtransform::autodetect_jit_markers_redvars(
                        original,
                        &greens,
                        driver_roots,
                    );
                    // The marker's explicit red operands are this port's
                    // declaration of which live variable is which. Record
                    // `red_marker_positions` against that payload before
                    // truncating it to the autodetected list
                    // (`jtransform.py` `autodetect_jit_markers_redvars`,
                    // `warmspot.py` `make_args_specification`).
                    let explicit_reds =
                        match &original.block(marker_block).operations[marker_index].kind {
                            crate::model::OpKind::Call { args, .. } => args
                                .iter()
                                .skip(1 + spec.greens.len())
                                .filter_map(|a| a.as_variable().cloned())
                                .collect::<Vec<_>>(),
                            _ => panic!("jit_merge_point must be a call"),
                        };
                    autored_positions =
                        Some(crate::codewriter::jtransform::red_marker_positions_for(
                            &spec.portal.canonical_key(),
                            &reds,
                            &explicit_reds,
                            None,
                        ));
                    // `support.py autodetect_jit_markers_redvars` does
                    // `op.args.extend(reds_v)` on a marker that carries greens
                    // only (`reds='auto'` drivers never pass reds). pyre's
                    // source marker carries hook payload after the greens, and
                    // `jtransform.rs try_handle_jit_marker` already ignores
                    // `user_args[num_greens..]` for an autoreds driver
                    // (`reds_raw = detected_reds...`). Truncate to receiver
                    // plus greens so the marker becomes
                    // `receiver, greens..., autodetected reds...`.
                    match &mut original.block_mut(marker_block).operations[marker_index].kind {
                        crate::model::OpKind::Call { args, .. } => {
                            args.truncate(1 + spec.greens.len());
                            args.extend(reds.iter().cloned().map(crate::model::LinkArg::from));
                        }
                        _ => panic!("jit_merge_point must be a call"),
                    }
                    // `seed_split_portal_input_ops` reuses `declared` for
                    // named-red drivers. Autoreds extras have empty
                    // `red_kinds`, so type each green+red from this original
                    // graph (`producer_input_type` chases inputargs) before
                    // `copygraph`.
                    extra_declared = {
                        let mut vars = greens;
                        vars.extend(reds.iter().cloned());
                        vars.iter()
                            .map(|var| {
                                crate::codewriter::support::producer_input_type(original, var)
                                    .map(|(ty, _)| ty)
                                    .unwrap_or(crate::model::ValueType::Ref(None))
                            })
                            .collect()
                    };
                    seed_red_kinds = crate::codewriter::support::ir_kinds_for_seed(original, &reds);
                    reds.len()
                } else {
                    spec.reds.len()
                }
            };
            let original = call_control
                .function_graphs()
                .get(&spec.portal)
                .expect("portal graph remains after annotate_access_directly");
            let mut portal = crate::model::copygraph(&original);
            let original_identity = original
                .source_identity
                .clone()
                .unwrap_or_else(|| original.name.clone());
            let portal_name = format!(
                "{}_portal",
                spec.portal
                    .last_segment()
                    .expect("non-empty portal path asserted above")
            );
            portal.name = portal_name.clone();
            portal.source_identity = Some(format!("{original_identity}#portal"));
            let mut portal_segments = spec.portal.segments.clone();
            *portal_segments
                .last_mut()
                .expect("non-empty portal path asserted above") = portal_name;
            let portal_path = crate::parse::CallPath::from_segments(portal_segments);
            assert!(
                !call_control.function_graphs().contains_key(&portal_path),
                "derived split portal path `{}` collides with an existing graph",
                portal_path.canonical_key(),
            );

            let (marker_block, marker_index) =
                crate::codewriter::support::find_jit_merge_point(&portal, driver_roots)
                    .expect("no jit_merge_point found in configured portal graph");
            portal.startblock = crate::codewriter::support::split_before_jit_merge_point(
                &mut portal,
                marker_block,
                marker_index,
                spec.greens.len(),
                numreds,
                driver_roots,
            );
            let split_start = portal.startblock;
            crate::codewriter::support::seed_split_portal_input_ops(
                &mut portal,
                split_start,
                &spec.greens,
                &spec.green_kinds,
                &seed_red_kinds,
                &spec.red_types,
                &extra_declared,
            );
            // `warmspot.py split_graph_and_record_jitdriver` copies the
            // portal after the annotator has already flagged the merge-point
            // reds (`interp_jit.py dispatch` `hint(self, access_directly=True)`
            // in the same function as `jit_merge_point`). The copy keeps
            // those annotations; bind the flagged reds onto the new
            // startblock formals (`annrpython.py bindinputargs`).
            crate::codewriter::call::inherit_split_portal_access_directly(
                &mut portal,
                split_start,
                numreds,
            );
            // `warmspot.py WarmRunnerDesc.split_graph_and_record_jitdriver`:
            // keep the copied portal as a backend-inlining boundary and let
            // JIT policy inspect its loop.
            portal.func.dont_inline = true;
            portal.push_hint("unroll_safe");
            let split_start = portal.startblock;
            call_control.register_function_graph(portal_path.clone(), portal);
            let registered = call_control
                .function_graphs()
                .get(&portal_path)
                .expect("registered split portal path must resolve");
            // The marker heads the split block up to the operations
            // `split_block` re-emits before it: upstream inserts `same_as` of
            // a constant there and `remove_same_as` folds it into the marker's
            // operand, so the marker lands at index 0; here the receiver's
            // producer stays as a real operation because operands are
            // Variables, so only the block is asserted.
            assert_eq!(
                crate::codewriter::support::find_jit_merge_point(&registered, driver_roots)
                    .map(|(block, _)| block),
                Some(split_start),
                "registered portal path aliased away from the split graph body"
            );
            // `warmspot.py split_graph_and_record_jitdriver` sets
            // `graph.func._dont_inline_ = True` and
            // `graph.func._jit_unroll_safe_ = True` on the copy, whose
            // `func` is the same function object as the original. pyre's
            // `copygraph` clones `FuncEffects`, so stamp the original too
            // unless it already carries those flags. `find_all_graphs`
            // then sees the unrewritten origportal loop as an
            // `unroll_safe` candidate.
            if let Some(original) = call_control.function_graphs_mut().get_mut(&spec.portal) {
                original.func.dont_inline = true;
                if !original.func.unroll_safe {
                    original.push_hint("unroll_safe");
                }
            }
            portal_path
        };
        call_control.setup_jitdriver(
            portal_path,
            spec.greens.clone(),
            spec.reds.clone(),
            spec.green_kinds.clone(),
            spec.red_kinds.clone(),
            spec.autoreds,
            spec.virtualizables.clone(),
            spec.red_types.clone(),
            spec.portal.clone(),
        );
        if let Some(positions) = autored_positions {
            call_control
                .jitdriver_sd_from_jitdriver_mut(index)
                .expect("setup_jitdriver just pushed this driver")
                .red_marker_positions = positions;
        }
        call_control.set_jitdriver_portal_runner(index, spec.portal_runner.clone());
        // `jitdriver.numreds` after `autodetect_jit_markers_redvars`
        // (`jitdriver_sd_from_jitdriver_mut`). `rewrite_jit_merge_points`
        // reads it after rtyping.
        if spec.split_portal
            && spec.autoreds
            && let Some(jd) = call_control.jitdriver_sd_from_jitdriver_mut(index)
        {
            jd.numreds = Some(numreds);
        }
    }
    // EvalFn override paths are helper-seeded here so
    // `grab_initial_jitcodes` allocates their shells; bodies are filled
    // by `rewrite_jit_merge_points` after rtyping.
    for path in call_control.eval_override_graphs().to_vec() {
        call_control.register_helper_graph(path);
    }
    // `interp_jit.py class __extend__(PyFrame)` replaces `dispatch`
    // before annotation. `GraphStore::share_path` binds every `extends`
    // spelling onto the origportal GraphKey (`bind_path` keeps
    // `existing`'s key), so a later `rewrite_jit_merge_point` mutation
    // of that stored graph is visible through the alias.
    alias_extended_functions_to_origportal(call_control, specs);
}

/// Share every spelling of a spec's `extends` function with the origportal.
/// `interp_jit.py class __extend__(PyFrame)` replaces the interpreter
/// function with the portal definition before annotation.
/// `GraphStore::share_path` binds those spellings onto the origportal
/// GraphKey, so `rewrite_jit_merge_point` later mutating that stored
/// graph is visible as `return portal_runner(*args)`. The runtime
/// function keeps its body; only the tracing graph is the stub. Specs
/// whose portal or extended graphs are absent no-op.
fn alias_extended_functions_to_origportal(
    call_control: &mut call::CallControl,
    specs: &[pipeline::JitDriverSpec],
) {
    for spec in specs {
        if !(spec.split_portal && spec.portal_runner.is_some()) {
            continue;
        }
        let Some(extended) = &spec.extends else {
            continue;
        };
        if !call_control.function_graphs().names_funcobj(&spec.portal) {
            continue;
        }
        if !call_control.function_graphs().names_funcobj(extended) {
            continue;
        }
        let aliases = call_control.function_graphs().alias_paths(extended);
        for alias in aliases {
            call_control
                .function_graphs_mut()
                .share_path(alias, &spec.portal);
        }
    }
}

/// Produce JitCodes for the graph closure reachable from configured portals.
///
/// RPython parity (`rpython/jit/codewriter/codewriter.py` `make_jitcodes`):
///
/// ```python
/// def make_jitcodes(self, verbose=False):
///     self.callcontrol.grab_initial_jitcodes()
///     all_jitcodes = []
///     for graph, jitcode in self.callcontrol.enum_pending_graphs():
///         self.transform_graph_to_jitcode(graph, jitcode, verbose, len(all_jitcodes))
///         all_jitcodes.append(jitcode)
///     self.assembler.finished(self.callcontrol.callinfocollection)
///     return all_jitcodes
/// ```
#[expect(
    clippy::type_complexity,
    reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
)]
fn make_jitcodes(
    pipeline_config: &pipeline::PipelineConfig,
    call_control: &mut call::CallControl,
    prof: &mut PhaseProfiler,
    pytypes: &[(&str, i64)],
    pytypes_by_struct: &[(&str, i64)],
    refs: &[(&str, i64)],
) -> (
    Vec<std::sync::Arc<jitcode::JitCode>>,
    Vec<usize>,
    indexmap::IndexMap<String, u8>,
    Vec<jitcode::BhDescr>,
    Vec<u8>,
    Vec<majit_ir::effectinfo::CallInfoRow>,
) {
    // RPython codewriter.py: make_jitcodes().
    //
    // `Arc<JitCode>` shells live in `CallControl::jitcodes`; the drain loop
    // commits each shell's body via `JitCode::set_body`. After all phases,
    // `collect_jitcodes_in_alloc_order` materialises the `all_jitcodes[]`
    // vector with `all_jitcodes[i].index == i` (RPython codewriter.py
    // invariant).
    call_control.set_struct_storage(&pipeline_config.transform.struct_storage);
    let mut codewriter = codewriter::CodeWriter::new();
    // `Assembler.constants_r` is filled while this codewriter runs.
    // The name rows live on that assembler, not a process-global map.
    codewriter.assembler.intern_type_static_addrs(pytypes);
    codewriter
        .assembler
        .intern_type_static_addrs(pytypes_by_struct);
    codewriter.assembler.intern_static_ref_addrs(refs);

    // `warmspot.py:262-264` `vrefinfo = VirtualRefInfo(self);
    //  self.codewriter.setup_vrefinfo(vrefinfo)` — installs the
    // virtualref descr-index carrier on the codewriter's callcontrol
    // BEFORE `make_jitcodes` runs (line 281 in warmspot).  Pyre uses
    // a const-backed `DefaultVirtualRefInfoHandle` so majit-translate
    // can perform the install without depending on majit-metainterp
    // (the concrete `VirtualRefInfo` lives there).  The runtime path
    // through `MetaInterpStaticData::finish_setup` reads the handle
    // back at `pyjitpl.py self.virtualref_info = codewriter.
    // callcontrol.virtualref_info` parity, so this site is the
    // codewrite-time anchor for that read.
    codewriter.setup_vrefinfo(
        call_control,
        std::sync::Arc::new(call::DefaultVirtualRefInfoHandle),
    );

    // RPython grab_initial_jitcodes + drain portals and their callees.
    // RPython call.py.
    call_control.grab_initial_jitcodes();
    prof.mark("  grab_initial_jitcodes");
    // Two-phase rtyper prepass: annotate-all → rtype-all over the portal closure
    // before the drain publishes any covered graph, so a shared callee (e.g.
    // `type_error`) is unioned across all its callers before being rtyped.
    codewriter.run_two_phase_prepass(call_control);
    call_control.release_clean_mmap_pages();
    trim_host_allocator();
    prof.mark("  run_two_phase_prepass");
    // `warmspot.py WarmRunnerDesc.rewrite_jit_merge_points` after rtyping
    // and before `codewriter.make_jitcodes`. The injected
    // `direct_call(portal_runner_ptr)` is never seen by
    // `call_specialization` / the two-phase annotator.
    crate::codewriter::support::rewrite_jit_merge_points(
        call_control,
        &pipeline_config.transform.jitdriver_receiver_roots,
    );
    prof.mark("  rewrite_jit_merge_points");
    // RPython lowers indirect calls once on the translator's graphs,
    // before codewriter and the effect analyzers read them. The prepass
    // above still needed `family_key`; this consumes it.
    call_control.lower_registered_indirect_calls(codewriter.open_fnptr_field_families());
    prof.mark("  lower_registered_indirect_calls");
    // `warmspot.py WarmRunnerDesc.prejit_optimizations`.
    codewriter.prejit_optimizations(call_control, &pipeline_config.transform);
    prof.mark("  prejit_optimizations");
    codewriter.drain_pending_graphs(call_control, &pipeline_config.transform);
    codewriter.release_real_rtyper_registry();
    trim_host_allocator();
    prof.mark("  drain_pending_graphs");
    if std::env::var_os("MAJIT_FNADDR_ABI_DEBUG").is_some_and(|v| v == "1") {
        call_control.dump_fnaddr_abi_mismatches();
    }

    // `BuiltinCode.func` is a SomePBC function-pointer field.  The ordinary
    // translated indirect-call op contributes this family through
    // `IndirectCallTargets`; pyre's interpreter call boundary hides that op
    // behind the runtime `call_fn` helper, so publish the annotator's same
    // finite wrapper family on the shared Assembler explicitly.  The handles
    // are the exact `CallControl.jitcodes` objects materialized by
    // `grab_initial_jitcodes`, preserving RPython object identity.
    let builtin_wrapper_targets: Vec<jitcode::JitCodeHandle> = call_control
        .builtin_wrapper_indirect_graphs()
        .iter()
        .filter_map(|path| {
            let path = call_control.function_graphs().canonical_path(path);
            call_control.jitcodes().get(&path).cloned()
        })
        .map(jitcode::JitCodeHandle::from)
        .collect();
    codewriter
        .assembler
        .indirectcalltargets
        .extend(builtin_wrapper_targets);

    let builtin_fastfunc_2_targets: Vec<jitcode::JitCodeHandle> = call_control
        .builtin_fastfunc_2_indirect_graphs()
        .iter()
        .filter_map(|path| {
            let path = call_control.function_graphs().canonical_path(path);
            call_control.jitcodes().get(&path).cloned()
        })
        .map(jitcode::JitCodeHandle::from)
        .collect();
    codewriter
        .assembler
        .indirectcalltargets
        .extend(builtin_fastfunc_2_targets);

    // RPython codewriter.py:85: self.assembler.finished(callinfocollection).
    codewriter
        .assembler
        .finished(&call_control.callinfocollection);
    prof.mark("  assembler.finished");

    // The collection's calldescr is the one `getcalldescr` handed the
    // residual call. Pin each row to that descr's index in `Assembler.descrs`
    // before the snapshot, inserting a missing descr so the index exists.
    let callinfo_rows =
        export_callinfo_rows(&mut codewriter.assembler, &call_control.callinfocollection);

    // Materialise `all_jitcodes[]` from the completed jitcodes. Each
    // jitcode receives its dense index when appended, matching RPython
    // `make_jitcodes()`.
    let jitcodes = call_control.collect_jitcodes_in_alloc_order();
    let mut indirectcalltarget_indices: Vec<usize> = codewriter
        .assembler
        .indirectcalltargets
        .iter()
        .map(|target| target.index())
        .collect();
    indirectcalltarget_indices.sort_unstable();
    indirectcalltarget_indices.dedup();

    // RPython codewriter.py + assembler.py: `Assembler.insns` grows as
    // `write_insn` encounters new keys.  We snapshot the final table
    // here so the runtime can map `JitCode.code[i]` bytes back to
    // opnames — the key consumed by `BlackholeInterpBuilder::setup_insns`.
    let insns = codewriter.assembler.insns().clone();

    // RPython blackhole.py `self.setup_descrs(asm.descrs)` — the
    // shared descr table every 'd'/'j' argcode indexes into at runtime.
    // Snapshotted here so the build artifact carries it alongside
    // `insns`, mirroring RPython's single-store model.
    let descrs: Vec<jitcode::BhDescr> = codewriter.assembler.snapshot_descrs();

    if std::env::var_os("MAJIT_DESCR_POOL_CENSUS").is_some_and(|v| v == "1") {
        let dup = codewriter.assembler.descr_pool_duplication();
        // C1: the mint universe, beside the pool, in the same generation.
        // `all_descrs` stable while the pool moves is a SELECTION defect;
        // both moving is a POOL defect.  No artefact diff can tell them apart.
        let all_descrs = majit_ir::descr::gc_cache().lock().all_descrs_len();
        // C2: one cache slot answering for two different logical fields.
        let (field_hits, field_collisions) = majit_ir::descr::field_descr_cache_collisions();
        eprintln!(
            "[descriptor pool] total {} | all_descrs {} | effect-keyed {} | \
             concrete {} | wildcard {} | comparable {} | structurally distinct {} | \
             invariant violations {} | field-descr cache hits {} collisions {}",
            dup.total,
            all_descrs,
            dup.effect_keyed,
            dup.concrete,
            dup.wildcard,
            dup.comparable,
            dup.structurally_distinct,
            dup.invariant_violations,
            field_hits,
            field_collisions,
        );
        // The three counters above all measure the pool POPULATION, and all
        // three came back stable while `descrs.bin` still changed size.  The
        // bytes therefore moved inside entries, which no population counter
        // can see.  This walks exactly the slice that gets serialized and
        // sums each length-bearing channel separately, so the next A/B names
        // WHICH channel moved instead of only that the file did.
        let content = jitcode::descr_pool_content(&descrs);
        eprintln!(
            "[descriptor content] entries {} | strings {} ({} bytes) | \
             vec members {} | descr-set members {} | wildcard effects {} | \
             type_ids {} (sum {:#018x}) | kinds {:?}",
            content.entries,
            content.string_count,
            content.string_bytes,
            content.vec_members,
            content.descr_set_members,
            content.wildcard_effects,
            content.type_id_count,
            content.type_id_sum,
            content.kind_counts,
        );
        // The pool key carries every component of `BhDescr::Field`, so it is
        // injective and two entries for one logical field must differ
        // somewhere.  Printing the differing spellings turns the run-to-run
        // count difference into a single-run observation naming the component
        // that varied — the count is intermittent, so a cross-run diff can
        // easily sample two runs that agree and show nothing.
        // M1. Printed on the same line as the split totals because it is a
        // SUBSET of them and reading it alone invites the wrong denominator.
        // Zero says the `Option<usize>` key added no pool entry, so nothing
        // downstream that counts pool entries moved — the claim the widening
        // has to make good on, taken here rather than argued from the key's
        // shape. It must be READ OUT, not merely computed: a number nobody
        // prints is the same instrument as no number at all, which is the
        // defect this whole change exists to repair.
        eprintln!(
            "[field split] groups {} | entries {} | index-provenance splits {}",
            content.field_dupe_groups,
            content.field_dupe_entries,
            content.field_index_provenance_splits,
        );
        for line in &content.field_dupe_report {
            eprintln!("[field split] {line}");
        }
        // Two walks of the same population that disagree on its size make
        // every per-channel sum above unattributable.
        if content.entries != dup.total {
            eprintln!(
                "[descriptor content] content walk saw {} entries, pool \
                 census saw {} — the two walks disagree and every channel \
                 sum above is suspect",
                content.entries, dup.total
            );
        }
        // The census asserts nothing until it is shown to have seen both
        // shapes: a run with no `concrete` entry cannot have seen an
        // over-split whatever `structurally_distinct` says.  Reported rather
        // than asserted so a build still completes and says why.
        if !dup.counts_reconcile() {
            eprintln!(
                "[descriptor pool] counts do not reconcile — the shape \
                 classification lost entries; every field above is suspect"
            );
        } else if !dup.saw_both_shapes() {
            eprintln!(
                "[descriptor pool] census saw only one shape (concrete {}, \
                 wildcard {}) — `structurally distinct` is NOT interpretable",
                dup.concrete, dup.wildcard
            );
        }
    }

    // RPython `pyjitpl.py MetaInterpStaticData.finish_setup self.liveness_info = "".join(asm.all_liveness)`.
    // Snapshot the assembler's shared `all_liveness` byte stream so the runtime
    // can resolve the `BC_LIVE` offsets baked into `JitCode.code`.
    let all_liveness = codewriter.assembler.all_liveness().to_vec();

    (
        jitcodes,
        indirectcalltarget_indices,
        insns,
        descrs,
        all_liveness,
        callinfo_rows,
    )
}

/// `(oopspecindex, Assembler.descrs index, build-time func address)` for
/// every row `callinfocollection.add` recorded.
fn export_callinfo_rows(
    assembler: &mut codewriter::assembler::Assembler,
    cic: &majit_ir::CallInfoCollection,
) -> Vec<majit_ir::effectinfo::CallInfoRow> {
    cic.entries_in_oopspec_order()
        .into_iter()
        .map(|(oopspec, calldescr, func)| {
            let descr_index = callinfo_descr_index(assembler, oopspec, &calldescr);
            majit_ir::effectinfo::CallInfoRow {
                oopspecindex: oopspec,
                descr_index: u32::try_from(descr_index).expect("descr index exceeds u32"),
                func: func as i64,
            }
        })
        .collect()
}

/// `assembler.py` `_descr_dict`: the calldescr resolves to the index the
/// residual call's operand already holds, or is inserted if no call site
/// reached the assembler.
fn callinfo_descr_index(
    assembler: &mut codewriter::assembler::Assembler,
    oopspec: majit_ir::OopSpecIndex,
    calldescr: &majit_ir::DescrRef,
) -> usize {
    let Some(cd) = calldescr.as_call_descr() else {
        panic!("callinfocollection row {oopspec:?} is not a calldescr");
    };
    assembler.emit_ready_descr(jitcode::BhDescr::Call {
        calldescr: jitcode::BhCallDescr::from_call_descr(cd),
    })
}

/// Generate tracing code directly from the canonical pipeline result.
pub fn generate_trace_code_from_pipeline(result: &pipeline::ProgramPipelineResult) -> String {
    codegen::generate_from_pipeline(result)
}

/// Produce a recognition report for canonical driver and JitCode output.
pub fn recognition_report(result: &pipeline::ProgramPipelineResult) -> codegen::RecognitionReport {
    codegen::recognition_report(result)
}
pub use codegen::{JitCodeRecognition, RecognitionReport};

/// Generate code from graph pipeline results.
/// `rlib` — Rust port of `rpython/rlib/` helpers pulled in on demand.
/// Currently only the pieces required by the annotator port are
/// present (rarithmetic subset for `compute_restype`).
pub mod rlib;

#[cfg(test)]
mod portal_driver_tests {
    use super::*;

    #[test]
    fn unique_impl_leaf_census_deduplicates_aliases_by_struct_identity() {
        let mut program = front::SemanticProgram::default();
        let pyframe = majit_ir::descr::StructId::from_canonical("pyframe::PyFrame");
        for alias in [
            "PyFrame",
            "pyframe::PyFrame",
            "pyre_interpreter::pyframe::PyFrame",
        ] {
            program.struct_fields.fields.insert(
                alias.to_string(),
                Vec::<crate::front::semantic::FieldRow>::new(),
            );
            program.struct_ids.insert(alias.to_string(), Some(pyframe));
        }
        let identities = distinct_struct_identities_by_leaf(&program);
        assert_eq!(
            identities.get("PyFrame").map(Vec::len),
            Some(1),
            "lookup aliases of one RPython class identity are not ambiguous"
        );

        let mut owners = TraitImplOwners::new();
        owners
            .entry("pyre_interpreter::pyopcode::OpcodeStepExecutor".to_string())
            .or_default()
            .insert("pyframe::PyFrame".to_string());
        let unique = unique_trait_impl_roots(&program, owners);
        assert_eq!(
            unique.get("pyre_interpreter::pyopcode::OpcodeStepExecutor"),
            Some(&"pyre_interpreter::pyframe::PyFrame".to_string()),
            "one class identity uses its fully-qualified registry spelling"
        );

        let mut owners = TraitImplOwners::new();
        let bucket = owners
            .entry("pyre_interpreter::pyopcode::OpcodeStepExecutor".to_string())
            .or_default();
        bucket.insert("PyFrame".to_string());
        bucket.insert("pyframe::PyFrame".to_string());
        let unique = unique_trait_impl_roots(&program, owners);
        assert_eq!(
            unique.get("pyre_interpreter::pyopcode::OpcodeStepExecutor"),
            Some(&"pyre_interpreter::pyframe::PyFrame".to_string()),
            "two lookup spellings of one StructId stay one class"
        );

        let foreign = "other_runtime::PyFrame";
        program.struct_fields.fields.insert(
            foreign.to_string(),
            Vec::<crate::front::semantic::FieldRow>::new(),
        );
        program.struct_ids.insert(
            foreign.to_string(),
            Some(majit_ir::descr::StructId::from_canonical(foreign)),
        );
        let identities = distinct_struct_identities_by_leaf(&program);
        assert_eq!(
            identities.get("PyFrame").map(Vec::len),
            Some(2),
            "genuinely distinct same-leaf classes remain ambiguous"
        );
    }

    #[test]
    fn unique_trait_default_override_is_method_agnostic() {
        let store = front::semantic::SemanticFunction::with_empty_graph(
            "store_attr_cached",
            "PyFrame::store_attr_cached",
            Some("PyFrame".into()),
            Some("OpcodeStepExecutor".into()),
            Some("pyre_interpreter::pyopcode::OpcodeStepExecutor".into()),
        );
        let to_bool = front::semantic::SemanticFunction::with_empty_graph(
            "to_bool",
            "PyFrame::to_bool",
            Some("PyFrame".into()),
            Some("OpcodeStepExecutor".into()),
            Some("pyre_interpreter::pyopcode::OpcodeStepExecutor".into()),
        );
        let mut overrides = std::collections::HashMap::new();
        overrides.insert(
            ("OpcodeStepExecutor", "store_attr_cached"),
            ("PyFrame", &store),
        );
        overrides.insert(("OpcodeStepExecutor", "to_bool"), ("PyFrame", &to_bool));
        let mut types = std::collections::HashMap::new();
        types.insert("OpcodeStepExecutor", vec!["PyFrame"]);
        let program = front::SemanticProgram::default();
        let leaf_identities = std::collections::HashMap::new();

        let hit = unique_trait_default_override(
            &program,
            &leaf_identities,
            true,
            "OpcodeStepExecutor",
            "store_attr_cached",
            &overrides,
            &types,
        );
        assert_eq!(
            hit.map(|(owner, func)| (owner, func.graph().name.as_str())),
            Some(("PyFrame", "PyFrame::store_attr_cached"))
        );
        let hit = unique_trait_default_override(
            &program,
            &leaf_identities,
            true,
            "OpcodeStepExecutor",
            "to_bool",
            &overrides,
            &types,
        );
        assert_eq!(
            hit.map(|(owner, func)| (owner, func.graph().name.as_str())),
            Some(("PyFrame", "PyFrame::to_bool"))
        );
        assert!(
            unique_trait_default_override(
                &program,
                &leaf_identities,
                true,
                "OpcodeStepExecutor",
                "no_override",
                &overrides,
                &types,
            )
            .is_none(),
            "a method the unique impl does not override keeps the trait default"
        );
        assert!(
            unique_trait_default_override(
                &program,
                &leaf_identities,
                false,
                "OpcodeStepExecutor",
                "store_attr_cached",
                &overrides,
                &types,
            )
            .is_none(),
            "a concrete impl entry is not a default-body shadow"
        );

        types.insert("OpcodeStepExecutor", vec!["PyFrame", "OtherFrame"]);
        assert!(
            unique_trait_default_override(
                &program,
                &leaf_identities,
                true,
                "OpcodeStepExecutor",
                "store_attr_cached",
                &overrides,
                &types,
            )
            .is_none(),
            "several concrete impls leave the default on the direct path"
        );
    }

    fn sem_fn(
        name: &str,
        graph: &str,
        owner: Option<&str>,
        trait_root: Option<&str>,
        trait_qualified: Option<&str>,
    ) -> front::semantic::SemanticFunction {
        front::semantic::SemanticFunction::with_empty_graph(
            name,
            graph,
            owner.map(str::to_string),
            trait_root.map(str::to_string),
            trait_qualified.map(str::to_string),
        )
    }

    fn pyframe_id() -> majit_ir::descr::StructId {
        majit_ir::descr::StructId::from_canonical("pyre_interpreter::pyframe::PyFrame")
    }

    /// T1. Two lookup spellings of one class still bind the override.
    #[test]
    fn alias_spellings_of_one_class_bind_the_trait_default_override() {
        let id = pyframe_id();
        let mut program = front::SemanticProgram::default();
        for alias in ["pyframe::PyFrame", "pyre_interpreter::pyframe::PyFrame"] {
            program.struct_ids.insert(alias.to_string(), Some(id));
        }
        let first = sem_fn(
            "to_bool",
            "PyFrame::to_bool",
            Some("pyframe::PyFrame"),
            Some("OpcodeStepExecutor"),
            Some("pyre_interpreter::pyopcode::OpcodeStepExecutor"),
        );
        let second = sem_fn(
            "to_bool",
            "PyFrame::to_bool",
            Some("pyre_interpreter::pyframe::PyFrame"),
            Some("OpcodeStepExecutor"),
            Some("pyre_interpreter::pyopcode::OpcodeStepExecutor"),
        );
        let mut overrides = std::collections::HashMap::new();
        overrides.insert(
            ("OpcodeStepExecutor", "to_bool"),
            (first.self_ty_root.as_deref().unwrap(), &first),
        );
        overrides.insert(
            ("OpcodeStepExecutor", "to_bool"),
            (second.self_ty_root.as_deref().unwrap(), &second),
        );
        let mut types = std::collections::HashMap::new();
        types.insert(
            "OpcodeStepExecutor",
            vec!["pyframe::PyFrame", "pyre_interpreter::pyframe::PyFrame"],
        );
        let leaf_identities = std::collections::HashMap::new();
        let hit = unique_trait_default_override(
            &program,
            &leaf_identities,
            true,
            "OpcodeStepExecutor",
            "to_bool",
            &overrides,
            &types,
        );
        let (owner, func) = hit.expect("alias spellings of one StructId bind the override");
        assert!(
            owner == "pyframe::PyFrame" || owner == "pyre_interpreter::pyframe::PyFrame",
            "owner {owner}"
        );
        assert_eq!(func.graph().name, "PyFrame::to_bool");
    }

    /// T2. Two struct identities keep the trait default.
    #[test]
    fn two_struct_identities_keep_the_trait_default() {
        let mut program = front::SemanticProgram::default();
        program.struct_ids.insert(
            "pyframe::PyFrame".into(),
            Some(majit_ir::descr::StructId::from_canonical(
                "pyframe::PyFrame",
            )),
        );
        program.struct_ids.insert(
            "other::OtherFrame".into(),
            Some(majit_ir::descr::StructId::from_canonical(
                "other::OtherFrame",
            )),
        );
        let override_fn = sem_fn(
            "to_bool",
            "PyFrame::to_bool",
            Some("pyframe::PyFrame"),
            Some("OpcodeStepExecutor"),
            Some("pyre_interpreter::pyopcode::OpcodeStepExecutor"),
        );
        let mut overrides = std::collections::HashMap::new();
        overrides.insert(
            ("OpcodeStepExecutor", "to_bool"),
            ("pyframe::PyFrame", &override_fn),
        );
        let mut types = std::collections::HashMap::new();
        types.insert(
            "OpcodeStepExecutor",
            vec!["pyframe::PyFrame", "other::OtherFrame"],
        );
        let leaf_identities = std::collections::HashMap::new();
        assert!(
            unique_trait_default_override(
                &program,
                &leaf_identities,
                true,
                "OpcodeStepExecutor",
                "to_bool",
                &overrides,
                &types,
            )
            .is_none(),
            "two struct identities leave the default on the direct path"
        );
    }

    /// T3. The registration loop binds `[OpcodeStepExecutor, to_bool]` to
    /// the override and leaves an unimplemented method on the default graph.
    #[test]
    fn registration_binds_unique_override_and_keeps_unoverridden_default() {
        let id = pyframe_id();
        let mut program = front::SemanticProgram::default();
        for alias in ["pyframe::PyFrame", "pyre_interpreter::pyframe::PyFrame"] {
            program.struct_ids.insert(alias.to_string(), Some(id));
        }
        program.functions.push(sem_fn(
            "to_bool",
            "OpcodeStepExecutor::to_bool",
            None,
            Some("OpcodeStepExecutor"),
            None,
        ));
        program.functions.push(sem_fn(
            "to_bool",
            "PyFrame::to_bool",
            Some("pyframe::PyFrame"),
            Some("OpcodeStepExecutor"),
            Some("pyre_interpreter::pyopcode::OpcodeStepExecutor"),
        ));
        program.functions.push(sem_fn(
            "to_bool",
            "PyFrame::to_bool",
            Some("pyre_interpreter::pyframe::PyFrame"),
            Some("OpcodeStepExecutor"),
            Some("pyre_interpreter::pyopcode::OpcodeStepExecutor"),
        ));
        program.functions.push(sem_fn(
            "rotate3",
            "OpcodeStepExecutor::rotate3",
            None,
            Some("OpcodeStepExecutor"),
            None,
        ));
        let leaf_identities = distinct_struct_identities_by_leaf(&program);
        let mut call_control = call::CallControl::new();
        bind_trait_default_direct_paths(&program, &mut call_control, &leaf_identities);
        let to_bool = call_control
            .function_graphs()
            .get(&CallPath::from_segments(["OpcodeStepExecutor", "to_bool"]))
            .expect("direct path registered");
        assert_eq!(to_bool.name, "PyFrame::to_bool");
        let rotate3 = call_control
            .function_graphs()
            .get(&CallPath::from_segments(["OpcodeStepExecutor", "rotate3"]))
            .expect("unoverridden default stays registered");
        assert_eq!(rotate3.name, "OpcodeStepExecutor::rotate3");
    }

    /// T4. The override key is the trait leaf, matching the default's
    /// `trait_root`, not the qualified trait path.
    #[test]
    fn trait_default_override_key_is_the_leaf_not_the_qualified_path() {
        let id = pyframe_id();
        let mut program = front::SemanticProgram::default();
        program
            .struct_ids
            .insert("pyframe::PyFrame".into(), Some(id));
        let override_fn = sem_fn(
            "to_bool",
            "PyFrame::to_bool",
            Some("pyframe::PyFrame"),
            Some("OpcodeStepExecutor"),
            Some("pyre_interpreter::pyopcode::OpcodeStepExecutor"),
        );
        let mut types = std::collections::HashMap::new();
        let mut overrides = std::collections::HashMap::new();
        index_concrete_trait_method(&override_fn, &mut types, &mut overrides);
        assert!(overrides.contains_key(&("OpcodeStepExecutor", "to_bool")));
        assert!(
            !overrides.contains_key(&("pyre_interpreter::pyopcode::OpcodeStepExecutor", "to_bool")),
            "the qualified trait path is not the override key"
        );
        let leaf_identities = std::collections::HashMap::new();
        let hit = unique_trait_default_override(
            &program,
            &leaf_identities,
            true,
            "OpcodeStepExecutor",
            "to_bool",
            &overrides,
            &types,
        );
        assert_eq!(
            hit.map(|(owner, func)| (owner, func.graph().name.as_str())),
            Some(("pyframe::PyFrame", "PyFrame::to_bool"))
        );
        assert!(
            unique_trait_default_override(
                &program,
                &leaf_identities,
                true,
                "pyre_interpreter::pyopcode::OpcodeStepExecutor",
                "to_bool",
                &overrides,
                &types,
            )
            .is_none(),
            "looking the leaf-keyed override up under the qualified path misses"
        );
    }

    fn driver(portal: CallPath) -> pipeline::JitDriverSpec {
        pipeline::JitDriverSpec {
            portal,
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
        }
    }

    fn return_graph(name: &str) -> FunctionGraph {
        let mut graph = FunctionGraph::new(name);
        graph.set_return(graph.startblock, None);
        graph
    }

    #[test]
    #[should_panic(expected = "duplicate JIT driver portal graph")]
    fn rejects_two_aliases_of_one_portal_graph() {
        let mut call_control = call::CallControl::new();
        let first = CallPath::from_segments(["first_alias"]);
        let second = CallPath::from_segments(["second_alias"]);
        // GraphStore intentionally interns aliases of one source graph. The
        // driver layer must preserve that identity instead of allocating two
        // JitDriverStaticData records for it.
        call_control.register_function_graph(first.clone(), return_graph("portal"));
        call_control.register_function_graph(second.clone(), return_graph("portal"));

        register_configured_jitdrivers(
            &mut call_control,
            &[driver(first), driver(second)],
            &GraphTransformConfig::default().jitdriver_receiver_roots,
        );
    }

    #[test]
    #[should_panic(expected = "derived split portal path `fixture::eval_loop_jit_portal` collides")]
    fn rejects_split_portal_path_collision() {
        use crate::codewriter::type_state::ConcreteType;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "eval_loop_jit"]);
        let derived = CallPath::from_segments(["fixture", "eval_loop_jit_portal"]);
        let mut graph = FunctionGraph::new("eval_loop_jit");
        let receiver = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.block_mut(graph.startblock).inputargs = vec![receiver.clone()];
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into())),
                    args: crate::model::call_args(vec![receiver]),
                    result_ty: ValueType::Void,
                },
            });
        graph.set_return(graph.startblock, None);
        call_control.register_function_graph(portal.clone(), graph);
        call_control.register_function_graph(derived, return_graph("unrelated_existing_graph"));
        let mut spec = driver(portal);
        spec.split_portal = true;

        register_configured_jitdrivers(
            &mut call_control,
            &[spec],
            &GraphTransformConfig::default().jitdriver_receiver_roots,
        );
    }

    #[test]
    fn inherent_method_on_raw_storage_owner_resolves_as_portal() {
        // `call.py CallControl.setup_jitdriver` / `warmspot.py find_portals`
        // take the portal graph from the function object. An inherent method
        // is an ordinary function graph whatever the gckind of its `self`:
        // a raw `self` changes how *calls* to the method lower (`direct_call`
        // with an address argument), never whether the method's own graph
        // exists or the path it is registered under.
        let mut call_control = call::CallControl::new();
        let portal = CallPath::for_impl_method("mod::RawOwner", "dispatch");
        assert_eq!(
            portal,
            CallPath::from_segments(["mod", "RawOwner", "dispatch"])
        );
        call_control.register_function_graph(portal.clone(), return_graph("dispatch"));
        register_configured_jitdrivers(
            &mut call_control,
            &[driver(portal.clone())],
            &GraphTransformConfig::default().jitdriver_receiver_roots,
        );
        assert!(
            call_control.function_graphs().get(&portal).is_some(),
            "the configured portal must resolve the inherent method graph"
        );
        assert_eq!(call_control.jitdrivers_sd().len(), 1);
        assert_eq!(call_control.jitdrivers_sd()[0].portal_graph, portal);
    }

    #[test]
    fn make_jitcodes_compiles_a_registered_portal_graph() {
        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "portal"]);
        call_control.register_function_graph(portal.clone(), return_graph("portal"));
        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![driver(portal.clone())],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        let mut policy = policy::DefaultJitPolicy::new();
        call_control.find_all_graphs(&mut policy);

        let (jitcodes, _, _, _, _, _) = make_jitcodes(
            &config,
            &mut call_control,
            &mut PhaseProfiler::new(),
            &[],
            &[],
            &[],
        );
        assert_eq!(jitcodes.len(), 1);
        assert_eq!(jitcodes[0].index(), 0);
        assert!(call_control.jitcodes().contains_key(&portal));
    }

    /// A portal whose body calls a `dyn` method: one family with a
    /// registered impl, one with none. The public `CodeWriter::make_jitcodes`
    /// must lower both before jtransform, the unregistered one to the
    /// unknown family.
    #[test]
    fn codewriter_make_jitcodes_lowers_indirect_calls() {
        let handler_impl = |name: &str| {
            let mut graph = FunctionGraph::new(name);
            let receiver = graph
                .push_op_var(
                    graph.startblock,
                    OpKind::input("self", ValueType::Ref(None)),
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(graph.startblock, receiver);
            graph.set_return(graph.startblock, None);
            graph
        };
        let mut call_control = call::CallControl::new();
        // The vtable STRUCT a Charon `{vtable}` TypeDecl declares in production
        // (`derive_program_metadata` → `set_struct_fields` / `set_struct_layout`);
        // `rclass.py ClassRepr._setup_repr` builds the vtable STRUCT before any
        // `getclsfield`.
        let handler_owner = "Handler::{vtable}";
        let unregistered_owner = "Unregistered::{vtable}";
        let handler_id = majit_ir::descr::StructId::from_canonical(handler_owner);
        let unregistered_id = majit_ir::descr::StructId::from_canonical(unregistered_owner);
        let _registry =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (handler_owner.to_string(), Some(handler_id)),
                (unregistered_owner.to_string(), Some(unregistered_id)),
            ]));
        let mut struct_fields = crate::front::StructFieldRegistry::default();
        for (owner, field_name) in [
            (handler_owner, "method_run"),
            (unregistered_owner, "method_go"),
        ] {
            struct_fields.fields.insert(
                owner.to_string(),
                vec![(field_name.to_string(), "usize".to_string())],
            );
        }
        call_control.set_struct_fields(struct_fields);
        for (id, field_name) in [(handler_id, "method_run"), (unregistered_id, "method_go")] {
            call_control.set_struct_layout(
                id,
                crate::call::StructLayout {
                    size: 8,
                    align: 8,
                    gckind: crate::translator::rtyper::lltypesystem::lltype::GcKind::Raw,
                    repr_transparent: false,
                    fields: vec![crate::call::StructFieldLayout {
                        name: field_name.to_string(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    }],
                    host: None,
                    ll_struct: std::cell::RefCell::new(None),
                    ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
                },
            );
        }
        call_control.register_trait_method("run", Some("Handler"), "A", handler_impl("A::run"));
        let portal = CallPath::from_segments(["fixture", "portal"]);
        let mut graph = FunctionGraph::new("portal");
        let receiver = graph
            .push_op_var(
                graph.startblock,
                OpKind::input("handler", ValueType::Ref(None)),
                true,
            )
            .unwrap();
        for (trait_root, method) in [("Handler", "run"), ("Unregistered", "go")] {
            let funcptr = graph
                .push_op_var(
                    graph.startblock,
                    OpKind::FieldRead {
                        base: receiver.clone(),
                        field: crate::model::FieldDescriptor::new(
                            format!("method_{method}"),
                            Some(format!("{trait_root}::{{vtable}}")),
                        ),
                        ty: ValueType::Int,
                        pure: true,
                    },
                    true,
                )
                .unwrap();
            graph.push_op_var(
                graph.startblock,
                OpKind::IndirectCall {
                    funcptr,
                    args: vec![receiver.clone()],
                    graphs: None,
                    family_key: Some(crate::model::IndirectFamilyKey::dyn_trait(
                        trait_root, method,
                    )),
                    signature: None,
                    result_ty: ValueType::Void,
                },
                true,
            );
        }
        graph.set_return(graph.startblock, None);
        call_control.register_function_graph(portal.clone(), graph);
        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![driver(portal.clone())],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        let mut policy = policy::DefaultJitPolicy::new();
        call_control.find_all_graphs(&mut policy);

        let mut codewriter = codewriter::CodeWriter::new();
        let all = codewriter.make_jitcodes(&mut call_control, &config.transform);
        assert!(all.by_path.contains_key(&portal));

        // The in-place pass fills `Handler::run` with its one registered
        // impl and leaves `Unregistered::go` as `IndirectCall { graphs: None,
        // family_key: Some }` (collapse_unresolved is false).
        let stored = call_control
            .function_graphs()
            .get(&portal)
            .expect("portal graph stays registered");
        let ops: Vec<_> = stored
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .collect();
        let filled: Vec<_> = ops
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::IndirectCall {
                    graphs, family_key, ..
                } => Some((graphs.clone(), family_key.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            filled,
            vec![
                (Some(vec![CallPath::from_segments(["A", "run"])]), None),
                (
                    None,
                    Some(crate::model::IndirectFamilyKey::dyn_trait(
                        "Unregistered",
                        "go",
                    )),
                ),
            ],
            "Handler::run must keep A::run as its only candidate; Unregistered::go stays unresolved"
        );
    }

    #[test]
    fn make_jitcodes_keeps_explicit_driver_reds_from_marker_callsite() {
        use crate::codewriter::flatten::FlatOp;
        use crate::codewriter::type_state::ConcreteType;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "eval_loop_jit"]);
        let mut graph = FunctionGraph::new("pyre_jit::eval::eval_loop_jit");
        let next_instr = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let is_being_profiled = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let pycode = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let frame = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let ec = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0].inputargs = vec![
            next_instr.clone(),
            is_being_profiled.clone(),
            pycode.clone(),
            frame.clone(),
            ec.clone(),
        ];
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into())),
                    args: crate::model::call_args(vec![
                        frame.clone(),
                        next_instr,
                        is_being_profiled,
                        pycode,
                        frame.clone(),
                        ec.clone(),
                    ]),
                    result_ty: ValueType::Void,
                },
            });
        graph.set_return(graph.startblock, None);
        call_control.register_function_graph(portal.clone(), graph);

        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![pipeline::JitDriverSpec {
                portal: portal.clone(),
                portal_runner: Some(CallPath::from_segments(["fixture", "portal_runner"])),

                greens: vec![
                    "next_instr".into(),
                    "is_being_profiled".into(),
                    "pycode".into(),
                ],
                reds: vec!["frame".into(), "ec".into()],
                green_kinds: Vec::new(),
                red_kinds: Vec::new(),
                autoreds: false,
                virtualizables: vec!["frame".into()],
                red_types: vec!["PyFrame".into(), "ExecutionContext".into()],
                split_portal: true,
                extends: None,
            }],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        let split_portal = CallPath::from_segments(["fixture", "eval_loop_jit_portal"]);
        assert_eq!(call_control.jitdrivers_sd()[0].portal_graph, split_portal);
        assert_eq!(
            call_control.jitdrivers_sd()[0].portal_runner,
            Some(CallPath::from_segments(["fixture", "portal_runner"]))
        );
        let split_graph = call_control
            .function_graphs()
            .get(&split_portal)
            .expect("split portal graph must be registered under its derived path");
        assert_eq!(split_graph.name, "eval_loop_jit_portal");
        assert!(split_graph.func.dont_inline);
        assert!(split_graph.hints.iter().any(|hint| hint == "unroll_safe"));
        assert_eq!(
            split_graph.source_identity.as_deref(),
            Some("pyre_jit::eval::eval_loop_jit#portal")
        );
        let split_reds = split_graph.block(split_graph.startblock).inputargs[3..5].to_vec();
        drop(split_graph);
        let mut policy = policy::DefaultJitPolicy::new();
        call_control.find_all_graphs(&mut policy);
        crate::codewriter::support::rewrite_jit_merge_points(
            &mut call_control,
            &config.transform.jitdriver_receiver_roots,
        );
        let original_graph = call_control
            .function_graphs()
            .get(&portal)
            .expect("original portal graph remains registered");
        let calls_runner = original_graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => segments.as_slice() == ["fixture", "portal_runner"],
                _ => false,
            })
        });
        assert!(
            calls_runner,
            "rewrite_jit_merge_point must leave a direct call to portal_runner"
        );
        assert!(
            !original_graph.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call { target, .. }
                            if crate::codewriter::jtransform::jit_marker_key_from_target(
                                target,
                                &config.transform.jitdriver_receiver_roots,
                            ) == Some(crate::codewriter::jtransform::JitMarkerKey::JitMergePoint)
                    )
                })
            }),
            "original portal must not keep jit_merge_point after the rewrite"
        );
        drop(original_graph);

        let (jitcodes, _, _, _, _, _) = make_jitcodes(
            &config,
            &mut call_control,
            &mut PhaseProfiler::new(),
            &[],
            &[],
            &[],
        );
        assert_eq!(jitcodes[0].name, "eval_loop_jit_portal");
        let merge = jitcodes[0]
            .body()
            ._ssarepr
            .as_ref()
            .and_then(|ssarepr| ssarepr.as_any().downcast_ref::<SSARepr>())
            .expect("assembled portal keeps its SSA representation")
            .insns
            .iter()
            .find_map(|flat_op| match flat_op {
                FlatOp::Op(inner) => match &inner.kind {
                    OpKind::JitMergePoint { reds_r, .. } => Some(reds_r),
                    _ => None,
                },
                _ => None,
            })
            .expect("portal emits a jit_merge_point");
        assert_eq!(merge.len(), 2);
        assert_eq!(merge, &split_reds);
        assert!(
            merge
                .iter()
                .all(|var| FunctionGraph::concretetype_of(var) == ConcreteType::GcRef)
        );
        assert_ne!(merge[0].id(), merge[1].id());
        let jd0 = &call_control.jitdrivers_sd()[0];
        assert!(!jd0.autoreds);
        assert_eq!(jd0.numreds, Some(2));
    }

    /// Product skip-arm portals keep a Method `jit_merge_point` whose
    /// callee is the specialized no-op body. `simplify.transform_dead_op_vars`
    /// must not drop it (`ExtEnterLeaveMarker.specialize_call` would already
    /// have rewritten it to `jit_marker`). The assembled portal then has
    /// `jit_merge_point` at the dispatch-loop head, and `can_enter_jit`'s
    /// `loop_header` successor reaches that merge.
    #[test]
    fn make_jitcodes_keeps_portal_merge_when_tdov_sees_a_specialized_marker_noop() {
        use crate::codewriter::flatten::FlatOp;
        use crate::codewriter::type_state::ConcreteType;
        use std::rc::Rc;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "dispatch_portal"]);
        let mut graph = FunctionGraph::new("dispatch_portal");
        let next_instr = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let is_being_profiled = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let pycode = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let frame = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let ec = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0].inputargs = vec![
            next_instr.clone(),
            is_being_profiled.clone(),
            pycode.clone(),
            frame.clone(),
            ec.clone(),
        ];
        let marker_args = crate::model::call_args(vec![
            frame.clone(),
            next_instr.clone(),
            is_being_profiled.clone(),
            pycode.clone(),
            frame.clone(),
            ec.clone(),
        ]);
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into())),
                    args: marker_args.clone(),
                    result_ty: ValueType::Void,
                },
            });
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method("can_enter_jit", Some("PyPyJitDriver".into())),
                    args: marker_args,
                    result_ty: ValueType::Void,
                },
            });
        graph.set_return(graph.startblock, None);
        call_control.register_function_graph(portal.clone(), graph);

        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![pipeline::JitDriverSpec {
                portal: portal.clone(),
                portal_runner: Some(CallPath::from_segments(["fixture", "portal_runner"])),
                greens: vec![
                    "next_instr".into(),
                    "is_being_profiled".into(),
                    "pycode".into(),
                ],
                reds: vec!["frame".into(), "ec".into()],
                green_kinds: Vec::new(),
                red_kinds: Vec::new(),
                autoreds: false,
                virtualizables: vec!["frame".into()],
                red_types: vec!["PyFrame".into(), "ExecutionContext".into()],
                split_portal: true,
                extends: None,
            }],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        let split_portal = CallPath::from_segments(["fixture", "dispatch_portal_portal"]);
        assert_eq!(call_control.jitdrivers_sd()[0].portal_graph, split_portal);

        let merge_target = CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into()));
        let mut noop = FunctionGraph::new("jit_merge_point");
        noop.set_return(noop.startblock, None);
        struct MarkerNoopLookup {
            merge: CallTarget,
            graph: Rc<FunctionGraph>,
        }
        impl crate::model::ModelGraphLookup for MarkerNoopLookup {
            fn direct_graph(&self, target: &CallTarget) -> Option<(CallPath, Rc<FunctionGraph>)> {
                (target == &self.merge).then(|| {
                    (
                        CallPath::from_segments(["jit_merge_point"]),
                        Rc::clone(&self.graph),
                    )
                })
            }
            fn indirect_graph(&self, _: &CallPath) -> Option<Rc<FunctionGraph>> {
                None
            }
            fn rtyper_already_seen(&self, _: &CallPath) -> bool {
                true
            }
        }
        let lookup = MarkerNoopLookup {
            merge: merge_target,
            graph: Rc::new(noop),
        };
        {
            let split_graph = call_control
                .function_graphs_mut()
                .get_mut(&split_portal)
                .expect("split portal graph must be registered under its derived path");
            crate::model::transform_dead_op_vars(split_graph, &lookup);
            let kept = split_graph.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call { target, .. }
                            if crate::codewriter::jtransform::jit_marker_key_from_target(
                                target,
                                &config.transform.jitdriver_receiver_roots,
                            ) == Some(crate::codewriter::jtransform::JitMarkerKey::JitMergePoint)
                    )
                })
            });
            assert!(
                kept,
                "TDOV must keep the skip-arm portal jit_merge_point Method call"
            );
        }

        let mut policy = policy::DefaultJitPolicy::new();
        call_control.find_all_graphs(&mut policy);
        crate::codewriter::support::rewrite_jit_merge_points(
            &mut call_control,
            &config.transform.jitdriver_receiver_roots,
        );

        let (jitcodes, _, _, _, _, _) = make_jitcodes(
            &config,
            &mut call_control,
            &mut PhaseProfiler::new(),
            &[],
            &[],
            &[],
        );
        assert_eq!(jitcodes[0].name, "dispatch_portal_portal");
        let insns = &jitcodes[0]
            .body()
            ._ssarepr
            .as_ref()
            .and_then(|ssarepr| ssarepr.as_any().downcast_ref::<SSARepr>())
            .expect("assembled portal keeps its SSA representation")
            .insns;
        let merge_idx = insns.iter().position(|flat_op| {
            matches!(
                flat_op,
                FlatOp::Op(inner) if matches!(inner.kind, OpKind::JitMergePoint { .. })
            )
        });
        let header_idx = insns.iter().position(|flat_op| {
            matches!(
                flat_op,
                FlatOp::Op(inner) if matches!(inner.kind, OpKind::LoopHeader { .. })
            )
        });
        let merge_idx = merge_idx.expect("portal emits a jit_merge_point");
        let header_idx = header_idx.expect("portal emits a loop_header from can_enter_jit");
        assert!(
            merge_idx < header_idx,
            "jit_merge_point must sit at the dispatch-loop head, before loop_header"
        );
    }

    /// `interp_jit.py PyFrame.dispatch` callers must see the rewritten
    /// origportal stub (`return portal_runner(*args)`), so a look-inside
    /// resume meets `do_recursive_call`.
    #[test]
    fn dispatch_frame_aliases_onto_rewritten_origportal() {
        use crate::codewriter::type_state::ConcreteType;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["eval", "eval_loop_jit"]);
        let dispatch = CallPath::from_segments(["eval", "dispatch_frame"]);
        let dispatch_alias =
            CallPath::from_segments(["pyre_interpreter", "eval", "dispatch_frame"]);
        let mut graph = FunctionGraph::new("pyre_jit::eval::eval_loop_jit");
        let next_instr = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let is_being_profiled = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let pycode = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let frame = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let ec = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0].inputargs = vec![
            next_instr.clone(),
            is_being_profiled.clone(),
            pycode.clone(),
            frame.clone(),
            ec.clone(),
        ];
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into())),
                    args: crate::model::call_args(vec![
                        frame.clone(),
                        next_instr,
                        is_being_profiled,
                        pycode,
                        frame.clone(),
                        ec.clone(),
                    ]),
                    result_ty: ValueType::Void,
                },
            });
        graph.set_return(graph.startblock, None);
        call_control.register_function_graph(portal.clone(), graph);

        let mut dispatch_graph = FunctionGraph::new("eval::dispatch_frame");
        dispatch_graph.blocks[dispatch_graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::function_path(["eval", "should_not_survive"]),
                    args: Vec::new(),
                    result_ty: ValueType::Void,
                },
            });
        dispatch_graph.set_return(dispatch_graph.startblock, None);
        call_control.register_function_graph(dispatch.clone(), dispatch_graph);
        call_control
            .function_graphs_mut()
            .share_path(dispatch_alias.clone(), &dispatch);

        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![pipeline::JitDriverSpec {
                portal: portal.clone(),
                portal_runner: Some(CallPath::from_segments([
                    "call_jit",
                    "ll_portal_runner_shim",
                ])),

                greens: vec![
                    "next_instr".into(),
                    "is_being_profiled".into(),
                    "pycode".into(),
                ],
                reds: vec!["frame".into(), "ec".into()],
                green_kinds: Vec::new(),
                red_kinds: Vec::new(),
                autoreds: false,
                virtualizables: vec!["frame".into()],
                red_types: vec!["PyFrame".into(), "ExecutionContext".into()],
                split_portal: true,
                extends: Some(dispatch.clone()),
            }],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        crate::codewriter::support::rewrite_jit_merge_points(
            &mut call_control,
            &config.transform.jitdriver_receiver_roots,
        );

        let calls_runner = |path: &CallPath| {
            call_control
                .function_graphs()
                .get(path)
                .expect("dispatch alias must resolve")
                .blocks
                .iter()
                .any(|block| {
                    block.operations.iter().any(|op| match &op.kind {
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } => segments.as_slice() == ["call_jit", "ll_portal_runner_shim"],
                        _ => false,
                    })
                })
        };
        let calls_dummy = |path: &CallPath| {
            call_control
                .function_graphs()
                .get(path)
                .expect("dispatch alias must resolve")
                .blocks
                .iter()
                .any(|block| {
                    block.operations.iter().any(|op| match &op.kind {
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } => segments.as_slice() == ["eval", "should_not_survive"],
                        _ => false,
                    })
                })
        };
        assert!(
            calls_runner(&dispatch),
            "dispatch_frame must share the rewritten origportal stub"
        );
        assert!(
            calls_runner(&dispatch_alias),
            "every dispatch_frame spelling must share the origportal stub"
        );
        assert!(
            !calls_dummy(&dispatch) && !calls_dummy(&dispatch_alias),
            "the pre-alias dispatch_frame body must not remain"
        );
        assert!(
            std::rc::Rc::ptr_eq(
                &call_control
                    .function_graphs()
                    .get(&portal)
                    .expect("origportal remains"),
                &call_control
                    .function_graphs()
                    .get(&dispatch)
                    .expect("dispatch aliases origportal"),
            ),
            "dispatch_frame and eval_loop_jit must be the same graph object"
        );
    }

    /// Autoreds split portal whose interpreter entry is an OnceLock hook
    /// dispatcher (`tuple_hash_portal_runner`). `JitDriverSpec.extends`
    /// must share that dispatcher with the rewritten origportal so
    /// `_descr_hash_jitdriver_w` sees `return portal_runner(*args)` and
    /// `guess_call_kind` classifies the call `'recursive'`.
    #[test]
    fn autoreds_oncelock_dispatcher_aliases_onto_rewritten_origportal() {
        use crate::codewriter::type_state::ConcreteType;
        use crate::flowspace::model::Variable;
        use crate::model::Link;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["builtins", "tuple_hash_portal"]);
        let dispatcher = CallPath::from_segments(["call", "tuple_hash_portal_runner"]);
        let dispatcher_alias =
            CallPath::from_segments(["pyre_interpreter", "call", "tuple_hash_portal_runner"]);
        let caller = CallPath::from_segments(["builtins", "_descr_hash_jitdriver_w"]);
        let runner = CallPath::from_segments(["eval", "ll_tuple_hash_portal_runner_shim"]);

        let mut graph = FunctionGraph::new("builtins::tuple_hash_portal");
        let receiver = Variable::named("driver");
        let w_type = Variable::named("w_type");
        let w_tuple = Variable::named("w_tuple");
        let len = Variable::named("len");
        FunctionGraph::set_concretetype_of_inline(&receiver, ConcreteType::GcRef);
        FunctionGraph::set_concretetype_of_inline(&w_type, ConcreteType::GcRef);
        FunctionGraph::set_concretetype_of_inline(&w_tuple, ConcreteType::GcRef);
        FunctionGraph::set_concretetype_of_inline(&len, ConcreteType::Signed);
        graph.block_mut(graph.startblock).inputargs =
            vec![w_type.clone(), w_tuple.clone(), len.clone()];
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(receiver.clone()),
                kind: OpKind::ConstRefNull,
            });
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method(
                        "jit_merge_point",
                        Some("TupleHashJitDriver".into()),
                    ),
                    args: crate::model::call_args(vec![receiver, w_type.clone()]),
                    result_ty: ValueType::Void,
                },
            });
        graph.block_mut(graph.startblock).exits = vec![Link::from_variables(
            &graph,
            vec![w_type, w_tuple, len],
            graph.startblock,
            None,
        )];
        call_control.register_function_graph(portal.clone(), graph);
        call_control.register_function_graph(
            runner.clone(),
            return_graph("ll_tuple_hash_portal_runner_shim"),
        );

        let mut dispatcher_graph = FunctionGraph::new("call::tuple_hash_portal_runner");
        let d_w_type = dispatcher_graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let d_w_tuple = dispatcher_graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let d_len = dispatcher_graph.alloc_value_var_with_type(ConcreteType::Signed);
        dispatcher_graph
            .block_mut(dispatcher_graph.startblock)
            .inputargs = vec![d_w_type.clone(), d_w_tuple.clone(), d_len.clone()];
        let cell = dispatcher_graph.alloc_value_var_with_type(ConcreteType::GcRef);
        dispatcher_graph
            .block_mut(dispatcher_graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(cell.clone()),
                kind: OpKind::ConstRefNull,
            });
        let offset = dispatcher_graph.alloc_value_var_with_type(ConcreteType::Signed);
        dispatcher_graph
            .block_mut(dispatcher_graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(offset.clone()),
                kind: OpKind::ConstInt(8),
            });
        let fnptr = dispatcher_graph.alloc_value_var_with_type(ConcreteType::Signed);
        dispatcher_graph
            .block_mut(dispatcher_graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(fnptr.clone()),
                kind: OpKind::RawLoad {
                    base: cell,
                    offset,
                    item_ty: ValueType::Int,
                    itemsize: 8,
                    is_item_signed: true,
                },
            });
        dispatcher_graph
            .block_mut(dispatcher_graph.startblock)
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::IndirectCall {
                    funcptr: fnptr,
                    args: vec![d_w_type, d_w_tuple, d_len],
                    graphs: None,
                    family_key: None,
                    signature: None,
                    result_ty: ValueType::Void,
                },
            });
        dispatcher_graph.set_return(dispatcher_graph.startblock, None);
        call_control.register_function_graph(dispatcher.clone(), dispatcher_graph);
        call_control
            .function_graphs_mut()
            .share_path(dispatcher_alias.clone(), &dispatcher);

        let mut caller_graph = FunctionGraph::new("builtins::_descr_hash_jitdriver_w");
        let obj = caller_graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let c_w_type = caller_graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let c_len = caller_graph.alloc_value_var_with_type(ConcreteType::Signed);
        caller_graph.block_mut(caller_graph.startblock).inputargs = vec![obj.clone()];
        caller_graph
            .block_mut(caller_graph.startblock)
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::function_path(dispatcher.segments.clone()),
                    args: crate::model::call_args(vec![c_w_type, obj, c_len]),
                    result_ty: ValueType::Void,
                },
            });
        caller_graph.set_return(caller_graph.startblock, None);
        call_control.register_function_graph(caller.clone(), caller_graph);

        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![pipeline::JitDriverSpec {
                portal: portal.clone(),
                portal_runner: Some(runner.clone()),

                greens: vec!["w_type".into()],
                reds: vec![],
                green_kinds: vec![majit_ir::Type::Ref],
                red_kinds: vec![],
                autoreds: true,
                virtualizables: vec![],
                red_types: vec![],
                split_portal: true,
                extends: Some(dispatcher.clone()),
            }],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        crate::codewriter::support::rewrite_jit_merge_points(
            &mut call_control,
            &config.transform.jitdriver_receiver_roots,
        );

        let calls_runner = |path: &CallPath| {
            call_control
                .function_graphs()
                .get(path)
                .expect("dispatcher alias must resolve")
                .blocks
                .iter()
                .any(|block| {
                    block.operations.iter().any(|op| match &op.kind {
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } => segments.as_slice() == runner.segments.as_slice(),
                        _ => false,
                    })
                })
        };
        let has_indirect = |path: &CallPath| {
            call_control
                .function_graphs()
                .get(path)
                .expect("dispatcher alias must resolve")
                .blocks
                .iter()
                .any(|block| {
                    block
                        .operations
                        .iter()
                        .any(|op| matches!(op.kind, OpKind::IndirectCall { .. }))
                })
        };
        assert!(
            calls_runner(&dispatcher),
            "tuple_hash_portal_runner must share the rewritten origportal stub"
        );
        assert!(
            calls_runner(&dispatcher_alias),
            "every tuple_hash_portal_runner spelling must share the origportal stub"
        );
        assert!(
            !has_indirect(&dispatcher) && !has_indirect(&dispatcher_alias),
            "the OnceLock-hook IndirectCall must not remain on the tracing graph"
        );

        let runner_call = call_control
            .function_graphs()
            .get(&dispatcher)
            .expect("dispatcher aliases origportal")
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => segments.as_slice() == runner.segments.as_slice(),
                _ => false,
            })
            .cloned()
            .expect("origportal stub must call portal_runner");
        assert_eq!(
            call_control.guess_call_kind(&runner_call),
            call::CallKind::Recursive,
            "direct call to portal_runner_ptr is recursive"
        );

        let caller_still_names_dispatcher = call_control
            .function_graphs()
            .get(&caller)
            .expect("caller remains")
            .blocks
            .iter()
            .any(|block| {
                block.operations.iter().any(|op| match &op.kind {
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } => segments.as_slice() == dispatcher.segments.as_slice(),
                    _ => false,
                })
            });
        assert!(
            caller_still_names_dispatcher,
            "_descr_hash_jitdriver_w must keep calling the dispatcher path"
        );
        assert!(
            std::rc::Rc::ptr_eq(
                &call_control
                    .function_graphs()
                    .get(&portal)
                    .expect("origportal remains"),
                &call_control
                    .function_graphs()
                    .get(&dispatcher)
                    .expect("dispatcher aliases origportal"),
            ),
            "tuple_hash_portal_runner and tuple_hash_portal must be the same graph object"
        );
    }

    /// Autoreds split portal whose loop-exit returns an unsigned formal.
    /// `rewrite_jit_merge_point` must plant `portal_runner` with
    /// `PORTALFUNC.RESULT` (`ValueType::Unsigned`), not the kind floor
    /// `ValueType::Int`.
    #[test]
    fn rewritten_origportal_runner_call_keeps_unsigned_result() {
        use crate::codewriter::type_state::ConcreteType;
        use crate::flowspace::model::Variable;
        use crate::model::Link;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["builtins", "tuple_hash_portal"]);
        let runner = CallPath::from_segments(["eval", "ll_tuple_hash_portal_runner_shim"]);

        let mut graph = FunctionGraph::new("builtins::tuple_hash_portal");
        let receiver = Variable::named("driver");
        let w_type = Variable::named("w_type");
        let w_tuple = Variable::named("w_tuple");
        let acc = Variable::named("acc");
        FunctionGraph::set_concretetype_of_inline(&receiver, ConcreteType::GcRef);
        FunctionGraph::set_concretetype_of_inline(&w_type, ConcreteType::GcRef);
        FunctionGraph::set_concretetype_of_inline(&w_tuple, ConcreteType::GcRef);
        FunctionGraph::set_concretetype_of_inline(&acc, ConcreteType::Signed);
        FunctionGraph::set_concretetype_of_inline(
            &graph.block(graph.returnblock).inputargs[0],
            ConcreteType::Signed,
        );
        graph.block_mut(graph.startblock).inputargs =
            vec![w_type.clone(), w_tuple.clone(), acc.clone()];
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(acc.clone()),
                kind: OpKind::input("acc", ValueType::Unsigned),
            });
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(receiver.clone()),
                kind: OpKind::ConstRefNull,
            });
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method(
                        "jit_merge_point",
                        Some("TupleHashJitDriver".into()),
                    ),
                    args: crate::model::call_args(vec![receiver, w_type.clone()]),
                    result_ty: ValueType::Void,
                },
            });
        graph.block_mut(graph.startblock).exits = vec![
            Link::from_variables(
                &graph,
                vec![w_type.clone(), w_tuple.clone(), acc.clone()],
                graph.startblock,
                None,
            ),
            Link::from_variables(&graph, vec![acc], graph.returnblock, None),
        ];
        call_control.register_function_graph(portal.clone(), graph);
        call_control.register_function_graph(
            runner.clone(),
            return_graph("ll_tuple_hash_portal_runner_shim"),
        );

        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![pipeline::JitDriverSpec {
                portal: portal.clone(),
                portal_runner: Some(runner.clone()),
                greens: vec!["w_type".into()],
                reds: vec![],
                green_kinds: vec![majit_ir::Type::Ref],
                red_kinds: vec![],
                autoreds: true,
                virtualizables: vec![],
                red_types: vec![],
                split_portal: true,
                extends: None,
            }],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        crate::codewriter::support::rewrite_jit_merge_points(
            &mut call_control,
            &config.transform.jitdriver_receiver_roots,
        );

        let result_ty = call_control
            .function_graphs()
            .get(&portal)
            .expect("origportal remains")
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    result_ty,
                    ..
                } if segments.as_slice() == runner.segments.as_slice() => Some(result_ty.clone()),
                _ => None,
            })
            .expect("origportal's planted portal_runner Call");
        assert_eq!(
            result_ty,
            ValueType::Unsigned,
            "portal_runner Call must carry PORTALFUNC.RESULT, got {result_ty:?}"
        );
    }

    #[test]
    fn a_function_without_extends_keeps_its_own_graph() {
        let portal = CallPath::from_segments(["a", "portal"]);
        let wrapper = CallPath::from_segments(["a", "wrapper"]);
        let runner = CallPath::from_segments(["a", "runner"]);

        let mut call_control = call::CallControl::new();
        call_control.register_function_graph(portal.clone(), return_graph("a::portal"));
        call_control.register_function_graph(wrapper.clone(), return_graph("a::wrapper"));
        let mut spec = driver(portal.clone());
        spec.split_portal = true;
        spec.portal_runner = Some(runner);
        spec.extends = None;
        alias_extended_functions_to_origportal(&mut call_control, &[spec]);
        assert!(
            !std::rc::Rc::ptr_eq(
                &call_control
                    .function_graphs()
                    .get(&portal)
                    .expect("portal remains"),
                &call_control
                    .function_graphs()
                    .get(&wrapper)
                    .expect("wrapper keeps its graph"),
            ),
            "without extends the wrapper keeps its own graph"
        );
    }

    /// Origportal-for-EvalFn: a one-input portal stub transplants onto the
    /// two-input override graph, which then `direct_call`s `portal_runner`.
    #[test]
    fn rewrite_eval_override_graph_calls_portal_runner() {
        use crate::codewriter::type_state::ConcreteType;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "eval_loop_jit"]);
        let eval_fn = CallPath::from_segments(["fixture", "eval_with_jit"]);
        let mut graph = FunctionGraph::new("pyre_jit::eval::eval_loop_jit");
        let frame = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0].inputargs = vec![frame.clone()];
        graph.push_op_with_result_var(
            graph.startblock,
            OpKind::Input {
                name: "frame".into(),
                ty: ValueType::Ref(None),
                class_root: Some("PyFrame".into()),
                param: None,
            },
            frame.clone(),
        );
        let next_instr = graph
            .push_op_var(graph.startblock, OpKind::ConstInt(0), true)
            .unwrap();
        let is_being_profiled = graph
            .push_op_var(graph.startblock, OpKind::ConstInt(0), true)
            .unwrap();
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into())),
                    args: crate::model::call_args(vec![
                        frame.clone(),
                        next_instr,
                        is_being_profiled,
                        frame.clone(),
                        frame.clone(),
                        frame.clone(),
                    ]),
                    result_ty: ValueType::Void,
                },
            });
        graph.set_return(graph.startblock, None);
        call_control.register_function_graph(portal.clone(), graph);

        let mut override_graph = FunctionGraph::new("pyre_jit::eval::eval_with_jit");
        let eval_frame = override_graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let resume = override_graph.alloc_value_var_with_type(ConcreteType::GcRef);
        override_graph.blocks[override_graph.startblock.0].inputargs =
            vec![eval_frame.clone(), resume.clone()];
        override_graph.push_op_with_result_var(
            override_graph.startblock,
            OpKind::Input {
                name: "frame".into(),
                ty: ValueType::Ref(None),
                class_root: Some("PyFrame".into()),
                param: None,
            },
            eval_frame,
        );
        override_graph.push_op_with_result_var(
            override_graph.startblock,
            OpKind::input("resume", ValueType::Ref(None)),
            resume,
        );
        override_graph.set_return(override_graph.startblock, None);
        call_control.register_function_graph(eval_fn.clone(), override_graph);
        call_control.set_eval_override_graphs(vec![eval_fn.clone()]);

        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![pipeline::JitDriverSpec {
                portal: portal.clone(),
                portal_runner: Some(CallPath::from_segments(["fixture", "portal_runner"])),

                greens: vec![
                    "next_instr".into(),
                    "is_being_profiled".into(),
                    "pycode".into(),
                ],
                reds: vec!["frame".into(), "ec".into()],
                green_kinds: Vec::new(),
                red_kinds: Vec::new(),
                autoreds: false,
                virtualizables: vec!["frame".into()],
                red_types: vec!["PyFrame".into(), "ExecutionContext".into()],
                split_portal: true,
                extends: None,
            }],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        crate::codewriter::support::rewrite_jit_merge_points(
            &mut call_control,
            &config.transform.jitdriver_receiver_roots,
        );
        let eval_graph = call_control
            .function_graphs()
            .get(&eval_fn)
            .expect("override graph remains registered");
        assert_eq!(eval_graph.name, "pyre_jit::eval::eval_with_jit");
        assert_eq!(
            eval_graph.block(eval_graph.startblock).inputargs.len(),
            2,
            "EvalFn formals stay (frame, resume)"
        );
        let calls_runner = eval_graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => segments.as_slice() == ["fixture", "portal_runner"],
                _ => false,
            })
        });
        assert!(
            calls_runner,
            "rewritten override graph must direct_call portal_runner"
        );
        assert!(eval_graph.func.unroll_safe);
        assert!(
            !eval_graph.access_directly,
            "EvalFn stub is not an AccessDirect copy; portal_runner_ptr stays residual"
        );
        assert!(eval_graph.access_directly_inputs.is_none());
        assert_eq!(
            eval_graph.block(eval_graph.startblock).exits.len(),
            1,
            "EvalFn stub returns from the startblock"
        );
        assert_eq!(
            eval_graph.block(eval_graph.startblock).exits[0].target,
            eval_graph.returnblock
        );
        assert!(
            eval_graph
                .blocks
                .iter()
                .all(|block| block.id == eval_graph.startblock || block.operations.is_empty()),
            "EvalFn stub is a single block of field reads plus portal_runner"
        );
    }

    /// `interp_jit.py dispatch` hints `self` in the same function as
    /// `jit_merge_point`. After `split_graph_and_record_jitdriver` the
    /// portal copy's red `frame` formal keeps that flag
    /// (`inherit_split_portal_access_directly`).
    #[test]
    fn split_portal_inherits_access_directly_on_the_hinted_red() {
        use crate::codewriter::type_state::ConcreteType;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "eval_loop_jit"]);
        let mut graph = FunctionGraph::new("pyre_jit::eval::eval_loop_jit");
        let next_instr = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let is_being_profiled = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let pycode = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let frame = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let ec = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0].inputargs = vec![
            next_instr.clone(),
            is_being_profiled.clone(),
            pycode.clone(),
            frame.clone(),
            ec.clone(),
        ];
        let hinted = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: Some(hinted.clone()),
                kind: OpKind::Call {
                    target: CallTarget::function_path(["hint_access_directly"]),
                    args: crate::model::call_args(vec![frame.clone()]),
                    result_ty: ValueType::Ref(None),
                },
            });
        let aliased = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: Some(aliased.clone()),
                kind: OpKind::UnaryOp {
                    op: "same_as".into(),
                    operand: hinted,
                    result_ty: ValueType::Ref(None),
                },
            });
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into())),
                    args: crate::model::call_args(vec![
                        aliased.clone(),
                        next_instr,
                        is_being_profiled,
                        pycode,
                        aliased,
                        ec,
                    ]),
                    result_ty: ValueType::Void,
                },
            });
        graph.set_return(graph.startblock, None);
        call_control.register_function_graph(portal.clone(), graph);

        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![pipeline::JitDriverSpec {
                portal: portal.clone(),
                portal_runner: Some(CallPath::from_segments(["fixture", "portal_runner"])),

                greens: vec![
                    "next_instr".into(),
                    "is_being_profiled".into(),
                    "pycode".into(),
                ],
                reds: vec!["frame".into(), "ec".into()],
                green_kinds: Vec::new(),
                red_kinds: Vec::new(),
                autoreds: false,
                virtualizables: vec!["frame".into()],
                red_types: vec!["PyFrame".into(), "ExecutionContext".into()],
                split_portal: true,
                extends: None,
            }],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        let split_portal = CallPath::from_segments(["fixture", "eval_loop_jit_portal"]);
        let split_graph = call_control
            .function_graphs()
            .get(&split_portal)
            .expect("split portal graph must be registered");
        let frame_red = &split_graph.block(split_graph.startblock).inputargs[3];
        let ec_red = &split_graph.block(split_graph.startblock).inputargs[4];
        assert_eq!(
            split_graph.access_directly_inputs.as_deref(),
            Some([frame_red.id()].as_slice()),
            "hinted merge-point red must bind the portal copy's frame formal"
        );
        // Pre-annotator split: origin has no SomeInstance yet, so inherit
        // records the formal id and does not fabricate a classdef-less
        // shell (`stamp_access_directly_annotation`). Flags are stamped
        // onto the Input-op ClassDef cell by `derive_subject_inputcells`.
        assert!(
            frame_red.annotation.borrow().is_none(),
            "pre-annotator inherit must not fabricate a classdef-less SomeInstance"
        );
        assert!(
            !call::CallControl::access_directly_result_ids(split_graph.as_ref())
                .contains(&ec_red.id()),
            "unhinted ec red must not inherit access_directly"
        );
    }

    #[test]
    fn split_portal_batch_annotate_propagates_across_multiple_drivers() {
        use crate::codewriter::type_state::ConcreteType;

        let mut call_control = call::CallControl::new();
        let mut shared = FunctionGraph::new("shared_passthrough");
        let shared_in = shared.alloc_value_var_with_type(ConcreteType::GcRef);
        shared.blocks[shared.startblock.0].inputargs = vec![shared_in.clone()];
        let shared_out = shared.alloc_value_var_with_type(ConcreteType::GcRef);
        shared.blocks[shared.startblock.0]
            .operations
            .push(SpaceOperation {
                result: Some(shared_out.clone()),
                kind: OpKind::Call {
                    target: CallTarget::function_path(["gc_roots", "reload_top_root"]),
                    args: crate::model::call_args(vec![shared_in]),
                    result_ty: ValueType::Ref(None),
                },
            });
        shared.set_return(shared.startblock, Some(shared_out));
        let shared_path = CallPath::from_segments(["shared_passthrough"]);
        call_control.register_function_graph(shared_path.clone(), shared);

        let build_driver_graph = |name: &str| {
            let mut graph = FunctionGraph::new(name);
            let green = graph.alloc_value_var_with_type(ConcreteType::Signed);
            let red = graph.alloc_value_var_with_type(ConcreteType::GcRef);
            graph.blocks[graph.startblock.0].inputargs = vec![green.clone(), red.clone()];
            let hinted = graph.alloc_value_var_with_type(ConcreteType::GcRef);
            graph.blocks[graph.startblock.0]
                .operations
                .push(SpaceOperation {
                    result: Some(hinted.clone()),
                    kind: OpKind::Call {
                        target: CallTarget::function_path(["hint_access_directly"]),
                        args: crate::model::call_args(vec![red]),
                        result_ty: ValueType::Ref(None),
                    },
                });
            let forwarded = graph.alloc_value_var_with_type(ConcreteType::GcRef);
            graph.blocks[graph.startblock.0]
                .operations
                .push(SpaceOperation {
                    result: Some(forwarded.clone()),
                    kind: OpKind::Call {
                        target: CallTarget::function_path(["shared_passthrough"]),
                        args: crate::model::call_args(vec![hinted]),
                        result_ty: ValueType::Ref(None),
                    },
                });
            graph.blocks[graph.startblock.0]
                .operations
                .push(SpaceOperation {
                    result: None,
                    kind: OpKind::Call {
                        target: CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into())),
                        args: crate::model::call_args(vec![forwarded.clone(), green, forwarded]),
                        result_ty: ValueType::Void,
                    },
                });
            graph.set_return(graph.startblock, None);
            graph
        };

        let portal_a = CallPath::from_segments(["fixture", "portal_a"]);
        let portal_b = CallPath::from_segments(["fixture", "portal_b"]);
        call_control.register_function_graph(portal_a.clone(), build_driver_graph("portal_a"));
        call_control.register_function_graph(portal_b.clone(), build_driver_graph("portal_b"));

        let make_spec = |portal: CallPath, runner: &str| pipeline::JitDriverSpec {
            portal,
            portal_runner: Some(CallPath::from_segments(["fixture", runner])),
            greens: vec!["green".into()],
            reds: vec!["red".into()],
            green_kinds: Vec::new(),
            red_kinds: Vec::new(),
            autoreds: false,
            virtualizables: vec!["red".into()],
            red_types: vec!["Frame".into()],
            split_portal: true,
            extends: None,
        };
        let specs = vec![
            make_spec(portal_a, "runner_a"),
            make_spec(portal_b, "runner_b"),
        ];
        register_configured_jitdrivers(
            &mut call_control,
            &specs,
            &GraphTransformConfig::default().jitdriver_receiver_roots,
        );

        let shared_ad = call::access_directly_path(&shared_path);
        let shared_ad_graph = call_control
            .function_graphs()
            .get(&shared_ad)
            .expect("batched annotate must mint shared AccessDirect copy");
        assert!(shared_ad_graph.access_directly);

        for split_name in ["portal_a_portal", "portal_b_portal"] {
            let split_path = CallPath::from_segments(["fixture", split_name]);
            let split_graph = call_control
                .function_graphs()
                .get(&split_path)
                .expect("split portal must be registered");
            let red_formal = &split_graph.block(split_graph.startblock).inputargs[1];
            assert_eq!(
                split_graph.access_directly_inputs.as_deref(),
                Some([red_formal.id()].as_slice()),
                "{split_name} must inherit access_directly through shared callee"
            );
        }
    }

    /// `warmspot.py rewrite_jit_merge_point` leaves
    /// `return portal_runner(*args)` on origportalgraph. A merge-point red
    /// that carries `access_directly` must not retarget that call onto
    /// `{runner}__AccessDirect_None`; jtransform emits `RecursiveCall`
    /// of the registered runner (`call.py guess_call_kind` →
    /// `jtransform.py handle_recursive_call`).
    #[test]
    fn rewritten_portal_with_access_directly_red_emits_recursive_call() {
        use crate::codewriter::flatten::FlatOp;
        use crate::codewriter::type_state::ConcreteType;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "eval_loop_jit"]);
        let runner = CallPath::from_segments(["fixture", "portal_runner"]);
        call_control.register_function_graph(runner.clone(), {
            let mut graph = FunctionGraph::new("portal_runner");
            graph.set_return(graph.startblock, None);
            graph
        });
        let mut graph = FunctionGraph::new("pyre_jit::eval::eval_loop_jit");
        let next_instr = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let is_being_profiled = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let pycode = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let frame = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let ec = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0].inputargs = vec![
            next_instr.clone(),
            is_being_profiled.clone(),
            pycode.clone(),
            frame.clone(),
            ec.clone(),
        ];
        let hinted = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: Some(hinted.clone()),
                kind: OpKind::Call {
                    target: CallTarget::function_path(["hint_access_directly"]),
                    args: crate::model::call_args(vec![frame]),
                    result_ty: ValueType::Ref(None),
                },
            });
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into())),
                    args: crate::model::call_args(vec![
                        hinted.clone(),
                        next_instr,
                        is_being_profiled,
                        pycode,
                        hinted,
                        ec,
                    ]),
                    result_ty: ValueType::Void,
                },
            });
        graph.set_return(graph.startblock, None);
        call_control.register_function_graph(portal.clone(), graph);
        call_control.register_helper_graph(portal.clone());

        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![pipeline::JitDriverSpec {
                portal: portal.clone(),
                portal_runner: Some(runner.clone()),
                greens: vec![
                    "next_instr".into(),
                    "is_being_profiled".into(),
                    "pycode".into(),
                ],
                reds: vec!["frame".into(), "ec".into()],
                green_kinds: Vec::new(),
                red_kinds: Vec::new(),
                autoreds: false,
                virtualizables: vec!["frame".into()],
                red_types: vec!["PyFrame".into(), "ExecutionContext".into()],
                split_portal: true,
                extends: None,
            }],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        let mut policy = policy::DefaultJitPolicy::new();
        call_control.find_all_graphs(&mut policy);
        crate::codewriter::support::rewrite_jit_merge_points(
            &mut call_control,
            &config.transform.jitdriver_receiver_roots,
        );

        {
            let original_graph = call_control
                .function_graphs()
                .get(&portal)
                .expect("original portal graph remains registered");
            let runner_ops: Vec<_> = original_graph
                .blocks
                .iter()
                .flat_map(|block| block.operations.iter())
                .filter(|op| match &op.kind {
                    OpKind::Call {
                        target:
                            CallTarget::FunctionPath {
                                segments,
                                specialization,
                                ..
                            },
                        ..
                    } => {
                        segments.as_slice() == runner.segments.as_slice()
                            && *specialization == GraphSpecialization::Regular
                    }
                    _ => false,
                })
                .cloned()
                .collect();
            assert_eq!(
                runner_ops.len(),
                1,
                "rewrite must leave one Regular portal_runner call"
            );
            assert_eq!(
                call_control.guess_call_kind(&runner_ops[0]),
                call::CallKind::Recursive
            );
        }
        let mut ad_runner = runner.clone();
        ad_runner.specialization = GraphSpecialization::AccessDirect;
        assert!(
            call_control.function_graphs().get(&ad_runner).is_none(),
            "injected portal_runner call must not mint an AccessDirect copy"
        );

        let (jitcodes, _, _, _, _, _) = make_jitcodes(
            &config,
            &mut call_control,
            &mut PhaseProfiler::new(),
            &[],
            &[],
            &[],
        );
        let orig_jc = call_control
            .jitcodes()
            .get(&portal)
            .cloned()
            .or_else(|| {
                jitcodes
                    .iter()
                    .find(|jc| jc.name == "eval_loop_jit")
                    .cloned()
            })
            .expect("orig portal jitcode");
        let recursive = orig_jc
            .body()
            ._ssarepr
            .as_ref()
            .and_then(|ssarepr| ssarepr.as_any().downcast_ref::<SSARepr>())
            .expect("assembled orig portal keeps its SSA representation")
            .insns
            .iter()
            .find_map(|flat_op| match flat_op {
                FlatOp::Op(inner) => match &inner.kind {
                    OpKind::RecursiveCall { jd_index, .. } => Some(*jd_index),
                    _ => None,
                },
                _ => None,
            });
        assert_eq!(
            recursive,
            Some(0),
            "origportalgraph must emit RecursiveCall of the registered runner"
        );
    }

    /// `eval_loop_jit` reloads the hinted frame through
    /// `gc_roots::reload_top_root` (`peel_recast_to_source`) or through a
    /// callee whose `access_directly_return` the annotator analog reads
    /// (`annrpython.py recursivecall`). Prefix `reload_cached(slot, frame)`
    /// is not a GC-reload identity. The loop reload is `reload_top_root` so
    /// the join keeps the flag the way `unionof` keeps a backedge that still
    /// carries it.
    fn check_split_portal_inherits_access_directly(name: &str, via_callee_return: bool) {
        use crate::codewriter::type_state::ConcreteType;

        let mut call_control = call::CallControl::new();
        let (prefix_target, prefix_needs_slot) = if via_callee_return {
            let mut cached = FunctionGraph::new("reload_cached");
            let slot_in = cached.alloc_value_var_with_type(ConcreteType::Signed);
            let frame_in = cached.alloc_value_var_with_type(ConcreteType::GcRef);
            cached.blocks[cached.startblock.0].inputargs = vec![slot_in, frame_in.clone()];
            let cached_out = cached.alloc_value_var_with_type(ConcreteType::GcRef);
            cached.blocks[cached.startblock.0]
                .operations
                .push(SpaceOperation {
                    result: Some(cached_out.clone()),
                    kind: OpKind::Call {
                        target: CallTarget::function_path(["gc_roots", "reload_top_root"]),
                        args: crate::model::call_args(vec![frame_in]),
                        result_ty: ValueType::Ref(None),
                    },
                });
            cached.set_return(cached.startblock, Some(cached_out));
            call_control
                .register_function_graph(CallPath::from_segments(["reload_cached"]), cached);
            (CallTarget::function_path(["reload_cached"]), true)
        } else {
            (
                CallTarget::function_path(["gc_roots", "reload_top_root"]),
                false,
            )
        };

        let portal = CallPath::from_segments(["fixture", "eval_loop_jit"]);
        let mut graph = FunctionGraph::new("pyre_jit::eval::eval_loop_jit");
        let next_instr = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let is_being_profiled = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let pycode = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let frame = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let ec = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0].inputargs = vec![
            next_instr.clone(),
            is_being_profiled.clone(),
            pycode.clone(),
            frame.clone(),
            ec.clone(),
        ];
        let hinted = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: Some(hinted.clone()),
                kind: OpKind::Call {
                    target: CallTarget::function_path(["hint_access_directly"]),
                    args: crate::model::call_args(vec![frame]),
                    result_ty: ValueType::Ref(None),
                },
            });
        let prefix_args = if prefix_needs_slot {
            crate::model::call_args(vec![is_being_profiled.clone(), hinted])
        } else {
            crate::model::call_args(vec![hinted])
        };
        let f0 = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.blocks[graph.startblock.0]
            .operations
            .push(SpaceOperation {
                result: Some(f0.clone()),
                kind: OpKind::Call {
                    target: prefix_target,
                    args: prefix_args,
                    result_ty: ValueType::Ref(None),
                },
            });
        let (loop_block, loop_ins) = graph.create_block_with_arg_vars(5);
        graph.set_goto(
            graph.startblock,
            loop_block,
            vec![next_instr, is_being_profiled, pycode, f0, ec],
        );
        let loop_next = loop_ins[0].clone();
        let loop_profiled = loop_ins[1].clone();
        let loop_pycode = loop_ins[2].clone();
        let loop_f = loop_ins[3].clone();
        let loop_ec = loop_ins[4].clone();
        let f1 = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.block_mut(loop_block).operations.push(SpaceOperation {
            result: Some(f1.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path(["gc_roots", "reload_top_root"]),
                args: crate::model::call_args(vec![loop_f]),
                result_ty: ValueType::Ref(None),
            },
        });
        graph.block_mut(loop_block).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target: CallTarget::method("jit_merge_point", Some("PyPyJitDriver".into())),
                args: crate::model::call_args(vec![
                    f1.clone(),
                    loop_next.clone(),
                    loop_profiled.clone(),
                    loop_pycode.clone(),
                    f1.clone(),
                    loop_ec.clone(),
                ]),
                result_ty: ValueType::Void,
            },
        });
        graph.set_goto(
            loop_block,
            loop_block,
            vec![loop_next, loop_profiled, loop_pycode, f1, loop_ec],
        );
        call_control.register_function_graph(portal.clone(), graph);

        let config = pipeline::PipelineConfig {
            transform: GraphTransformConfig::default(),
            jit_drivers: vec![pipeline::JitDriverSpec {
                portal: portal.clone(),
                portal_runner: Some(CallPath::from_segments(["fixture", "portal_runner"])),

                greens: vec![
                    "next_instr".into(),
                    "is_being_profiled".into(),
                    "pycode".into(),
                ],
                reds: vec!["frame".into(), "ec".into()],
                green_kinds: Vec::new(),
                red_kinds: Vec::new(),
                autoreds: false,
                virtualizables: vec!["frame".into()],
                red_types: vec!["PyFrame".into(), "ExecutionContext".into()],
                split_portal: true,
                extends: None,
            }],
            register_trait_families: Vec::new(),
            helper_graphs: Vec::new(),
            builtin_graphs: Vec::new(),
        };
        register_configured_jitdrivers(
            &mut call_control,
            &config.jit_drivers,
            &config.transform.jitdriver_receiver_roots,
        );
        let split_portal = CallPath::from_segments(["fixture", "eval_loop_jit_portal"]);
        let split_graph = call_control
            .function_graphs()
            .get(&split_portal)
            .expect("split portal graph must be registered");
        let n_inputs = split_graph.block(split_graph.startblock).inputargs.len();
        let frame_red = &split_graph.block(split_graph.startblock).inputargs[n_inputs - 2];
        let ec_red = &split_graph.block(split_graph.startblock).inputargs[n_inputs - 1];
        assert_eq!(
            split_graph.access_directly_inputs.as_deref(),
            Some([frame_red.id()].as_slice()),
            "{name}: reload binding must flag the merge-point frame red"
        );
        assert!(
            !call::CallControl::access_directly_result_ids(&split_graph).contains(&ec_red.id()),
            "{name}: unhinted ec red must not inherit access_directly"
        );
    }

    #[test]
    fn split_portal_inherits_access_directly_through_reload_bindings() {
        check_split_portal_inherits_access_directly("identity_wrapper", false);
        check_split_portal_inherits_access_directly("callee_return", true);
    }

    #[test]
    fn splits_an_autoreds_portal_after_autodetect() {
        use crate::codewriter::type_state::ConcreteType;
        use crate::flowspace::model::Variable;
        use crate::model::Link;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "unpackiterable"]);
        let mut graph = FunctionGraph::new("unpackiterable");
        let receiver = Variable::named("driver");
        let green = Variable::named("greenkey");
        let w_iterator = Variable::named("w_iterator");
        let items = Variable::named("items");
        for variable in [&receiver, &green, &w_iterator, &items] {
            FunctionGraph::set_concretetype_of_inline(variable, ConcreteType::GcRef);
        }
        graph.block_mut(graph.startblock).inputargs =
            vec![green.clone(), w_iterator.clone(), items.clone()];
        // RPython's marker receiver is a JitDriver Constant. Rematerialize it
        // after the split the way `unsimplify.split_block` does for a
        // const-produced driver singleton.
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(receiver.clone()),
                kind: OpKind::ConstRefNull,
            });
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method(
                        "jit_merge_point",
                        Some("UnpackIterableJitDriver".into()),
                    ),
                    args: crate::model::call_args(vec![
                        receiver,
                        green.clone(),
                        w_iterator.clone(),
                        items.clone(),
                    ]),
                    result_ty: ValueType::Void,
                },
            });
        graph.block_mut(graph.startblock).exits = vec![Link::from_variables(
            &graph,
            vec![green, w_iterator, items],
            graph.startblock,
            None,
        )];
        call_control.register_function_graph(portal.clone(), graph);

        let mut spec = driver(portal);
        spec.greens = vec!["greenkey".into()];
        spec.autoreds = true;
        spec.split_portal = true;
        register_configured_jitdrivers(
            &mut call_control,
            &[spec],
            &GraphTransformConfig::default().jitdriver_receiver_roots,
        );
        let split = CallPath::from_segments(["fixture", "unpackiterable_portal"]);
        assert_eq!(call_control.jitdrivers_sd()[0].portal_graph, split);
        let split_graph = call_control
            .function_graphs()
            .get(&split)
            .expect("autoreds split registers the cut portal");
        assert!(split_graph.func.dont_inline);
        assert!(
            crate::codewriter::support::find_jit_merge_point(
                &split_graph,
                &GraphTransformConfig::default().jitdriver_receiver_roots,
            )
            .is_some()
        );
    }

    #[test]
    fn autoreds_split_portal_drops_hook_payload_after_greens() {
        use crate::codewriter::type_state::ConcreteType;
        use crate::flowspace::model::Variable;
        use crate::model::Link;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "unpackiterable"]);
        let mut graph = FunctionGraph::new("unpackiterable");
        let receiver = Variable::named("driver");
        let green = Variable::named("greenkey");
        let w_iterator = Variable::named("w_iterator");
        let items = Variable::named("items");
        let extra = Variable::named("hook_payload");
        for variable in [&receiver, &green, &w_iterator, &items] {
            FunctionGraph::set_concretetype_of_inline(variable, ConcreteType::GcRef);
        }
        FunctionGraph::set_concretetype_of_inline(&extra, ConcreteType::Void);
        graph.block_mut(graph.startblock).inputargs =
            vec![green.clone(), w_iterator.clone(), items.clone()];
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(receiver.clone()),
                kind: OpKind::ConstRefNull,
            });
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: None,
                kind: OpKind::Call {
                    target: CallTarget::method(
                        "jit_merge_point",
                        Some("UnpackIterableJitDriver".into()),
                    ),
                    args: crate::model::call_args(vec![
                        receiver,
                        green.clone(),
                        w_iterator.clone(),
                        items.clone(),
                        extra.clone(),
                    ]),
                    result_ty: ValueType::Void,
                },
            });
        graph.block_mut(graph.startblock).exits = vec![Link::from_variables(
            &graph,
            vec![green, w_iterator, items],
            graph.startblock,
            None,
        )];
        call_control.register_function_graph(portal.clone(), graph);

        let mut spec = driver(portal.clone());
        spec.greens = vec!["greenkey".into()];
        spec.autoreds = true;
        spec.split_portal = true;
        register_configured_jitdrivers(
            &mut call_control,
            &[spec],
            &GraphTransformConfig::default().jitdriver_receiver_roots,
        );
        let split = CallPath::from_segments(["fixture", "unpackiterable_portal"]);
        let split_graph = call_control
            .function_graphs()
            .get(&split)
            .expect("autoreds split registers the cut portal");
        let roots = GraphTransformConfig::default().jitdriver_receiver_roots;
        let (block, index) = crate::codewriter::support::find_jit_merge_point(&split_graph, &roots)
            .expect("split portal keeps jit_merge_point");
        let OpKind::Call { args, .. } = &split_graph.block(block).operations[index].kind else {
            panic!("jit_merge_point must be a call");
        };
        let marker_vars = crate::model::call_arg_vars(args);
        assert!(
            marker_vars
                .iter()
                .all(|var| !var.name_prefix().starts_with("hook_payload")),
            "autoreds extend must drop the source hook payload: {marker_vars:?}"
        );
        // receiver + one green + two autodetected reds
        assert_eq!(marker_vars.len(), 4, "marker args: {marker_vars:?}");
        // `find_portals` extends the original before `copygraph`; this
        // fixture has no `portal_runner`, so `rewrite_jit_merge_point`
        // does not run and the original still holds that marker.
        let original_graph = call_control
            .function_graphs()
            .get(&portal)
            .expect("original portal remains");
        let (block, index) =
            crate::codewriter::support::find_jit_merge_point(&original_graph, &roots)
                .expect("original keeps jit_merge_point until rewrite_jit_merge_point");
        let OpKind::Call { args, .. } = &original_graph.block(block).operations[index].kind else {
            panic!("jit_merge_point must be a call");
        };
        let original_vars = crate::model::call_arg_vars(args);
        assert!(
            original_vars
                .iter()
                .all(|var| !var.name_prefix().starts_with("hook_payload")),
            "original autoreds extend must drop the source hook payload: {original_vars:?}"
        );
        assert_eq!(
            original_vars.len(),
            4,
            "original marker args: {original_vars:?}"
        );
    }

    #[test]
    fn autoreds_split_portal_seeds_integer_red_carried_through_inputarg() {
        use crate::codewriter::type_state::ConcreteType;

        let mut call_control = call::CallControl::new();
        let portal = CallPath::from_segments(["fixture", "tuple_hash"]);
        let mut graph = FunctionGraph::new("tuple_hash");
        let w_type = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let obj = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.block_mut(graph.startblock).inputargs = vec![w_type.clone(), obj.clone()];
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(w_type.clone()),
                kind: OpKind::input("w_type", ValueType::Ref(None)),
            });
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(obj.clone()),
                kind: OpKind::input("obj", ValueType::Ref(None)),
            });
        let len = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(len.clone()),
                kind: OpKind::ConstUInt(3),
            });
        let acc = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(acc.clone()),
                kind: OpKind::ConstUInt(0),
            });
        let i = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph
            .block_mut(graph.startblock)
            .operations
            .push(SpaceOperation {
                result: Some(i.clone()),
                kind: OpKind::ConstUInt(0),
            });

        let (loop_block, loop_ins) = graph.create_block_with_arg_vars(5);
        FunctionGraph::set_concretetype_of_inline(&loop_ins[0], ConcreteType::Signed);
        FunctionGraph::set_concretetype_of_inline(&loop_ins[1], ConcreteType::Signed);
        FunctionGraph::set_concretetype_of_inline(&loop_ins[2], ConcreteType::Signed);
        FunctionGraph::set_concretetype_of_inline(&loop_ins[3], ConcreteType::GcRef);
        FunctionGraph::set_concretetype_of_inline(&loop_ins[4], ConcreteType::GcRef);
        graph.set_goto(graph.startblock, loop_block, vec![len, acc, i, obj, w_type]);
        let len_phi = loop_ins[0].clone();
        let acc_phi = loop_ins[1].clone();
        let i_phi = loop_ins[2].clone();
        let obj_phi = loop_ins[3].clone();
        let w_type_phi = loop_ins[4].clone();

        let receiver = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.block_mut(loop_block).operations.push(SpaceOperation {
            result: Some(receiver.clone()),
            kind: OpKind::ConstRefNull,
        });
        graph.block_mut(loop_block).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target: CallTarget::method("jit_merge_point", Some("TupleHashJitDriver".into())),
                args: crate::model::call_args(vec![
                    receiver,
                    w_type_phi.clone(),
                    obj_phi.clone(),
                    len_phi.clone(),
                    acc_phi.clone(),
                    i_phi.clone(),
                ]),
                result_ty: ValueType::Void,
            },
        });
        let one = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph.block_mut(loop_block).operations.push(SpaceOperation {
            result: Some(one.clone()),
            kind: OpKind::ConstInt(1),
        });
        let i2 = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph.block_mut(loop_block).operations.push(SpaceOperation {
            result: Some(i2.clone()),
            kind: OpKind::BinOp {
                op: "int_add".into(),
                lhs: i_phi.clone(),
                rhs: one,
                result_ty: ValueType::Int,
            },
        });
        graph.set_goto(
            loop_block,
            loop_block,
            vec![len_phi, acc_phi, i2, obj_phi, w_type_phi],
        );
        call_control.register_function_graph(portal.clone(), graph);

        let mut spec = driver(portal);
        spec.greens = vec!["w_type".into()];
        spec.green_kinds = vec![majit_ir::Type::Ref];
        spec.autoreds = true;
        spec.split_portal = true;
        register_configured_jitdrivers(
            &mut call_control,
            &[spec],
            &GraphTransformConfig::default().jitdriver_receiver_roots,
        );
        let split = CallPath::from_segments(["fixture", "tuple_hash_portal"]);
        let split_graph = call_control
            .function_graphs()
            .get(&split)
            .expect("autoreds split registers the cut portal");
        let input_tys: Vec<ValueType> = split_graph
            .block(split_graph.startblock)
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::Input { ty, .. } => Some(ty.clone()),
                _ => None,
            })
            .collect();
        assert!(
            input_tys
                .iter()
                .any(|ty| matches!(ty, ValueType::Int | ValueType::Unsigned)),
            "integer red carried through a block inputarg must be seeded with the integer type, got {input_tys:?}"
        );
        assert_eq!(
            input_tys
                .iter()
                .filter(|ty| matches!(ty, ValueType::Unsigned))
                .count(),
            3,
            "len/acc/i ConstUInt reds stay Unsigned through the inputarg copy, got {input_tys:?}"
        );
    }
}

#[cfg(test)]
mod free_function_alias_paths_tests {
    use super::*;
    use crate::parse::CallPath;

    #[test]
    fn free_function_alias_paths_prefixes_harvested_foreign_body_crate() {
        let callables = vec![("core".to_string(), "num::<Impl>::div_ceil".to_string())];
        let paths = free_function_alias_paths("div_ceil", "num::<Impl>", &callables);
        let expected = CallPath::from_segments(["core", "num", "<Impl>", "div_ceil"]);
        let stripped = CallPath::from_segments(["num", "<Impl>", "div_ceil"]);
        assert!(
            paths.iter().any(|p| p == &expected),
            "callsite spelling must be a registered alias: {paths:?}"
        );
        assert!(
            paths.iter().any(|p| p == &stripped),
            "crate-stripped harvest spelling must remain: {paths:?}"
        );
        let opaque = free_function_alias_paths("transmute", "mem", &callables);
        assert!(
            !opaque
                .iter()
                .any(|p| p.segments.first().map(String::as_str) == Some("core")),
            "an Opaque FunDecl must not gain a harvested crate prefix: {opaque:?}"
        );
    }
}

/// Harvested decorator hints on helpers missing from `program.functions`.
#[cfg(test)]
pub(crate) mod harvested_funcobj_hints_tests {
    use super::*;
    use crate::call::{AnalysisCache, CallControl};
    use crate::model::{CallTarget, FunctionGraph, OpKind, SpaceOperation, ValueType};
    use crate::parse::CallPath;
    use majit_ir::descr::{ExtraEffect, OopSpecIndex};
    use majit_ir::value::Type;

    fn direct_call_op(target: CallTarget) -> SpaceOperation {
        SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target,
                args: vec![],
                result_ty: ValueType::Void,
            },
        }
    }

    /// [`direct_call_op`] that passes `nargs` operands.
    fn direct_call_op_passing(target: CallTarget, nargs: usize) -> SpaceOperation {
        let mut op = direct_call_op(target);
        let OpKind::Call { args, .. } = &mut op.kind else {
            unreachable!("direct_call_op builds a call")
        };
        *args = crate::model::call_args(
            (0..nargs).map(|_| crate::flowspace::model::Variable::default()),
        );
        op
    }

    /// `RBigInt::invert` is `@jit.elidable` (`rbigint.py`). Charon's
    /// crate-less duplicate marker must not set `_elidable_function_` on
    /// `descroperation::invert`, or `policy.py _reject_function` /
    /// `look_inside_graph` residualizes that free function and
    /// `graphs_from` never enters `_int_invert`.
    #[test]
    fn rbigint_elidable_invert_does_not_mark_descroperation_invert() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/llbc/majit-rlib.ullbc"
        );
        let llbc = crate::test_support::load_ullbc(path);
        let harvested =
            crate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(llbc));
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            let mut cc = CallControl::new();
            let graph = FunctionGraph::new("invert");
            for alias in free_function_alias_paths("invert", "objspace::descroperation", &[]) {
                cc.register_function_graph(alias, graph.clone());
            }
            apply_harvested_funcobj_hints(&mut cc, &harvested);
            assert!(
                !cc.is_elidable(&CallTarget::function_path([
                    "objspace",
                    "descroperation",
                    "invert",
                ])),
                "descroperation::invert must stay look-inside"
            );
            assert!(
                !cc.is_elidable(&CallTarget::function_path(["invert"])),
                "bare invert alias shares the free-function graph"
            );
        });
    }

    /// Charon `ItemMeta::render_name_path` spells inherent impls as
    /// `<Impl>` (`rbigint.py` `RBigInt.invert`). `free_function_alias_paths`
    /// on that leaf would share the GraphStore row with
    /// `descroperation::invert`; `call.py` getattr / `policy.py
    /// _reject_function` then residualize the wrong funcobj.
    #[test]
    fn harvested_impl_elidable_invert_does_not_alias_free_invert() {
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            let mut cc = CallControl::new();
            let graph = FunctionGraph::new("invert");
            for alias in free_function_alias_paths("invert", "objspace::descroperation", &[]) {
                cc.register_function_graph(alias, graph.clone());
            }
            let mut harvested = std::collections::HashMap::new();
            harvested.insert(
                "rbigint::<Impl>::invert".to_string(),
                vec!["elidable".to_string()],
            );
            apply_harvested_funcobj_hints(&mut cc, &harvested);
            assert!(
                !cc.is_elidable(&CallTarget::function_path([
                    "objspace",
                    "descroperation",
                    "invert",
                ])),
                "descroperation::invert must stay look-inside"
            );
            assert!(
                !cc.is_elidable(&CallTarget::function_path(["invert"])),
                "bare invert alias shares the free-function graph"
            );
            assert!(
                cc.is_elidable(&CallTarget::function_path(["rbigint", "<Impl>", "invert"])),
                "RBigInt.invert remains elidable on its own funcobj"
            );
        });
    }

    /// An un-lowered `#[elidable_promote]` original is residual: harvested
    /// `"elidable"` must still set `_elidable_function_` so `getcalldescr`
    /// emits `EF_ELIDABLE_CAN_RAISE` (`call.py`).
    #[test]
    fn harvested_elidable_on_unlowered_helper_is_elidable() {
        crate::local_crates::with_local_crate_root("pyre_module", || {
            let mut cc = CallControl::new();
            let mut harvested = std::collections::HashMap::new();
            harvested.insert(
                "module::_cffi_backend::lib_obj::_orig_get_attr_elidable_unlikely_name".to_string(),
                vec!["elidable".to_string()],
            );
            apply_harvested_funcobj_hints(&mut cc, &harvested);

            let crate_qualified = CallTarget::function_path([
                "pyre_module",
                "module",
                "_cffi_backend",
                "lib_obj",
                "_orig_get_attr_elidable_unlikely_name",
            ]);
            assert!(
                cc.is_elidable(&crate_qualified),
                "crate-qualified residual of an un-lowered elidable original"
            );
            assert!(cc.is_elidable(&CallTarget::function_path([
                "module",
                "_cffi_backend",
                "lib_obj",
                "_orig_get_attr_elidable_unlikely_name",
            ])));

            let mut cache = AnalysisCache::default();
            let descriptor = cc.getcalldescr(
                &direct_call_op_passing(crate_qualified.clone(), 2),
                vec![Type::Ref, Type::Ref],
                Type::Ref,
                OopSpecIndex::None,
                None,
                &mut cache,
                None,
                None,
            );
            assert_eq!(
                descriptor.extra_info.extraeffect,
                ExtraEffect::ElidableCanRaise,
            );
            assert!(descriptor.extra_info.check_is_elidable());

            // Residual `call_pure` names the word-ABI trampoline
            // (`getfunctionptr`); `_elidable_function_` lives on the
            // user orig (`user_path_behind_majit_call_target`).
            let trampoline = CallTarget::function_path([
                "__fn_const",
                "pyre_module",
                "module",
                "_cffi_backend",
                "lib_obj",
                "__majit_call_target__orig_get_attr_elidable_unlikely_name",
            ]);
            assert!(
                cc.is_elidable(&trampoline),
                "elidable follows __majit_call_target_ to the harvested orig"
            );
            let mut cache = AnalysisCache::default();
            let descriptor = cc.getcalldescr(
                &direct_call_op_passing(trampoline, 2),
                vec![Type::Ref, Type::Ref],
                Type::Ref,
                OopSpecIndex::None,
                None,
                &mut cache,
                None,
                None,
            );
            assert_eq!(
                descriptor.extra_info.extraeffect,
                ExtraEffect::ElidableCanRaise,
            );
            assert!(descriptor.extra_info.check_is_elidable());

            // A policy-opaque stub registered under the crate-qualified
            // spelling must not hide the harvested `_elidable_function_`
            // on the crate-stripped orig (`call.py` getattr on the user
            // funcobj). Without `alt.elidable` on crate-strip, getcalldescr
            // emits EF_RANDOM_EFFECTS and residual CALL rather than CALL_PURE.
            cc.register_function_graph(
                CallPath::from_segments([
                    "pyre_module",
                    "module",
                    "_cffi_backend",
                    "lib_obj",
                    "_orig_get_attr_elidable_unlikely_name",
                ]),
                FunctionGraph::new("_orig_get_attr_elidable_unlikely_name"),
            );
            assert!(
                cc.is_elidable(&crate_qualified),
                "crate-qualified opaque stub must not hide harvested elidable"
            );
        });
    }

    /// Production `pyre-module.ullbc`: the `#[elidable_promote]` wrapper's
    /// residual orig call must get `EF_ELIDABLE_CAN_RAISE` (`call.py`
    /// `getattr(func, "_elidable_function_", False)` on the renamed orig).
    pub(crate) fn check_product_get_attr_elidable_orig_residual_is_elidable_can_raise(
        graph: &FunctionGraph,
        orig_graph: &FunctionGraph,
    ) {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/llbc/pyre-module.ullbc"
        );
        let llbc = crate::test_support::load_ullbc(path);
        let harvested =
            crate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(llbc));
        let orig_key = "module::_cffi_backend::lib_obj::_orig_get_attr_elidable_unlikely_name";
        assert!(
            harvested
                .get(orig_key)
                .is_some_and(|hints| hints.iter().any(|h| h == "elidable")),
            "harvested orig hints: {:?}",
            harvested.get(orig_key)
        );

        crate::local_crates::with_local_crate_root("pyre_module", || {
            let orig_ops: Vec<_> = graph
                .blocks
                .iter()
                .flat_map(|block| block.operations.iter())
                .filter_map(|op| match &op.kind {
                    OpKind::Call { target, .. } => {
                        let rendered = format!("{target:?}");
                        if rendered.contains("get_attr") || rendered.contains("orig") {
                            Some((op.clone(), rendered))
                        } else {
                            None
                        }
                    }
                    OpKind::IndirectCall { graphs, .. } => {
                        let rendered = format!("{graphs:?}");
                        if rendered.contains("get_attr") || rendered.contains("orig") {
                            Some((op.clone(), rendered))
                        } else {
                            None
                        }
                    }
                    _ => None,
                })
                .collect();
            let wrapper_calls: Vec<String> = graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .map(|op| format!("{:?}", op.kind))
                .collect();
            assert!(
                !orig_ops.is_empty(),
                "wrapper graph calls: {wrapper_calls:?}"
            );
            eprintln!("wrapper calls ({}): {wrapper_calls:?}", wrapper_calls.len());
            for (op, rendered) in &orig_ops {
                eprintln!("orig residual op: {rendered} kind={:?}", op.kind);
            }

            let mut cc = CallControl::new();
            apply_harvested_funcobj_hints(&mut cc, &harvested);

            for (op, rendered) in &orig_ops {
                let OpKind::Call { target, .. } = &op.kind else {
                    panic!("orig residual is not a direct Call: {rendered}");
                };
                assert!(
                    cc.is_elidable(target),
                    "is_elidable({rendered}) after harvest; target={target:?}"
                );
                let mut cache = AnalysisCache::default();
                let descriptor = cc.getcalldescr(
                    op,
                    vec![Type::Ref, Type::Ref],
                    Type::Ref,
                    OopSpecIndex::None,
                    None,
                    &mut cache,
                    None,
                    None,
                );
                assert_eq!(
                    descriptor.extra_info.extraeffect,
                    ExtraEffect::ElidableCanRaise,
                    "getcalldescr({rendered})"
                );
            }

            // Product prepass registers the orig graph (policy-opaque
            // elidable still has a funcobj graph). Isolated harvest-only
            // CallControl has none, so readwrite is bottom. Register the
            // lowered orig and re-run getcalldescr — that is the product
            // difference (`call.py` still analyzes `funcobj.graph`).
            let orig_name = "pyre_module::module::_cffi_backend::lib_obj::_orig_get_attr_elidable_unlikely_name";
            let orig_calls: Vec<String> = orig_graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .map(|op| format!("{:?}", op.kind))
                .collect();
            eprintln!(
                "orig lowered as {orig_name}; {} ops: {orig_calls:?}",
                orig_calls.len()
            );
            let orig_path =
                CallPath::from_segments(orig_name.split("::").filter(|s| !s.is_empty()));
            cc.register_function_graph(orig_path, orig_graph.clone());
            apply_harvested_funcobj_hints(&mut cc, &harvested);
            for (op, rendered) in &orig_ops {
                let mut cache = AnalysisCache::default();
                let descriptor = cc.getcalldescr(
                    op,
                    vec![Type::Ref, Type::Ref],
                    Type::Ref,
                    OopSpecIndex::None,
                    None,
                    &mut cache,
                    None,
                    None,
                );
                assert_eq!(
                    descriptor.extra_info.extraeffect,
                    ExtraEffect::ElidableCanRaise,
                    "getcalldescr with orig graph registered ({rendered}); \
                     orig_name={orig_name}; orig ops={orig_calls:?}; \
                     wrapper calls={wrapper_calls:?}"
                );
            }
        });
    }

    /// `rffi.py llexternal` stores `random_effects_on_gcobjs` on the
    /// graphless C functionptr; `effectinfo.py RandomEffectsAnalyzer`
    /// returns True for it, so a wrapper graph that calls that leaf gets
    /// `EF_RANDOM_EFFECTS`. `releasegil = false` and `sandboxsafe = true`
    /// without releasegil leave the leaf unmarked.
    #[test]
    fn releasegil_llexternal_gets_random_effects() {
        let mut harvested = std::collections::HashMap::new();
        harvested.insert(
            "clibffi::__rffi_fp_c_ffi_call".to_string(),
            vec!["gc_effects".to_string()],
        );
        // Local majit_rlib leaf: crate-stripped (`unspecialized_fun_segments`
        // / `target_to_path` / `free_function_alias_paths`). Foreign libc
        // leaf: crate kept.
        let foreign_leaf = "libc::unix::bsd::apple::stat";
        harvested.insert(foreign_leaf.to_string(), vec!["gc_effects".to_string()]);
        let mut cc = CallControl::new();
        apply_harvested_funcobj_hints(&mut cc, &harvested);

        let mut wrapper = FunctionGraph::new("c_ffi_call");
        let start = wrapper.startblock;
        wrapper.blocks[start.0]
            .operations
            .push(direct_call_op(CallTarget::function_path([
                "clibffi",
                "__rffi_fp_c_ffi_call",
            ])));
        wrapper.set_return(start, None);
        cc.register_function_graph(CallPath::from_segments(["clibffi", "c_ffi_call"]), wrapper);

        let mut c_stat = FunctionGraph::new("c_stat");
        let start = c_stat.startblock;
        c_stat.blocks[start.0]
            .operations
            .push(direct_call_op(CallTarget::function_path(
                foreign_leaf.split("::"),
            )));
        c_stat.set_return(start, None);
        cc.register_function_graph(CallPath::from_segments(["rposix_stat", "c_stat"]), c_stat);

        let mut no_gil = FunctionGraph::new("c_memcpy");
        let start = no_gil.startblock;
        no_gil.blocks[start.0]
            .operations
            .push(direct_call_op(CallTarget::function_path([
                "rffi",
                "__rffi_fp_c_memcpy",
            ])));
        no_gil.set_return(start, None);
        cc.register_function_graph(CallPath::from_segments(["rffi", "c_memcpy"]), no_gil);

        let mut sandbox = FunctionGraph::new("c_strlen");
        let start = sandbox.startblock;
        sandbox.blocks[start.0]
            .operations
            .push(direct_call_op(CallTarget::function_path([
                "rffi",
                "__rffi_fp_c_strlen",
            ])));
        sandbox.set_return(start, None);
        cc.register_function_graph(CallPath::from_segments(["rffi", "c_strlen"]), sandbox);

        for path in [
            CallTarget::function_path(["clibffi", "c_ffi_call"]),
            CallTarget::function_path(["clibffi", "__rffi_fp_c_ffi_call"]),
            CallTarget::function_path(["rposix_stat", "c_stat"]),
            CallTarget::function_path(foreign_leaf.split("::")),
        ] {
            let mut cache = AnalysisCache::default();
            let descriptor = cc.getcalldescr(
                &direct_call_op(path.clone()),
                Vec::new(),
                Type::Void,
                OopSpecIndex::None,
                None,
                &mut cache,
                None,
                None,
            );
            assert_eq!(
                descriptor.extra_info.extraeffect,
                ExtraEffect::RandomEffects,
                "{path:?}"
            );
        }

        for (path, why) in [
            (
                CallTarget::function_path(["rffi", "c_memcpy"]),
                "releasegil = false",
            ),
            (
                CallTarget::function_path(["rffi", "c_strlen"]),
                "sandboxsafe = true without releasegil",
            ),
        ] {
            let mut cache = AnalysisCache::default();
            let descriptor = cc.getcalldescr(
                &direct_call_op(path.clone()),
                Vec::new(),
                Type::Void,
                OopSpecIndex::None,
                None,
                &mut cache,
                None,
                None,
            );
            assert_ne!(
                descriptor.extra_info.extraeffect,
                ExtraEffect::RandomEffects,
                "{why}: {path:?}"
            );
        }
    }

    /// `rffi.py llexternal` sets `_callable._elidable_function_` on the
    /// graphless C function; `call.py getcalldescr` reads it off the
    /// funcobj. `rffi.py llexternal` creates it with `canraise=False`, which
    /// `canraise.py analyze_external_call` answers, so the call is elidable-cannot-raise.
    #[test]
    fn elidable_llexternal_leaf_gets_elidable_calldescr() {
        let mut harvested = std::collections::HashMap::new();
        harvested.insert(
            "rffi::__rffi_fp_c_strlen".to_string(),
            vec!["elidable".to_string(), "funcptr_canraise_false".to_string()],
        );
        let mut cc = CallControl::new();
        apply_harvested_funcobj_hints(&mut cc, &harvested);
        let descriptor = cc.getcalldescr(
            &direct_call_op(CallTarget::function_path(["rffi", "__rffi_fp_c_strlen"])),
            Vec::new(),
            Type::Int,
            OopSpecIndex::None,
            None,
            &mut AnalysisCache::default(),
            None,
            None,
        );
        assert_eq!(
            descriptor.extra_info.extraeffect,
            ExtraEffect::ElidableCannotRaise
        );
    }

    /// `#[specialize_memo]` on `Cache::getorbuild` harvests as
    /// `specialize:memo` (`cache.py` `Cache.getorbuild._annspecialcase_`).
    #[test]
    fn harvested_cache_getorbuild_is_specialize_memo() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/llbc/majit-rlib.ullbc"
        );
        if !crate::test_support::artifacts_present(&[path]) {
            return;
        }
        let llbc = crate::test_support::load_ullbc(path);
        let harvested =
            crate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(llbc));
        let hits: Vec<_> = harvested
            .iter()
            .filter(|(key, hints)| {
                key.contains("getorbuild") && hints.iter().any(|hint| hint == "specialize:memo")
            })
            .map(|(key, _)| key.as_str())
            .collect();
        assert!(
            !hits.is_empty(),
            "Cache::getorbuild specialize:memo missing; getorbuild keys: {:?}",
            harvested
                .keys()
                .filter(|key| key.contains("getorbuild"))
                .collect::<Vec<_>>()
        );
    }

    /// Body-less `specialize:memo` is annotator policy
    /// (`func._annspecialcase_`), not a JIT `DecoratorAttr`. Harvest still
    /// stamps the token so `source_graph_func` copies it onto
    /// `GraphFunc.annspecialcase` (`Bookkeeper.newfuncdesc`).
    #[test]
    fn harvested_specialize_memo_stamps_without_decorator_attr() {
        use crate::codewriter::call::DecoratorAttr;
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            let mut cc = CallControl::new();
            let path = CallPath::from_segments(["cache", "Cache", "getorbuild"]);
            cc.register_function_graph(path.clone(), FunctionGraph::new("getorbuild"));
            let mut harvested = std::collections::HashMap::new();
            harvested.insert(
                "cache::Cache::getorbuild".to_string(),
                vec!["specialize:memo".to_string()],
            );
            apply_harvested_funcobj_hints(&mut cc, &harvested);
            let graph = cc
                .function_graphs()
                .get(&path)
                .expect("registered getorbuild graph");
            assert!(
                graph.hints.iter().any(|h| h == "specialize:memo"),
                "harvested specialize:memo must land on the registered graph: {:?}",
                graph.hints
            );
            assert!(
                DecoratorAttr::from_hint("specialize:memo").is_none(),
                "specialize:memo is not a JIT DecoratorAttr"
            );
        });
    }

    /// The same fallback still stamps `oopspec` that the previous skip
    /// condition already forwarded.
    #[test]
    fn harvested_oopspec_still_applies() {
        let mut cc = CallControl::new();
        let mut harvested = std::collections::HashMap::new();
        harvested.insert(
            "rint::ll_int_py_div".to_string(),
            vec!["oopspec:int.py_div(x, y)".to_string()],
        );
        apply_harvested_funcobj_hints(&mut cc, &harvested);
        let target = CallTarget::function_path(["rint", "ll_int_py_div"]);
        assert_eq!(cc.get_oopspec(&target).as_deref(), Some("int.py_div(x, y)"));
    }

    /// `int_ll_newlist` harvests as `listobject::int_ll_newlist`. The
    /// callsite in `_orig_ll_list_int_resize_hint_really` spells
    /// `pyre_object::listobject::int_ll_newlist`. With the defining crate
    /// registered as an alias root, `get_oopspec` must see `newlist(length)`
    /// so jtransform emits `NewArray` instead of residual `CallR(4)`.
    #[test]
    fn harvested_int_ll_newlist_oopspec_is_visible_on_crate_prefixed_callsite() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/llbc/pyre-object.ullbc"
        );
        let llbc = crate::test_support::load_ullbc(path);
        let harvested =
            crate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(llbc));
        crate::local_crates::with_local_crate_root("pyre_object", || {
            let mut cc = CallControl::new();
            apply_harvested_funcobj_hints(&mut cc, &harvested);
            let target = CallTarget::function_path(["pyre_object", "listobject", "int_ll_newlist"]);
            assert_eq!(
                cc.get_oopspec(&target).as_deref(),
                Some("newlist(length)"),
                "callsite pyre_object::listobject::int_ll_newlist must see the harvested spec"
            );
        });
    }
}
