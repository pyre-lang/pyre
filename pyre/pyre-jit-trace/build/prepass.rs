//! Build script for pyre-jit: runs majit-translate on the active pyre
//! interpreter to auto-generate tracing code. This is the Rust
//! equivalent of RPython's translation pipeline.
//!
//! Analyzes all source files from:
//! - pyre-object (Python object types: W_IntObject, W_FloatObject, etc.)
//! - pyre-interpreter (object space, bytecode dispatch, eval loop)
//! - pyre-module (optional builtin modules: math, _csv, …), when linked

#[cfg(all(feature = "pyre-module", not(feature = "prepass-module")))]
compile_error!(
    "pyre-jit-trace: `prepass` with `pyre-module` requires `prepass-module` so host \
     `pyre-module` is linked into the build script. Replace `prepass,pyre-module` with \
     `prepass-module` (or use `cache-restore,pyre-module` to restore from an existing cache)."
);

#[path = "../src/call_spec.rs"]
mod call_spec;
#[path = "fnaddr_adapters.rs"]
mod fnaddr_adapters;
#[path = "../src/pypyjit_driver_layout.rs"]
mod pypyjit_driver_layout;
#[path = "../../pyre-interpreter/src/module/pypyjit/policy.rs"]
mod pypyjit_policy;
#[path = "../src/virtualizable_spec.rs"]
mod virtualizable_spec;

use super::cache_restore::{
    CODEGEN_OUTPUTS, DECLINE_CENSUS_FILE, DETERMINISM_CHECK_ENV, DeterminismCheck,
    EMIT_JIT_METADATA_ENV, PEAK_RSS_BUDGET_ENV, cache_bypass_reason,
    codegen_cache::{LLBC_CRATES, LLBC_SUBDIR},
    codegen_cache_dir, codegen_cache_key, collect_source_paths, emit_rerun_directives,
    forward_engine_env_aliases, llbc_layout_sidecars, preflight_llbc_or_fail, prune_codegen_cache,
    restore_codegen_cache, touch_codegen_cache_entry,
};

/// The translation prepass churns the whole graph universe through short-lived
/// allocations; the system allocator keeps the freed spans and the process's
/// peak RSS tracks the churn rather than the live set.
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Outputs carrying this build-script process's own addresses, by
/// construction. ASLR moves them on every process, so two processes always
/// disagree and that disagreement is not a defect.
///
/// The three `*_bindings` tables are nothing but addresses: `fnaddr_bindings`
/// is `(path, build_fnaddr)` and the other two are `(name, build_addr)`,
/// captured so `runtime_fnaddr_patch` can re-pair them with the runtime's
/// addresses (see the comments at their write sites).
///
/// The other five carry the values those tables exist to repair — the
/// codewriter bakes `pyre_interpreter::jit_trace_fnaddrs()` addresses into
/// `JitCode.fnaddr` and funcptr/static-data entries of `JitCode.constants_i`,
/// which `runtime_fnaddr_patch::patch_constants_i_fnaddrs` and
/// `patch_static_addr_constants` overwrite after deserialization. They reach
/// `jitcodes.bin` directly, `descrs.bin` through `BhDescr::JitCode.fnaddr`
/// (`codewriter/assembler.rs`, `fnaddr: jitcode.fnaddr`),
/// `indirectcalltargets.bin` through its `(index, jitcode.fnaddr)` pairs, and
/// `callinfo_rows.bin` through `CallInfoRow.func` (`export_callinfo_rows`,
/// same host word `JitCode.fnaddr` / residual `constants_i` carry).
/// `descr_layouts.bin` carries the parent `BhSizeSpec.vtable` word.
///
/// Excluded from the cross-process verdict only. Within one process the
/// addresses are the same, so `DeterminismCheck::InProcess` still judges every
/// one of them — a difference there is real, and `jitcodes.bin` / `descrs.bin`
/// / `indirectcalltargets.bin` moving between two in-process generations is
/// the defect that mode was written for.
///
/// What decides the cross-process verdict after these exclusions:
/// `jit_trace_gen.rs`, `minted_exception_classes.rs`, `jitcodes_index.bin`,
/// `pathed_jitcode_index.rs`,
/// `jit_drivers.bin`, `insns.bin`,
/// `descrs_index.bin`, `descr_layouts_index.bin`, `effect_infos_index.bin`,
/// `ei_descr_mints.bin`, `ei_descr_mints_index.bin`, `ei_descr_stamps.bin`,
/// `ei_descr_stamps_index.bin`, `ei_descr_lookups.bin`,
/// `liveness.bin`.
/// `jitcodes_index.bin` is the load-bearing one — it holds each jitcode's name
/// and its byte boundaries in `jitcodes.bin`, and an address is a fixed-width
/// `i64` there, so a change in jitcode population, order or body length still
/// moves it while an address change alone does not.
/// `pathed_jitcode_index.rs` is the translation-time `CallControl.jitcodes`
/// reverse map (`warmspot.py` / `codewriter.py make_jitcodes`): sorted
/// `CallPath::canonical_key` rows plus the offset and reachable-symbolic
/// columns the first JIT entry reads without decoding `paths` / `alias_groups`
/// / `names`.
/// `descrs_index.bin` is likewise a pure byte-offset/kind table: `descrs.bin`
/// remains host-addressed, but its index contains no address and stays in the
/// cross-process verdict to judge descriptor population, order, lengths, and
/// setup-pass classification.
///
/// Caching them is still sound: a restore serves these tables and the
/// `constants_i` baked against them from the *same* generation, so they stay
/// consistent with each other.
const HOST_ADDRESSED_OUTPUTS: &[&str] = &[
    "jitcodes.bin",
    "indirectcalltargets.bin",
    "descrs.bin",
    "callinfos.bin",
    "descr_layouts.bin",
    "effect_infos.bin",
    "fnaddr_bindings.bin",
    "fnaddr_bindings.rs",
    "callinfo_rows.bin",
    "static_pytype_bindings.bin",
    "static_ref_bindings.bin",
];

/// Outputs whose contents count work against process-global state and therefore
/// cannot be compared between two generations in the same process.
///
/// `field_mint_census.bin` includes `fieldless_size_shell_mints` and
/// `ei_identical`. The process-global GcCache and ei-descr ledger persist across
/// the two generations, so the second generation legitimately does less work:
/// it mints no fieldless shells and finds more identical entries already stored.
/// The reset at the start of each generation remains necessary so the file
/// describes the generation that wrote it instead of accumulating both runs.
///
/// Excluded from the in-process verdict only. A cross-process cache comparison
/// still judges the census, unlike [`HOST_ADDRESSED_OUTPUTS`], whose exclusions
/// apply only across processes.
const IN_PROCESS_STATEFUL_OUTPUTS: &[&str] = &["field_mint_census.bin"];

/// Subdirectory of `OUT_DIR` holding the second generation's outputs. Left in
/// place after the comparison so a reported difference can be diffed by hand.
const DETERMINISM_PROBE_SUBDIR: &str = "determinism-probe";

/// Offset of `data` in std `alloc::sync::ArcInner<T>`.
/// `ArcInner` is `#[repr(C)] { strong: AtomicUsize, weak: AtomicUsize, data: T }`.
fn arc_inner_data_offset<T>() -> i64 {
    let header = 2 * std::mem::size_of::<usize>();
    let align = std::mem::align_of::<T>();
    (header.div_ceil(align) * align) as i64
}

/// Thin Arc word: `Arc::as_ptr` is `&T` (`data`); the header is that
/// address minus [`arc_inner_data_offset`]. `rclass.py`
/// `InstanceRepr.convert_const` / `convert_const_exact` IntCast the live leaf.
fn arc_inner_header_addr<T>(arc: &std::sync::Arc<T>) -> i64 {
    std::sync::Arc::as_ptr(arc) as i64 - arc_inner_data_offset::<T>()
}

fn space_cache_header_addr(inst: &pyre_interpreter::SpaceCacheInstance) -> i64 {
    match inst {
        pyre_interpreter::SpaceCacheInstance::ClassDictStrategy(arc) => arc_inner_header_addr(arc),
        pyre_interpreter::SpaceCacheInstance::SysState(arc) => arc_inner_header_addr(arc),
        pyre_interpreter::SpaceCacheInstance::AppReCache(arc) => arc_inner_header_addr(arc),
        pyre_interpreter::SpaceCacheInstance::PyPyJitCache(arc) => arc_inner_header_addr(arc),
    }
}

fn space_cache_variant_qualname(key: pyre_interpreter::SpaceCacheClass) -> &'static str {
    match key {
        pyre_interpreter::SpaceCacheClass::ClassDictStrategy => {
            "baseobjspace::SpaceCacheInstance::ClassDictStrategy"
        }
        pyre_interpreter::SpaceCacheClass::SysState => "baseobjspace::SpaceCacheInstance::SysState",
        pyre_interpreter::SpaceCacheClass::AppReCache => {
            "baseobjspace::SpaceCacheInstance::AppReCache"
        }
        pyre_interpreter::SpaceCacheClass::PyPyJitCache => {
            "baseobjspace::SpaceCacheInstance::PyPyJitCache"
        }
    }
}

/// Driver `specialize:memo` evaluator (`specialize.py memo` `func(*args)`).
/// Decodes the receiver cache PBC and its positional constant
/// `SpaceCacheClass` key and returns the rustc value
/// `Result::Ok(SpaceCacheInstance::X(ArcInner<T>))` as Owned enum
/// HostObjects around a `ConstValue::LLPtr` header
/// (`description.py` `MemoDesc.pycall`; `lltype.py` `_ptrEntry`).
/// The live leaf is interned by the active bookkeeper using the enum
/// field's declared SomePtr; the two Owned levels carry qualname-only
/// classes and `specialize.py` `memo` rebinds them through
/// `bookkeeper.py` `getuniqueclassdef`. Isolated receivers have no
/// PREBUILT live address and are refused.
fn specialize_memo_host_call() -> majit_translate::flowspace::model::HostCall {
    use majit_translate::flowspace::model::{ConstValue, HostCall, HostObject};
    use pyre_interpreter::SpaceCacheClass;
    use std::sync::Arc;

    let space = pyre_interpreter::object_space();
    // `specialize.py` `memo` executes func(*args). Retain the actual owner
    // alongside its cache identity: an unknown receiver has no owner to call.
    // Isolated spaces are not registered by this build-time importer.
    let owners = [(space.fromcache_cache_addr(), space)];
    HostCall(Arc::new(move |args: &[ConstValue]| {
        let receiver = args.first().and_then(|arg| match arg {
            ConstValue::HostObject(host) => host.live_ref_addr(),
            _ => None,
        });
        let space = owners
            .iter()
            .find_map(|(addr, owner)| (Some(*addr) == receiver).then_some(*owner))
            .ok_or_else(|| "specialize:memo host_call: unsupported cache receiver".to_string())?;
        let key = args.get(1).and_then(|arg| match arg {
            ConstValue::Int(n) => SpaceCacheClass::from_discriminant(*n),
            _ => None,
        });
        let Some(key) = key else {
            return Err("specialize:memo host_call: no fromcache key".to_string());
        };
        let inst = space.fromcache(key);
        let header = space_cache_header_addr(&inst);
        let bk = majit_translate::annotator::bookkeeper::getbookkeeper()
            .ok_or_else(|| "specialize:memo host_call: no active bookkeeper".to_string())?;
        let leaf = bk
            .intern_prebuilt_field_value(header, space_cache_variant_qualname(key), "__pos_0")
            .map_err(|err| format!("specialize:memo host_call: {err}"))?
            .ok_or_else(|| {
                format!(
                    "specialize:memo host_call: no intern for {}.__pos_0",
                    space_cache_variant_qualname(key)
                )
            })?;
        if let ConstValue::HostObject(host) = &leaf {
            for (name, field_addr) in inst.immortal_ptr_fields() {
                let name = name.rsplit("::").next().expect("prebuilt field symbol");
                bk.intern_prebuilt_ptr_field(host, key.jit_ref_name(), name, field_addr)
                    .map_err(|err| format!("specialize:memo host_call: {err}"))?;
            }
        }
        let variant_cls = HostObject::new_class(space_cache_variant_qualname(key), Vec::new());
        let variant = HostObject::new_instance(variant_cls, Vec::new());
        variant
            .instance_set("__pos_0", leaf)
            .map_err(|e| format!("specialize:memo host_call variant __pos_0: {e:?}"))?;
        let ok_cls = HostObject::new_class("result::Result::Ok", Vec::new());
        let ok = HostObject::new_instance(ok_cls, Vec::new());
        ok.instance_set("__pos_0", ConstValue::HostObject(variant))
            .map_err(|e| format!("specialize:memo host_call Result::Ok __pos_0: {e:?}"))?;
        Ok(ConstValue::HostObject(ok))
    }))
}

/// Entry of the real build: the translation prepass over the LLBC set.
///
/// `build.rs` dispatches here only when the `prepass` feature is on and the
/// build is not an LLBC extraction; both other cases end in its placeholders.
pub fn main() {
    forward_engine_env_aliases();

    // Fail fast with an actionable message when the Charon-extracted LLBC
    // artefacts the codegen consumes are absent.  Without this, the missing
    // set surfaces deep inside `real_main` as a worker-thread `panic!`
    // (`build-script worker panicked: Any { .. }`) printed *below* the
    // 150-line source-path dump, where it is easy to miss.
    preflight_llbc_or_fail();

    // The codegen worker (`real_main`) runs the RPythonTyper
    // specialization (`specialize_legacy_graph_with_registry` → annotator
    // `complete_pending_blocks` / rtyper `specialize_more_blocks`).  Its
    // visit order is keyed off the annotator/rtyper worklist maps
    // (`genpendingblocks`, `annotated`, `all_blocks`, …), which are
    // insertion-ordered `IndexMap`s, so the order in which the callee
    // specialization chain is walked does not depend on the per-process
    // SipHash seed.
    //
    // That covers the walk order and nothing downstream of it.  It does not
    // establish that the emitted bytes are a function of the inputs: two
    // generations of the same sources have been observed to produce different
    // `jitcodes.bin` / `descrs.bin` / `ei_descr_mints.bin` while
    // `jitcodes_index.bin` held still, from ordering and population decided
    // after the walk (heap addresses used as a canonical order, a
    // process-global mint registry).  `DeterminismCheck` is the opt-in check;
    // an earlier reading of the paragraph above concluded "a single in-process
    // run suffices", and that conclusion is why no check existed to catch it.
    //
    // The 1 GiB thread stack is needed for syn's recursive parse of ~150
    // files plus the rtyper chain (on Windows the main thread's 1 MiB default
    // would STATUS_STACK_OVERFLOW).
    run_worker();
}

/// pyre's fallible-return carrier: a bare `PyError`, materialised through
/// the published `pyerror_to_exc_object` free function and rebuilt through
/// the `PyError::from_exc_object` associated fn.
///
/// `front::result_exc` lowers a `Result<T, E>`-returning graph into
/// exception edges; naming `E` is the consumer's job, so the identity of
/// pyre's own `E` lives here rather than in majit.
///
/// These conversions transport the application-level exception object, not
/// the complete interpreter-level carrier. `PyError::from_exc_object`
/// initializes `attach_tb` and `context_recorded` rather than restoring their
/// input values, so the conversion pair is not a lossless carrier round trip.
const PYRE_ERROR_CARRIER: majit_translate::ErrorCarrierSpec<'static> =
    majit_translate::ErrorCarrierSpec {
        carrier_path: "pyre_interpreter::error::PyError",
        carrier_class: "error::PyErrorObject",
        carrier_wrappers: &[],
        to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
        from_exc_object: Some(("PyError", "from_exc_object")),
    };

fn analysis_llbc_paths(repo_root: &str) -> Vec<String> {
    if let Some(paths) = std::env::var_os("MAJIT_MIR_FRONTEND_LLBC") {
        let paths: Vec<String> = std::env::split_paths(&paths)
            .filter(|path| !path.as_os_str().is_empty())
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
        if !paths.is_empty() {
            return paths;
        }
    }

    let llbc_dir = std::path::Path::new(repo_root)
        .join("target")
        .join(LLBC_SUBDIR);
    LLBC_CRATES
        .iter()
        .map(|crate_name| llbc_dir.join(format!("{crate_name}.ullbc")))
        .chain(
            llbc_layout_sidecars()
                .into_iter()
                .map(|name| llbc_dir.join(name)),
        )
        .map(|path| path.to_string_lossy().into_owned())
        .collect()
}

/// Run the codegen worker on a large-stack thread, propagating any panic so
/// the build fails loudly instead of emitting partial output.
fn run_worker() {
    std::thread::Builder::new()
        .stack_size(1024 * 1024 * 1024)
        .spawn(real_main)
        .expect("spawn build-script worker")
        .join()
        .expect("build-script worker panicked");
    check_peak_rss_budget();
}

/// Report the peak resident set size of this build script, and fail the
/// build when it is above [`PEAK_RSS_BUDGET_ENV`]. The peak covers whatever
/// the worker did: a cache hit stays small, an analysis run is the prepass.
/// Under `CI` the report is a cargo warning, so it shows in the job log.
fn check_peak_rss_budget() {
    let peak_mib = majit_translate::peak_rss_bytes() / (1024 * 1024);
    if peak_mib == 0 {
        // No `getrusage` on this platform.
        return;
    }
    let budget_mib = std::env::var(PEAK_RSS_BUDGET_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok());
    let budget_text = match budget_mib {
        Some(budget) => format!(" (budget {budget} MiB)"),
        None => String::new(),
    };
    let report = format!("[pyre-jit-trace build.rs] peak RSS {peak_mib} MiB{budget_text}");
    if std::env::var_os("CI").is_some() {
        println!("cargo::warning={report}");
    } else {
        eprintln!("{report}");
    }
    if budget_mib.is_some_and(|budget| peak_mib > budget) {
        eprintln!(
            "[pyre-jit-trace build.rs] error: the build script's peak RSS is above \
             {PEAK_RSS_BUDGET_ENV}. Find what raised the prepass working set before \
             raising the budget."
        );
        std::process::exit(1);
    }
}

fn opcode_published_descr_members(
    descrs: &[majit_translate::jitcode::BhDescr],
) -> std::collections::BTreeSet<majit_ir::effectinfo::DescrSetMember> {
    use majit_ir::effectinfo::DescrSetMember;
    use majit_translate::jitcode::{BhDescr, BhSizeSpec};

    fn field_key(owner: &str, name: &str) -> String {
        if owner.is_empty() {
            return name.to_string();
        }
        name.strip_prefix(&format!("{owner}."))
            .unwrap_or(name)
            .to_string()
    }

    fn add_layout(members: &mut std::collections::BTreeSet<DescrSetMember>, layout: &BhSizeSpec) {
        if layout.type_id == 0 {
            return;
        }
        for field in &layout.all_fielddescrs {
            members.insert(DescrSetMember::Field {
                struct_id: layout.type_id,
                field_name: field.field_key().to_string(),
            });
        }
    }

    fn add_descr(members: &mut std::collections::BTreeSet<DescrSetMember>, descr: &BhDescr) {
        match descr {
            BhDescr::Field {
                parent: Some(parent),
                owner,
                name,
                ..
            } => {
                add_layout(members, parent);
                if parent.type_id != 0 {
                    members.insert(DescrSetMember::Field {
                        struct_id: parent.type_id,
                        field_name: field_key(owner, name),
                    });
                }
            }
            BhDescr::Array {
                type_id,
                interior_fields,
                ..
            } if *type_id != 0 => {
                members.insert(DescrSetMember::Array { array_id: *type_id });
                for field in interior_fields {
                    members.insert(DescrSetMember::InteriorField {
                        array_id: *type_id,
                        name: field.field.field_key().to_string(),
                    });
                }
            }
            BhDescr::InteriorField { array, field } => {
                add_descr(members, array);
                add_descr(members, field);
                if let (BhDescr::Array { type_id, .. }, BhDescr::Field { owner, name, .. }) =
                    (array.as_ref(), field.as_ref())
                    && *type_id != 0
                {
                    members.insert(DescrSetMember::InteriorField {
                        array_id: *type_id,
                        name: field_key(owner, name),
                    });
                }
            }
            BhDescr::Size {
                size,
                type_id,
                vtable,
                owner,
                all_fielddescrs,
                is_gc_managed,
            } => add_layout(
                members,
                &BhSizeSpec {
                    size: *size,
                    type_id: *type_id,
                    vtable: *vtable,
                    owner: owner.clone(),
                    is_gc_managed: *is_gc_managed,
                    headerless: owner == majit_translate::jitcode::HEADERLESS_SIZE_OWNER_MARKER,
                    is_immutable: false,
                    all_fielddescrs: all_fielddescrs.clone(),
                },
            ),
            _ => {}
        }
    }

    let mut members = std::collections::BTreeSet::new();
    for descr in descrs {
        add_descr(&mut members, descr);
    }
    members
}

fn real_main() {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let pyre_base = format!("{manifest_dir}/..");
    let repo_root = format!("{manifest_dir}/../..");
    let out_dir = std::env::var("OUT_DIR").unwrap();

    let (source_paths, source_dir_count) = collect_source_paths(&pyre_base, &repo_root);

    eprintln!(
        "[pyre-jit-trace build.rs] collected {} source paths from {} dirs (+ pyre-jit/src/eval.rs): {:?}",
        source_paths.len(),
        source_dir_count,
        source_paths,
    );

    // Run analysis on ALL files with PyFrame virtualizable metadata.
    //
    // This keeps the generic analyzer closer to the proc-macro/runtime path:
    // graph rewrite can recognize `next_instr`, `valuestackdepth`, and
    // `locals_cells_stack_w[*]` as virtualizable accesses before legacy
    // TracePattern classification runs.
    //
    // `owner_root` below is also the `_virtualizable_` declaration upstream
    // reads off the class (`classdesc.get_param('_virtualizable_')`, consulted
    // by `rlib/jit.py`'s `hint` entry before it mints `access_directly`). The
    // pipeline derives the front end's root set from these descriptors, so
    // this table is the single place the frame is declared virtualizable.
    let analyze_config = majit_translate::AnalyzeConfig {
        pipeline: majit_translate::PipelineConfig {
            transform: majit_translate::GraphTransformConfig {
                vable_fields: virtualizable_spec::PYFRAME_VABLE_FIELDS
                    .iter()
                    .map(|(name, idx)| {
                        majit_translate::VirtualizableFieldDescriptor::new(
                            *name,
                            Some(virtualizable_spec::PYFRAME_VABLE_OWNER_ROOT.to_string()),
                            *idx,
                        )
                    })
                    .collect(),
                vable_arrays: virtualizable_spec::PYFRAME_VABLE_ARRAYS
                    .iter()
                    .map(|(name, idx)| {
                        // virtualizable.py — VirtualizableInfo.array_descrs[i] =
                        // cpu.arraydescrof(getattr(VTYPE, name).TO). Python frame
                        // locals are PyObjectRef pointers: itemsize is one
                        // target word (the build host's word would mis-stride
                        // `FixedObjectArray` on a narrower target), is_signed=false.
                        majit_translate::VirtualizableFieldDescriptor::new_with_arraydescr(
                            *name,
                            Some(virtualizable_spec::PYFRAME_VABLE_OWNER_ROOT.to_string()),
                            *idx,
                            majit_translate::layout::target_word_size(),
                            false, // is_signed: pointers are unsigned
                        )
                    })
                    .collect(),
                call_effects: build_call_effect_overrides(),
                // `rclass.CLASSTYPE` is embedded in the translated type-info
                // group, not allocated as an independent GC object.  Pyre's
                // `PyType` is likewise static raw storage: it has no
                // `GcHeader`, so fields such as `instantiate` must not acquire
                // a GC-managed parent descr merely because the pointer travels
                // through the Ref bank.  `PyCode.code_ptr` is `*const
                // UnverifiedCodeObject`, a raw host address (`history.getkind` of a
                // `Ptr` whose `TO._gckind == 'raw'` is `"int"`); the same
                // parent-descr rule applies so `varnames.len` does not take
                // `protect_speculative_field`'s non-object typeid branch
                // (`llmodel.py protect_speculative_field`).
                struct_storage: vec![
                    majit_translate::StructStorageDescriptor::raw("pyobject::PyType"),
                    majit_translate::StructStorageDescriptor::raw("bytecode::UnverifiedCodeObject"),
                ],
                ..Default::default()
            },
            // The bodies behind the opcode residuals the walker descends
            // (`specialize.rs try_walker_orthodox_descent`).  The portal
            // reaches none of them in source: `call_spec.rs` classifies the
            // eval loop's `binary_value` call as a residual, and the residual
            // is lowered to `jit_binary_value_from_tag`, whose body this is.
            // `is_op` (IS_OP), `format_simple_w` (FORMAT_SIMPLE,
            // `space.format`), `convert_value` (CONVERT_VALUE) and the
            // `*_deref_value` pair (LOAD_DEREF / STORE_DEREF) are the
            // codewriter's `inline_call` targets for those opcodes
            // (`flatten.rs inline_call_targets`).
            helper_graphs: vec![
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "is_op",
                ]),
                // BUILD_LIST 0 of a comprehension over a sized iterable.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "build_list_from_arg",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "type_methods",
                    "format_simple_w",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "convert_value",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "set_function_attribute",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "load_deref_value",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "store_deref_value",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "opcode_ops",
                    "binary_value_from_tag",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "opcode_ops",
                    "compare_value_from_tag",
                ]),
                // BOOL / POP_JUMP_IF_* truth residual `bh_truth_fn`. The
                // descent looks the body up by this graph key
                // (`specialize.rs try_walker_orthodox_truth`,
                // `descroperation.py is_true`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "opcode_ops",
                    "truth_value",
                ]),
                // BINARY_SLICE residual `bh_binary_slice_fn`. The portal
                // never calls this split, so the descent looks the body up
                // by this graph key (`specialize.rs
                // try_walker_orthodox_binary_slice`). The wrapper holds
                // `push_roots`; this is the inner graph.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "binary_slice_values_inner",
                ]),
                // STORE_SUBSCR of a list slice. The residual
                // `bh_store_subscr_fn` reaches it, not the portal, so the
                // descent looks the body up by this graph key
                // (`specialize.rs try_walker_orthodox_setslice`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "setitem_list_slice",
                ]),
                // STORE_SLICE residual `bh_store_slice_fn`. The portal never
                // calls this; the descent looks the body up by this graph
                // key (`specialize.rs try_walker_orthodox_store_slice`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "store_slice_values",
                ]),
                // UNPACK_SEQUENCE `lower_unpack_sequence_hlop_to_insn`. The
                // portal handler is residual, so the lowering looks the body
                // up by this graph key.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "unpack_sequence_items",
                ]),
                // STORE_ATTR residual `bh_store_attr_fn`. The portal never
                // calls this; the descent looks the body up by this graph
                // key (`specialize.rs try_walker_orthodox_setattr`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "store_attr_value",
                ]),
                // STORE_SUBSCR the same way (`try_walker_orthodox_setitem`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "runtime_ops",
                    "store_subscr_value",
                ]),
                // LOAD_ATTR residual `bh_load_attr_fn`, looked up the same way
                // (`specialize.rs try_walker_orthodox_getattr`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "getattr",
                ]),
                // `W_FastListIterObject.descr_next` is residual `jit_next`.
                // The portal never calls this split, so the descent looks the
                // body up by this one graph key.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "list_iter_descr_next",
                ]),
                // `W_Zip.next_w`. FOR_ITER records `zip_two_tuple_next`
                // (`ZIP_NEXT_DESCENT`). `jit_next` never calls this split,
                // so the descent looks the body up by this graph key.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "zip_two_tuple_next",
                ]),
                // `zip_two_tuple_second_stopped` / `first_stopped` are
                // `inline(never)` and called from the recorded length-2
                // `W_Zip.next_w` except arm (`_raise_strict_error`). Seed
                // them like `zip_two_tuple_next` so the translator still
                // emits their jitcodes when the portal residual never
                // calls them.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "zip_two_tuple_second_stopped",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "zip_two_tuple_first_stopped",
                ]),
                // `format_int_or_long`'s decimal arm. The portal's
                // `format_w` residual never calls it, so the descent looks
                // the body up by this graph key.
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "intobject",
                    "format_int_decimal",
                ]),
                // GET_ITER residual `bh_get_iter_fn`. The portal never
                // calls `W_Range.descr_iter`, so the descent looks the body
                // up by this graph key (`specialize.rs
                // try_walker_orthodox_get_iter`).
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "functional",
                    "w_range_iter",
                ]),
                // `W_Range.descr_new`. `range()` is residual `bh_call_fn`, so
                // the portal never reaches these splits. The walker looks
                // the body up by graph key (`specialize.rs RANGE_NEW_*`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "builtins",
                    "w_range_new_stop",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "builtins",
                    "w_range_new_start_stop",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "builtins",
                    "w_range_new_start_stop_step",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "builtins",
                    "w_range_new",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "builtins",
                    "compute_range_length",
                ]),
                // `W_Zip___new__`. CALL_FUNCTION is residual `bh_call_fn`
                // until `try_walker_orthodox_zip_new` intercepts it. The
                // walker looks the body up by graph key
                // (`specialize.rs ZIP_NEW_DESCENT`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "builtins",
                    "w_zip_new_from_args",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "builtins",
                    "build_iterators_from_args",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "builtins",
                    "_orig_build_iterators_from_args",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "iter",
                ]),
                // `descroperation.py next`. `W_Zip.next_w` calls `space.next`
                // (`zip_two_tuple_next`); FOR_ITER is residual `jit_next`, so
                // the portal never reaches this split. The walker looks the
                // body up by this graph key the way `_orig_build_iterators_from_args`
                // looks up `iter`.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "next",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "functional",
                    "w_zip_allocate",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "iterobject",
                    "w_tuple_iter_allocate",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "iterobject",
                    "w_list_iter_allocate",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "listobject",
                    "w_list_new_one",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "listobject",
                    "w_list_new_two",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "listobject",
                    "w_list_from_object_items",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "tupleobject",
                    "w_tuple_new_one",
                ]),
                // `W_Zip.iter_w`. `space.iter` stays residual, so the
                // descent looks the body up by this graph key
                // (`specialize.rs ZIP_ITER_DESCENT`).
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "functional",
                    "w_zip_iter",
                ]),
                // `W_Map.iter_w` / `W_Filter.iter_w` (`specialize.rs`
                // `MAP_ITER_DESCENT` / `FILTER_ITER_DESCENT`).
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "functional",
                    "w_map_iter",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "functional",
                    "w_filter_iter",
                ]),
                // `W_AbstractSeqIterObject.descr_iter` /
                // `W_ReverseSeqIterObject.descr_iter`.
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "iterobject",
                    "w_seqiter_iter",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "iterobject",
                    "w_reverseseqiter_iter",
                ]),
                // `W_AbstractRangeIterator.descr_iter`. `space.iter` stays
                // residual, so the descent looks the body up by this graph
                // key (`specialize.rs RANGE_ITERATOR_ITER_DESCENT`).
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "functional",
                    "w_range_iterator_iter",
                ]),
                // `GeneratorIterator.descr__iter`. `space.iter` stays
                // residual, so the descent looks the body up by this graph
                // key (`specialize.rs GENERATOR_ITER_DESCENT`).
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "generator",
                    "w_generator_iter",
                ]),
                // Range `FOR_ITER` descends the `next` of the iterator's shape.
                // `space.next` calls it, and that call stays residual, so the
                // graphs are seeded here for the path lookup.
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "functional",
                    "w_range_iter_general_next",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "functional",
                    "w_range_iter_one_arg_next",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "functional",
                    "w_range_iter_step_one_next",
                ]),
                // BUILD_LIST residual `newlist_from_array`. The portal never
                // calls `w_list_from_list_w`, so the descent looks the body
                // up by this graph key (`specialize.rs
                // try_walker_orthodox_newlist`). It reaches `w_list_make_empty`.
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "listobject",
                    "w_list_from_list_w",
                ]),
                // BUILD_TUPLE residual `newtuple_from_array`. The portal never
                // calls `wraptuple`, so the descent looks the body up by this
                // graph key (`specialize.rs try_walker_orthodox_newtuple`).
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "tupleobject",
                    "wraptuple",
                ]),
                // BUILD_MAP's `inline_call` target (`flatten.rs
                // inline_call_targets`). `build_map_from_refs` stores through
                // `w_dict_store_checked`, so the portal closure never names
                // this wrapper.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "dict_display_setitem",
                ]),
                // STORE_NAME / STORE_GLOBAL `inline_call` targets
                // (`flatten.rs inline_call_targets`). The production portal
                // is the bytecode frontend, so the portal closure never
                // names these interpreter stores.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "eval",
                    "store_name_value_w",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "eval",
                    "store_global_value_w",
                ]),
                // `_send_ex` finished-arm `frame_is_finished` (`generator.py`).
                // The walker descends this body by path
                // (`walk_send_ex_finished_tail`). Production callers are
                // `dont_look_inside` (`genentry_raise_returned`) or residual,
                // so the portal closure never names it. Upstream looks
                // inside the method (no `@dont_look_inside`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "generator_frame_is_finished",
                ]),
                // generator.py GeneratorOrCoroutine._invoke_execute_frame;
                // upstream looks inside it.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "generator_invoke_execute_frame",
                ]),
                // The dispatch jitcode's exception-edge `inline_call` target:
                // `pyopcode.py PyFrame.handle_bytecode`'s `except
                // OperationError` body. The portal calls it on its
                // `access_directly` frame, so the AccessDirect copy comes from
                // the portal closure; this seeds the Regular origin that
                // `FunctionDesc.cachedgraph` copies.
                // `operation_error_record_context` and
                // `handle_operation_error_attach_tb` are its callees.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "eval",
                    "handle_bytecode_except_operation_error",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "error",
                    "operation_error_normalize_exception",
                ]),
                // SET_ADD's `inline_call` target (`flatten.rs
                // inline_call_targets`). The portal residual is
                // `bh_set_add_fn`; the portal closure never names
                // `call_method_add`.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "baseobjspace",
                    "call_method_add",
                ]),
                // CALL_KW walker descends `Arguments::match_signature`
                // (`argument.py` `_match_signature`, `@jit.unroll_safe`;
                // `MATCH_SIGNATURE_DESCENT`). Flatten residualizes the
                // opcode to `bh_call_kw`; `parse_into_scope` / `funcrun`
                // are never named by the portal, so the portal closure
                // never reaches this graph (`call.py`
                // `CallControl.register_helper_graph` /
                // `grab_initial_jitcodes`). Path is
                // `CallPath::for_impl_method` of the crate-stripped owner
                // (`argument::Arguments`).
                //
                // Seeded with the other opcode-residual helpers, before the
                // JUMP_BACKWARD pair. `grab_initial_jitcodes` pushes helper
                // seeds onto `unfinished_graphs` after the portals, and
                // `enum_pending_graphs` pops LIFO (`call.py`), so the last
                // seed is the first assembled jitcode and the first interned
                // `all_liveness` record (`assembler.py` `_encode_liveness`).
                majit_translate::CallPath::from_segments([
                    "argument",
                    "Arguments",
                    "match_signature",
                ]),
                // CALL_FUNCTION_EX walker descends `call_function_ex_arguments_w`
                // (`argument.py` `Arguments.__init__`;
                // `COMBINE_STARARGS_DESCENT`). Flatten residualizes the
                // opcode to `bh_call_function_ex_fn`; the portal never
                // names this graph (`call.py`
                // `CallControl.register_helper_graph` /
                // `grab_initial_jitcodes`). Path is the crate-stripped
                // owner (`argument::call_function_ex_arguments_w`).
                majit_translate::CallPath::from_segments([
                    "argument",
                    "call_function_ex_arguments_w",
                ]),
                // CALL_FUNCTION_EX walker then descends
                // `combine_starstarargs_wrapped` (`argument.py`
                // `_combine_starstarargs_wrapped`;
                // `COMBINE_STARSTARARGS_DESCENT`) when a mapping is
                // present. Same residual and portal as the `*` helper;
                // not last in this list because `enum_pending_graphs`
                // pops LIFO and the last seed is assembled first.
                majit_translate::CallPath::from_segments([
                    "argument",
                    "combine_starstarargs_wrapped",
                ]),
                // `baseobjspace::view_as_kwargs` calls
                // `DictStrategy.view_as_kwargs` (`dictmultiobject.py`
                // `W_DictMultiObject.view_as_kwargs`). That graph is
                // `MethodsPBCRepr.redispatch_call` (getfield `typeptr`,
                // getfield `method_view_as_kwargs`, indirect_call). The
                // portal never names it, and BFS from combine residualizes
                // the call (`graphs_from` None) unless this seed puts it
                // in `candidate_graphs`. Family harvest then pulls the
                // unicode / kwargs / empty overrides, including
                // `UnicodeDictStrategy.view_as_kwargs`
                // (`look_inside_iff(_unrolling_heuristic)`). Not last:
                // `enum_pending_graphs` pops LIFO.
                majit_translate::CallPath::from_segments([
                    "dictstrategy",
                    "DictStrategy",
                    "view_as_kwargs",
                ]),
                // `UnicodeDictStrategy.view_as_kwargs`:
                // `@jit.look_inside_iff(lambda self, w_dict:
                // w_dict._unrolling_heuristic())`. The orig body is
                // `unroll_safe`; a virtual dict unrolls, a residual dict
                // takes the trampoline. Seeded so the wrapper is a
                // candidate even when the class-method family member is
                // a residual of the trampoline. Not last: LIFO assemble.
                majit_translate::CallPath::from_segments([
                    "dictmultiobject",
                    "w_dict_view_as_kwargs_unicode_strategy",
                ]),
                // Seeded so `BuiltinCode.funcrun_obj` (`gateway.py`) and
                // the `BuiltinActivation.run` family get jitcodes: the
                // portal never names this graph (`call.py`
                // `CallControl.register_helper_graph` /
                // `grab_initial_jitcodes`). Path is the crate-stripped
                // owner (`gateway::builtin_code_run_scope`), the same
                // spelling style as `argument::Arguments::match_signature`.
                majit_translate::CallPath::from_segments(["gateway", "builtin_code_run_scope"]),
                // Handwritten JUMP_BACKWARD jitcode inline_calls these
                // (`emit_jump_absolute_tick`); the portal never names them.
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "gil_ready",
                    "gil_ready_word",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_jit",
                    "eval",
                    "_get_adapted_tick_counter",
                ]),
                // `space.newbool` (`baseobjspace.py` `newbool`): `if b:
                // return w_True; else: return w_False`. The residual
                // wrapper is `dont_look_inside`; these bodies are the
                // look-inside graphs portal interpret descends.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "opcode_ops",
                    "bool_value_from_truth",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "boolobject",
                    "w_bool_from",
                ]),
                // `_float_math1` / `_float_math2` name the unboxed math
                // leaves (`descroperation.rs`). `complex_abs` is their
                // look-inside caller, but `builtin_abs_complex` is
                // `dont_look_inside`, so `call.py find_all_graphs` never
                // scans the hub. Seed it the way that walk seeds
                // `inline_calls_to` helpers the codewriter residualizes.
                //
                // `_float_mul` / `_float_truediv` are the same unboxed
                // leaves the walker descends (`FLOAT_MUL_DESCENT` /
                // `FLOAT_TRUEDIV_DESCENT`). `mul_impl` contains the
                // sequence-repeat loop, so `look_inside_graph` declines
                // it and BFS never reaches the leaf from
                // `binary_value_from_tag`; seed the leaves the walker
                // looks up by path.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_mul",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_truediv",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_math1",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_math2",
                ]),
                // `w_list_getitem` and `list_iter_getitem_locked` are
                // `dont_look_inside`; the walker descends
                // `w_list_getitem_inner` by name (`list_getitem_jitcode`).
                // A declined callee is not scanned, so seed the inner
                // like `list_iter_descr_next`.
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "listobject",
                    "w_list_getitem_inner",
                ]),
                // BUILD_MAP 0 residualises `build_map_from_empty_array` /
                // NewEmptyDict. The portal never calls `newdict_empty` in
                // source (`pyopcode.py BUILD_MAP` is `space.newdict()`;
                // pyre's codewriter lowers the opcode to the residual), so
                // the walker looks the body up by this graph key
                // (`specialize.rs NEWDICT_DESCENT`).
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "dictmultiobject",
                    "newdict_empty",
                ]),
                // `mapdict.py AbstractAttribute.read` after `find_map_attr`.
                // LOAD_ATTR descends this split by path (`specialize.rs ATTRIBUTE_READ_DESCENT` /
                // `ATTRIBUTE_READ_UNBOXED_DESCENT`).
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "std",
                    "mapdict",
                    "attribute_read",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "std",
                    "mapdict",
                    "attribute_read_unboxed",
                ]),
                // The handler landing's `inline_call` target
                // (`codewriter.rs emit_exc_cell_w_value_inline_call`): the
                // landing's `operr.normalize_exception(space)` push in
                // `pyopcode.py handle_operation_error`.  The landing is
                // emitted by the codewriter, so no portal graph names it.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "error",
                    "exc_cell_w_value",
                ]),
                // `pyframe.py execute_frame` calls `ec.call_trace` after
                // `enter`. The inline walker walks this body
                // (`walker_walk_call_trace` /
                // `pyjitpl.py _opimpl_inline_call1`), so seed it like
                // the other walker-descended helpers.
                majit_translate::CallPath::from_segments([
                    "executioncontext",
                    "ExecutionContext",
                    "call_trace",
                ]),
                // LOAD_FAST_CHECK / DELETE_FAST unbound arm
                // (`codewriter.rs emit_load_fast_failed_inline_call`).
                // `pyopcode.py _load_fast_failed` is `@dont_inline` and the
                // portal never names it: the codewriter emits the inline_call.
                majit_translate::CallPath::from_segments([
                    "pyframe",
                    "PyFrame",
                    "_load_fast_failed",
                ]),
                // Leaves the descent enters by graph key (`specialize.rs`
                // `HelperDescent` rows). Each is small enough for
                // `prejit_optimizations` to inline into every translated caller,
                // so no call site allocates its JitCode.
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_int_add",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_int_sub",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_int_mul",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_lt",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_le",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_gt",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_ge",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_eq",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "objspace",
                    "descroperation",
                    "_float_ne",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "floatobject",
                    "newfloat",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "complexobject",
                    "newcomplex",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "complexobject",
                    "complex_descr_get_real",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_object",
                    "complexobject",
                    "complex_descr_get_imag",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "pyframe",
                    "descr_get_f_back",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "pyframe",
                    "descr_get_f_lasti",
                ]),
                majit_translate::CallPath::from_segments([
                    "pyre_interpreter",
                    "pyframe",
                    "descr_get_f_lineno",
                ]),
            ],
            // `support.py` `builtin_func_for_spec` / `inline_calls_to`
            // look the helper up under the single-segment impl name.
            // The graphs are registered under the same crate-qualified
            // spelling as `helper_graphs` above. Sqrt's Rust name is
            // `ll_math_sqrt`; `_ll_1_ll_math_ll_math_sqrt` is the
            // `support.py` alias of that function object, so the seed
            // path shares its GraphKey (`pin_builtin_graphs`).
            builtin_graphs: vec![
                (
                    "_ll_2_int_floordiv".to_string(),
                    majit_translate::CallPath::from_segments([
                        "pyre_interpreter",
                        "objspace",
                        "descroperation",
                        "_ll_2_int_floordiv",
                    ]),
                ),
                (
                    "_ll_2_int_mod".to_string(),
                    majit_translate::CallPath::from_segments([
                        "pyre_interpreter",
                        "objspace",
                        "descroperation",
                        "_ll_2_int_mod",
                    ]),
                ),
                (
                    "_ll_1_ll_math_ll_math_sqrt".to_string(),
                    majit_translate::CallPath::from_segments([
                        "pyre_interpreter",
                        "objspace",
                        "descroperation",
                        "ll_math_sqrt",
                    ]),
                ),
            ],
            jit_drivers: vec![
                majit_translate::JitDriverSpec {
                    portal: majit_translate::CallPath::from_segments(["eval", "eval_loop_jit"]),
                    portal_runner: Some(majit_translate::CallPath::from_segments([
                        "call",
                        "pypyjit_portal_runner",
                    ])),
                    greens: pypyjit_driver_layout::PYPYJIT_GREEN_VARS
                        .iter()
                        .map(|(name, _)| (*name).to_string())
                        .collect(),
                    reds: pypyjit_driver_layout::PYPYJIT_RED_VARS
                        .iter()
                        .map(|(name, _)| (*name).to_string())
                        .collect(),
                    green_kinds: pypyjit_driver_layout::PYPYJIT_GREEN_VARS
                        .iter()
                        .map(|(_, kind)| *kind)
                        .collect(),
                    red_kinds: pypyjit_driver_layout::PYPYJIT_RED_VARS
                        .iter()
                        .map(|(_, kind)| *kind)
                        .collect(),
                    autoreds: false,
                    virtualizables: vec![pypyjit_driver_layout::PYPYJIT_VIRTUALIZABLE.to_string()],
                    red_types: pypyjit_driver_layout::PYPYJIT_RED_TYPES
                        .iter()
                        .map(|name| (*name).to_string())
                        .collect(),
                    // warmspot.py find_portals → split_graph_and_record_jitdriver
                    split_portal: true,
                    extends: Some(majit_translate::CallPath::from_segments([
                        "eval",
                        "dispatch_frame",
                    ])),
                },
                majit_translate::JitDriverSpec {
                    // `warmspot.py split_graph_and_record_jitdriver` copy of
                    // `_unpackiterable_unknown_length`, cut at `jit_merge_point`.
                    // greens=['greenkey'], reds='auto' (baseobjspace.py
                    // `unpackiterable_driver`).
                    portal: majit_translate::CallPath::from_segments([
                        "baseobjspace",
                        "unpackiterable_portal",
                    ]),
                    portal_runner: Some(majit_translate::CallPath::from_segments([
                        "eval",
                        "ll_unpackiterable_portal_runner_shim",
                    ])),

                    greens: vec!["greenkey".to_string()],
                    reds: vec![],
                    green_kinds: vec![majit_ir::Type::Ref],
                    red_kinds: vec![],
                    autoreds: true,
                    virtualizables: vec![],
                    red_types: vec![],
                    // `warmspot.py split_graph_and_record_jitdriver` copies
                    // `_unpackiterable_unknown_length` and cuts at `jit_merge_point`.
                    // The registered jitcode is `unpackiterable_portal_portal`.
                    split_portal: true,
                    // `_unpackiterable_unknown_length` calls `unpack_portal_runner`.
                    // Alias that dispatcher onto the rewritten origportal so
                    // tracing sees `return portal_runner(*args)`
                    // (`warmspot.py rewrite_jit_merge_point`). The runtime
                    // function keeps the OnceLock hook that ticks
                    // `increment_function_threshold`.
                    extends: Some(majit_translate::CallPath::from_segments([
                        "call",
                        "unpack_portal_runner",
                    ])),
                },
                majit_translate::JitDriverSpec {
                    // `generator.py` `generatorentry_driver`. Greens `pycode`,
                    // reds `gen`/`w_arg`, no virtualizable. The portal is the
                    // source-level cut at `split_before_jit_merge_point`:
                    // `generatorentry_portal` starts at the marker.
                    portal: majit_translate::CallPath::from_segments([
                        "baseobjspace",
                        "generatorentry_portal",
                    ]),
                    portal_runner: Some(majit_translate::CallPath::from_segments([
                        "eval",
                        "ll_generatorentry_portal_runner_shim",
                    ])),

                    greens: vec!["pycode".to_string()],
                    reds: vec!["gen".to_string(), "w_arg".to_string()],
                    green_kinds: vec![majit_ir::Type::Ref],
                    red_kinds: vec![majit_ir::Type::Ref, majit_ir::Type::Ref],
                    autoreds: false,
                    virtualizables: vec![],
                    red_types: vec![],
                    // `generator_send_ex` calls `generatorentry_portal`.
                    // `split_graph_and_record_jitdriver` copies the loop;
                    // `rewrite_jit_merge_point` leaves the original as the
                    // stub whose only call is this driver's `portal_runner`.
                    split_portal: true,
                    extends: None,
                },
                majit_translate::JitDriverSpec {
                    // `tupleobject.py` `hash_driver = jit.JitDriver(name='tuple.hash',
                    // greens=['w_type'], reds='auto')`. The portal is the
                    // source-level cut at `split_before_jit_merge_point`:
                    // `tuple_hash_portal` starts the loop at the marker;
                    // `_descr_hash_jitdriver_w` is the prologue that calls
                    // `tuple_hash_portal_runner`.
                    portal: majit_translate::CallPath::from_segments([
                        "builtins",
                        "tuple_hash_portal",
                    ]),
                    portal_runner: Some(majit_translate::CallPath::from_segments([
                        "eval",
                        "ll_tuple_hash_portal_runner_shim",
                    ])),

                    greens: vec!["w_type".to_string()],
                    reds: vec![],
                    green_kinds: vec![majit_ir::Type::Ref],
                    red_kinds: vec![],
                    autoreds: true,
                    virtualizables: vec![],
                    red_types: vec![],
                    split_portal: true,
                    // `interp_jit.py class __extend__(PyFrame)` analog:
                    // `_descr_hash_jitdriver_w` calls `tuple_hash_portal_runner`.
                    // Alias that dispatcher onto the rewritten origportal so
                    // tracing sees `return portal_runner(*args)`
                    // (`warmspot.py rewrite_jit_merge_point`). The runtime
                    // function keeps the OnceLock hook that ticks
                    // `increment_function_threshold`.
                    extends: Some(majit_translate::CallPath::from_segments([
                        "call",
                        "tuple_hash_portal_runner",
                    ])),
                },
                majit_translate::JitDriverSpec {
                    // `listobject.py` `_do_extend_jitdriver`.
                    // greens=['strategy_type', 'greenkey'], reds='auto'.
                    // The portal is the source-level split of
                    // `_do_extend_from_iterable` at `jit_merge_point`.
                    portal: majit_translate::CallPath::from_segments([
                        "type_methods",
                        "list_extend_portal",
                    ]),
                    portal_runner: Some(majit_translate::CallPath::from_segments([
                        "eval",
                        "ll_list_extend_portal_runner_shim",
                    ])),
                    greens: vec!["strategy_type".to_string(), "greenkey".to_string()],
                    reds: vec![],
                    green_kinds: vec![majit_ir::Type::Int, majit_ir::Type::Ref],
                    red_kinds: vec![],
                    autoreds: true,
                    virtualizables: vec![],
                    red_types: vec![],
                    // `warmspot.py split_graph_and_record_jitdriver` copies
                    // `_do_extend_from_iterable` and cuts at `jit_merge_point`.
                    // The registered jitcode is `list_extend_portal_portal`.
                    split_portal: true,
                    // `do_extend_from_iterable` calls `list_extend_portal_runner`.
                    // Alias that dispatcher onto the rewritten origportal so
                    // tracing sees `return portal_runner(*args)`
                    // (`warmspot.py rewrite_jit_merge_point`). The runtime
                    // function keeps the OnceLock hook that ticks
                    // `increment_function_threshold`.
                    extends: Some(majit_translate::CallPath::from_segments([
                        "call",
                        "list_extend_portal_runner",
                    ])),
                },
                majit_translate::JitDriverSpec {
                    // `functional.py` `filter_jitdriver`.
                    // greens=['reverse', 'callable_greenkey', 'greenkey'],
                    // reds='auto'. The portal is the source-level split of
                    // `_filter_jitdriver` at `jit_merge_point`.
                    portal: majit_translate::CallPath::from_segments([
                        "baseobjspace",
                        "filter_jitdriver_portal",
                    ]),
                    portal_runner: Some(majit_translate::CallPath::from_segments([
                        "eval",
                        "ll_filter_portal_runner_shim",
                    ])),
                    greens: vec![
                        "reverse".to_string(),
                        "callable_greenkey".to_string(),
                        "greenkey".to_string(),
                    ],
                    reds: vec![],
                    green_kinds: vec![
                        majit_ir::Type::Int,
                        majit_ir::Type::Ref,
                        majit_ir::Type::Ref,
                    ],
                    red_kinds: vec![],
                    autoreds: true,
                    virtualizables: vec![],
                    red_types: vec![],
                    // `warmspot.py split_graph_and_record_jitdriver` copies
                    // `_filter_jitdriver` and cuts at `jit_merge_point`.
                    // The registered jitcode is `filter_jitdriver_portal_portal`.
                    split_portal: true,
                    // `filter_jitdriver` calls `filter_portal_runner`.
                    // Alias that dispatcher onto the rewritten origportal so
                    // tracing sees `return portal_runner(*args)`
                    // (`warmspot.py rewrite_jit_merge_point`). The runtime
                    // function keeps the OnceLock hook that ticks
                    // `increment_function_threshold`.
                    extends: Some(majit_translate::CallPath::from_segments([
                        "call",
                        "filter_portal_runner",
                    ])),
                },
                majit_translate::JitDriverSpec {
                    // `generator.py` `_create_unpack_into` for `unpack_into_w`.
                    // greens=['pycode'], reds='auto', name='unpack_into'.
                    // The portal is the source-level split of
                    // `unpack_into_w` at `jit_merge_point`.
                    portal: majit_translate::CallPath::from_segments([
                        "baseobjspace",
                        "unpack_into_w_portal",
                    ]),
                    portal_runner: Some(majit_translate::CallPath::from_segments([
                        "eval",
                        "ll_unpack_into_w_portal_runner_shim",
                    ])),
                    greens: vec!["pycode".to_string()],
                    reds: vec![],
                    green_kinds: vec![majit_ir::Type::Ref],
                    red_kinds: vec![],
                    autoreds: true,
                    virtualizables: vec![],
                    red_types: vec![],
                    // `warmspot.py split_graph_and_record_jitdriver` copies
                    // `unpack_into_w` and cuts at `jit_merge_point`.
                    // The registered jitcode is `unpack_into_w_portal_portal`.
                    split_portal: true,
                    // `generator_unpack_into_w` calls `unpack_into_w_portal_runner`.
                    // Alias that dispatcher onto the rewritten origportal so
                    // tracing sees `return portal_runner(*args)`
                    // (`warmspot.py rewrite_jit_merge_point`). The runtime
                    // function keeps the OnceLock hook that ticks
                    // `increment_function_threshold`.
                    extends: Some(majit_translate::CallPath::from_segments([
                        "call",
                        "unpack_into_w_portal_runner",
                    ])),
                },
                majit_translate::JitDriverSpec {
                    // listobject.py `sortkey_jmp`. greens strategy_type+tp,
                    // reds='auto'. Source-split like unpackiterable_portal.
                    portal: majit_translate::CallPath::from_segments([
                        "builtins",
                        "sortkey_portal",
                    ]),
                    portal_runner: Some(majit_translate::CallPath::from_segments([
                        "eval",
                        "ll_sortkey_portal_runner_shim",
                    ])),
                    greens: vec!["strategy_type".to_string(), "tp".to_string()],
                    reds: vec![],
                    green_kinds: vec![majit_ir::Type::Ref, majit_ir::Type::Ref],
                    red_kinds: vec![],
                    autoreds: true,
                    virtualizables: vec![],
                    red_types: vec![],
                    split_portal: false,
                    extends: None,
                },
                majit_translate::JitDriverSpec {
                    // `setobject.py` `update_set_driver`.
                    // Upstream's greens are `['tp', 'strategy']`; `strategy`
                    // is an Int here, and `decode_hp_hint_args` wants ints
                    // first. reds='auto'.
                    // The portal is the source-level split of
                    // `_update_from_iterable` at `jit_merge_point`.
                    portal: majit_translate::CallPath::from_segments([
                        "objspace",
                        "std",
                        "setobject",
                        "update_set_portal",
                    ]),
                    portal_runner: Some(majit_translate::CallPath::from_segments([
                        "eval",
                        "ll_update_set_portal_runner_shim",
                    ])),
                    greens: vec!["strategy".to_string(), "tp".to_string()],
                    reds: vec![],
                    green_kinds: vec![majit_ir::Type::Int, majit_ir::Type::Ref],
                    red_kinds: vec![],
                    autoreds: true,
                    virtualizables: vec![],
                    red_types: vec![],
                    // `warmspot.py split_graph_and_record_jitdriver` copies
                    // `_update_from_iterable` and cuts at `jit_merge_point`.
                    // The registered jitcode is `update_set_portal_portal`.
                    split_portal: true,
                    // `_update_from_iterable` calls `update_set_portal_runner`.
                    // Alias that dispatcher onto the rewritten origportal so
                    // tracing sees `return portal_runner(*args)`
                    // (`warmspot.py rewrite_jit_merge_point`). The runtime
                    // function keeps the OnceLock hook that ticks
                    // `increment_function_threshold`.
                    extends: Some(majit_translate::CallPath::from_segments([
                        "call",
                        "update_set_portal_runner",
                    ])),
                },
            ],
            // pyre production registers no trait-dispatch families (#346).
            register_trait_families: Vec::new(),
        },
    };
    // warmspot.py `vinfos[VTYPEPTR] = VirtualizableInfo(self, VTYPEPTR)` —
    // pyre's runtime `VirtualizableInfo` constructor lives in the
    // `majit-metainterp` crate (`__build_virtualizable_info`) and runs
    // at `JitDriver::new` (jitdriver.rs) where the field offsets
    // resolved by `mem::offset_of!` are available.  build.rs cannot
    // import that crate (no metainterp build-dep, and the offsets are
    // a runtime fact), so the codewriter-side factory returns the
    // offset-free `CodewriterVirtualizableInfo` that
    // `codewriter_vinfo_from_config_with_cpu` builds from the
    // `vable_fields` / `vable_arrays` table above and mints
    // `array_descrs` through `cpu.arraydescrof` at construction
    // (`VirtualizableInfo(self, VTYPEPTR)`).  TODO: documented at
    // `CallControl::make_virtualizable_infos`.
    let vinfo_factory: &majit_translate::VirtualizableInfoFactory<'_> = &|_jd_idx, vtype, cpu| {
        majit_translate::call::codewriter_vinfo_from_config_with_cpu(
            vtype,
            &analyze_config.pipeline.transform,
            cpu,
        )
    };
    // Link the optional-module crate into this process so its
    // `#[pyre_methods]` wrappers join `BUILTIN_WRAPPER_DESCRIPTORS`.
    // `jit_trace_fnaddrs` reads that slice; without the crate the
    // moved builtins publish no address and
    // `compute_builtin_wrapper_indirect_graphs` records
    // `no jitcode for address`. `register` is idempotent with the
    // crate's ctor.
    #[cfg(feature = "prepass-module")]
    pyre_module::register();
    let fnaddr_bindings = pyre_interpreter::jit_trace_fnaddrs();
    // This build script is the host, so it reads the linkme slice. The
    // wasm guest fills the same set from constructors. A missing row
    // here means the build-dep was dropped and every moved builtin
    // residualises at `no jitcode for address`.
    // `dont_look_inside` residuals the portal walk still executes.
    // Unbound, each one is a symbolic path hash and
    // `refuse_reachable_symbolic_residuals` aborts the trace.
    #[cfg(feature = "prepass-module")]
    if !fnaddr_bindings
        .iter()
        .any(|(path, _)| path.contains("pyre_module::module::") && path.contains("__majit_wrap_"))
    {
        panic!(
            "prepass fnaddr table has no pyre-module #[pyre_methods] wrappers; \
             pyre-module must be linked into this build script"
        );
    }
    // Prebuilt object-space singleton addresses (static `PyType` pointers
    // and dict-strategy refs).  `majit-translate` is the translation
    // layer and must not import `pyre-object`; the driver supplies these
    // across the translation boundary.  Resolved here in the same
    // build-script process the translator runs in, so the captured
    // addresses match a direct `&pyre_object::X` read at the codewriter
    // call site.
    let static_pytype_addrs = pyre_interpreter::jit_static_pytype_addrs();
    // This script is compiled for the host even when the crate it feeds is
    // built for another target, so a name bound here is only useful if the
    // runtime pool carries it too — `runtime_fnaddr_patch::
    // patch_static_addr_constants` rewrites only names it finds in both, and
    // an unmatched name keeps this process's address.  The `#[pyre_class]`
    // registry populates on every target for that reason; where the two pools
    // can still disagree is the module set, which this process cannot read for
    // another target, and `disarm_unpaired_build_addrs` writes zero over an
    // address of that kind so the call sites reading it decline.
    let registry_rows = pyre_interpreter::pyre_class_pytype_addrs();
    let registry_keys: std::collections::HashSet<&str> =
        registry_rows.iter().map(|&(key, _)| key).collect();
    // Counts the rows that survived, not the registry's size: the table
    // drops every registry row whose static a hand-written row already
    // names.
    let kept_from_registry = static_pytype_addrs
        .iter()
        .filter(|(key, _)| registry_keys.contains(key))
        .count();
    eprintln!(
        "[PREPASS statics] pytype rows = {} ({kept_from_registry} of {} \
         #[pyre_class] registry rows kept)",
        static_pytype_addrs.len(),
        registry_rows.len(),
    );
    // The same singletons keyed by their owning type's path, for the
    // `PyreClassPyTypeOf::PYTYPE` reads whose Charon path names every
    // trait impl in their module at once. See
    // `HostStaticAddrs::pytypes_by_struct`.
    let static_pytype_by_struct = pyre_interpreter::pyre_class_pytype_by_struct_addrs();
    let static_ref_addrs = pyre_interpreter::jit_static_ref_addrs();
    let static_memo_addrs = pyre_interpreter::jit_static_memo_addrs();
    let ref_kinds: Vec<(&str, majit_translate::StaticRefKind)> =
        pyre_interpreter::jit_static_identity_ref_keys()
            .iter()
            .map(|key| (*key, majit_translate::StaticRefKind::Identity))
            .collect();
    let memo_arg_lists: Vec<Vec<majit_translate::MemoArg<'static>>> = static_memo_addrs
        .iter()
        .map(|(_, _, args, _, _)| {
            args.iter()
                .map(|arg| match arg {
                    pyre_interpreter::MemoArg::Str(s) => majit_translate::MemoArg::Str(*s),
                    pyre_interpreter::MemoArg::Int(n) => majit_translate::MemoArg::Int(*n),
                    pyre_interpreter::MemoArg::Bool(b) => majit_translate::MemoArg::Bool(*b),
                })
                .collect()
        })
        .collect();
    let memo_rows: Vec<majit_translate::MemoRow<'_>> = static_memo_addrs
        .iter()
        .zip(memo_arg_lists.iter())
        .map(|((callee, key, _, result, name), args)| {
            (*callee, *key, args.as_slice(), *result, name.as_str())
        })
        .collect();
    let static_int_values = pyre_interpreter::jit_static_int_values();
    let memo_host_call = specialize_memo_host_call();
    // This driver evaluator implements exactly Cache.getorbuild. The
    // frontend records its method-owner key and its FunDecl impl key as
    // aliases of that funcobj; the translator receives both identities.
    let memo_host_call_keys = vec![
        majit_translate::CallPath::from_segments(["cache", "Cache", "getorbuild"]),
        majit_translate::CallPath::from_segments(["cache", "<Impl>", "getorbuild"]),
    ];
    let space = pyre_interpreter::object_space();
    let cache_addr = space.fromcache_cache_addr();
    let mut ptr_fields: Vec<(i64, &'static str, i64)> = vec![
        (space as *const _ as i64, "fromcache", cache_addr),
        // `InternalSpaceCache.getorbuild` reads `self.base`
        // (`FrozenDesc` `getattr`). The intern identity of that
        // wrapper is the inner `Cache` address the memo host_call
        // matches (`cache.py` `Cache`).
        (cache_addr, "base", cache_addr),
    ];
    for (name, addr) in space.immortal_ptr_fields() {
        let name = name.rsplit("::").next().expect("prebuilt field symbol");
        ptr_fields.push((space as *const _ as i64, name, addr));
    }
    for cls in pyre_interpreter::SpaceCacheClass::ALL {
        let inst = space.fromcache(cls);
        for (name, addr) in inst.immortal_ptr_fields() {
            let name = name.rsplit("::").next().expect("prebuilt field symbol");
            ptr_fields.push((inst.live_addr(), name, addr));
        }
    }
    let static_addrs = majit_translate::HostStaticAddrs {
        pytypes: &static_pytype_addrs,
        pytypes_by_struct: &static_pytype_by_struct,
        refs: &static_ref_addrs,
        ref_kinds: &ref_kinds,
        memo: &memo_rows,
        int_values: &static_int_values,
        error_carrier: PYRE_ERROR_CARRIER,
        // This interpreter mutates a scalar field through an ordinary
        // assignment the lowering already reaches, so it declares no store
        // boundary.
        scalar_field_stores: &[],
        memo_host_call: Some(&memo_host_call),
        memo_host_call_keys: &memo_host_call_keys,
        ptr_fields: &ptr_fields,
    };
    // Per-source crate-stripped module paths — the analyzer-side
    // metadata (`front::mir`) records
    // `struct_origins[bare_name] = module_path`.  Aligns with
    // the runtime's `build_object_descr_group_with_def_path` qualified
    // def-path slot in `gc_cache._cache_size` so a future
    // `path_hash(canonical_struct_name)` analyzer hash lands on the
    // same Arc the runtime publishes (PyPy `cache[STRUCT]` lltype-
    // object identity, descr.py `get_size_descr`).
    let module_paths: Vec<String> = source_paths
        .iter()
        .map(|p| majit_translate::module_path::module_path_from_source_file(p))
        .collect();
    let module_path_refs: Vec<&str> = module_paths.iter().map(|s| s.as_str()).collect();

    emit_rerun_directives(&repo_root, &source_paths);

    let cache_key = codegen_cache_key(manifest_dir, &repo_root, &source_paths);
    let cache_dir = codegen_cache_dir(&repo_root, &cache_key);
    let determinism_check = DeterminismCheck::from_env();
    let emit_jit_metadata = std::env::var_os(EMIT_JIT_METADATA_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty());
    let fnaddr_bootstrap =
        std::env::var_os("MAJIT_FNADDR_BOOTSTRAP").is_some_and(|value| !value.is_empty());
    // Bootstrap publication needs `pipeline.symbolic_fnaddr_targets` from this
    // run. A cache restore would replay OUT_DIR adapters without that vector.
    // Extraction sets `MAJIT_FNADDR_BOOTSTRAP` only when the keyed directory
    // is missing, so this is one prepass per combined key.
    if !fnaddr_bootstrap
        && cache_bypass_reason(majit_ir::descr::field_mint_trace_enabled(), &cache_dir).is_none()
        && restore_codegen_cache(&cache_dir, &out_dir)
    {
        eprintln!(
            "[pyre-jit-trace build.rs] restored generated JIT trace artifacts from cache {}",
            cache_key
        );
        touch_codegen_cache_entry(&cache_dir);
        prune_codegen_cache(&repo_root, &cache_dir);
        return;
    }
    if fnaddr_bootstrap {
        eprintln!(
            "[pyre-jit-trace build.rs] MAJIT_FNADDR_BOOTSTRAP: running the prepass so \
             publication sees pipeline.symbolic_fnaddr_targets"
        );
    }

    // One whole generation, writing every [`CODEGEN_OUTPUTS`] entry into the
    // directory it is handed. That directory is `OUT_DIR` for the build's own
    // outputs and the probe subdirectory for the second generation
    // `DeterminismCheck::InProcess` compares against; the parameter shadows
    // the outer `out_dir` so both calls read as "write into out_dir".
    let llbc_paths = analysis_llbc_paths(&repo_root);
    let llbc_path_refs: Vec<&str> = llbc_paths.iter().map(String::as_str).collect();
    let generate_into = |out_dir: &str| {
        majit_ir::descr::reset_field_mint_census();
        // `targetpypystandalone.py jitpolicy`: `return PyPyJitPolicy(pypy_hooks)`.
        let mut jitpolicy = pypyjit_policy::PyPyJitPolicy::new();
        let mut pipeline = majit_translate::analyze_multiple_pipeline_from_llbc_with_modules(
            &llbc_path_refs,
            &module_path_refs,
            &analyze_config,
            None,
            vinfo_factory,
            &fnaddr_bindings,
            static_addrs,
            Some(&mut jitpolicy),
        );
        eprintln!(
            "[pyre-jit-trace build.rs] analyze done: {} jitcodes",
            pipeline.jitcodes.len()
        );

        // Generate tracing code from the canonical graph-first analysis result.
        let code = majit_translate::generate_trace_code_from_pipeline(&pipeline);
        let code_len = code.len();
        eprintln!("[pyre-jit-trace build.rs] generate_trace_code done");

        std::fs::write(format!("{out_dir}/jit_trace_gen.rs"), &code).unwrap();
        drop(code);
        // Intern keys only. An empty harvest (no interpreter marker today)
        // is an empty table, so every build compiles. Not host-addressed:
        // the `PyType` statics are compiled into the runtime binary.
        let minted_rs = majit_translate::front::llbc_hints::render_minted_exception_classes_rs(
            &pipeline.minted_exception_classes,
        );
        std::fs::write(format!("{out_dir}/minted_exception_classes.rs"), minted_rs).unwrap();
        let function_count = pipeline.functions.len();
        if !emit_jit_metadata {
            drop(std::mem::take(&mut pipeline.functions));
        }

        // RPython runs effectinfo.compute_bitstrings during translation and
        // puts both outputs directly into the translated image: compact
        // bitstrings on each EffectInfo and `ei_index` on each descriptor.
        // Pyre's analyzer is a build-script process, so freeze that same
        // object graph into the serialized image before crossing the process
        // boundary. Move owned storage out when `emit_jit_metadata` is off so
        // peak prepass RSS stays bounded without cloning the whole pipeline.
        eprintln!("[pyre-jit-trace build.rs] freeze clone start");
        let mut frozen_paths = vec![None; pipeline.jitcodes.len()];
        let (mut frozen_descrs, mut frozen_jitcodes, mut frozen_mints) = if emit_jit_metadata {
            for (path, jitcode) in &pipeline.jitcodes_by_path {
                frozen_paths[jitcode.index()] = Some(path.clone());
            }
            (
                pipeline.descrs.clone(),
                pipeline
                    .jitcodes
                    .iter()
                    .map(|jitcode| std::sync::Arc::new((**jitcode).clone()))
                    .collect::<Vec<_>>(),
                pipeline.ei_descr_mints.clone(),
            )
        } else {
            for (path, jitcode) in std::mem::take(&mut pipeline.jitcodes_by_path) {
                frozen_paths[jitcode.index()] = Some(path);
            }
            (
                std::mem::take(&mut pipeline.descrs),
                std::mem::take(&mut pipeline.jitcodes)
                    .into_iter()
                    .map(|jitcode| match std::sync::Arc::try_unwrap(jitcode) {
                        Ok(owned) => std::sync::Arc::new(owned),
                        Err(shared) => std::sync::Arc::new((*shared).clone()),
                    })
                    .collect::<Vec<_>>(),
                std::mem::take(&mut pipeline.ei_descr_mints),
            )
        };
        let frozen_jitcode_count = frozen_jitcodes.len();
        eprintln!(
            "[pyre-jit-trace build.rs] freeze clone done: {} descrs {} jitcodes",
            frozen_descrs.len(),
            frozen_jitcodes.len()
        );
        let mut call_descrs: Vec<&mut majit_translate::jitcode::BhCallDescr> = Vec::new();
        for descr in &mut frozen_descrs {
            match descr {
                majit_translate::jitcode::BhDescr::Call { calldescr }
                | majit_translate::jitcode::BhDescr::JitCode { calldescr, .. } => {
                    call_descrs.push(calldescr)
                }
                _ => {}
            }
        }
        for jitcode in &mut frozen_jitcodes {
            // `jitcode.py` `self.calldescr` is a header field, not a
            // `setup()` body field. Freeze mutates extra_info in place.
            call_descrs.push(
                std::sync::Arc::get_mut(jitcode)
                    .expect("fresh frozen JitCode clone is unexpectedly shared")
                    .calldescr
                    .get_mut()
                    .expect("JitCode.calldescr is set before freeze"),
            );
        }
        // `effectinfo.compute_bitstrings(self.cpu.setup_descrs())` sees every
        // CallDescr in GcCache, not only the subset an opcode or JitCode body
        // happens to serialize. Include that full call group so descriptors
        // minted by a non-opcode call still receive their upstream partition.
        // The serialized BhCallDescr copies below are appended only so their
        // translated object ids and bitstrings are written in place; ordinary
        // duplicates collapse through EffectInfo._cache identity.
        let mut cached_effect_infos: Vec<majit_ir::EffectInfo> = majit_ir::descr::gc_cache()
            .lock()
            .snapshot_calls()
            .into_iter()
            .filter_map(|descr| {
                descr.as_call_descr().map(|call| {
                    let mut effect_info = call.get_extra_info().clone();
                    // The frozen partition reads `descr_set_keys` plus scalar
                    // EI metadata. Drop its live-object frozenset projection
                    // immediately instead of retaining a second cumulative
                    // Arc graph until codegen ends. Serialized BhCallDescrs
                    // below keep their own complete values.
                    effect_info._readonly_descrs_fields = None;
                    effect_info._write_descrs_fields = None;
                    effect_info._readonly_descrs_arrays = None;
                    effect_info._write_descrs_arrays = None;
                    effect_info._readonly_descrs_interiorfields = None;
                    effect_info._write_descrs_interiorfields = None;
                    effect_info.single_write_descr_array = None;
                    effect_info.extradescrs = None;
                    effect_info
                })
            })
            .collect();
        let cached_effect_info_count = cached_effect_infos.len();
        let frozen_layout = {
            let mut effect_infos: Vec<&mut majit_ir::EffectInfo> =
                cached_effect_infos.iter_mut().collect();
            effect_infos.extend(
                call_descrs
                    .iter_mut()
                    .map(|calldescr| &mut calldescr.extra_info),
            );
            majit_ir::effectinfo::compute_frozen_bitstrings(&mut effect_infos)
        };
        drop(cached_effect_infos);
        eprintln!("[pyre-jit-trace build.rs] compute_frozen_bitstrings done");
        let serialized_effect_info_ids: Vec<u32> = frozen_layout
            .effect_info_ids
            .iter()
            .copied()
            .skip(cached_effect_info_count)
            .collect();
        assert_eq!(call_descrs.len(), serialized_effect_info_ids.len());
        let mut frozen_effect_infos = std::collections::BTreeMap::new();
        for (calldescr, effect_info_id) in call_descrs.into_iter().zip(serialized_effect_info_ids) {
            calldescr.translated_effect_info_id = Some(effect_info_id);
            frozen_effect_infos
                .entry(effect_info_id)
                .or_insert_with(|| calldescr.extra_info.clone());
            // The translated image stores one EffectInfo object and lets every
            // CallDescr point at it. Keep BhCallDescr's host-side field for
            // codewriter use, but serialize only this inert placeholder once
            // the dense identity above has been assigned.
            calldescr.extra_info = majit_ir::EffectInfo::MOST_GENERAL.clone();
        }
        for entry in &mut frozen_mints {
            let category = match &entry.member {
                majit_ir::effectinfo::DescrSetMember::Field { .. } => 0,
                majit_ir::effectinfo::DescrSetMember::Array { .. } => 1,
                majit_ir::effectinfo::DescrSetMember::InteriorField { .. } => 2,
            };
            // A descriptor can be minted while write-analysis is still
            // assembling a concrete EI and then survive in GcCache after a
            // later unrepresentable member degrades that EI to
            // EF_RANDOM_EFFECTS. `setup_descrs()` still enumerates it, while
            // effectinfo.py leaves its `ei_index = sys.maxint` because no
            // final raw frozenset names it. Preserve that sentinel instead of
            // pretending the mint log is exactly the final raw-set union.
            entry.ei_index = frozen_layout.descr_indices[category]
                .get(&entry.member)
                .copied()
                .unwrap_or(u32::MAX);
        }
        // `effectinfo.py compute_bitstrings` is the one writer of
        // `descr.ei_index`. A serialized `BhDescr::Array` still holds the
        // index the codewriter's live descr had before this freeze, and the
        // runtime descr rebuilt from it is stamped with that index, so give
        // it the frozen partition's slot (or the sentinel) the frozen
        // bitstrings test.
        fn restamp_array_ei_index(
            descr: &mut majit_translate::jitcode::BhDescr,
            arrays: &std::collections::BTreeMap<majit_ir::effectinfo::DescrSetMember, u32>,
        ) {
            match descr {
                majit_translate::jitcode::BhDescr::Array {
                    type_id, ei_index, ..
                } => {
                    *ei_index = arrays
                        .get(&majit_ir::effectinfo::DescrSetMember::Array { array_id: *type_id })
                        .copied()
                        .filter(|_| *type_id != 0)
                        .unwrap_or(u32::MAX);
                }
                majit_translate::jitcode::BhDescr::InteriorField { array, .. } => {
                    restamp_array_ei_index(array, arrays);
                }
                _ => {}
            }
        }
        for descr in &mut frozen_descrs {
            restamp_array_ei_index(descr, &frozen_layout.descr_indices[1]);
        }

        if emit_jit_metadata {
            // Opt-in JSON metadata for debugging (~57 MB pretty-printed; unused
            // by production `include!` / `include_bytes!` sites).
            let mut frozen_pipeline = pipeline.clone();
            frozen_pipeline.descrs = frozen_descrs.clone();
            frozen_pipeline.jitcodes = frozen_jitcodes.clone();
            frozen_pipeline.ei_descr_mints = frozen_mints.clone();
            let json = serde_json::to_string_pretty(&frozen_pipeline).unwrap();
            std::fs::write(format!("{out_dir}/jit_metadata.json"), &json).unwrap();
        }

        // `pipeline.ei_descr_mints` is the whole analyzer GcCache mint log.
        // Runtime has already replayed every member reachable through
        // `Assembler.descrs` before it consumes this table, just as PyPy's
        // one process has already populated those cache slots. Carry only an
        // `(object key, ei_index)` stamp for such members. An unset index
        // means `compute_bitstrings` found the descriptor in none of the six
        // final raw sets (`effectinfo.py::compute_bitstrings`); if no opcode
        // names it either, it is analyzer-only dead state and has no runtime
        // consumer.
        // The remaining full specs are therefore precisely the cache misses
        // that a frozen EffectInfo will look up and runtime must mint.
        let opcode_members = opcode_published_descr_members(&frozen_descrs);
        let mut frozen_stamps = Vec::new();
        frozen_mints.retain(|entry| {
            if opcode_members.contains(&entry.member) {
                if entry.ei_index != u32::MAX {
                    frozen_stamps.push((entry.member.clone(), entry.ei_index));
                }
                return false;
            }
            if entry.ei_index != u32::MAX {
                return true;
            }
            false
        });

        // `effectinfo.compute_bitstrings` already assigned every raw-set
        // member an `ei_index`; `GcCache.setup_descrs` already numbered the
        // opcode-published subset. Collapse those two tables into one dense
        // slot space (stamps, then mints) and rewrite each EffectInfo's
        // structural spellings as indices into it, so the runtime pass is
        // an index lookup rather than a `descr_from_set_member` walk of
        // every membership. Drop the duplicated `DescrSetMember` strings
        // from the serialized EffectInfo; they are not part of the
        // translated object (`effectinfo.py`).
        let mut member_index = std::collections::BTreeMap::new();
        for (i, (member, _)) in frozen_stamps.iter().enumerate() {
            member_index.insert(member.clone(), i as u32);
        }
        let stamp_count = frozen_stamps.len();
        for (i, entry) in frozen_mints.iter().enumerate() {
            member_index.insert(
                entry.member.clone(),
                u32::try_from(stamp_count + i).expect("too many frozen descriptor slots"),
            );
        }
        // Opcode layouts can publish a field `GcCache.setup_descrs` already
        // numbered without a mint-log row. Those members still live in some
        // EffectInfo raw set; give them slots after the mint table and resolve
        // them with `descr_from_set_member` once gccache is populated.
        let mut leftover_set = std::collections::BTreeSet::new();
        for effect_info in frozen_effect_infos.values() {
            let Some(keys) = effect_info.descr_set_keys.as_ref() else {
                continue;
            };
            for member in keys.iter_members() {
                if !member_index.contains_key(member) {
                    leftover_set.insert(member.clone());
                }
            }
        }
        let frozen_lookups: Vec<_> = leftover_set.into_iter().collect();
        let mint_count = frozen_mints.len();
        for (i, member) in frozen_lookups.iter().enumerate() {
            member_index.insert(
                member.clone(),
                u32::try_from(stamp_count + mint_count + i)
                    .expect("too many frozen descriptor slots"),
            );
        }
        let mut frozen_slots: std::collections::BTreeMap<
            u32,
            Option<majit_ir::effectinfo::DescrSetSlots>,
        > = std::collections::BTreeMap::new();
        for (translated_id, effect_info) in &mut frozen_effect_infos {
            let slots = effect_info
                .descr_set_keys
                .as_ref()
                .map(|keys| keys.to_slots(&member_index));
            if effect_info.descr_set_keys.is_some() {
                effect_info.descr_set_keys = Some(majit_ir::effectinfo::DescrSetKeysImage::Empty);
            }
            frozen_slots.insert(*translated_id, slots);
        }

        // Persist `pipeline.jitcodes` (RPython `all_jitcodes` returned by
        // codewriter.py `make_jitcodes`) as individually encoded entries plus a name/offset
        // index. Runtime materializes entries lazily into the shared
        // MetaInterpStaticData jitcodes store — same single-store model as
        // RPython warmspot.py `WarmRunnerDesc.__init__` `self.metainterp_sd.jitcodes =
        // codewriter.make_jitcodes()`.
        let alias_groups = if pipeline.jitcode_alias_paths.len() == frozen_jitcodes.len() {
            std::mem::take(&mut pipeline.jitcode_alias_paths)
        } else {
            Vec::new()
        };
        let reachable = majit_translate::artifacts::reachable_symbolic_residual_table(
            &frozen_jitcodes,
            &frozen_descrs,
        );
        let (index, jitcodes_bin) = majit_translate::artifacts::JitCodeIndex::encode(
            &frozen_jitcodes,
            frozen_paths,
            alias_groups,
            reachable,
            std::mem::take(&mut pipeline.inherited_trait_defaults),
        )
        .expect("encode JitCode archive");
        let jitcodes_bin_len = jitcodes_bin.len();
        let jitcodes_index_bin = bincode::serialize(&index).unwrap();
        let jitcodes_index_bin_len = jitcodes_index_bin.len();
        std::fs::write(format!("{out_dir}/jitcodes.bin"), &jitcodes_bin).unwrap();
        std::fs::write(format!("{out_dir}/jitcodes_index.bin"), &jitcodes_index_bin).unwrap();
        emit_pathed_jitcode_index_rs(out_dir, &index);
        drop(jitcodes_bin);
        drop(jitcodes_index_bin);
        drop(index);
        // Keep the shell fnaddr beside each dense index.  A translated PyPy
        // binary already owns these JitCode shells as AOT objects; pyre must
        // not deserialize every body merely to build
        // `bytecode_for_address`'s runtime fnaddr dictionary.
        let indirectcalltargets: Vec<(usize, i64)> = pipeline
            .indirectcalltarget_indices
            .iter()
            .map(|&index| (index, frozen_jitcodes[index].fnaddr))
            .collect();
        drop(frozen_jitcodes);
        let indirectcalltargets_bin = bincode::serialize(&indirectcalltargets).unwrap();
        std::fs::write(
            format!("{out_dir}/indirectcalltargets.bin"),
            &indirectcalltargets_bin,
        )
        .unwrap();

        // Persist the explicit portal → main-JitCode mapping. Runtime consumes
        // this directly instead of rediscovering the portal through name or flag
        // scans.
        let jit_drivers_bin = bincode::serialize(&pipeline.jit_drivers).unwrap();
        std::fs::write(format!("{out_dir}/jit_drivers.bin"), &jit_drivers_bin).unwrap();

        // Persist the runtime opname → u8 table so
        // `JitCode.code` (assembler-local mapping) decodes back to the
        // canonical `(opname, argcodes)` shape at runtime (shadow dispatch,
        // IR diffing).  RPython equivalent: the table handed to
        // `BlackholeInterpBuilder::setup_insns` at metainterp startup
        // (pyjitpl.py `MetaInterpStaticData.setup_insns`).
        //
        // RPython parity (assembler.py `Assembler.write_insn` `self.insns.setdefault(key,
        // len(self.insns))`): the table is the assembler's emission-driven
        // dict, populated by `write_insn` calls during graph flattening.
        // Pyre's analog is `pipeline.insns`, snapshotted from
        // `codewriter.assembler.insns()` after `make_jitcodes` finishes
        // (`make_jitcodes` in `majit-translate/src/lib.rs`).  Each distinct key gets a
        // fresh byte; the forward map is injective.  blackhole.py
        // `bhimpl_goto_if_not_int_is_true = bhimpl_goto_if_not`
        // aliases the bhimpl handler under two Python attribute names
        // (`bhimpl_goto_if_not_int_is_true = bhimpl_goto_if_not`) but
        // does NOT register a second opname in `Assembler.insns`; the
        // alias is at the dispatch-function-name level only.  Pyre
        // therefore registers exactly one opname per byte; the runtime
        // inverse (`byte → opname`) is 1:1 and panics on duplicate-byte
        // collisions (`jitcode_runtime.rs:INSNS_BYTE_TO_OPNAME`).
        //
        // Serialize through a `BTreeMap` view so the byte output is stable
        // across processes (Rust's `HashMap` SipHash makes raw iteration
        // non-deterministic; RPython's Python dict is insertion-ordered).
        let insns_sorted: std::collections::BTreeMap<&String, &u8> =
            pipeline.insns.iter().collect();
        let insns_bin = bincode::serialize(&insns_sorted).unwrap();
        std::fs::write(format!("{out_dir}/insns.bin"), &insns_bin).unwrap();

        // RPython `blackhole.py self.setup_descrs(asm.descrs)` + `:102-103
        // def setup_descrs(self, descrs): self.descrs = descrs`. Persists the
        // build-time assembler's shared descr pool so that 'd'/'j' argcodes
        // in `JitCode.code` resolve at runtime via
        // `BlackholeInterpBuilder::setup_descrs(...)` — the single-store
        // model (same list consumed by every `BlackholeInterpreter` produced
        // by `acquire_interp`).
        // Encode entries independently so runtime can retain the one-pointer
        // table shape upstream gets from translation-time constants without
        // reconstituting every descriptor in this process.
        let mut descrs_bin = Vec::new();
        let mut descr_offsets = Vec::with_capacity(frozen_descrs.len() + 1);
        let mut descr_kinds = Vec::with_capacity(frozen_descrs.len());
        let mut descr_parent_layouts = Vec::with_capacity(frozen_descrs.len());
        let mut descr_size_type_ids = Vec::with_capacity(frozen_descrs.len());
        let mut canonical_layouts: Vec<std::sync::Arc<majit_translate::jitcode::BhSizeSpec>> =
            Vec::new();
        let mut conflicting_layouts: Vec<(u64, String)> = Vec::new();
        descr_offsets.push(0_u32);
        for descr in &frozen_descrs {
            // `GcCache.setup_descrs` publishes its structural descriptors
            // before call descriptors. `SwitchDictDescr` and the pyre opcode
            // adapters do not belong to any of GcCache's six dictionaries;
            // they remain solely in `Assembler.descrs` and are decoded lazily
            // by the opcode reader. Persist that three-way classification so
            // runtime setup does not materialize and immediately drop them.
            descr_kinds.push(match descr {
                majit_translate::jitcode::BhDescr::Call { .. }
                | majit_translate::jitcode::BhDescr::JitCode { .. } => 1_u8,
                majit_translate::jitcode::BhDescr::Field { .. }
                | majit_translate::jitcode::BhDescr::Array { .. }
                | majit_translate::jitcode::BhDescr::InteriorField { .. }
                | majit_translate::jitcode::BhDescr::Size { .. } => 0_u8,
                majit_translate::jitcode::BhDescr::Switch { .. }
                | majit_translate::jitcode::BhDescr::VableField { .. }
                | majit_translate::jitcode::BhDescr::VableArray { .. } => 2_u8,
            });
            // `GcCache.get_field_descr` attaches every FieldDescr to the
            // one SizeDescr in `GcCache._cache_size[STRUCT]`; the parent and
            // its `all_fielddescrs` are not copied into each field.  Preserve
            // that object graph across pyre's process boundary: serialize
            // each parent layout once, and put only its dense reference next
            // to the opcode-descr slot.  A linear ordered table is deliberate
            // here — it is the translated constant list, not a second
            // semantic cache beside GcCache.
            let mut wire_descr = descr.clone();
            let parent_layout = match descr {
                majit_translate::jitcode::BhDescr::Field {
                    parent: Some(parent),
                    ..
                } => {
                    let index = canonical_layouts
                        .iter()
                        .position(|known| {
                            if parent.type_id != 0 {
                                known.type_id == parent.type_id
                            } else {
                                known.same_descr_layout(parent)
                            }
                        })
                        .unwrap_or_else(|| {
                            canonical_layouts.push(parent.clone());
                            canonical_layouts.len() - 1
                        });
                    if !canonical_layouts[index].same_descr_layout(parent)
                        && !conflicting_layouts
                            .iter()
                            .any(|(type_id, _)| *type_id == parent.type_id)
                    {
                        conflicting_layouts.push((
                            parent.type_id,
                            format!(
                                "type_id={:#x}\n  first={:?}\n  later={:?}",
                                parent.type_id, canonical_layouts[index], parent,
                            ),
                        ));
                    }
                    Some(u32::try_from(index).expect("too many canonical descriptor layouts"))
                }
                _ => None,
            };
            if let majit_translate::jitcode::BhDescr::Field { parent, .. } = &mut wire_descr {
                *parent = None;
            }
            descr_parent_layouts.push(parent_layout.unwrap_or(u32::MAX));
            let size_type_id = match descr {
                majit_translate::jitcode::BhDescr::Size { type_id, .. } => *type_id,
                _ => 0,
            };
            descr_size_type_ids.push(size_type_id);
            // `descr.py` `get_size_descr` reads the STRUCT row `finish_setup_descrs`
            // already numbered. A parentless size with a cache key is that row:
            // pack it the same way as `descr_layouts.bin`, not as a bincode enum.
            if let majit_translate::jitcode::BhDescr::Size {
                size,
                type_id,
                vtable,
                owner,
                all_fielddescrs,
                is_gc_managed,
            } = &wire_descr
                && *type_id != 0
            {
                majit_translate::jitcode::BhSizeSpec {
                    size: *size,
                    type_id: *type_id,
                    vtable: *vtable,
                    owner: owner.clone(),
                    is_gc_managed: *is_gc_managed,
                    headerless: owner == majit_translate::jitcode::HEADERLESS_SIZE_OWNER_MARKER,
                    is_immutable: false,
                    all_fielddescrs: all_fielddescrs.clone(),
                }
                .pack_into(&mut descrs_bin);
            } else {
                descrs_bin.extend(bincode::serialize(&wire_descr).unwrap());
            }
            descr_offsets.push(
                u32::try_from(descrs_bin.len())
                    .expect("serialized descrs.bin exceeds the u32 offset range"),
            );
        }
        assert_eq!(descr_offsets.len(), frozen_descrs.len() + 1);
        assert_eq!(descr_kinds.len(), frozen_descrs.len());
        assert_eq!(descr_parent_layouts.len(), frozen_descrs.len());
        assert!(
            conflicting_layouts.is_empty(),
            "one STRUCT identity produced conflicting SizeDescr layouts:\n{}",
            conflicting_layouts
                .iter()
                .map(|(_, message)| message.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
        );
        assert_eq!(descr_offsets.first().copied(), Some(0));
        assert_eq!(descr_offsets.last().copied(), Some(descrs_bin.len() as u32));
        assert!(descr_offsets.windows(2).all(|pair| pair[0] <= pair[1]));
        let descrs_index_bin = bincode::serialize(&(
            descr_offsets,
            descr_kinds,
            descr_parent_layouts,
            descr_size_type_ids,
        ))
        .unwrap();
        std::fs::write(format!("{out_dir}/descrs.bin"), &descrs_bin).unwrap();
        std::fs::write(format!("{out_dir}/descrs_index.bin"), &descrs_index_bin).unwrap();
        // `CallControl.callinfocollection` rows, indexed into the descr
        // table just written. `func` is the build-time address (or a
        // symbolic path hash), so the file is host-addressed.
        std::fs::write(
            format!("{out_dir}/callinfos.bin"),
            bincode::serialize(&pipeline.callinfo_rows).unwrap(),
        )
        .unwrap();
        drop(descrs_bin);
        drop(descrs_index_bin);
        drop(frozen_descrs);

        let mut descr_layouts_bin = Vec::new();
        let mut descr_layout_offsets = Vec::with_capacity(canonical_layouts.len() + 1);
        descr_layout_offsets.push(0_u32);
        for layout in &canonical_layouts {
            // `pyjitpl.py` `finish_setup_descrs` numbers the layout translation
            // already built. Pack that row; startup must not bincode it again.
            layout.pack_into(&mut descr_layouts_bin);
            descr_layout_offsets.push(
                u32::try_from(descr_layouts_bin.len())
                    .expect("serialized descr_layouts.bin exceeds the u32 offset range"),
            );
        }
        let descr_layouts_index_bin = bincode::serialize(&descr_layout_offsets).unwrap();
        std::fs::write(format!("{out_dir}/descr_layouts.bin"), &descr_layouts_bin).unwrap();
        std::fs::write(
            format!("{out_dir}/descr_layouts_index.bin"),
            &descr_layouts_index_bin,
        )
        .unwrap();

        // RPython's translated constants preserve EffectInfo object identity:
        // thousands of CallDescrs point at a small canonical object table.
        // Keep the same ownership instead of repeating each EffectInfo inside
        // every BhCallDescr wire record. Entries stay independently decodable
        // so runtime setup drops their structural key strings immediately.
        let mut effect_infos_bin = Vec::new();
        let mut effect_info_offsets = Vec::with_capacity(frozen_effect_infos.len() + 1);
        effect_info_offsets.push(0_u32);
        for (translated_id, effect_info) in &frozen_effect_infos {
            let slots = frozen_slots
                .get(translated_id)
                .expect("every frozen EffectInfo has a slot image");
            effect_infos_bin
                .extend(bincode::serialize(&(*translated_id, effect_info, slots)).unwrap());
            effect_info_offsets.push(
                u32::try_from(effect_infos_bin.len())
                    .expect("serialized effect_infos.bin exceeds the u32 offset range"),
            );
        }
        let effect_infos_index_bin = bincode::serialize(&effect_info_offsets).unwrap();
        std::fs::write(format!("{out_dir}/effect_infos.bin"), &effect_infos_bin).unwrap();
        std::fs::write(
            format!("{out_dir}/effect_infos_index.bin"),
            &effect_infos_index_bin,
        )
        .unwrap();
        drop(effect_infos_bin);
        drop(effect_infos_index_bin);
        drop(frozen_effect_infos);
        drop(frozen_slots);

        // `MAJIT_MINT_INDEX_CENSUS=1`: how many `fielddescrof` mints resolved a
        // slot for `index_in_parent`, and how many carried out the `0` they were
        // initialised with. The split the emitted descr cannot record — an
        // unwritten initialiser and a real slot-0 claim are the same bytes once
        // this function returns.
        //
        // Read in the minting build process: runtime statistics run in another
        // process and would see fresh zeroed atomics. A cached build emits no
        // warning, so force the build script to rerun when collecting this
        // census.
        if std::env::var_os("MAJIT_MINT_INDEX_CENSUS").is_some() {
            let [claimed, placeholder] = majit_ir::descr::GcCache::mint_index_census();
            println!(
                "cargo::warning=mint_index_census: claimed={claimed} placeholder={placeholder} \
                 (fielddescrof mints; placeholder=0 means no descr in this build carries an \
                 unresolved index_in_parent)"
            );
        }

        // The table above is RPython's `opcode_descrs` (pyjitpl.py
        // `MetaInterpStaticData.finish_setup` `self.setup_descrs(asm.descrs)`), not its `all_descrs` (`pyjitpl.py
        // self.cpu.setup_descrs()` = the full gccache walk at `descr.py`).
        // Upstream never has to distinguish them here because one gccache serves
        // one process, so `compute_bitstrings` unions descrs that are already
        // present. Pyre mints in this process and resolves in another, so the
        // raw-set members no opcode names would have no slot on the far side;
        // persist their mint arguments and let the runtime cache take the same
        // descr.py `get_field_descr` miss branch this one did.
        // Mint specs are one-shot setup inputs.  Keep the same indexed-entry
        // shape as `descrs.bin` so the runtime can deserialize and publish one
        // spec at a time instead of retaining all member/spec strings at the
        // peak of first-JIT setup.
        let mut ei_descr_mints_bin = Vec::new();
        let mut ei_descr_mint_offsets = Vec::with_capacity(frozen_mints.len() + 1);
        ei_descr_mint_offsets.push(0_u32);
        for entry in &frozen_mints {
            ei_descr_mints_bin.extend(bincode::serialize(entry).unwrap());
            ei_descr_mint_offsets.push(
                u32::try_from(ei_descr_mints_bin.len())
                    .expect("serialized ei_descr_mints.bin exceeds the u32 offset range"),
            );
        }
        let ei_descr_mints_index_bin = bincode::serialize(&ei_descr_mint_offsets).unwrap();
        std::fs::write(format!("{out_dir}/ei_descr_mints.bin"), &ei_descr_mints_bin).unwrap();
        std::fs::write(
            format!("{out_dir}/ei_descr_mints_index.bin"),
            &ei_descr_mints_index_bin,
        )
        .unwrap();

        let mut ei_descr_stamps_bin = Vec::new();
        let mut ei_descr_stamp_offsets = Vec::with_capacity(frozen_stamps.len() + 1);
        ei_descr_stamp_offsets.push(0_u32);
        for stamp in &frozen_stamps {
            ei_descr_stamps_bin.extend(bincode::serialize(stamp).unwrap());
            ei_descr_stamp_offsets.push(
                u32::try_from(ei_descr_stamps_bin.len())
                    .expect("serialized ei_descr_stamps.bin exceeds the u32 offset range"),
            );
        }
        let ei_descr_stamps_index_bin = bincode::serialize(&ei_descr_stamp_offsets).unwrap();
        std::fs::write(
            format!("{out_dir}/ei_descr_stamps.bin"),
            &ei_descr_stamps_bin,
        )
        .unwrap();
        std::fs::write(
            format!("{out_dir}/ei_descr_stamps_index.bin"),
            &ei_descr_stamps_index_bin,
        )
        .unwrap();

        let ei_descr_lookups_bin = bincode::serialize(&frozen_lookups).unwrap();
        std::fs::write(
            format!("{out_dir}/ei_descr_lookups.bin"),
            &ei_descr_lookups_bin,
        )
        .unwrap();
        drop(ei_descr_mints_bin);
        drop(ei_descr_mints_index_bin);
        drop(ei_descr_stamps_bin);
        drop(ei_descr_stamps_index_bin);
        drop(ei_descr_lookups_bin);
        drop(frozen_mints);
        drop(frozen_stamps);
        drop(frozen_lookups);

        // Analyzer-side descriptor producers run in this build-script process,
        // while the runtime formats the field-position report. Persist the
        // producer census beside the mint ledger.
        let field_mint_census_bin =
            bincode::serialize(&majit_ir::descr::field_mint_census_snapshot()).unwrap();
        std::fs::write(
            format!("{out_dir}/field_mint_census.bin"),
            &field_mint_census_bin,
        )
        .unwrap();

        // RPython `pyjitpl.py MetaInterpStaticData.finish_setup self.liveness_info = "".join(asm.all_liveness)`.
        // Persist the build-time assembler's shared `all_liveness` byte stream so a
        // runtime consumer re-tracing a build-time jitcode (whose `BC_LIVE` ops
        // carry offsets baked against this table) can install it into
        // `metainterp_sd.liveness_info` and resolve those offsets.
        let liveness_bin = bincode::serialize(&pipeline.all_liveness).unwrap();
        std::fs::write(format!("{out_dir}/liveness.bin"), &liveness_bin).unwrap();

        // `pyjitpl.py MetaInterpStaticData.finish_setup`:
        // `self.callinfocollection = codewriter.callcontrol.callinfocollection`.
        // `export_callinfo_rows` already filled `pipeline.callinfo_rows`.
        // `func` is a build-process host address (or symbolic path hash),
        // same class of word as `JitCode.fnaddr`.
        let callinfo_rows_bin = bincode::serialize(&pipeline.callinfo_rows).unwrap();
        std::fs::write(format!("{out_dir}/callinfo_rows.bin"), &callinfo_rows_bin).unwrap();

        // RPython's translator AOT-compiles every helper into a single binary, so
        // `JitCode.fnaddr` / `constants_i` funcptrs are linker-resolved and stable
        // at runtime.  Pyre's `majit-translate` runs in `build.rs` — a separate
        // process from `pyre-dynasm` — so every fnaddr captured here is the
        // build-script process's address, which ASLR (and the divergent executable
        // layouts) invalidates at runtime.  Persist the `(path, build_fnaddr)`
        // table the codewriter consumed so the runtime patcher
        // (`runtime_fnaddr_patch::patch_constants_i_fnaddrs`) can pair each build
        // address with the matching runtime address from
        // `pyre_interpreter::jit_trace_fnaddrs()` and overwrite stale constants
        // before the walker invokes them.
        let fnaddr_bindings_owned: Vec<(String, i64)> = fnaddr_bindings
            .iter()
            .map(|(p, a)| ((*p).to_string(), *a))
            .collect();
        let fnaddr_bindings_bin = bincode::serialize(&fnaddr_bindings_owned).unwrap();
        std::fs::write(
            format!("{out_dir}/fnaddr_bindings.bin"),
            &fnaddr_bindings_bin,
        )
        .unwrap();
        emit_fnaddr_bindings_rs(out_dir, &fnaddr_bindings);
        // `symbolic_fnaddr_for_path` hashes have no reverse map in the runtime
        // process: the codewriter records them only while it runs, in the
        // build script. Persist that snapshot so a residual-call bail can
        // name the path. Hashes are path identity, not host addresses.
        std::fs::write(
            format!("{out_dir}/symbolic_fnaddr_paths.bin"),
            bincode::serialize(&pipeline.symbolic_fnaddr_paths).unwrap(),
        )
        .unwrap();
        // `rtyper.py` `getfunctionptr(graph)`: one word-ABI adapter per
        // nameable symbolic target. Runtime rebinding consults the table.
        fnaddr_adapters::write_generated_fnaddr_adapters(
            out_dir,
            &pipeline.symbolic_fnaddr_targets,
            &canonical_layouts,
        );

        // Same ASLR hazard for the static-data addresses the codewriter baked
        // into `constants_i` (host `PyType` singletons and prebuilt refs supplied
        // via `HostStaticAddrs`): the build-script process's `&pyre_object::X`
        // address does not survive into the runtime executable.  Persist the
        // `(name, build_addr)` tables so `runtime_fnaddr_patch::
        // patch_constants_i_static_addrs` can re-pair them with the runtime
        // addresses from `jit_static_pytype_addrs` / `jit_static_ref_addrs`.
        let pytype_bindings_owned: Vec<(String, i64)> = static_pytype_addrs
            .iter()
            .map(|(n, a)| ((*n).to_string(), *a))
            .collect();
        std::fs::write(
            format!("{out_dir}/static_pytype_bindings.bin"),
            bincode::serialize(&pytype_bindings_owned).unwrap(),
        )
        .unwrap();
        let mut ref_bindings_owned: Vec<(String, i64)> = static_ref_addrs
            .iter()
            .map(|(n, a)| ((*n).to_string(), *a))
            .collect();
        let mut seen_memo_names: Vec<&str> = Vec::new();
        for (_, _, _, addr, name) in &static_memo_addrs {
            if seen_memo_names.contains(&name.as_str()) {
                panic!("duplicate encoded memo name `{name}`");
            }
            seen_memo_names.push(name.as_str());
            if static_ref_addrs
                .iter()
                .any(|(key, _)| *key == name.as_str())
            {
                panic!("encoded memo name `{name}` is also a refs key");
            }
            ref_bindings_owned.push((name.clone(), *addr));
        }
        std::fs::write(
            format!("{out_dir}/static_ref_bindings.bin"),
            bincode::serialize(&ref_bindings_owned).unwrap(),
        )
        .unwrap();

        let cargo_toml =
            std::fs::read_to_string(format!("{manifest_dir}/Cargo.toml")).unwrap_or_default();
        let enabled_features: std::collections::BTreeSet<String> = std::env::vars()
            .filter_map(|(key, _)| {
                key.strip_prefix("CARGO_FEATURE_")
                    .map(|rest| rest.to_ascii_lowercase().replace('_', "-"))
            })
            .collect();
        let nameability = majit_translate::residual_shim::Nameability::from_cargo_and_sources(
            &cargo_toml,
            &enabled_features,
            &source_paths,
        );
        let (shim_source, shim_census) = majit_translate::residual_shim::emit_residual_shim_source(
            &pipeline.residual_shim_targets,
            &nameability,
        );
        std::fs::write(
            format!("{out_dir}/generated_residual_shims.rs"),
            &shim_source,
        )
        .unwrap();
        eprintln!(
            "[pyre-jit-trace build.rs] residual-shims: {}",
            shim_census.line()
        );

        // Report
        eprintln!(
            "[pyre-jit-trace build.rs] canonical analysis: {} JIT drivers, {} functions, {} blocks, {} flat ops, {} all_jitcodes ({} bytes bodies + {} bytes index), generated {} bytes",
            pipeline.jit_drivers.len(),
            function_count,
            pipeline.total_blocks,
            pipeline.total_ops,
            frozen_jitcode_count,
            jitcodes_bin_len,
            jitcodes_index_bin_len,
            code_len,
        );
    };

    generate_into(&out_dir);

    let reproducible = match determinism_check {
        DeterminismCheck::Off => true,
        DeterminismCheck::InProcess => {
            let probe_dir = std::path::Path::new(&out_dir).join(DETERMINISM_PROBE_SUBDIR);
            let _ = std::fs::remove_dir_all(&probe_dir);
            std::fs::create_dir_all(&probe_dir).expect("create the determinism probe directory");
            eprintln!(
                "[pyre-jit-trace build.rs] codegen determinism: generating a second time into {}",
                probe_dir.display()
            );
            // The second generation runs against whatever process-global
            // state the first one left behind. If that state makes it panic,
            // the outputs are not a function of the inputs either, so report
            // it rather than take down a build whose own outputs — the first
            // generation's, already written — are intact.
            let completed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                generate_into(&probe_dir.to_string_lossy())
            }))
            .is_ok();
            if completed {
                codegen_outputs_match(
                    "a second in-process generation",
                    std::path::Path::new(&out_dir),
                    &probe_dir,
                    false,
                )
            } else {
                report_determinism(&format!(
                    "the second in-process generation panicked (see the panic above), so \
                     nothing was compared; the codegen does not survive running twice in one \
                     process. Compare across processes with {DETERMINISM_CHECK_ENV}=cache \
                     instead"
                ));
                false
            }
        }
        DeterminismCheck::AgainstCache => {
            if CODEGEN_OUTPUTS
                .iter()
                .all(|name| cache_dir.join(name).is_file())
            {
                codegen_outputs_match(
                    &format!("the stored cache entry {cache_key}"),
                    &cache_dir,
                    std::path::Path::new(&out_dir),
                    true,
                )
            } else {
                // Compared nothing, which is neither a pass nor a failure —
                // say so rather than let an empty comparison read as clean.
                // Storing below is what gives the next run something to
                // compare against.
                report_determinism(&format!(
                    "cache key {cache_key} has no stored entry, so nothing was compared; \
                     re-run this build to compare against the entry it is about to store"
                ));
                true
            }
        }
    };
    if !reproducible {
        // What the refusal actually costs differs by mode, so only the
        // consequence is chosen and the report is written once. `AgainstCache`
        // reaches a `false` verdict only when an entry already exists — that
        // entry is what it compared against — and `store_codegen_cache`
        // returns early when it does, so there was never a store to refuse.
        // Saying "refusing to store them" there would tell a reader the bad
        // outputs were kept out of the cache while the unverified entry sits
        // in it, ready for the next ordinary build to restore.
        let consequence = match determinism_check {
            DeterminismCheck::AgainstCache => format!(
                "nothing was stored — the entry it disagreed with was already there and stays, \
                 so the next ordinary build restores it; remove {} to stop that",
                cache_dir.display()
            ),
            _ => "refusing to store them".to_string(),
        };
        report_determinism(&format!(
            "the outputs at cache key {cache_key} are not reproducible; {consequence}"
        ));
        return;
    }

    let decline_census = (determinism_check == DeterminismCheck::Off)
        .then(|| majit_translate::decline::format_counters_replay("analyze_pipeline"))
        .flatten();
    if let Err(e) = store_codegen_cache(
        &cache_dir,
        &out_dir,
        emit_jit_metadata,
        decline_census.as_deref(),
    ) {
        eprintln!(
            "[pyre-jit-trace build.rs] warning: could not store generated JIT trace cache {}: {e}",
            cache_key
        );
        return;
    }
    touch_codegen_cache_entry(&cache_dir);
    prune_codegen_cache(&repo_root, &cache_dir);
}

fn build_call_effect_overrides() -> Vec<majit_translate::CallEffectOverride> {
    call_spec::PYFRAME_CALL_EFFECTS
        .iter()
        .map(|spec| {
            let target = match spec.target {
                call_spec::CallTargetSpec::Method {
                    name,
                    receiver_root,
                } => majit_translate::CallTarget::method(name, Some(receiver_root.to_string())),
                call_spec::CallTargetSpec::FunctionPath(segments) => {
                    majit_translate::CallTarget::function_path(segments.iter().copied())
                }
            };
            let effect = match spec.effect {
                call_spec::CallEffectKind::Elidable => majit_translate::CallEffectKind::Elidable,
                call_spec::CallEffectKind::Residual => majit_translate::CallEffectKind::Residual,
                call_spec::CallEffectKind::Declared(declared) => {
                    majit_translate::CallEffectKind::Declared(
                        majit_translate::DeclaredCallEffects {
                            extra: declared_extra_effect(declared.extra),
                            can_collect: declared.can_collect,
                            can_invalidate: declared.can_invalidate,
                        },
                    )
                }
            };
            majit_translate::CallEffectOverride::new(target, effect)
        })
        .collect()
}

/// Carry one declared `EF_*` across the crate boundary.
///
/// Two enums rather than one shared type because `call_spec.rs` is the
/// data-only contract pyre owns and `majit-translate` is the consumer; the
/// arms are enumerated so adding a member on either side is a compile error
/// here rather than a silent re-mapping.
fn declared_extra_effect(
    extra: call_spec::DeclaredExtraEffect,
) -> majit_translate::DeclaredExtraEffect {
    use call_spec::DeclaredExtraEffect as Spec;
    use majit_translate::DeclaredExtraEffect as Translate;
    match extra {
        Spec::ElidableCannotRaise => Translate::ElidableCannotRaise,
        Spec::LoopInvariant => Translate::LoopInvariant,
        Spec::CannotRaise => Translate::CannotRaise,
        Spec::ElidableOrMemoryError => Translate::ElidableOrMemoryError,
        Spec::ElidableCanRaise => Translate::ElidableCanRaise,
        Spec::CanRaise => Translate::CanRaise,
        Spec::ForcesVirtualOrVirtualizable => Translate::ForcesVirtualOrVirtualizable,
    }
}

/// Compare two generated output sets file by file. True only when every
/// [`CODEGEN_OUTPUTS`] entry was read on both sides and is byte-identical: an
/// output that cannot be read on one side is an inconclusive comparison, and
/// an inconclusive comparison must not report as a clean one.
///
/// Reports through [`report_determinism`], which writes `cargo::warning` —
/// cargo surfaces that for a workspace crate's build script, where a bare
/// `println!` / `eprintln!` needs `-vv`, which is how a build-script line
/// documenting the cache restore went unread long enough to be mistaken for the
/// restore not happening — and repeats the same finding on stderr for a build
/// script invoked directly.
///
/// Names the identical outputs as well as the differing ones. Which files hold
/// still localises the cause faster than which files move: `jitcodes.bin`
/// moving while `jitcodes_index.bin` holds says the entries changed while
/// their names and boundaries did not, which rules out the walk order and
/// points at what is written into each entry. A size change and an
/// equal-size change are different findings too — one moved a count, the
/// other only an order — so both lengths are reported, not just that they
/// differ.
///
/// `cross_process` excuses [`HOST_ADDRESSED_OUTPUTS`] from the verdict; its
/// inverse excuses [`IN_PROCESS_STATEFUL_OUTPUTS`]. Both are still reported on
/// their own lines: a check that files a by-design difference as a defect is one
/// people learn to ignore, and then it reports nothing at all.
/// Emit one determinism finding on both streams.
///
/// `cargo::warning` is honoured on stdout only, while every line this build
/// script narrates is an `eprintln!` on stderr. A build script invoked directly
/// — the prepass rig runs one with the two streams captured to separate files —
/// therefore put its pass sentence on stderr and its entire failure report on
/// stdout, so filtering stderr for `codegen determinism` yielded the two
/// exclusion lines and no verdict at all. That reads as a quieter pass, and a
/// failing generation was taken for a passing one on exactly that reading. The
/// direct run also exits 0 either way, so the exit code does not correct it.
fn report_determinism(finding: &str) {
    println!("cargo::warning=codegen determinism: {finding}");
    eprintln!("[pyre-jit-trace build.rs] codegen determinism: {finding}");
}

fn codegen_outputs_match(
    label: &str,
    baseline: &std::path::Path,
    probe: &std::path::Path,
    cross_process: bool,
) -> bool {
    let mut identical: Vec<&str> = Vec::new();
    let mut differing: Vec<String> = Vec::new();
    let mut host_addressed: Vec<&str> = Vec::new();
    let mut in_process_stateful: Vec<&str> = Vec::new();
    let mut unreadable: Vec<String> = Vec::new();
    for name in CODEGEN_OUTPUTS {
        match (
            std::fs::read(baseline.join(name)),
            std::fs::read(probe.join(name)),
        ) {
            (Ok(a), Ok(b)) if a == b => identical.push(name),
            (Ok(_), Ok(_)) if cross_process && HOST_ADDRESSED_OUTPUTS.contains(name) => {
                host_addressed.push(name);
            }
            (Ok(_), Ok(_)) if !cross_process && IN_PROCESS_STATEFUL_OUTPUTS.contains(name) => {
                in_process_stateful.push(name);
            }
            (Ok(a), Ok(b)) => {
                let offset = a
                    .iter()
                    .zip(b.iter())
                    .position(|(x, y)| x != y)
                    .unwrap_or_else(|| a.len().min(b.len()));
                differing.push(format!(
                    "{name} ({} vs {} bytes, first difference at offset {offset})",
                    a.len(),
                    b.len()
                ));
            }
            (a, b) => unreadable.push(format!(
                "{name} (baseline {}, probe {})",
                if a.is_ok() { "read" } else { "unreadable" },
                if b.is_ok() { "read" } else { "unreadable" }
            )),
        }
    }
    if !host_addressed.is_empty() {
        eprintln!(
            "[pyre-jit-trace build.rs] codegen determinism: {} host-addressed output(s) differ \
             from {label} as expected, excluded from the verdict: {}",
            host_addressed.len(),
            host_addressed.join(" ")
        );
    }
    if !in_process_stateful.is_empty() {
        eprintln!(
            "[pyre-jit-trace build.rs] codegen determinism: {} process-stateful output(s) \
             differ from {label} as expected, excluded from the in-process verdict: {}",
            in_process_stateful.len(),
            in_process_stateful.join(" ")
        );
    }
    if differing.is_empty() && unreadable.is_empty() {
        eprintln!(
            "[pyre-jit-trace build.rs] codegen determinism: all {} reproducible outputs are \
             identical to {label}",
            identical.len()
        );
        return true;
    }
    for entry in &differing {
        report_determinism(&format!("DIFFERS from {label}: {entry}"));
    }
    for entry in &unreadable {
        report_determinism(&format!("NOT COMPARED against {label}: {entry}"));
    }
    report_determinism(&format!(
        "{} of {} outputs unchanged from {label}: {}",
        identical.len(),
        CODEGEN_OUTPUTS.len(),
        identical.join(" ")
    ));
    // Both exclusions already went to stderr above, in either outcome. Repeat
    // them as warnings so the cargo-visible report of a failure carries what
    // was left out of the verdict it just reported; a plain `println!` here
    // keeps them off stderr a second time.
    if !host_addressed.is_empty() {
        println!(
            "cargo::warning=codegen determinism: excluded as host addresses (expected to differ \
             across processes): {}",
            host_addressed.join(" ")
        );
    }
    if !in_process_stateful.is_empty() {
        println!(
            "cargo::warning=codegen determinism: excluded as process-stateful (expected to \
             differ across in-process generations): {}",
            in_process_stateful.join(" ")
        );
    }
    false
}

/// Build-script `(path, fnaddr)` snapshot as a static slice.
///
/// `CallControl` / `warmspot.py` hand the running binary prebuilt tables;
/// pyre's codewriter runs in `build.rs`, so this file is that snapshot. The
/// matching `fnaddr_bindings.bin` stays for anything that still deserialises
/// it.
fn emit_fnaddr_bindings_rs(out_dir: &str, bindings: &[(&str, i64)]) {
    use std::fmt::Write as _;
    let mut src = String::new();
    src.push_str("// @generated by pyre-jit-trace/build/prepass.rs. Do not edit.\n\n");
    src.push_str(
        "/// Build-script `(path, fnaddr)` snapshot the codewriter consumed.\n\
         ///\n\
         /// RPython's translator AOT-compiles every helper into the same binary,\n\
         /// so `CallControl` / `warmspot.py` hand the running process prebuilt\n\
         /// tables. pyre's codewriter runs in `build.rs`; this table is that\n\
         /// snapshot.\n",
    );
    writeln!(
        src,
        "static BUILD_TIME_FNADDR_BINDINGS: &[(&str, i64)] = &["
    )
    .unwrap();
    for (path, addr) in bindings {
        writeln!(src, "    ({path:?}, {addr}),").unwrap();
    }
    src.push_str("];\n");
    std::fs::write(format!("{out_dir}/fnaddr_bindings.rs"), src).unwrap();
}

/// Sorted `CallPath::canonical_key` reverse map plus the small `JitCodeIndex`
/// columns the runtime first-JIT path reads.
///
/// RPython fills `CallControl.jitcodes` during `codewriter.py make_jitcodes`
/// and `warmspot.py` hands that table to `MetaInterpStaticData`; the running
/// binary only reads the prebuilt constants. `call.py CallControl.get_jitcode`
/// keys by graph object; `description.py FunctionDesc._cache` splits
/// `(AccessDirect, None)` from every other key, so the two slices stay
/// apart the same way.
fn emit_pathed_jitcode_index_rs(out_dir: &str, index: &majit_translate::artifacts::JitCodeIndex) {
    use std::collections::BTreeMap;

    let mut regular = BTreeMap::new();
    let mut access_direct = BTreeMap::new();
    for (jitcode_index, path) in index.paths.iter().enumerate() {
        let jitcode_index = u32::try_from(jitcode_index).expect("jitcode index exceeds u32");
        if let Some(path) = path {
            insert_generated_pathed_path(&mut regular, &mut access_direct, path, jitcode_index);
        }
        if let Some(aliases) = index.alias_groups.get(jitcode_index as usize) {
            for alias in aliases {
                insert_generated_pathed_path(
                    &mut regular,
                    &mut access_direct,
                    alias,
                    jitcode_index,
                );
            }
        }
    }

    let mut src = String::new();
    src.push_str("// @generated by pyre-jit-trace/build/prepass.rs. Do not edit.\n\n");
    src.push_str(
        "/// Reverse lookup of `CallControl.jitcodes`.\n\
         ///\n\
         /// RPython keeps one dict on `CallControl` (`call.py CallControl.get_jitcode`);\n\
         /// `description.py FunctionDesc.cachedgraph` splits the same segments under\n\
         /// different specialization keys (`FunctionDesc._cache`). Frozen harvest\n\
         /// DISPLAY keys and `alias_groups` GraphStore spellings share one jitcode.\n\
         /// `None` paths are omitted: those jitcodes were minted without a graph key.\n\
         /// Two different jitcodes under one path in one specialization table fail\n\
         /// the prepass. Duplicate identical `(key, index)` pairs collapse to one row.\n\
         /// Production `pathed_*` lookups read Regular; AccessDirect is the sibling\n\
         /// `FunctionDesc._cache` map so `owner::f` does not collide with a Regular\n\
         /// last segment of the same spelling.\n",
    );
    write_pathed_static(&mut src, "PATHED_JITCODE_REGULAR", &regular);
    src.push_str(
        "/// `description.py FunctionDesc._cache[(AccessDirect, None)]` sibling of\n\
         /// [`PATHED_JITCODE_REGULAR`].\n",
    );
    write_pathed_static(&mut src, "PATHED_JITCODE_ACCESS_DIRECT", &access_direct);

    let mut name_index = BTreeMap::new();
    for (jitcode_index, name) in index.names.iter().enumerate() {
        let jitcode_index = u32::try_from(jitcode_index).expect("jitcode index exceeds u32");
        name_index
            .entry(name.clone())
            .and_modify(|existing| *existing = u32::MAX)
            .or_insert(jitcode_index);
    }
    src.push_str(
        "/// Leaf-name reverse map of `JitCodeIndex.names`.\n\
         ///\n\
         /// `codewriter.py make_jitcodes` records each JitCode's name as the\n\
         /// graph's last path segment; `warmspot.py` keeps that list as a\n\
         /// prebuilt constant. One row per distinct name, sorted in byte\n\
         /// order so `binary_search_by` is the lookup. A name that labels\n\
         /// more than one jitcode stores `u32::MAX` (ambiguous).\n",
    );
    write_pathed_static(&mut src, "JITCODE_NAME_INDEX", &name_index);
    src.push_str(
        "/// `JitCodeIndex.offsets`: body slice bounds in `jitcodes.bin`.\n\
         /// First JIT entry loads a body through this table without decoding\n\
         /// `paths` / `alias_groups` / `names`.\n",
    );
    write_int_static(&mut src, "JITCODE_ARCHIVE_OFFSETS", "u32", &index.offsets);
    src.push_str("/// `JitCodeIndex.reachable_symbolic_residuals`.\n");
    write_int_static(
        &mut src,
        "JITCODE_REACHABLE_SYMBOLIC_RESIDUALS",
        "i64",
        &index.reachable_symbolic_residuals,
    );
    src.push_str("/// `JitCodeIndex.reachable_symbolic_offsets`.\n");
    write_int_static(
        &mut src,
        "JITCODE_REACHABLE_SYMBOLIC_OFFSETS",
        "u32",
        &index.reachable_symbolic_offsets,
    );
    src.push_str("/// `JitCodeIndex.reachable_symbolic_visited`.\n");
    write_int_static(
        &mut src,
        "JITCODE_REACHABLE_SYMBOLIC_VISITED",
        "u32",
        &index.reachable_symbolic_visited,
    );
    src.push_str(
        "/// `JitCodeIndex.paths` DISPLAY names, allocation order.\n\
         /// Empty string when the jitcode has no graph key.\n\
         /// `codewriter.py setup_indirectcalltargets` and\n\
         /// `pyjitpl.py bytecode_for_address` bind ICT from this column\n\
         /// without decoding `CallPath`.\n",
    );
    let path_names: Vec<String> = index
        .paths
        .iter()
        .map(|path| path.as_ref().map(|p| p.display_name()).unwrap_or_default())
        .collect();
    write_str_static(&mut src, "JITCODE_PATH_DISPLAY_NAMES", &path_names);
    src.push_str(
        "/// `JitCodeIndex.inherited_trait_defaults`:\n\
         /// `(impl_key, trait_leaf, method)` for trait-default ICT binding.\n",
    );
    write_str_triple_static(
        &mut src,
        "JITCODE_INHERITED_TRAIT_DEFAULTS",
        &index.inherited_trait_defaults,
    );
    src.push_str(
        "/// `JitCodeIndex.alias_groups` DISPLAY names, flattened.\n\
         /// Entry `i` is `JITCODE_ALIAS_DISPLAY_NAMES\n\
         /// [JITCODE_ALIAS_OFFSETS[i]..JITCODE_ALIAS_OFFSETS[i + 1]]`.\n",
    );
    let mut alias_names = Vec::new();
    let mut alias_offsets = vec![0u32];
    for i in 0..index.names.len() {
        if let Some(aliases) = index.alias_groups.get(i) {
            for alias in aliases {
                alias_names.push(alias.display_name());
            }
        }
        alias_offsets
            .push(u32::try_from(alias_names.len()).expect("alias display names exceed u32"));
    }
    write_str_static(&mut src, "JITCODE_ALIAS_DISPLAY_NAMES", &alias_names);
    write_int_static(&mut src, "JITCODE_ALIAS_OFFSETS", "u32", &alias_offsets);
    std::fs::write(format!("{out_dir}/pathed_jitcode_index.rs"), src).unwrap();
}

fn insert_generated_pathed_path(
    regular: &mut std::collections::BTreeMap<String, u32>,
    access_direct: &mut std::collections::BTreeMap<String, u32>,
    path: &majit_translate::CallPath,
    jitcode_index: u32,
) {
    let map = match path.specialization {
        majit_translate::GraphSpecialization::Regular => regular,
        majit_translate::GraphSpecialization::AccessDirect => access_direct,
    };
    match map.entry(path.canonical_key()) {
        std::collections::btree_map::Entry::Vacant(slot) => {
            slot.insert(jitcode_index);
        }
        std::collections::btree_map::Entry::Occupied(existing) => {
            // Same graph, another GraphStore spelling (`get_jitcode` keys
            // by graph object). A second JitCode under one path is the
            // broken `CallControl.jitcodes` invariant.
            if *existing.get() != jitcode_index {
                panic!(
                    "pyre-jit-trace: build-time pipeline has more than one jitcode \
                     under path `{}`; CallControl.jitcodes keys each graph once",
                    path.display_name()
                );
            }
        }
    }
}

fn write_pathed_static(
    src: &mut String,
    name: &str,
    map: &std::collections::BTreeMap<String, u32>,
) {
    use std::fmt::Write as _;
    writeln!(src, "static {name}: &[(&str, u32)] = &[").unwrap();
    for (key, index) in map {
        writeln!(src, "    ({key:?}, {index}),").unwrap();
    }
    src.push_str("];\n\n");
}

fn write_str_static(src: &mut String, name: &str, values: &[String]) {
    use std::fmt::Write as _;
    writeln!(src, "static {name}: &[&str] = &[").unwrap();
    for value in values {
        writeln!(src, "    {value:?},").unwrap();
    }
    src.push_str("];\n\n");
}

fn write_str_triple_static(src: &mut String, name: &str, values: &[(String, String, String)]) {
    use std::fmt::Write as _;
    writeln!(src, "static {name}: &[(&str, &str, &str)] = &[").unwrap();
    for (a, b, c) in values {
        writeln!(src, "    ({a:?}, {b:?}, {c:?}),").unwrap();
    }
    src.push_str("];\n\n");
}

fn write_int_static<T: std::fmt::Display>(src: &mut String, name: &str, ty: &str, values: &[T]) {
    use std::fmt::Write as _;
    writeln!(src, "static {name}: &[{ty}] = &[").unwrap();
    for (i, value) in values.iter().enumerate() {
        if i % 8 == 0 {
            src.push_str("    ");
        }
        write!(src, "{value},").unwrap();
        if i % 8 == 7 || i + 1 == values.len() {
            src.push('\n');
        } else {
            src.push(' ');
        }
    }
    src.push_str("];\n\n");
}

fn store_codegen_cache(
    cache_dir: &std::path::Path,
    out_dir: &str,
    emit_jit_metadata: bool,
    decline_census: Option<&str>,
) -> std::io::Result<()> {
    if CODEGEN_OUTPUTS
        .iter()
        .all(|name| cache_dir.join(name).is_file())
    {
        if let Some(census) = decline_census {
            let census_path = cache_dir.join(DECLINE_CENSUS_FILE);
            if !census_path.is_file() {
                let tmp_path =
                    cache_dir.join(format!(".{DECLINE_CENSUS_FILE}.tmp-{}", std::process::id()));
                std::fs::write(&tmp_path, census)?;
                if let Err(e) = std::fs::rename(&tmp_path, &census_path) {
                    let _ = std::fs::remove_file(&tmp_path);
                    if !census_path.is_file() {
                        return Err(e);
                    }
                }
            }
        }
        return Ok(());
    }
    let Some(parent) = cache_dir.parent() else {
        return Ok(());
    };
    std::fs::create_dir_all(parent)?;
    let tmp_dir = parent.join(format!(
        ".{}.tmp-{}",
        cache_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("cache"),
        std::process::id()
    ));
    if tmp_dir.exists() {
        std::fs::remove_dir_all(&tmp_dir)?;
    }
    std::fs::create_dir_all(&tmp_dir)?;
    for name in CODEGEN_OUTPUTS {
        let src = std::path::Path::new(out_dir).join(name);
        let dst = tmp_dir.join(name);
        std::fs::copy(src, dst)?;
    }
    if emit_jit_metadata {
        // Stage beside the binaries from this exact generation so `rename`
        // publishes one consistent snapshot; an already-existing cache entry
        // returned early above and is never mixed with a later generation's JSON.
        let src = std::path::Path::new(out_dir).join("jit_metadata.json");
        let dst = tmp_dir.join("jit_metadata.json");
        std::fs::copy(src, dst)?;
    }
    if let Some(census) = decline_census {
        std::fs::write(tmp_dir.join(DECLINE_CENSUS_FILE), census)?;
    }
    match std::fs::rename(&tmp_dir, cache_dir) {
        Ok(()) => Ok(()),
        Err(e) if cache_dir.exists() => {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            eprintln!("[pyre-jit-trace build.rs] cache already stored by another process: {e}");
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            Err(e)
        }
    }
}
