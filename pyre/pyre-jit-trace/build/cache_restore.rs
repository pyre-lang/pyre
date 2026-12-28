//! Lightweight LLBC preflight and codegen-cache restore for `pyre-jit-trace`.
//!
//! Shared between the full translation prepass (`build/prepass.rs`, feature
//! `prepass`) and the cache-only restore mode (`cache-restore` without
//! `prepass`). Keeping the preflight, rerun directives, and cache key in one
//! module guarantees that `cache-restore` computes the exact same content key
//! as `prepass` while depending only on `std`, `walkdir`, `memmap2`, and
//! `memchr` — no `majit-translate` and no host copies of `pyre-interpreter` or
//! `pyre-module`.

#[path = "../src/codegen_cache.rs"]
pub(super) mod codegen_cache;
#[path = "fingerprint_oracle.rs"]
mod fingerprint_oracle;
#[path = "../src/llbc_fingerprint.rs"]
mod llbc_fingerprint;
#[path = "../src/ullbc_semantic.rs"]
mod ullbc_semantic;

use codegen_cache::{LLBC_CRATES, LLBC_SUBDIR};
// The stamp and the `--fingerprint` stdout are the same `key=value` format
// written by the same producer, so both are parsed by `llbc_fingerprint`
// rather than once per reader here.  `tests/llbc_fingerprint_format_test.rs`
// pins that module against the driver's real output.
use llbc_fingerprint::{
    FingerprintFields, FreshnessMode, freshness_policy, platform_key, stamp_field,
};
use walkdir::WalkDir;

/// Bump whenever the bytes of a cached output change shape. `bincode` is not
/// self-describing, so a record written by an older generation is not detected
/// as stale -- it decodes, into the wrong fields.
pub(super) const CODEGEN_CACHE_VERSION: &str = "pyre-jit-trace-codegen-cache-v34";
/// Retained cache entries, per version. Without the opt-in `jit_metadata.json`
/// debug dump (~57 MB), an entry measures ~14 MB, so eight covers the
/// configurations one checkout switches between (native/wasm × with/without
/// `pyre-module`, across a few source states) inside ~115 MB.
///
/// A cache shared between worktrees (`PYRE_JIT_TRACE_CACHE_DIR`) has to hold
/// every checkout's working set at once, so its floor is the number of
/// checkouts times the local figure. Below that floor an active worktree ends
/// up with fewer entries than it had on its own, which is slower than not
/// sharing at all -- so the multiplier is spelled out rather than folded into a
/// literal, and `PYRE_JIT_TRACE_CACHE_ENTRIES` raises it for a machine carrying
/// more. The cap only evicts, so the disk cost follows the entries a machine
/// actually produces.
const CODEGEN_CACHE_MAX_ENTRIES_LOCAL: usize = 8;
const CODEGEN_CACHE_SHARED_CHECKOUTS: usize = 12;
const CODEGEN_CACHE_MAX_ENTRIES_SHARED: usize =
    CODEGEN_CACHE_SHARED_CHECKOUTS * CODEGEN_CACHE_MAX_ENTRIES_LOCAL;
/// A cache version nothing has touched for this long belongs to no working
/// set. Only consulted for a shared cache; see `prune_codegen_cache`.
const CODEGEN_CACHE_STALE_VERSION: std::time::Duration =
    std::time::Duration::from_secs(14 * 24 * 60 * 60);
/// Names the directory the two settings above are read out of.
const CODEGEN_CACHE_DIR_ENV: &str = "PYRE_JIT_TRACE_CACHE_DIR";
const CODEGEN_CACHE_ENTRIES_ENV: &str = "PYRE_JIT_TRACE_CACHE_ENTRIES";
/// Names the largest peak resident set size, in MiB, this build script may
/// reach. Unset: the peak is only reported.
pub(super) const PEAK_RSS_BUDGET_ENV: &str = "PYRE_PREPASS_PEAK_RSS_BUDGET_MIB";
/// Opt-in switch for writing the ~57 MB pretty-printed `jit_metadata.json`
/// debug dump. Nothing in production includes or reads it, and constructing it
/// clones the entire translated pipeline at peak prepass RSS while accounting
/// for ~80% of every codegen cache entry.
pub(super) const EMIT_JIT_METADATA_ENV: &str = "PYRE_EMIT_JIT_METADATA";
/// Rewritten on every cache hit; its mtime is the entry's last-use stamp.
const CODEGEN_CACHE_USED_MARKER: &str = ".last-used";
/// Cached stderr replay of a `MAJIT_DECLINE_LOG=1` run so `cache-restore`
/// satisfies `scripts/check-rtyper-skip-subjects.py` without re-running the
/// prepass.
pub(super) const DECLINE_CENSUS_FILE: &str = "decline_census.txt";

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeclineLogMode {
    Off,
    Counters,
    Events,
}

fn decline_log_mode() -> DeclineLogMode {
    match std::env::var_os("MAJIT_DECLINE_LOG") {
        Some(value) if value == "2" => DeclineLogMode::Events,
        Some(value) if value == "0" || value.is_empty() => DeclineLogMode::Off,
        Some(_) => DeclineLogMode::Counters,
        None => DeclineLogMode::Off,
    }
}
pub(super) const CODEGEN_OUTPUTS: &[&str] = &[
    "jit_trace_gen.rs",
    "minted_exception_classes.rs",
    "jitcodes.bin",
    "jitcodes_index.bin",
    "pathed_jitcode_index.rs",
    "indirectcalltargets.bin",
    "jit_drivers.bin",
    "insns.bin",
    "descrs.bin",
    "descrs_index.bin",
    "callinfos.bin",
    "descr_layouts.bin",
    "descr_layouts_index.bin",
    "effect_infos.bin",
    "effect_infos_index.bin",
    "ei_descr_mints.bin",
    "ei_descr_mints_index.bin",
    "ei_descr_stamps.bin",
    "ei_descr_stamps_index.bin",
    "ei_descr_lookups.bin",
    "field_mint_census.bin",
    "liveness.bin",
    "callinfo_rows.bin",
    "fnaddr_bindings.bin",
    "fnaddr_bindings.rs",
    "symbolic_fnaddr_paths.bin",
    "static_pytype_bindings.bin",
    "static_ref_bindings.bin",
    "generated_residual_shims.rs",
];

/// Opt-in self-check that the generated outputs are a function of the inputs
/// [`codegen_cache_key`] hashes. Deliberately not part of that key: it changes
/// nothing about what gets generated, it only compares two generations.
pub(super) const DETERMINISM_CHECK_ENV: &str = "PYRE_CODEGEN_DETERMINISM_CHECK";
/// Changing this value re-runs the build script and nothing else — see
/// [`emit_rerun_directives`] for why the `cache` mode cannot be exercised
/// without it.
const DETERMINISM_NONCE_ENV: &str = "PYRE_CODEGEN_NONCE";

/// Which pair of generations [`super::prepass::codegen_outputs_match`] compares.
///
/// Off by default because it doubles a multi-minute prepass.
///
/// * `1` / `in-process` — generate a second time into
///   `DETERMINISM_PROBE_SUBDIR` and compare the two sets byte for byte.
/// * `cache` — compare this run's outputs against the entry already stored
///   under the same cache key, i.e. against a *different* process's bytes.
///   Reports that it compared nothing when no entry exists yet; editing this
///   file rekeys the cache, so that is the expected result of the first run
///   after any change here.
///
/// Neither mode subsumes the other. `in-process` catches whatever is carried
/// in mutable process state — a never-reset global registry, an allocation
/// address used as an order — but it shares this process's hash seeds with
/// the run it compares against, so a seed-derived order is invisible to it.
/// `cache` sees the seed class as well, and only ever compares against a key
/// that already has an entry.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DeterminismCheck {
    Off,
    InProcess,
    AgainstCache,
}

impl DeterminismCheck {
    /// Panics on an unrecognised value rather than reading it as `Off`: a
    /// misspelled gate that silently checks nothing reports exactly like a
    /// clean run.
    pub(super) fn from_env() -> Self {
        match std::env::var(DETERMINISM_CHECK_ENV)
            .unwrap_or_default()
            .as_str()
        {
            "" | "0" => Self::Off,
            "1" | "in-process" => Self::InProcess,
            "cache" => Self::AgainstCache,
            other => {
                panic!("{DETERMINISM_CHECK_ENV}={other} is not one of: 0, 1, in-process, cache")
            }
        }
    }
}

const LOWERING_GATE_ENV: [&str; 5] = [
    "PYRE_DYN_INDIRECT",
    "MAJIT_FNPTR_INDIRECT",
    "MAJIT_MIR_FRAMESTATE",
    "PYRE_OPTION_RESIDUAL_NARROW",
    "PYRE_TUPLE_PER_SHAPE_CLASSDEF",
];

const ENGINE_ENV_ALIASES: &[(&str, &str)] = &[
    ("PYRE_RTYPER_VERBOSE", "MAJIT_RTYPER_VERBOSE"),
    ("PYRE_CALLEE_CENSUS", "MAJIT_CALLEE_CENSUS"),
    ("PYRE_CALLEE_CENSUS_ROWS", "MAJIT_CALLEE_CENSUS_ROWS"),
    ("PYRE_MIR_FRONTEND_LLBC", "MAJIT_MIR_FRONTEND_LLBC"),
    ("PYRE_PROFILE_PIPELINE", "MAJIT_PROFILE_PIPELINE"),
    ("PYRE_FNPTR_INDIRECT", "MAJIT_FNPTR_INDIRECT"),
    ("PYRE_MIR_FRAMESTATE", "MAJIT_MIR_FRAMESTATE"),
];

pub(super) fn forward_engine_env_aliases() {
    for &(runtime_name, engine_name) in ENGINE_ENV_ALIASES {
        if std::env::var_os(engine_name).is_none()
            && let Some(value) = std::env::var_os(runtime_name)
        {
            // The build script has not created its analysis worker yet, so no
            // other thread can concurrently read or modify this process's
            // environment. The worker and majit libraries then see the
            // engine-owned spelling.
            unsafe { std::env::set_var(engine_name, value) };
        }
    }
}

/// Entry for `cache-restore` builds (when `prepass` is disabled).
///
/// Validates LLBC freshness, registers every `cargo::rerun-if-*` directive,
/// computes the exact same `codegen_cache_key` as `prepass`, and restores every
/// `CODEGEN_OUTPUTS` file into `OUT_DIR`. Fails loudly if a diagnostic bypass
/// switch is set or if the cache entry is missing.
#[cfg(not(feature = "prepass"))]
pub fn restore_only_main() {
    if std::env::var_os("MAJIT_FNADDR_BOOTSTRAP").is_some_and(|value| !value.is_empty()) {
        println!(
            "cargo::error=MAJIT_FNADDR_BOOTSTRAP requires the `prepass` (or `prepass-module`) \
             feature so publication can reuse pipeline.symbolic_fnaddr_targets"
        );
        std::process::exit(1);
    }
    forward_engine_env_aliases();
    preflight_llbc_or_fail();

    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let pyre_base = format!("{manifest_dir}/..");
    let repo_root = format!("{manifest_dir}/../..");
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR is set");

    let (source_paths, _) = collect_source_paths(&pyre_base, &repo_root);
    emit_rerun_directives(&repo_root, &source_paths);

    let cache_key = codegen_cache_key(manifest_dir, &repo_root, &source_paths);
    let cache_dir = codegen_cache_dir(&repo_root, &cache_key);

    if let Some(reason) =
        cache_bypass_reason(majit_ir::descr::field_mint_trace_enabled(), &cache_dir)
    {
        println!(
            "cargo::error=pyre-jit-trace cache-restore mode cannot run while {reason} is enabled: \
             rebuild with the `prepass` (or `prepass-module`) feature enabled"
        );
        std::process::exit(1);
    }

    if restore_codegen_cache(&cache_dir, &out_dir) {
        eprintln!(
            "[pyre-jit-trace build.rs] restored generated JIT trace artifacts from cache {} \
             (cache-restore mode)",
            cache_key
        );
        touch_codegen_cache_entry(&cache_dir);
        prune_codegen_cache(&repo_root, &cache_dir);
        return;
    }

    println!(
        "cargo::error=pyre-jit-trace built in cache-restore mode (without `prepass`), \
         but no cached prepass entry exists for key {cache_key} at {}. \
         Populate the cache with a `prepass` / `prepass-module` build first or rebuild \
         with that feature enabled.",
        cache_dir.display()
    );
    std::process::exit(1);
}

/// Return the reason a build must bypass cache restore and run the full
/// prepass, or `None` when restoring from cache is valid.
pub(super) fn cache_bypass_reason(
    field_mint_trace: bool,
    cache_dir: &std::path::Path,
) -> Option<&'static str> {
    // The verbose prepass is a census over every attempted graph. Restoring
    // generated outputs would skip the analysis entirely and leave no
    // `PREPASS phaseA/phaseB fail` lines, contradicting the documented
    // `MAJIT_RTYPER_VERBOSE=1` workflow.
    if std::env::var_os("MAJIT_RTYPER_VERBOSE").is_some_and(|value| value == "1") {
        return Some("MAJIT_RTYPER_VERBOSE=1");
    }
    // `MAJIT_DECLINE_LOG=2` streams every individual decline and stays
    // uncached. Counter mode (`MAJIT_DECLINE_LOG=1`) can restore when the
    // entry carries `decline_census.txt` for stderr replay.
    match decline_log_mode() {
        DeclineLogMode::Events => return Some("MAJIT_DECLINE_LOG=2"),
        DeclineLogMode::Counters if !cache_dir.join(DECLINE_CENSUS_FILE).is_file() => {
            return Some("MAJIT_DECLINE_LOG");
        }
        DeclineLogMode::Off | DeclineLogMode::Counters => {}
    }
    // The callee census is emitted from the analysis itself. A cache restore
    // would print no rows, which is indistinguishable from an empty census.
    if std::env::var_os("MAJIT_CALLEE_CENSUS").is_some_and(|value| value == "1") {
        return Some("MAJIT_CALLEE_CENSUS=1");
    }
    // These diagnostics are emitted while the analyzer is running. A cache
    // restore would make an enabled census look empty.
    if field_mint_trace {
        return Some("MAJIT_FIELD_MINT_TRACE");
    }
    if std::env::var_os("MAJIT_STRUCT_LAYOUT_CENSUS").is_some_and(|value| value == "1") {
        return Some("MAJIT_STRUCT_LAYOUT_CENSUS=1");
    }
    // Opt-in debug dump: bypass the cache when requested so `jit_metadata.json`
    // is emitted even if an ordinary build already cached the binary outputs.
    if std::env::var_os(EMIT_JIT_METADATA_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
    {
        return Some(EMIT_JIT_METADATA_ENV);
    }
    // Restoring the outputs leaves the self-check nothing to compare, so it
    // bypasses the cache for the same reason the verbose prepass does.
    if DeterminismCheck::from_env() != DeterminismCheck::Off {
        return Some(DETERMINISM_CHECK_ENV);
    }
    None
}

/// Collect the source-path list consumed by the prepass module filter,
/// `emit_rerun_directives`, and `codegen_cache_key`.
///
/// Kept here so `cache-restore` and `prepass` produce the exact same
/// `source_paths` vector without importing `majit_translate::module_path`.
pub(super) fn collect_source_paths(pyre_base: &str, repo_root: &str) -> (Vec<String>, usize) {
    // Collect ALL source file paths from the active interpreter crates.
    // Only the paths are consumed — module-path derivation plus
    // `cargo::rerun-if-changed` tracking; the graph bodies come from the
    // Charon-extracted LLBC set, so the file contents are never read.
    let source_dirs = [
        format!("{pyre_base}/pyre-object/src"),
        format!("{pyre_base}/pyre-interpreter/src"),
        // Optional builtins live in this crate; `should_lower_module`
        // admits `module::*` only when a matching source path is in
        // this census. Interpreter `module/mod.rs` currently contributes
        // the `module` root as well, but the moved graphs belong here.
        // The core translation leaves the crate out with its LLBC.
        #[cfg(feature = "pyre-module")]
        format!("{pyre_base}/pyre-module/src"),
    ];

    let mut source_paths = Vec::new();
    for dir in &source_dirs {
        source_paths.extend(collect_rs_files(dir));
    }

    // Include the canonical portal source so its module-qualified identity is
    // present in the analyzer manifest. Production configures the exact
    // `eval::eval_loop_jit` CallPath; there is no handler-level fallback.
    // Using the real portal preserves the dispatch loop that blackhole resume
    // needs to continue from a user bytecode PC.
    //
    // Single-file inclusion (not the whole `pyre-jit/src` tree)
    // because `eval_loop_jit` is the only function in pyre-jit that
    // belongs in the portal closure; the rest of pyre-jit
    // (codewriter, assembler, regalloc, etc.) is JIT infrastructure
    // that must NOT be analyzed as user code, and the orchestration
    // would inflate analysis time and risk pulling unrelated
    // helpers into `find_all_graphs(portal)` BFS.
    let eval_path = format!("{pyre_base}/pyre-jit/src/eval.rs");
    collect_single_file(&eval_path, &mut source_paths);

    // `materialize_virtual_from_rd` (`pyre-jit/src/eval.rs`) destructures
    // `majit_ir::RdVirtualInfo` enum variants whose named fields carry
    // primitive concretetypes (`kind: u8`, `descr_index: u32`, ...).
    // Without the enum declaration in the analyser source set the variant
    // arms surface as untyped, and the rtyper's exitswitch emission for
    // `match descr.kind { 0 => ..., 1 => ..., 2 => ..., }` falls back to
    // 'r' (Ref), which `flatten.rs`'s `insert_exits` rejects as
    // `switch exitswitch must be int`.  Single-file inclusion mirrors the
    // `pyre-jit/src/eval.rs` carve-out above: only the resoperation enum
    // declarations belong in the analyser closure, not the rest of
    // majit-ir which would inflate analysis time and pull JIT
    // infrastructure into the user-code BFS.
    let resoperation_path = format!("{repo_root}/majit/majit-ir/src/resoperation.rs");
    collect_single_file(&resoperation_path, &mut source_paths);

    (source_paths, source_dirs.len())
}

/// Same sorted recursive walk as `majit_translate::module_path::collect_rs_files`,
/// duplicated locally so `cache-restore` does not build-depend on `majit-translate`.
fn collect_rs_files(dir: &str) -> Vec<String> {
    let mut paths = Vec::new();
    collect_rs_files_into(std::path::Path::new(dir), &mut paths);
    paths
}

fn collect_rs_files_into(dir: &std::path::Path, paths: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        eprintln!(
            "[pyre-jit-trace build.rs] warning: cannot read {}",
            dir.display()
        );
        return;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files_into(&path, paths);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            paths.push(path.to_string_lossy().to_string());
        }
    }
}

/// Collect a single `.rs` file by absolute path, appending to the same
/// vec the directory walk fills.  Used to thread
/// `pyre-jit/src/eval.rs` (the portal canonical)
/// into the analysis without including the rest of pyre-jit's JIT
/// infrastructure (codewriter, assembler, regalloc, ...).
fn collect_single_file(path: &str, paths: &mut Vec<String>) {
    match std::fs::metadata(path) {
        Ok(_) => paths.push(path.to_string()),
        Err(e) => {
            eprintln!("[pyre-jit-trace build.rs] warning: cannot read {path}: {e}");
        }
    }
}

/// The pin and the `<platform>/<version>` layout live in
/// `scripts/install-charon.py` (`CHARON_VERSION_DEFAULT`,
/// `default_charon_dest`). This only checks that binary so a missing-LLBC
/// error can omit the install step when it is already there.
fn charon_install_present(repo_root: &std::path::Path) -> bool {
    let pin = repo_root.join("scripts").join("install-charon.py");
    let Ok(text) = std::fs::read_to_string(&pin) else {
        return false;
    };
    let Some(version) = text.lines().find_map(|line| {
        let line = line.trim();
        let rest = line.strip_prefix("CHARON_VERSION_DEFAULT = ")?;
        Some(rest.trim_matches('"').to_string())
    }) else {
        return false;
    };
    let version = std::env::var("CHARON_VERSION").unwrap_or(version);
    if let Some(dest) = std::env::var_os("CHARON_DEST") {
        return std::path::PathBuf::from(dest)
            .join(charon_exe_name())
            .exists();
    }
    let Some(platform) = platform_key(std::env::consts::OS, std::env::consts::ARCH) else {
        return false;
    };
    let shared = shared_build_dir(repo_root);
    shared
        .join("charon")
        .join(platform)
        .join(version)
        .join(charon_exe_name())
        .exists()
}

fn charon_exe_name() -> &'static str {
    if std::env::consts::OS == "windows" {
        "charon.exe"
    } else {
        "charon"
    }
}

/// Same rule as `scripts/llbc_extract.py` `shared_build_dir`: `PYRE_SHARED_BUILD`
/// if set, else `<repo>/../.pyre-build`.
fn shared_build_dir(repo_root: &std::path::Path) -> std::path::PathBuf {
    std::env::var_os("PYRE_SHARED_BUILD")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| repo_root.join("..").join(".pyre-build"))
}

/// Pre-flight the LLBC prerequisite, mirroring the resolution order in
/// `majit-translate` (`build_semantic_program_via_active_frontend`):
/// honour the `MAJIT_MIR_FRONTEND_LLBC` override, else require the
/// `LLBC_CRATES` artefacts under `target/<LLBC_SUBDIR>/`. `pyre-jit` contains
/// the exact `eval::eval_loop_jit` portal; `pyre-module`, in a build that
/// links it, holds optional builtin-module graphs so look_inside/elidable survive
/// the crate split.
///
/// When neither resolves, emit a clean, copy-pasteable bootstrap message
/// and fail the build *before* the worker spawns — so the contributor
/// sees the exact steps to run instead of a worker-thread panic buried
/// under the source-file dump.  Auto-running the bootstrap from here is
/// deliberately avoided: `scripts/extract-llbc.py` shells out to a nested
/// `cargo build`, which would block on the outer build's target-directory
/// lock (deadlock), and a build script that downloads a toolchain breaks
/// hermetic / offline / CI builds.
///
/// That ban does not cover the stamp comparison in `fail_if_llbc_stale`:
/// `scripts/extract-llbc.py --fingerprint` returns before `extract` runs and
/// only performs a `cargo metadata` walk plus `git ls-files`, so it starts no
/// nested build and takes no target-directory lock.
pub(super) fn preflight_llbc_or_fail() {
    // Explicit override: trust it and let the translator validate the
    // individual paths (its loader panics per-file with the bad path).
    if std::env::var_os("MAJIT_MIR_FRONTEND_LLBC")
        .map(|v| std::env::split_paths(&v).any(|p| !p.as_os_str().is_empty()))
        .unwrap_or(false)
    {
        return;
    }

    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let llbc_dir = repo_root.join("target").join(LLBC_SUBDIR);
    let mut missing: Vec<String> = LLBC_CRATES
        .iter()
        .map(|crate_name| format!("{crate_name}.ullbc"))
        .filter(|name| !llbc_dir.join(name).exists())
        .collect();
    // Cross-compiling additionally needs this target's layout sidecars:
    // Charon resolves struct layouts per target, and the artefacts above
    // carry the extraction host's.  Without them every descr field past the
    // first pointer names the wrong bytes on a target whose pointers are a
    // different width, which corrupts reads instead of failing.
    for name in llbc_layout_sidecars() {
        if !llbc_dir.join(&name).exists() {
            missing.push(name);
        }
    }
    if missing.is_empty() {
        // Present is not the same as current: the artefacts are frozen
        // snapshots and nothing above compares them to the sources they were
        // extracted from.
        fail_if_llbc_stale(&repo_root);
        return;
    }

    let charon_present = charon_install_present(&repo_root);

    // `cargo::error=` lines (no embedded newlines) surface in Cargo's
    // error summary on modern Cargo and fail the build on their own; the
    // framed stderr block below stays readable on every toolchain, and the
    // explicit non-zero exit is the belt-and-suspenders stop for a Cargo
    // too old to recognise `cargo::error`.
    println!(
        "cargo::error=pyre-jit codegen needs the Charon-extracted LLBC artefacts, but target/{LLBC_SUBDIR}/ is missing: {}",
        missing.join(", "),
    );
    if !charon_present {
        println!("cargo::error=Install charon (one-time): scripts/install-charon.py");
    }
    // Cross-compiling: the driver's default `LAYOUT_TARGETS` only covers
    // wasm32, so any other target's sidecars are produced only when the
    // extraction is told this target explicitly.  Advertise it (harmless but
    // redundant for wasm32).  The override must also list the sidecar paths,
    // since `MAJIT_MIR_FRONTEND_LLBC` is treated as the complete input set and
    // returns before the sidecar check above.
    let sidecars = llbc_layout_sidecars();
    let (extract_cmd, override_extra) = if sidecars.is_empty() {
        ("scripts/extract-llbc.py".to_string(), String::new())
    } else {
        let target = std::env::var("TARGET").unwrap_or_default();
        (
            format!("LLBC_LAYOUT_TARGETS={target} scripts/extract-llbc.py"),
            sidecars
                .iter()
                .map(|name| format!(":/abs/{name}"))
                .collect::<String>(),
        )
    };
    println!("cargo::error=Extract the LLBC: {extract_cmd}");

    // The install step is only needed when the charon binary is absent;
    // with it present the fix is the single extract command.
    let install_line = if charon_present {
        String::new()
    } else {
        "   scripts/install-charon.py                            # one-time\n".to_string()
    };
    eprintln!(
        "\n\
========================================================================\n\
 pyre-jit-trace: JIT codegen prerequisite missing\n\
------------------------------------------------------------------------\n\
 The Charon-extracted LLBC artefacts are required but were not found:\n\
{}\n\
 Bootstrap (run from the repo root):\n\
{}\
   {}\n\
\n\
 …or point the build at existing artefacts:\n\
   export MAJIT_MIR_FRONTEND_LLBC={}{}\n\
========================================================================\n",
        missing
            .iter()
            .map(|name| format!("   target/{LLBC_SUBDIR}/{name}"))
            .collect::<Vec<_>>()
            .join("\n"),
        install_line,
        extract_cmd,
        // Spelled from `LLBC_CRATES` because setting this override returns
        // before the mandatory-artefact check: an example short one artefact
        // is a working command that silently drops that crate's bodies.
        LLBC_CRATES
            .iter()
            .map(|crate_name| format!("/abs/{crate_name}.ullbc"))
            .collect::<Vec<_>>()
            .join(":"),
        override_extra,
    );

    std::process::exit(1);
}

/// Compare every `.ullbc` against the sources it was extracted from.
///
/// The prepass reads `target/llbc/*.ullbc`, never the Rust sources, so a field
/// inserted anywhere but last in a `#[repr(C)]` struct shifts every following
/// descr offset while the build stays green if the artefact is not
/// re-extracted. The existence test in `preflight_llbc_or_fail` cannot see
/// this. The cache key hashes the artefact bytes, not the interpreter sources,
/// so a source-only edit still hits the cache — this check is what refuses
/// that hit when the artefact is stale.
///
/// The oracle is the extractor's own stamp. The extraction engine already
/// skips a crate whose stamp still matches, so this is the comparison the
/// producer trusts, evaluated by the consumer.
///
/// `source=`, `external=` and `artefacts=` are stale gates. `closure=`
/// preserves the old whole-cargo-closure hash, but a mismatch there alone
/// warns: the artefact's declared inputs did not move, while a trait impl
/// outside its file table can still affect method resolution. The standalone
/// `--check` uses the same three-way verdict.
///
/// `artefacts=` is the only one of the four that describes an OUTPUT. The
/// input fields answer "would a fresh extraction write different bytes"; a
/// build killed part-way through a Charon write leaves a short artefact under
/// a stamp whose inputs have not moved, and all three answer "current" over
/// it. Comparing it here, rather than only in `--check`, is what keeps a plain
/// `cargo build` from consuming those bytes.
///
/// A stale artefact fails the build.  It was warning-only, on the argument
/// that the build still works for everything whose layout did not move; the
/// measured cost of that leniency is the opposite — a binary built over a
/// stale artefact reads the *old* layout while the sources say otherwise, so
/// every measurement taken from it describes code that is not in the tree, and
/// the warning scrolls past inside `target/*/build/*/output` where nobody
/// reads it.  `PYRE_LLBC_STRICT=0` demotes it back to a warning for a
/// deliberately-stale working build, and `PYRE_LLBC_SKIP_FINGERPRINT_CHECK`
/// skips the comparison entirely.
///
/// `PYRE_LLBC_SKIP_FINGERPRINT_CHECK=1` opts out entirely — announcing that it
/// did, so opting out and passing stay distinguishable.  Both take exactly
/// `1`, any other value is reported rather than ignored, and setting both is
/// refused; see `llbc_fingerprint::freshness_policy` for why that is a
/// contradiction and not a precedence question.
///
/// Three outcomes per crate, on two channels: **fresh** is silent, **stale**
/// errors (or warns with strict mode disabled), and **unknown** — unreadable stamp, or an
/// oracle that did not answer — warns without ever being promoted.  Keeping
/// unknown off the silent channel is the point: otherwise "no warning" means
/// both *checked and current* and *nobody checked*, and a reader cannot tell
/// which build they got.  Cf. the same conflation in `llbc_extract.py`'s
/// direct-invocation no-op.
fn fail_if_llbc_stale(repo_root: &std::path::Path) {
    println!("cargo::rerun-if-env-changed=PYRE_LLBC_STRICT");
    println!("cargo::rerun-if-env-changed=PYRE_LLBC_SKIP_FINGERPRINT_CHECK");
    // A non-UTF8 value is not `1`, so lossy conversion lands it in the
    // unrecognised arm and it is reported rather than read as unset.
    let strict_var =
        std::env::var_os("PYRE_LLBC_STRICT").map(|value| value.to_string_lossy().into_owned());
    let skip_var = std::env::var_os("PYRE_LLBC_SKIP_FINGERPRINT_CHECK")
        .map(|value| value.to_string_lossy().into_owned());
    let policy = freshness_policy(strict_var.as_deref(), skip_var.as_deref());
    let policy_directive = match policy.mode {
        FreshnessMode::Refuse => "cargo::error",
        _ => "cargo::warning",
    };
    for line in &policy.diagnostics {
        println!("{policy_directive}={line}");
    }
    match policy.mode {
        // Both switches set. Refuse rather than pick one: see `freshness_policy`.
        FreshnessMode::Refuse => std::process::exit(1),
        FreshnessMode::Skip => return,
        FreshnessMode::Warn | FreshnessMode::Strict => {}
    }
    let driver = repo_root.join("scripts").join("extract-llbc.py");
    if !driver.is_file() {
        // An oracle that cannot be found cannot answer, which is the unknown
        // case — not the fresh one — and returning quietly here would spell
        // "nobody checked" exactly like "checked and current" for every crate
        // at once.  The checkouts this fires in (a vendored tree, a source
        // archive, a partial clone) did not set
        // `PYRE_LLBC_SKIP_FINGERPRINT_CHECK`, so they get an acknowledgement
        // rather than silence.  One line, and the exit status is untouched:
        // failing here would break the builds the fallback exists for.
        println!(
            "cargo::warning=LLBC FRESHNESS UNKNOWN: no crate was checked \
             (scripts/extract-llbc.py is not present); the artefacts in target/llbc may or may \
             not match the current sources"
        );
        return;
    }
    let llbc_dir = repo_root.join("target").join(LLBC_SUBDIR);
    // `(crate, field, recorded, current)`. One crate can be stale on both
    // fields, and which one moved is the difference between "your own sources
    // changed" and "a dependency in another checkout changed".
    let mut stale: Vec<(&str, &'static str, String, String)> = Vec::new();
    let mut closure_warnings: Vec<&str> = Vec::new();
    // Freshness has THREE outcomes, and the third used to be spelled the same
    // way as "fresh": silence.  A crate whose stamp is unreadable, or whose
    // oracle does not answer, is *unknown* — and "nobody checked" is not a
    // licence to read its field offsets, it is the absence of the check that
    // would grant one.
    let mut unknown: Vec<(&str, &'static str)> = Vec::new();
    // The machine that ran the extraction, so this is the machine running the
    // build script -- not `CARGO_CFG_TARGET_*`, which names what is being built
    // FOR: a wasm or cross build legitimately reads this host's artefacts.
    let host_platform = platform_key(std::env::consts::OS, std::env::consts::ARCH);
    let mut checks = Vec::new();
    // Native consumer vs stamp `features=` for interpreter/module only.
    // `--check` still replays stamp `features=`; this xor is the consumer
    // gate that replay cannot be. wasm32 stays without cpyext, and the
    // shared host artefact still names it in `features=` because native
    // extraction follows `pypyoption.py working_modules`.
    let mut cpyext_mismatches: Vec<(&str, String, bool)> = Vec::new();
    let consumer_cpyext = std::env::var_os("CARGO_FEATURE_CPYEXT").is_some();
    let wasm_target = std::env::var("CARGO_CFG_TARGET_ARCH")
        .map(|arch| arch == "wasm32")
        .unwrap_or(false);
    for &crate_name in LLBC_CRATES {
        // An absent artefact is the bootstrap case, already reported by the
        // prepass; only an artefact that EXISTS can be silently trusted, so
        // only that case is worth calling unknown.
        let artefact_exists = llbc_dir.join(format!("{crate_name}.ullbc")).is_file();
        let stamp_path = llbc_dir.join(format!("{crate_name}.ullbc.fingerprint"));
        let Ok(stamp) = std::fs::read_to_string(&stamp_path) else {
            if artefact_exists {
                unknown.push((crate_name, "no .fingerprint stamp beside the artefact"));
            }
            continue;
        };
        let Some(recorded_source) = stamp_field(&stamp, "source=") else {
            unknown.push((crate_name, "stamp carries no source= line"));
            continue;
        };
        let Some(recorded_closure) = stamp_field(&stamp, "closure=") else {
            unknown.push((crate_name, "stamp carries no closure= line"));
            continue;
        };
        // Required, not defaulted: an empty `external=` is a positive claim
        // that nothing outside the repository was folded in, and a stamp too
        // old to carry the field never made it.
        let Some(recorded_external) = stamp_field(&stamp, "external=") else {
            unknown.push((crate_name, "stamp carries no external= line"));
            continue;
        };
        // Required for the same reason, and the only field here that describes
        // what is IN `target/llbc` rather than what went into it.  A stamp too
        // old to carry it cannot answer whether these are still the bytes
        // extraction wrote, and "nobody checked" is not a licence to read
        // their offsets.
        let Some(recorded_artefacts) = stamp_field(&stamp, "artefacts=") else {
            unknown.push((crate_name, "stamp carries no artefacts= line"));
            continue;
        };
        let Some(recorded_platform) = stamp_field(&stamp, "platform=") else {
            unknown.push((crate_name, "stamp carries no platform= line"));
            continue;
        };
        // Declining to compare this field must not cost the comparisons below.
        if let Some(host_platform) = host_platform
            && recorded_platform != host_platform
        {
            stale.push((
                crate_name,
                "platform",
                recorded_platform,
                host_platform.to_string(),
            ));
            continue;
        }
        let features = stamp_field(&stamp, "features=").unwrap_or_default();
        if !wasm_target && matches!(crate_name, "pyre-interpreter" | "pyre-module") {
            let stamp_cpyext = features.split(',').any(|f| f.trim() == "cpyext");
            if stamp_cpyext != consumer_cpyext {
                cpyext_mismatches.push((crate_name, features.clone(), stamp_cpyext));
            }
        }
        let layout_targets = stamp_field(&stamp, "layout_targets=").unwrap_or_default();
        checks.push((
            fingerprint_oracle::OracleRequest {
                crate_name,
                features,
                layout_targets,
            },
            FingerprintFields {
                source: recorded_source,
                closure: recorded_closure,
                external: recorded_external,
                artefacts: recorded_artefacts,
            },
        ));
    }
    if !cpyext_mismatches.is_empty() {
        let extract_features = if consumer_cpyext {
            "dynasm,cpyext"
        } else {
            "dynasm"
        };
        for (crate_name, features, stamp_cpyext) in &cpyext_mismatches {
            let stamp_side = if *stamp_cpyext { "contains" } else { "lacks" };
            let build_side = if consumer_cpyext {
                "sets"
            } else {
                "does not set"
            };
            println!(
                "cargo::error=LLBC FEATURE MISMATCH: {crate_name}.ullbc stamp \
                 features={features} {stamp_side} cpyext, this build {build_side} \
                 CARGO_FEATURE_CPYEXT"
            );
        }
        println!(
            "cargo::error=re-extract with: CARGO_FEATURES={extract_features} \
             python3 scripts/extract-llbc.py --force pyre-interpreter pyre-module"
        );
        std::process::exit(1);
    }
    let requests: Vec<_> = checks.iter().map(|(request, _)| request.clone()).collect();
    let currents =
        fingerprint_oracle::current_fingerprints(repo_root, &driver, &llbc_dir, &requests);
    for ((request, recorded), current) in checks.into_iter().zip(currents) {
        let crate_name = request.crate_name;
        let FingerprintFields {
            source: recorded_source,
            closure: recorded_closure,
            external: recorded_external,
            artefacts: recorded_artefacts,
        } = recorded;
        let Some(current) = current else {
            unknown.push((crate_name, "the fingerprint oracle did not answer"));
            continue;
        };
        let source_matches = recorded_source == current.source;
        if !source_matches {
            stale.push((crate_name, "source", recorded_source, current.source));
        }
        if recorded_external != current.external {
            stale.push((crate_name, "external", recorded_external, current.external));
        }
        if recorded_artefacts != current.artefacts {
            stale.push((
                crate_name,
                "artefacts",
                recorded_artefacts,
                current.artefacts,
            ));
        }
        if source_matches && recorded_closure != current.closure {
            closure_warnings.push(crate_name);
        }
    }
    // Reported as a warning and never promoted by `PYRE_LLBC_STRICT`: the
    // documented contract is that an unavailable oracle must not break offline,
    // hermetic or vendored builds, and failing here would break exactly the
    // builds the fallback exists for.  Saying so costs one line and removes the
    // ambiguity.  `PYRE_LLBC_SKIP_FINGERPRINT_CHECK` acknowledges and silences.
    for (crate_name, reason) in &unknown {
        println!(
            "cargo::warning=LLBC FRESHNESS UNKNOWN: {crate_name}.ullbc was not checked \
             ({reason}); it may or may not match the current sources"
        );
    }
    for crate_name in &closure_warnings {
        println!(
            "cargo::warning=LLBC CLOSURE MOVED: {crate_name}.ullbc's declared inputs are \
             unchanged, but something else in its dependency closure moved; if a trait impl \
             or proc macro changed, re-extract"
        );
    }
    if stale.is_empty() {
        return;
    }
    // The directive string is the only difference between the two modes, so it
    // is chosen once and the same lines go through it.  `cargo::warning=` and
    // `cargo::error=` each carry a single line with no embedded newline.
    let strict = policy.mode == FreshnessMode::Strict;
    let directive = if strict {
        "cargo::error"
    } else {
        "cargo::warning"
    };
    for (crate_name, field, recorded, current) in &stale {
        // Both sides are a per-file list, so printing them the way a digest is
        // printed would put kilobytes on one cargo line and still not say
        // which file moved.  `--check` renders that with `artefact_diff`.
        if *field == "artefacts" {
            println!(
                "{directive}=LLBC STALE: {crate_name}.ullbc, or a layout sidecar beside it, is \
                 not the bytes its stamp was written over; run \
                 `python3 scripts/extract-llbc.py --check` for which file and how it differs"
            );
            continue;
        }
        // The other fields are hashes of the tree; `platform` is not.
        let subject = if *field == "platform" {
            "this build is"
        } else {
            "the tree now has"
        };
        println!(
            "{directive}=LLBC STALE: {crate_name}.ullbc was extracted at {field}={recorded}, \
             {subject} {field}={current}"
        );
    }
    // Deduplicated: a crate stale on both fields contributed two lines above,
    // and the re-extraction takes it once.
    let mut stale_crates: Vec<&str> = Vec::new();
    for &(crate_name, ..) in &stale {
        if !stale_crates.contains(&crate_name) {
            stale_crates.push(crate_name);
        }
    }
    let crates = stale_crates.join(" ");
    println!(
        "{directive}=Field offsets read out of these artefacts may name the wrong bytes; \
         re-extract with: python3 scripts/extract-llbc.py {crates}"
    );
    if strict {
        std::process::exit(1);
    }
}

pub(super) fn emit_rerun_directives(repo_root: &str, source_paths: &[String]) {
    for path in source_paths {
        println!("cargo::rerun-if-changed={path}");
    }
    let inputs = codegen_cache::discover(
        std::path::Path::new(repo_root),
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")),
    );
    for rel in &inputs.src_trees {
        emit_rerun_if_changed_recursive(&format!("{repo_root}/{rel}"));
    }
    for rel in inputs.extra_files.iter().chain(&inputs.manifests) {
        println!("cargo::rerun-if-changed={repo_root}/{rel}");
    }
    // Neither reaches `codegen_cache_key` -- they choose where the cache lives
    // and how much of it is kept, not what it contains -- but cargo still has
    // to re-run this script when they move so the outputs land in, and are
    // pruned against, the directory now in force.
    println!("cargo::rerun-if-env-changed={CODEGEN_CACHE_DIR_ENV}");
    println!("cargo::rerun-if-env-changed={PEAK_RSS_BUDGET_ENV}");
    println!("cargo::rerun-if-env-changed=CI");
    println!("cargo::rerun-if-env-changed=PYRE_SHARED_BUILD");
    println!("cargo::rerun-if-env-changed={CODEGEN_CACHE_ENTRIES_ENV}");
    println!("cargo::rerun-if-env-changed=MAJIT_RTYPER_VERBOSE");
    println!("cargo::rerun-if-env-changed=MAJIT_CALLEE_CENSUS");
    println!("cargo::rerun-if-env-changed=MAJIT_CALLEE_CENSUS_ROWS");
    println!("cargo::rerun-if-env-changed=MAJIT_FIELD_MINT_TRACE");
    println!("cargo::rerun-if-env-changed=MAJIT_STRUCT_LAYOUT_CENSUS");
    println!("cargo::rerun-if-env-changed={DETERMINISM_CHECK_ENV}");
    for &(runtime_name, _) in ENGINE_ENV_ALIASES {
        println!("cargo::rerun-if-env-changed={runtime_name}");
    }
    // Re-runs this script without changing anything it hashes. That is the
    // only way to exercise `DeterminismCheck::AgainstCache`, which needs two
    // runs at the *same* cache key: with the gate value held constant Cargo
    // considers the script fresh and skips the second run, and any input edit
    // that would force one also rekeys the cache and leaves nothing to
    // compare against. Deliberately absent from `codegen_cache_key`.
    println!("cargo::rerun-if-env-changed={DETERMINISM_NONCE_ENV}");
    for key in LOWERING_GATE_ENV {
        println!("cargo::rerun-if-env-changed={key}");
    }
    // The mir-frontend analysis derives `jit_trace_gen.rs` from
    // the workspace LLBC artefacts or the `MAJIT_MIR_FRONTEND_LLBC`
    // override. Track both so re-extracting LLBC or repointing the override
    // invalidates Cargo's build-script cache and our content cache key.
    println!("cargo::rerun-if-env-changed=MAJIT_FNADDR_BOOTSTRAP");
    println!("cargo::rerun-if-env-changed=MAJIT_MIR_FRONTEND_LLBC");
    if let Some(paths) = std::env::var_os("MAJIT_MIR_FRONTEND_LLBC") {
        for path in std::env::split_paths(&paths) {
            if !path.as_os_str().is_empty() {
                println!("cargo::rerun-if-changed={}", path.display());
            }
        }
    }
    // Derived from `LLBC_CRATES` rather than repeated: a crate added there is a
    // production input, and a copy of the list that missed it would let cargo
    // skip this script after that artefact alone changed.
    for crate_name in LLBC_CRATES {
        println!("cargo::rerun-if-changed={repo_root}/target/{LLBC_SUBDIR}/{crate_name}.ullbc");
    }
    for sidecar in llbc_layout_sidecars() {
        println!("cargo::rerun-if-changed={repo_root}/target/{LLBC_SUBDIR}/{sidecar}");
    }
}

/// Same predicate as `majit_translate::layout::is_cross_target`, inlined so
/// `cache-restore` does not build-depend on `majit-translate`.
fn is_cross_target(target: &str, host: &str) -> bool {
    !target.is_empty() && target != host
}

/// Same naming convention as `majit_translate::layout::layout_sidecar_filename`,
/// inlined so `cache-restore` does not build-depend on `majit-translate`.
fn layout_sidecar_filename(crate_stem: &str, target: &str) -> String {
    format!("{crate_stem}.{target}.layouts.ullbc")
}

/// Layout-sidecar artefact names this build consumes, empty for a native
/// build.
///
/// `scripts/extract-llbc.py` re-extracts each crate for every cross target
/// and reduces the result to its `type_decls`. Each host artefact reads
/// its own sidecar (`<crate>.ullbc` pairs with
/// `<crate>.{target}.layouts.ullbc`). `pyre-jit` is always in the set: the
/// prepass lowers pyre-jit bodies for the target and those bodies read
/// pyre-jit's own type layouts. `pyre-module` follows `LLBC_CRATES`
/// (`cfg(feature = "pyre-module")`).
pub(super) fn llbc_layout_sidecars() -> Vec<String> {
    let target = std::env::var("TARGET").unwrap_or_default();
    let host = std::env::var("HOST").unwrap_or_default();
    if !is_cross_target(&target, &host) {
        return Vec::new();
    }
    LLBC_CRATES
        .iter()
        .copied()
        .map(|crate_name| layout_sidecar_filename(crate_name, &target))
        .collect()
}

/// The cache sits in the machine-wide shared dir (`<shared>/jit-trace-cache`)
/// so `cargo clean` does not drop it; CI keeps it under `target/`.
/// `codegen_cache_key` folds HOST, TARGET, the `pyre-module` feature, the
/// translator sources and the LLBC content, so an entry is only served to a
/// configuration whose prepass would write the same outputs.
/// The cache root when several checkouts share one directory, or `None` for the
/// per-worktree default (`target/pyre-jit-trace-cache`, used when `CI` is set).
///
/// Sharing is sound because `codegen_cache_key` derives the key from content
/// alone -- translator sources, `Cargo.lock`, the rustc version string, the
/// LLBC inputs -- and from repo-relative paths, so an entry stored by one
/// checkout is legible to every other on the same sources and artefacts. The
/// store is already safe to race on: it stages into a pid-suffixed sibling
/// and renames, and concedes without error when another process got there
/// first.
///
/// What that buys is capacity, not (usually) deduplication. Checkouts on
/// different branches disagree on the key -- twelve of them held 77 distinct
/// keys with none in common -- because the extracted LLBC alone differs
/// wherever the interpreter does. Two checkouts of the same tree now share
/// an entry: the key uses repo-relative paths. The remaining win of the
/// shared pool is that one LRU hands its slots to whichever checkouts are
/// building, instead of every idle one holding a local quota that nothing
/// is going to ask for.
///
/// Deliberately absent from `codegen_cache_key`: keying on where the cache
/// lives would give each worktree its own key again and defeat the point.
fn codegen_cache_shared_base(repo_root: &str) -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os(CODEGEN_CACHE_DIR_ENV)
        && !dir.is_empty()
    {
        return Some(std::path::PathBuf::from(dir));
    }
    if std::env::var_os("CI").is_some_and(|v| !v.is_empty()) {
        return None;
    }
    Some(shared_build_dir(std::path::Path::new(repo_root)).join("jit-trace-cache"))
}

fn codegen_cache_base(repo_root: &str) -> std::path::PathBuf {
    codegen_cache_shared_base(repo_root)
        .unwrap_or_else(|| std::path::Path::new(repo_root).join("target/pyre-jit-trace-cache"))
}

fn codegen_cache_max_entries(repo_root: &str) -> usize {
    if let Some(n) = std::env::var(CODEGEN_CACHE_ENTRIES_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        return n.max(1);
    }
    if codegen_cache_shared_base(repo_root).is_some() {
        CODEGEN_CACHE_MAX_ENTRIES_SHARED
    } else {
        CODEGEN_CACHE_MAX_ENTRIES_LOCAL
    }
}

/// Whether nothing under `version` has been used for `age`.
///
/// Reads each entry's `.last-used` marker, which a restore rewrites, and falls
/// back to the entry's own mtime; the newest of them dates the version.
fn codegen_cache_version_idle(version: &std::path::Path, age: std::time::Duration) -> bool {
    let newest = std::fs::read_dir(version)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            std::fs::metadata(entry.path().join(CODEGEN_CACHE_USED_MARKER))
                .or_else(|_| entry.metadata())
                .and_then(|meta| meta.modified())
                .ok()
        })
        .max();
    let stamp = match newest.or_else(|| {
        std::fs::metadata(version)
            .and_then(|meta| meta.modified())
            .ok()
    }) {
        Some(stamp) => stamp,
        // No readable timestamp: leave it alone rather than guess it is dead.
        None => return false,
    };
    stamp.elapsed().map(|since| since > age).unwrap_or(false)
}

pub(super) fn codegen_cache_dir(repo_root: &str, cache_key: &str) -> std::path::PathBuf {
    codegen_cache_base(repo_root)
        .join(CODEGEN_CACHE_VERSION)
        .join(cache_key)
}

/// Record that `cache_dir` was used, so [`prune_codegen_cache`] evicts by last
/// use rather than by creation: a configuration built daily but keyed long ago
/// would otherwise be dropped ahead of one-off keys minted by a source edit.
pub(super) fn touch_codegen_cache_entry(cache_dir: &std::path::Path) {
    let _ = std::fs::write(cache_dir.join(CODEGEN_CACHE_USED_MARKER), b"");
}

/// Drop entries beyond [`codegen_cache_max_entries`], least recently used
/// first, along with any directory left by an earlier `CODEGEN_CACHE_VERSION`.
/// Every distinct (target, profile, feature set, build-script binary, LLBC
/// content) combination mints a key and nothing removed them before, so the
/// directory grew without bound — 110 entries / 682 MB in one worktree.
///
/// Best effort throughout: a concurrent build whose entry is removed
/// mid-restore re-runs the prepass, because `restore_codegen_cache` copies
/// every output or reports failure — it never serves a partial set.
pub(super) fn prune_codegen_cache(repo_root: &str, keep: &std::path::Path) {
    let base = codegen_cache_base(repo_root);
    let shared = codegen_cache_shared_base(repo_root).is_some();
    if let Ok(versions) = std::fs::read_dir(&base) {
        for version in versions.flatten() {
            if version.file_name() == std::ffi::OsStr::new(CODEGEN_CACHE_VERSION) {
                continue;
            }
            // A worktree-local cache has one owner, so every other version is
            // this checkout's own leftovers and goes immediately. A shared one
            // is also read by checkouts sitting at commits whose version is
            // live *for them*: deleting it there would have each worktree
            // wiping the others' cache on every build. Wait for it to go
            // untouched instead.
            if shared && !codegen_cache_version_idle(&version.path(), CODEGEN_CACHE_STALE_VERSION) {
                continue;
            }
            let _ = std::fs::remove_dir_all(version.path());
        }
    }
    let Ok(entries) = std::fs::read_dir(base.join(CODEGEN_CACHE_VERSION)) else {
        return;
    };
    let mut by_last_use: Vec<(std::time::SystemTime, std::path::PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        // `store_codegen_cache` stages into a dot-prefixed sibling before its
        // rename; leaving those alone keeps a concurrent store intact.
        if path == keep || !path.is_dir() || entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let last_use = std::fs::metadata(path.join(CODEGEN_CACHE_USED_MARKER))
            .or_else(|_| std::fs::metadata(&path))
            .and_then(|meta| meta.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        by_last_use.push((last_use, path));
    }
    by_last_use.sort_by_key(|item| std::cmp::Reverse(item.0));
    // `keep` is excluded above and occupies one of the retained slots.
    let retained = codegen_cache_max_entries(repo_root).saturating_sub(1);
    for (_, path) in by_last_use.into_iter().skip(retained) {
        let _ = std::fs::remove_dir_all(path);
    }
}

pub(super) fn restore_codegen_cache(cache_dir: &std::path::Path, out_dir: &str) -> bool {
    if !CODEGEN_OUTPUTS
        .iter()
        .all(|name| cache_dir.join(name).is_file())
    {
        return false;
    }
    let decline_census = if decline_log_mode() == DeclineLogMode::Counters {
        let census_path = cache_dir.join(DECLINE_CENSUS_FILE);
        match std::fs::read_to_string(&census_path) {
            Ok(census) => Some(census),
            Err(e) => {
                eprintln!(
                    "[pyre-jit-trace build.rs] warning: cache restore failed for {}: {e}",
                    census_path.display()
                );
                return false;
            }
        }
    } else {
        None
    };
    for name in CODEGEN_OUTPUTS {
        let src = cache_dir.join(name);
        let dst = std::path::Path::new(out_dir).join(name);
        if let Err(e) = std::fs::copy(&src, &dst) {
            eprintln!(
                "[pyre-jit-trace build.rs] warning: cache restore failed for {}: {e}",
                src.display()
            );
            return false;
        }
    }
    if let Some(census) = decline_census {
        eprint!("{census}");
    }
    true
}

pub(super) fn codegen_cache_key(
    manifest_dir: &str,
    repo_root: &str,
    source_paths: &[String],
) -> String {
    let mut h = CacheHasher::new();
    let repo_root = std::path::Path::new(repo_root);
    h.write_str(CODEGEN_CACHE_VERSION);
    // Only what the prepass reads. HOST and TARGET select the layout
    // sidecars and the target word size (`CARGO_CFG_TARGET_*` is a function
    // of TARGET); `pyre-module` selects the LLBC crate set and the sampled
    // wrappers, `sandbox` reaches the interpreter this script links, and
    // `cpyext` is the same cfg inside those graphs (`pypyoption.py
    // working_modules`). PROFILE, OPT_LEVEL, the backend features, and
    // `prepass` vs `cache-restore` leave the outputs unchanged, so profiles,
    // backends, and restore-only builds of one tree share an entry.
    for key in [
        "HOST",
        "TARGET",
        "CARGO_FEATURE_PYRE_MODULE",
        "CARGO_FEATURE_SANDBOX",
        "CARGO_FEATURE_CPYEXT",
    ] {
        h.write_str(key);
        h.write_os(std::env::var_os(key));
    }
    h.write_os(std::env::var_os("MAJIT_MIR_FRONTEND_LLBC"));
    for key in LOWERING_GATE_ENV {
        h.write_str(key);
        h.write_os(std::env::var_os(key));
    }

    // Hash the sources the prepass actually reads, not every workspace crate
    // the build-script binary happens to link. A walk of `majit/*/src` and
    // `pyre/*/src` rekeyed the cache on a `majit-gc` comment and re-ran the
    // analysis over unchanged LLBC. Interpreter/object/jit bodies reach the
    // prepass only through the artefacts `hash_llbc_inputs` hashes;
    // `fail_if_llbc_stale` refuses a source/artefact mismatch before the
    // key is consulted.
    //
    // `scripts/llbc_extract.py` `publication_key` SHA-256s the same
    // translator `src` trees (`majit-translate` / `majit-jitcode` /
    // `majit-ir` / `majit-charon-reader`) plus this `build/` directory, so
    // a generator edit rekeys the fnaddr publication as well as this cache.
    //
    // Hash sources rather than the build-script executable's bytes. The
    // binary is not reproducible: recompiling it from unchanged sources —
    // which `cargo clean`, a fresh `CARGO_TARGET_DIR`, or a touched
    // `build.rs` all force — yields different bytes, so keying on them
    // rekeyed the cache on almost every build. `Cargo.lock` covers external
    // crate versions (`rustpython-compiler-core`, serde, bincode); the
    // compiler version string covers a toolchain that changes a type layout.
    hash_file_content(&mut h, repo_root, &repo_root.join("Cargo.lock"));
    h.write_str(&rustc_version_string());
    hash_file_content(
        &mut h,
        repo_root,
        &std::path::Path::new(manifest_dir).join("build.rs"),
    );
    // The whole `build/` directory, not `build.rs` alone. This prepass lives
    // in `build/prepass.rs` and `build/cache_restore.rs`, `#[path]`-included
    // by that wrapper rather than sitting under `src/`, so neither the line
    // above nor the discovered trees reach their bytes. Editing either
    // recompiles the build script and makes Cargo rerun it -- and then an
    // unchanged key would restore the previous generated tables over the ones
    // the rerun just wrote. Hashing the directory covers every module under
    // `build/`.
    hash_rs_dir_content(
        &mut h,
        repo_root,
        &std::path::Path::new(manifest_dir).join("build"),
    );
    let inputs = codegen_cache::discover(repo_root, std::path::Path::new(manifest_dir));
    for rel in &inputs.src_trees {
        hash_rs_dir_content(&mut h, repo_root, &repo_root.join(rel));
    }
    for rel in inputs.extra_files.iter().chain(&inputs.manifests) {
        hash_file_content(&mut h, repo_root, &repo_root.join(rel));
    }

    // Paths only. The analyzer derives `module_path` from the filename; the
    // graph bodies come from LLBC. Hashing contents here re-ran the prepass
    // on every interpreter edit even when the artefact was unchanged.
    // Repo-relative so two checkouts of the same tree share a key.
    let mut rel_sources: Vec<String> = source_paths
        .iter()
        .map(|path| codegen_cache::repo_relative(repo_root, std::path::Path::new(path)))
        .collect();
    rel_sources.sort();
    h.write_str("source-paths");
    for path in &rel_sources {
        h.write_str(path);
    }
    hash_llbc_inputs(&mut h, repo_root);

    format!("{:016x}", h.finish())
}

/// `rustc -vV`, so a toolchain upgrade that changes codegen or a type layout
/// rekeys the cache. Falls back to a marker when the compiler cannot be run —
/// a missing string only makes the key coarser, never staler, because every
/// other input is still hashed.
fn rustc_version_string() -> String {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    std::process::Command::new(rustc)
        .arg("-vV")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
        .unwrap_or_else(|| "rustc-version-unavailable".to_string())
}

fn hash_llbc_inputs(h: &mut CacheHasher, repo_root: &std::path::Path) {
    // Hash the LLBC by a single forward pass that drops span line/col,
    // `files[].contents`, and `dest_file`. Those move when a comment is
    // edited or the checkout path changes, and hashing the raw JSON
    // re-ran the prepass over an unchanged translation. `source_text`
    // stays in the feed (the translator reads `static mut` off it).
    // Extract does not run this pass: it must not rescan the artefact.
    // The `.ullbc` set is ~660 MB; the read plus this walk is still
    // seconds, next to the tens of seconds of analysis it gates.
    if let Some(paths) = std::env::var_os("MAJIT_MIR_FRONTEND_LLBC") {
        for path in std::env::split_paths(&paths) {
            if !path.as_os_str().is_empty() {
                hash_ullbc_file(h, repo_root, &path);
            }
        }
        return;
    }
    // Same single source of truth as `emit_rerun_directives`: a crate missing
    // from this hash keys the codegen cache on a stale snapshot of it.
    for crate_name in LLBC_CRATES {
        hash_ullbc_file(
            h,
            repo_root,
            &repo_root
                .join("target")
                .join(LLBC_SUBDIR)
                .join(format!("{crate_name}.ullbc")),
        );
    }
    // Cross-target sidecars are build inputs too: they supply the target field
    // offsets `auto_discover_workspace_llbc_paths` merges in.  Without them in
    // the key, regenerating a sidecar (same Rust sources, same target — e.g.
    // after fixing the extraction flags) leaves the key unchanged, so
    // `restore_codegen_cache` would serve the descrs built from the old
    // offsets.  Empty on a native build.
    for sidecar in llbc_layout_sidecars() {
        hash_ullbc_file(
            h,
            repo_root,
            &repo_root.join("target").join(LLBC_SUBDIR).join(&sidecar),
        );
    }
}

fn hash_ullbc_file(h: &mut CacheHasher, repo_root: &std::path::Path, path: &std::path::Path) {
    h.write_str(&codegen_cache::repo_relative(repo_root, path));
    let Ok(file) = std::fs::File::open(path) else {
        h.write_str("missing");
        return;
    };
    // SAFETY: the artefact is published by rename — llbc_extract.py
    // (via extract-llbc.py) and the LLBC store both write a sibling
    // temp file and `os.replace` it — so a mapped file is never
    // truncated or rewritten while a reader holds it
    let Ok(map) = (unsafe { memmap2::Mmap::map(&file) }) else {
        h.write_str("missing");
        return;
    };
    #[cfg(unix)]
    let _ = map.advise(memmap2::Advice::Sequential);
    h.write_str("semantic");
    ullbc_semantic::feed_semantic_ullbc(&map[..], &mut |chunk| h.write_bytes(chunk));
    #[cfg(unix)]
    {
        // SAFETY: `&map[..]` borrow has ended, the mapping is read-only, and
        // `.ullbc` artefacts are published atomically via rename, so
        // `MADV_DONTNEED` only drops clean page-table entries from RSS.
        unsafe {
            let _ = map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
        }
    }
}

fn hash_rs_dir_content(h: &mut CacheHasher, repo_root: &std::path::Path, dir: &std::path::Path) {
    let mut paths = Vec::new();
    for entry in WalkDir::new(dir) {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() || entry.path().extension().is_none_or(|ext| ext != "rs") {
            continue;
        }
        paths.push(entry.path().to_path_buf());
    }
    paths.sort();
    for path in paths {
        hash_file_content(h, repo_root, &path);
    }
}

fn hash_file_content(h: &mut CacheHasher, repo_root: &std::path::Path, path: &std::path::Path) {
    h.write_str(&codegen_cache::repo_relative(repo_root, path));
    let Ok(mut file) = std::fs::File::open(path) else {
        h.write_str("missing");
        return;
    };
    h.write_str("content");
    let mut buf = [0_u8; 64 * 1024];
    loop {
        match std::io::Read::read(&mut file, &mut buf) {
            Ok(0) => break,
            Ok(n) => h.write_bytes(&buf[..n]),
            Err(e) => {
                h.write_str("read-error");
                h.write_str(&e.to_string());
                break;
            }
        }
    }
}

/// Length-prefixed hashing wrapper over the std hasher.
///
/// `DefaultHasher` is fixed-key SipHash: deterministic within a given Rust
/// toolchain (no per-process seed), which is all the cache needs — a key
/// produced by one build matches the same build's stored entry. std does
/// not promise the algorithm is stable across Rust releases, so a toolchain
/// upgrade changes every key; that is fine here (a miss just regenerates,
/// and `rustc_version_string` is already in the key, so a toolchain
/// bump rekeys regardless). Inputs are length-prefixed so adjacent fields
/// cannot run together: `("ab", "c")` and `("a", "bc")` hash differently.
struct CacheHasher(std::collections::hash_map::DefaultHasher);

impl CacheHasher {
    fn new() -> Self {
        Self(std::collections::hash_map::DefaultHasher::new())
    }

    fn finish(&self) -> u64 {
        std::hash::Hasher::finish(&self.0)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        // Fixed-width length prefix, then the payload — the prefix frames
        // the byte run so concatenation stays unambiguous.
        std::hash::Hasher::write_u64(&mut self.0, bytes.len() as u64);
        std::hash::Hasher::write(&mut self.0, bytes);
    }

    fn write_str(&mut self, value: &str) {
        self.write_bytes(value.as_bytes());
    }

    fn write_os(&mut self, value: Option<std::ffi::OsString>) {
        match value {
            Some(value) => self.write_str(&value.to_string_lossy()),
            None => self.write_str("<unset>"),
        }
    }
}

fn emit_rerun_if_changed_recursive(dir: &str) {
    for entry in WalkDir::new(dir) {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() || entry.path().extension().is_none_or(|ext| ext != "rs") {
            continue;
        }
        println!("cargo::rerun-if-changed={}", entry.path().display());
    }
}
