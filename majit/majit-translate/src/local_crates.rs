//! Local-crate and harvested foreign-body alias roots for symbolic `CallPath`
//! resolution.
//!
//! RPython needs nothing like this: `Bookkeeper.getdesc`
//! (`bookkeeper.py`) keys `FunctionDesc`s by function-object
//! identity, so a callable has one identity regardless of the import
//! spelling. pyre resolves symbolic paths extracted from LLBC, where a
//! cross-crate callsite spells the callee with its crate name
//! (`somecrate::io::output_flush`) while the graph registers under
//! module-relative spellings — so every *local* (LLBC-extracted) crate
//! name must be an alias root on both the registration side
//! (`free_function_alias_paths`) and the canonical-dedup side
//! (`populate_call_registry_from_call_graphs`).
//!
//! A foreign FunDecl whose body is present is the same callable:
//! `FunctionDesc.getuniquegraph` / `cachedgraph` (`description.py`) →
//! `TranslationContext.buildflowgraph` (`translator.py`). Harvest that
//! FunDecl so a `core::num::<Impl>::div_ceil` callsite hits the graph
//! registered under `num::<Impl>::div_ceil`. An Opaque FunDecl is
//! `extfunc.py` / `lloperation.py` and keeps its crate-qualified spelling
//! (`CallControl.guess_call_kind` / `Bookkeeper.getdesc`). Admission is
//! per callable: harvesting one `core` body does not strip every
//! `core::m::f`.
//!
//! Seeded from the loaded LLBC set's `crate_name()`s by
//! `build_semantic_program_via_active_frontend`. Consumers that construct
//! programs without the active frontend must register their own crate roots.

use std::cell::RefCell;

struct CrateAliasRoots {
    local: Vec<String>,
}

impl CrateAliasRoots {
    const fn new() -> Self {
        Self { local: Vec::new() }
    }
}

thread_local! {
    /// Per-pipeline-invocation crate alias roots, seeded once at the
    /// top of `build_semantic_program_via_active_frontend` and read back at
    /// the alias / dedup / tie-break sites during the SAME invocation.
    ///
    /// Thread-local, not a process-global `RwLock`: a translate pipeline
    /// runs start-to-finish on one thread (there is no `par_iter` inside it),
    /// and `generated::all_jitcodes` already scopes the whole per-thread
    /// pipeline registry with a `thread_local!` `OnceCell` to preserve
    /// RPython's single-thread annotator invariant. A shared `RwLock` let a
    /// second pipeline on another thread (parallel `cargo test`, or any
    /// future parallel translate) overwrite this run's roots between its own
    /// seed and read, flaking alias resolution. The roots belong to one
    /// invocation, so scoping them to the invocation's thread is exact — the
    /// same TLS adaptation of a PyPy GIL-singleton as
    /// `generated::all_jitcodes`.
    static REGISTERED: RefCell<CrateAliasRoots> = const { RefCell::new(CrateAliasRoots::new()) };
}

/// Replace this thread's registered local-crate set with one pipeline
/// invocation's LLBC crate names. A later invocation on the same thread
/// overwrites (per-invocation semantics, like the
/// `STRUCT_ORIGIN_REGISTRY` re-seed). Harvested foreign-body tables live
/// on the translation's `StructFieldRegistry`.
pub fn register_local_crate_roots(names: impl IntoIterator<Item = String>) {
    REGISTERED.with(|registered| {
        registered.borrow_mut().local = names.into_iter().collect();
    });
}

fn set_local_crate_roots(names: Vec<String>) {
    REGISTERED.with(|registered| {
        registered.borrow_mut().local = names;
    });
}

/// Registered local crate names for the current pipeline invocation.
pub(crate) fn local_crate_roots() -> Vec<String> {
    REGISTERED.with(|registered| registered.borrow().local.clone())
}

pub(crate) fn is_local_crate_root(seg: &str) -> bool {
    REGISTERED.with(|registered| registered.borrow().local.iter().any(|r| r == seg))
}

/// True when `seg` is a crate prefix that every path under it may strip:
/// `crate` or a local crate. A harvested foreign crate is not an alias
/// root; only a FunDecl that lowered a body strips (`Bookkeeper.getdesc`).
pub(crate) fn is_crate_alias_root(seg: &str) -> bool {
    seg == "crate" || is_local_crate_root(seg)
}

/// Strip a leading `crate` / local crate. `None` when the path must keep
/// its spelling. Harvested foreign callables use
/// [`strip_alias_crate_prefix_with`].
pub(crate) fn strip_alias_crate_prefix(segments: &[String]) -> Option<Vec<String>> {
    strip_alias_crate_prefix_with(segments, &[])
}

/// Spellings [`crate::translator::rtyper::call_registry::CallRegistry::lookup`]
/// accepts for `segments`: the verbatim path and, when a crate / local
/// root prefixes it, the stripped path. `FunctionDesc::record_funcobj_key`
/// and `fn_const_registered_host` share this set so a crate-prefixed
/// identity that hits lookup also matches a stripped `funcobj_keys` row.
pub(crate) fn call_registry_funcobj_spellings(segments: &[String]) -> Vec<Vec<String>> {
    let mut out = vec![segments.to_vec()];
    if let Some(stripped) = strip_alias_crate_prefix(segments)
        && stripped != segments
    {
        out.push(stripped);
    }
    out
}

/// The path under a leading `crate` / local crate root, borrowed. `None`
/// when the first segment is not such a root. Same rule as
/// [`strip_alias_crate_prefix`], without the copy.
pub(crate) fn crate_alias_tail(segments: &[String]) -> Option<&[String]> {
    let first = segments.first()?;
    if is_crate_alias_root(first) {
        Some(&segments[1..])
    } else {
        None
    }
}

/// Whether [`call_registry_funcobj_spellings`] of `a` and of `b` share a
/// spelling, without building either set.
pub(crate) fn call_registry_funcobj_spellings_eq(a: &[String], b: &[String]) -> bool {
    if a == b {
        return true;
    }
    match (crate_alias_tail(a), crate_alias_tail(b)) {
        (Some(sa), Some(sb)) => sa == sb || sa == b || sb == a,
        (Some(sa), None) => sa == b,
        (None, Some(sb)) => sb == a,
        (None, None) => false,
    }
}

fn path_equals_joined_segments(mut path: &str, segments: &[String]) -> bool {
    for (idx, seg) in segments.iter().enumerate() {
        if idx > 0 {
            let Some(rest) = path.strip_prefix("::") else {
                return false;
            };
            path = rest;
        }
        let Some(rest) = path.strip_prefix(seg.as_str()) else {
            return false;
        };
        path = rest;
    }
    path.is_empty()
}

/// Strip a leading `crate` / local crate, or a harvested foreign callable's
/// crate root from `callables`. `None` when the path must keep its spelling.
pub(crate) fn strip_alias_crate_prefix_with(
    segments: &[String],
    callables: &[(String, String)],
) -> Option<Vec<String>> {
    let first = segments.first()?;
    if is_crate_alias_root(first) {
        return Some(segments[1..].to_vec());
    }
    if !callables.is_empty()
        && segments.len() > 1
        && callables
            .iter()
            .any(|(root, path)| root == first && path_equals_joined_segments(path, &segments[1..]))
    {
        return Some(segments[1..].to_vec());
    }
    None
}

/// Run one stand-alone, single-LLBC lowering with that artefact's crate root
/// present in the same invocation-local alias set used by the whole-program
/// frontend.
///
/// `build_semantic_program_via_active_frontend` seeds all loaded crates once.
/// The public `lower_fun_decl*` entry points bypass that driver, so without a
/// scoped seed their transparent constructors retain the defining crate while
/// the layout metadata derived from the same LLBC uses crate-relative names.
/// Preserve any surrounding multi-crate invocation and restore it even when
/// lowering unwinds. Harvested foreign-body tables live on the registry.
pub(crate) fn with_local_crate_root<R>(root: &str, f: impl FnOnce() -> R) -> R {
    struct Restore(Vec<String>);

    impl Drop for Restore {
        fn drop(&mut self) {
            set_local_crate_roots(std::mem::take(&mut self.0));
        }
    }

    let previous = local_crate_roots();
    if previous.iter().any(|registered| registered == root) {
        return f();
    }
    let mut scoped = previous.clone();
    scoped.push(root.to_string());
    set_local_crate_roots(scoped);
    let _restore = Restore(previous);
    f()
}

/// Seed every loaded artefact's crate root for one multi-LLBC lowering,
/// then restore the surrounding set. Production
/// `build_semantic_program_via_active_frontend` registers the same names
/// before it lowers. Lib harvested tests seed through
/// `test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names`,
/// or a `SyntheticTransparentCtor` of a foreign-crate struct (PyObject
/// inside a pyframe graph) keeps the defining crate in its owner while
/// `struct_field_attrs` is keyed crate-relative.
#[cfg(test)]
pub(crate) fn push_local_crate_roots(
    names: impl IntoIterator<Item = String>,
) -> LocalCrateRootsRestore {
    let previous = local_crate_roots();
    let mut scoped = previous.clone();
    for name in names {
        if !scoped.iter().any(|registered| registered == &name) {
            scoped.push(name);
        }
    }
    set_local_crate_roots(scoped);
    LocalCrateRootsRestore(previous)
}

#[cfg(test)]
pub(crate) struct LocalCrateRootsRestore(Vec<String>);

#[cfg(test)]
impl Drop for LocalCrateRootsRestore {
    fn drop(&mut self) {
        set_local_crate_roots(std::mem::take(&mut self.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harvested_foreign_callable_strips_only_that_path() {
        assert!(!is_crate_alias_root("core"));
        assert!(!is_local_crate_root("core"));
        assert!(is_crate_alias_root("crate"));
        let callables = vec![("core".to_string(), "num::<Impl>::div_ceil".to_string())];
        let stripped = strip_alias_crate_prefix_with(
            &[
                "core".to_string(),
                "num".to_string(),
                "<Impl>".to_string(),
                "div_ceil".to_string(),
            ],
            &callables,
        );
        assert_eq!(
            stripped,
            Some(vec![
                "num".to_string(),
                "<Impl>".to_string(),
                "div_ceil".to_string()
            ])
        );
        assert_eq!(
            strip_alias_crate_prefix_with(
                &[
                    "core".to_string(),
                    "mem".to_string(),
                    "transmute".to_string()
                ],
                &callables
            ),
            None
        );
        assert_eq!(
            strip_alias_crate_prefix(&[
                "core".to_string(),
                "num".to_string(),
                "<Impl>".to_string(),
                "div_ceil".to_string(),
            ]),
            None
        );
    }

    #[test]
    fn with_local_crate_root_does_not_make_foreign_crate_an_alias() {
        with_local_crate_root("pyre_interpreter", || {
            assert!(is_local_crate_root("pyre_interpreter"));
            assert!(!is_crate_alias_root("core"));
        });
    }

    #[test]
    fn strip_alias_crate_prefix_with_matches_segments_without_join() {
        let callables = vec![
            ("core".to_string(), "slice::<impl [T]>::len".to_string()),
            ("alloc".to_string(), "vec::Vec::new".to_string()),
        ];
        // A segment with an embedded "::" matches the joined representation cleanly.
        assert_eq!(
            strip_alias_crate_prefix_with(
                &[
                    "core".to_string(),
                    "slice::<impl [T]>".to_string(),
                    "len".to_string()
                ],
                &callables
            ),
            Some(vec!["slice::<impl [T]>".to_string(), "len".to_string()])
        );
        // A partial prefix must not match.
        assert_eq!(
            strip_alias_crate_prefix_with(
                &["alloc".to_string(), "vec::Vec::new_extra".to_string()],
                &callables
            ),
            None
        );
        // Missing a trailing segment must not match.
        assert_eq!(
            strip_alias_crate_prefix_with(
                &["alloc".to_string(), "vec::Vec".to_string()],
                &callables
            ),
            None
        );
    }
}
