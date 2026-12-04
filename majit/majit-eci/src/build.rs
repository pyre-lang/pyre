//! Crate `build.rs` entry that compiles every ECI this crate declares.

use std::path::{Path, PathBuf};

use syn::parse::Parser;
use syn::punctuated::Punctuated;
use syn::{Attribute, Expr, Item, Lit, Meta, Token, Type, UseTree};

use crate::ExternalCompilationInfo;
use crate::parse::{
    CExternVariableHead, COpaquePtrHead, EciInput, LlexternalHead, LlexternalUseEciHead,
};

/// `rffi.py` `TYPES` on POSIX, minus the machine-word names `cdecl` spells
/// without asking (`size_t`, `ssize_t`, `intptr_t`, `uintptr_t`).
/// `populate_inttypes` sizes each with `rfficache.sizeof_c_type` and takes
/// the sign from the name.
const RFFI_TYPES: &[&str] = &[
    "time_t",
    "wchar_t",
    "mode_t",
    "pid_t",
    "ptrdiff_t",
    "int_least8_t",
    "uint_least8_t",
    "int_least16_t",
    "uint_least16_t",
    "int_least32_t",
    "uint_least32_t",
    "int_least64_t",
    "uint_least64_t",
    "int_fast8_t",
    "uint_fast8_t",
    "int_fast16_t",
    "uint_fast16_t",
    "int_fast32_t",
    "uint_fast32_t",
    "int_fast64_t",
    "uint_fast64_t",
    "intmax_t",
    "uintmax_t",
];
/// `rffi_platform.SimpleType` entries of `rposix.py` `CConfig` (`OFF_T`,
/// `CLOCK_T`, `UID_T`, `GID_T`) and `_rsocket_rffi.py` `CConfig`
/// (`socklen_t`, `nfds_t`), with the header that declares each.
const SIMPLE_TYPES: &[(&str, &str)] = &[
    ("off_t", "sys/types.h"),
    ("clock_t", "time.h"),
    ("uid_t", "sys/types.h"),
    ("gid_t", "sys/types.h"),
    ("socklen_t", "sys/socket.h"),
    ("nfds_t", "poll.h"),
];

/// genc always has `rpython/translator/c` (`cdir`) on the include path, so C
/// files write `#include "src/precommondefs.h"`. Writes that header under
/// `$OUT_DIR/eci/cdir` and returns that directory.
fn cdir() -> PathBuf {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let dir = out_dir.join("eci").join("cdir");
    let src = dir.join("src");
    if let Err(err) = std::fs::create_dir_all(&src) {
        panic!("{}: {err}", src.display());
    }
    let header = src.join("precommondefs.h");
    if let Err(err) = std::fs::write(&header, include_str!("precommondefs.h")) {
        panic!("{}: {err}", header.display());
    }
    dir
}

/// ll2ctypes `compile_shared_lib` for one ECI: `convert_sources_to_files` then
/// `cc::Build`. Does not print link directives except what `cc` prints on
/// success. Link directives (`library_dirs`, `libraries`, `link_files`, the C++
/// runtime for `use_cpp_linker`) come from `link_eci` or `compile_crate_ecis`;
/// a direct caller pairs this with `link_eci`.
pub fn compile_eci(eci: &ExternalCompilationInfo, libname: &str) -> Result<(), cc::Error> {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let cache = out_dir.join("eci").join(libname);
    if let Err(err) = std::fs::remove_dir_all(&cache)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        panic!("{}: {err}", cache.display());
    }
    if let Err(err) = std::fs::create_dir_all(&cache) {
        panic!("{}: {err}", cache.display());
    }
    let e = eci.convert_sources_to_files(&cache);
    let mut build = cc::Build::new();
    for file in &e.separate_module_files {
        let path = resolve_against(&manifest, file);
        // Sources `convert_sources_to_files` just wrote into `cache` are
        // outputs of this run; only files that existed before it are inputs.
        if !path.starts_with(&out_dir) {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        build.file(&path);
    }
    for dir in &e.include_dirs {
        let path = resolve_against(&manifest, dir);
        // genc's Makefile makes each object depend on the headers it includes;
        // Cargo reruns this script when a file under a package include dir changes.
        if path.starts_with(&manifest) && path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        build.include(&path);
    }
    build.include(cdir());
    for flag in &e.compile_extra {
        build.flag(flag);
    }
    build.warnings(false);
    build.try_compile(libname)?;
    Ok(())
}

/// genc link step for an ECI no macro declared: `library_dirs`, `libraries`,
/// `frameworks`, `link_extra`, `link_files`.
pub fn link_eci(eci: &ExternalCompilationInfo) {
    print_eci_link_directives(eci);
    for lib in &eci.libraries {
        println!("cargo:rustc-link-lib={lib}");
    }
    for framework in &eci.frameworks {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn print_eci_link_directives(eci: &ExternalCompilationInfo) {
    for dir in &eci.library_dirs {
        println!("cargo:rustc-link-search=native={dir}");
    }
    for arg in &eci.link_extra {
        // Cargo applies `rustc-link-arg` to this package's own link only; a
        // dependent re-emits it from `links` metadata (`_minimal_curses`).
        println!("cargo:rustc-link-arg={arg}");
    }
    for file in &eci.link_files {
        let path = Path::new(file);
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let file_name_lower = path
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        // BasePosix._linkfiles hands each file to the linker as is. Cargo links only libraries:
        // archives and shared libraries go in verbatim; anything else is an object, archived
        // first and linked whole.
        let kind = match ext.as_str() {
            "a" | "lib" => "static:+verbatim",
            "so" | "dylib" | "tbd" => "dylib:+verbatim",
            _ if file_name_lower.contains(".so.") => "dylib:+verbatim",
            _ => {
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("obj");
                let sanitized: String = stem
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() {
                            c.to_ascii_lowercase()
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let name = format!(
                    "eci_linkfile_{:016x}_{}",
                    fnv1a64(file.as_bytes()),
                    sanitized
                );
                cc::Build::new()
                    .object(path)
                    .cargo_metadata(false)
                    .cargo_warnings(false)
                    .try_compile(&name)
                    .unwrap_or_else(|err| panic!("{file}: {err}"));
                let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
                println!("cargo:rustc-link-search=native={out_dir}");
                // +whole-archive because a direct object joins the link even when
                // nothing references it (a constructor or a registration record),
                // while an ordinary archive member is only pulled on demand.
                println!("cargo:rustc-link-lib=static:+whole-archive={name}");
                continue;
            }
        };
        if let Some(parent) = path.parent() {
            println!("cargo:rustc-link-search=native={}", parent.display());
        }
        if let Some(name) = path.file_name() {
            println!("cargo:rustc-link-lib={kind}={}", name.to_string_lossy());
        }
    }
    if eci.use_cpp_linker {
        // genc links with `g++` when `use_cpp_linker` (`posix.py` `CC_LINK`); rustc
        // drives the link here, so add the C++ runtime `g++` links.
        let env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
        if env != "msvc" {
            let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
            let runtime = if matches!(os.as_str(), "macos" | "ios" | "freebsd" | "openbsd") {
                "c++"
            } else {
                "stdc++"
            };
            println!("cargo:rustc-link-lib={runtime}");
        }
    }
}

/// ll2ctypes' C step for every ECI this crate declares: `compile_shared_lib`
/// per ECI (after `convert_sources_to_files`), plus the link directives genc
/// hands the linker. `extra` is merged into every ECI first; it carries what
/// upstream computes from the platform at import time (e.g.
/// `platform.include_dirs_for_libffi()`). The proc macro emits `#[link]` only
/// for what the declaration names; `extra` is computed by the build script.
/// This prints `extra`'s `libraries`/`frameworks`, then per ECI
/// `library_dirs`/`link_extra`/`link_files`.
pub fn compile_crate_ecis(extra: &ExternalCompilationInfo) {
    println!("cargo:rustc-check-cfg=cfg(majit_eci_build)");
    println!("cargo:rustc-cfg=majit_eci_build");
    for lib in &extra.libraries {
        println!("cargo:rustc-link-lib={lib}");
    }
    for framework in &extra.frameworks {
        println!("cargo:rustc-link-lib=framework={framework}");
    }

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let lib = manifest.join("src/lib.rs");
    let mut collected = CrateItems::default();
    collected.modules.push(Vec::new());
    let submodule_dir = submodule_dir_for_file(&lib);
    walk_file(&lib, &submodule_dir, &[], &mut collected);
    merge_macro_wrappers(&mut collected, extra);
    merge_cextern_variables(&mut collected, extra);
    resolve_llexternal_use_ecis(&collected);
    write_copaque_sizes(&collected, extra);

    for item in collected.ecis {
        let e = item.eci.merge(&[extra]);
        print_eci_link_directives(&e);
        if e.separate_module_sources.is_empty() && e.separate_module_files.is_empty() {
            continue;
        }
        let libname = eci_libname(&item.module_path, &item.name);
        compile_eci(&e, &libname).unwrap_or_else(|err| panic!("{libname}: {err}"));
    }
}

struct CollectedEci {
    module_path: Vec<String>,
    name: String,
    eci: ExternalCompilationInfo,
}

struct CollectedAlias {
    module_path: Vec<String>,
    name: String,
    ty: syn::Type,
}

struct CollectedLlexternal {
    file_path: PathBuf,
    module_path: Vec<String>,
    head: LlexternalHead,
}

struct CollectedCExternVariable {
    file_path: PathBuf,
    module_path: Vec<String>,
    head: CExternVariableHead,
}

struct CollectedCOpaquePtr {
    file_path: PathBuf,
    module_path: Vec<String>,
    head: COpaquePtrHead,
}

struct CollectedLlexternalUseEci {
    file_path: PathBuf,
    module_path: Vec<String>,
    head: LlexternalUseEciHead,
}

struct CollectedUse {
    module_path: Vec<String>,
    binding: Option<String>,
    target: Vec<String>,
    leading_colon: bool,
}

struct CollectedStruct {
    module_path: Vec<String>,
    name: String,
    /// `rffi.CStruct` `hints['c_name']` from `#[doc = "c_name: …"]`.
    c_name: Option<String>,
}

enum Target {
    Local(Vec<String>, String),
    Extern(Vec<String>),
}

enum ModuleTarget {
    Local(Vec<String>),
    Extern(Vec<String>),
}

#[derive(Default)]
struct CrateItems {
    ecis: Vec<CollectedEci>,
    aliases: Vec<CollectedAlias>,
    llexternals: Vec<CollectedLlexternal>,
    cextern_variables: Vec<CollectedCExternVariable>,
    copaque_ptrs: Vec<CollectedCOpaquePtr>,
    llexternal_use_ecis: Vec<CollectedLlexternalUseEci>,
    uses: Vec<CollectedUse>,
    modules: Vec<Vec<String>>,
    structs: Vec<CollectedStruct>,
}

/// `rffi.py generate_macro_wrapper`: merge each `macro` llexternal's C
/// wrapper into its ECI's `separate_module_sources` (`eci.merge` with an
/// ECI that holds only that source).
fn merge_macro_wrappers(collected: &mut CrateItems, extra: &ExternalCompilationInfo) {
    let llexternals = std::mem::take(&mut collected.llexternals);
    let mut eci_idxs: Vec<Option<usize>> = Vec::new();
    for item in &llexternals {
        if item.head.macro_.is_none() {
            eci_idxs.push(None);
            continue;
        }
        eci_idxs.push(Some(llexternal_eci_idx(collected, item)));
    }
    let (measured_rffi, measured_simple) =
        measure_macro_wrapper_inttypes(collected, extra, &llexternals, &eci_idxs);
    for (item, eci_idx) in llexternals.iter().zip(&eci_idxs) {
        let Some(macro_expr) = &item.head.macro_ else {
            continue;
        };
        let eci_idx = eci_idx.expect("macro llexternal eci_idx");
        let eci_name = collected.ecis[eci_idx].name.clone();
        let macro_name = match macro_c_name(macro_expr, &item.head.c_name) {
            Some(name) => name,
            None => panic!(
                "{}: llexternal `{}`: `macro` is `true` or the C macro's name (`rffi.py llexternal`) (ECI `{eci_name}`)",
                item.file_path.display(),
                item.head.name
            ),
        };
        let source = {
            let resolve =
                |path: &syn::Path, module_path: &[String]| -> Option<crate::cdecl::Resolved> {
                    resolve_macro_type(
                        collected,
                        &measured_rffi,
                        &measured_simple,
                        eci_idx,
                        path,
                        module_path,
                    )
                };
            let args: Vec<String> = item
                .head
                .args
                .iter()
                .map(|ty| {
                    // There are external C functions eating raw structures, not pointers.
                    crate::cdecl::gettype(ty, &item.module_path, &resolve).unwrap_or_else(|msg| {
                        panic!(
                            "{}: llexternal `{}`: {msg} (ECI `{eci_name}`)",
                            item.file_path.display(),
                            item.head.name
                        )
                    })
                })
                .collect();
            let result =
                crate::cdecl::functype_result(&item.head.result, &item.module_path, &resolve)
                    .unwrap_or_else(|msg| {
                        panic!(
                            "{}: llexternal `{}`: {msg} (ECI `{eci_name}`)",
                            item.file_path.display(),
                            item.head.name
                        )
                    });
            crate::generate_macro_wrapper(&item.head.c_name, &macro_name, &args, &result)
        };
        let wrapper = ExternalCompilationInfo {
            separate_module_sources: vec![source],
            ..ExternalCompilationInfo::default()
        };
        let merged = collected.ecis[eci_idx].eci.merge(&[&wrapper]);
        collected.ecis[eci_idx].eci = merged;
    }
}

/// `rffi.CExternVariable`: merge each declaration's getter/setter C into
/// its named ECI (`eci.merge` of `separate_module_sources` and
/// `post_include_bits`). Typedefs in `RFFI_TYPES` / `SIMPLE_TYPES` are
/// measured the same way `generate_macro_wrapper` measures them, so a
/// `libc::uid_t` site becomes the integer class `rffi_platform.SimpleType`
/// recorded. `extra` is the `compile_crate_ecis` ECI the macro-wrapper
/// path already merges into each SimpleType configure.
fn merge_cextern_variables(collected: &mut CrateItems, extra: &ExternalCompilationInfo) {
    let items = std::mem::take(&mut collected.cextern_variables);
    let mut eci_idxs: Vec<usize> = Vec::new();
    for item in &items {
        eci_idxs.push(compilation_info_eci_idx(
            collected,
            &item.file_path,
            "cextern_variable",
            &item.head.name,
            &item.module_path,
            &item.head.compilation_info,
        ));
    }
    let mut sites: Vec<(Vec<&syn::Type>, &[String], usize)> = Vec::new();
    for (item, eci_idx) in items.iter().zip(&eci_idxs) {
        sites.push((vec![&item.head.ty], item.module_path.as_slice(), *eci_idx));
    }
    let (rffi_names, simple_groups) = collect_inttype_groups_for_sites(
        collected,
        sites
            .iter()
            .map(|(types, module_path, eci_idx)| (types.as_slice(), *module_path, *eci_idx)),
    );
    let (measured_rffi, measured_simple) = if rffi_names.is_empty() && simple_groups.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        measure_collected_inttypes(collected, extra, rffi_names, simple_groups)
    };
    for (item, eci_idx) in items.iter().zip(&eci_idxs) {
        let eci_idx = *eci_idx;
        let resolve =
            |path: &syn::Path, module_path: &[String]| -> Option<crate::cdecl::Resolved> {
                resolve_macro_type(
                    collected,
                    &measured_rffi,
                    &measured_simple,
                    eci_idx,
                    path,
                    module_path,
                )
            };
        let c_type = cextern_c_type(item, &resolve);
        let declare_as_extern = item
            .head
            .declare_as_extern
            .unwrap_or_else(|| std::env::var("CARGO_CFG_WINDOWS").is_err());
        let includes = collected.ecis[eci_idx].eci.includes.clone();
        let generated = crate::generate_cextern_variable(
            &item.head.name,
            &c_type,
            item.head.getter_only,
            declare_as_extern,
            &includes,
        );
        collected.ecis[eci_idx].eci = collected.ecis[eci_idx].eci.merge(&[&generated]);
    }
}

/// `rffi.COpaque` `hints['getsize']`: `rffi_platform.sizeof` into
/// `$OUT_DIR/majit_copaque/<key>.rs`. A failed `sizeof` writes a panicking
/// const; rustc evaluates that associated const only where it is read.
fn write_copaque_sizes(collected: &CrateItems, extra: &ExternalCompilationInfo) {
    if collected.copaque_ptrs.is_empty() {
        return;
    }
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let dir = out_dir.join("majit_copaque");
    if let Err(err) = std::fs::create_dir_all(&dir) {
        panic!("{}: {err}", dir.display());
    }
    let mut written: Vec<(String, Option<u64>)> = Vec::new();
    for item in &collected.copaque_ptrs {
        let eci = match &item.head.compilation_info {
            Some(expr) => {
                let idx = compilation_info_eci_idx(
                    collected,
                    &item.file_path,
                    "copaque_ptr",
                    &item.head.name.to_string(),
                    &item.module_path,
                    expr,
                );
                collected.ecis[idx].eci.merge(&[extra])
            }
            None => ExternalCompilationInfo::default().merge(&[extra]),
        };
        let key = item.head.size_key();
        let (size, body) = match crate::rffi_platform::sizeof(&item.head.c_name, eci) {
            Ok(size) => (Some(size), format!("{size}\n")),
            Err(err) => {
                let msg = format!(
                    "rffi_platform.sizeof(\"{}\") failed: {}",
                    item.head.c_name,
                    short_sizeof_error(&err)
                );
                (
                    None,
                    format!("::core::panic!({})\n", rust_string_literal(&msg)),
                )
            }
        };
        if let Some((_, prev_size)) = written.iter().find(|(k, _)| k == &key) {
            if *prev_size != size {
                panic!(
                    "{}: copaque_ptr `{}`: key `{key}` sizeof {size:?} differs from {prev_size:?}",
                    item.file_path.display(),
                    item.head.name
                );
            }
            continue;
        }
        let path = dir.join(format!("{key}.rs"));
        if let Err(err) = std::fs::write(&path, &body) {
            panic!("{}: {err}", path.display());
        }
        written.push((key, size));
    }
}

fn short_sizeof_error(err: &crate::platform::CompilationError) -> String {
    let text = if !err.err.is_empty() {
        err.err.as_str()
    } else {
        err.out.as_str()
    };
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("compilation failed");
    let mut short = String::new();
    for c in line.chars() {
        if short.len() >= 200 {
            break;
        }
        if c == '\t' {
            short.push(' ');
        } else if !c.is_control() {
            short.push(c);
        }
    }
    short
}

fn rust_string_literal(s: &str) -> String {
    let mut out = String::from('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn cextern_c_type(
    item: &CollectedCExternVariable,
    resolve: &dyn Fn(&syn::Path, &[String]) -> Option<crate::cdecl::Resolved>,
) -> String {
    if let Some(c_type) = &item.head.c_type {
        return c_type.clone();
    }
    let resolved_path = resolved_cextern_extern_path(&item.head.ty, &item.module_path, resolve);
    match resolved_path
        .as_deref()
        .and_then(classify_cextern_rffi_type)
    {
        Some(CexternRffiCType::CharPP) => "char **".into(),
        Some(CexternRffiCType::CharP) => "char *".into(),
        None => {
            let template = crate::cdecl::gettype(&item.head.ty, &item.module_path, resolve)
                .unwrap_or_else(|msg| {
                    panic!(
                        "{}: cextern_variable `{}`: {msg}",
                        item.file_path.display(),
                        item.head.name
                    )
                });
            let model = CIntDataModel::from_target_env();
            if let Some(path) = resolved_path.as_deref() {
                let is_rffi = matches!(path, [a, b, _] if a == "majit_rlib" && b == "rffi");
                if !is_rffi {
                    if let Some(last) = path.last() {
                        if template == format!("{last} @")
                            && cextern_template_int_identity(&template, &model).is_none()
                        {
                            // An unmeasured typedef has no lltype here; its C name is emitted as written.
                            return crate::cdecl::cdecl(&template, "");
                        }
                    }
                }
            }
            let pointee_is_array =
                cextern_pointee_is_array(&item.head.ty, &item.module_path, resolve);
            match cextern_default_c_type(&template, &model, pointee_is_array) {
                Ok(c_type) => c_type,
                Err(CexternDefaultCTypeError::AmbiguousInt) => panic!(
                    "{}: cextern_variable `{}`: ambiguous type on 32-bit machines: give a c_type",
                    item.file_path.display(),
                    item.head.name
                ),
                Err(CexternDefaultCTypeError::NoPrimitive) => panic!(
                    "{}: cextern_variable `{}`: no primitive C type for this type: give a c_type",
                    item.file_path.display(),
                    item.head.name
                ),
            }
        }
    }
}

/// `CExternVariable` `c_type is None` after `TYPE == CCHARPP` / `CCHARP`.
#[derive(Debug, PartialEq, Eq)]
enum CexternDefaultCTypeError {
    /// `TYPE == INT or TYPE == LONG`.
    AmbiguousInt,
    /// `PrimitiveType[TYPE]` KeyError: pointer other than `CCHARP`/`CCHARPP`,
    /// struct, array, function, `CONST_CCHARP` (`const char *@`), or a
    /// typedef in neither `RFFI_TYPES` nor `SIMPLE_TYPES`.
    NoPrimitive,
}

/// Default `c_type` from a `gettype` template: integer identity, then the
/// non-integer primitive spellings `int_template` / `rffi_type_template` /
/// `last_segment_c_type` can emit (`Char` / `Float` / `SingleFloat` / `Void`),
/// then `CCHARP`/`CCHARPP` structure (`char *@` / `char **@`) when the type is
/// not a pointer to an array or slice. `UniChar` / `Bool` have no scalar
/// spelling there. `CONST_CCHARP` stays `NoPrimitive`.
fn cextern_default_c_type(
    template: &str,
    model: &CIntDataModel,
    pointee_is_array: bool,
) -> Result<String, CexternDefaultCTypeError> {
    if cextern_template_int_identity(template, model).is_some() {
        if cextern_template_is_ambiguous_int(template, model) {
            Err(CexternDefaultCTypeError::AmbiguousInt)
        } else {
            Ok(crate::cdecl::cdecl(template, ""))
        }
    } else if matches!(template, "char @" | "float @" | "double @" | "void @") {
        Ok(crate::cdecl::cdecl(template, ""))
    } else if matches!(template, "char *@" | "char **@") && !pointee_is_array {
        Ok(crate::cdecl::cdecl(template, ""))
    } else {
        Err(CexternDefaultCTypeError::NoPrimitive)
    }
}

/// `rffi.CExternVariable` default `c_type` when the resolved type is a `rffi` alias.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CexternRffiCType {
    CharPP,
    CharP,
}

/// Match a resolved extern path against `majit_rlib::rffi::{CCHARPP, CCHARP}`.
pub(crate) fn classify_cextern_rffi_type(resolved: &[String]) -> Option<CexternRffiCType> {
    let [a, b, c] = resolved else {
        return None;
    };
    if a != "majit_rlib" || b != "rffi" {
        return None;
    }
    match c.as_str() {
        "CCHARPP" => Some(CexternRffiCType::CharPP),
        "CCHARP" => Some(CexternRffiCType::CharP),
        _ => None,
    }
}

/// Data model `rffi.CExternVariable` uses when comparing `TYPE == INT or TYPE == LONG`.
/// `rarithmetic.build_int` / `lltype.build_number` identify an integer class by
/// `(signed, bits)`; C `int` is 32 bits, C `long` is 32 on Windows or 32-bit
/// pointers and 64 otherwise, and `Signed`/`intptr_t`/`ssize_t` follow the
/// pointer width (`LONG_BIT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CIntDataModel {
    int_bits: u32,
    long_bits: u32,
    ptr_bits: u32,
}

impl CIntDataModel {
    fn from_cfg(os: &str, pointer_width: u32) -> Self {
        let long_bits = if os == "windows" || pointer_width == 32 {
            32
        } else {
            64
        };
        Self {
            int_bits: 32,
            long_bits,
            ptr_bits: pointer_width,
        }
    }

    fn from_target_env() -> Self {
        let os = match std::env::var("CARGO_CFG_TARGET_OS") {
            Ok(os) => os,
            Err(_) => {
                if cfg!(windows) {
                    "windows".to_string()
                } else {
                    String::new()
                }
            }
        };
        let pointer_width = std::env::var("CARGO_CFG_TARGET_POINTER_WIDTH")
            .ok()
            .and_then(|w| w.parse().ok())
            .unwrap_or(usize::BITS);
        Self::from_cfg(&os, pointer_width)
    }
}

/// Integer identity `(signed, bits)` of a `gettype` template under `model`.
/// Spellings from `int_template` / `rffi_type_template` / `last_segment_c_type`.
fn cextern_template_int_identity(template: &str, model: &CIntDataModel) -> Option<(bool, u32)> {
    Some(match template {
        "signed char @" => (true, 8),
        "unsigned char @" => (false, 8),
        "short @" => (true, 16),
        "unsigned short @" => (false, 16),
        "int @" => (true, model.int_bits),
        "unsigned int @" => (false, model.int_bits),
        "long @" => (true, model.long_bits),
        "unsigned long @" => (false, model.long_bits),
        "long long @" => (true, 64),
        "unsigned long long @" => (false, 64),
        "Signed @" | "ssize_t @" | "intptr_t @" => (true, model.ptr_bits),
        "size_t @" | "uintptr_t @" => (false, model.ptr_bits),
        _ => return None,
    })
}

fn cextern_template_is_ambiguous_int(template: &str, model: &CIntDataModel) -> bool {
    match cextern_template_int_identity(template, model) {
        Some((true, bits)) => bits == model.int_bits || bits == model.long_bits,
        _ => false,
    }
}

fn resolved_cextern_extern_path(
    ty: &Type,
    module_path: &[String],
    resolve: &dyn Fn(&syn::Path, &[String]) -> Option<crate::cdecl::Resolved>,
) -> Option<Vec<String>> {
    let (current, module_path) = cextern_peel_aliases(ty, module_path, resolve)?;
    match current {
        Type::Path(type_path) if type_path.qself.is_none() => {
            match resolve(&type_path.path, &module_path) {
                Some(crate::cdecl::Resolved::Extern(p)) => Some(p),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Peel `Type::Paren`/`Type::Group` and follow `Resolved::Alias`.
fn cextern_peel_aliases(
    ty: &Type,
    module_path: &[String],
    resolve: &dyn Fn(&syn::Path, &[String]) -> Option<crate::cdecl::Resolved>,
) -> Option<(Type, Vec<String>)> {
    let mut current = ty.clone();
    let mut module_path = module_path.to_vec();
    let mut visited: Vec<(Vec<String>, String)> = Vec::new();
    loop {
        current = match current {
            Type::Paren(paren) => *paren.elem,
            Type::Group(group) => *group.elem,
            Type::Path(type_path) if type_path.qself.is_none() => {
                match resolve(&type_path.path, &module_path) {
                    Some(crate::cdecl::Resolved::Alias(target, alias_module)) => {
                        let key = (module_path.clone(), path_text(&type_path.path));
                        if visited.contains(&key) {
                            return None;
                        }
                        visited.push(key);
                        module_path = alias_module;
                        target
                    }
                    _ => return Some((Type::Path(type_path), module_path)),
                }
            }
            other => return Some((other, module_path)),
        };
    }
}

/// `TYPE == CCHARP` is false for `Ptr(FixedSizeArray(Char, n))`; `gettype`
/// still spells that pointer as `char *@` because `FixedSizeArrayDefNode.getptrtype`
/// collapses to a pointer to the item.
fn cextern_pointee_is_array(
    ty: &Type,
    module_path: &[String],
    resolve: &dyn Fn(&syn::Path, &[String]) -> Option<crate::cdecl::Resolved>,
) -> bool {
    let Some((current, module_path)) = cextern_peel_aliases(ty, module_path, resolve) else {
        return false;
    };
    let Type::Ptr(ptr) = current else {
        return false;
    };
    matches!(
        cextern_peel_aliases(&ptr.elem, &module_path, resolve),
        Some((Type::Array(_) | Type::Slice(_), _))
    )
}

fn resolve_macro_type(
    collected: &CrateItems,
    measured_rffi: &[(String, crate::rffi_platform::IntType)],
    measured_simple: &[((usize, String), crate::rffi_platform::IntType)],
    eci_idx: usize,
    path: &syn::Path,
    module_path: &[String],
) -> Option<crate::cdecl::Resolved> {
    match resolve_path(collected, path, module_path) {
        Some(Target::Local(m, n)) => {
            if is_majit_rlib_rffi_module(&m) {
                return Some(crate::cdecl::Resolved::Extern(vec![
                    "majit_rlib".into(),
                    "rffi".into(),
                    n,
                ]));
            }
            if let Some(alias) = collected
                .aliases
                .iter()
                .find(|a| a.module_path == m && a.name == n)
            {
                Some(crate::cdecl::Resolved::Alias(alias.ty.clone(), m))
            } else if let Some(st) = collected
                .structs
                .iter()
                .find(|s| s.module_path == m && s.name == n)
            {
                Some(crate::cdecl::Resolved::LocalStruct {
                    name: n,
                    c_name: st.c_name.clone(),
                })
            } else {
                None
            }
        }
        Some(Target::Extern(p)) => {
            if p.len() == 2 && p[0] == "libc" {
                let n = &p[1];
                if SIMPLE_TYPES.iter().any(|(name, _)| name == n) {
                    if let Some((_, t)) = measured_simple
                        .iter()
                        .find(|((idx, name), _)| *idx == eci_idx && name == n)
                    {
                        return Some(crate::cdecl::Resolved::Int(*t));
                    }
                } else if let Some((_, t)) = measured_rffi.iter().find(|(name, _)| name == n) {
                    return Some(crate::cdecl::Resolved::Int(*t));
                }
            }
            Some(crate::cdecl::Resolved::Extern(p))
        }
        None => None,
    }
}

/// The ECI index `llexternal` `compilation_info` resolves to, the same
/// lookup `merge_macro_wrappers` used to attach the wrapper source.
fn llexternal_eci_idx(collected: &mut CrateItems, item: &CollectedLlexternal) -> usize {
    match &item.head.compilation_info {
        Some(expr) => compilation_info_eci_idx(
            collected,
            &item.file_path,
            "llexternal",
            &item.head.name.to_string(),
            &item.module_path,
            expr,
        ),
        None => {
            collected.ecis.push(CollectedEci {
                module_path: item.module_path.clone(),
                name: format!("_macro_{}", item.head.c_name),
                eci: ExternalCompilationInfo::default(),
            });
            collected.ecis.len() - 1
        }
    }
}

fn compilation_info_eci_idx(
    collected: &CrateItems,
    file_path: &Path,
    kind: &str,
    item_name: &str,
    module_path: &[String],
    expr: &Expr,
) -> usize {
    let Some(path) = expr_as_path(expr) else {
        panic!(
            "{}: {kind} `{item_name}`: compilation_info is not a path",
            file_path.display(),
        );
    };
    match resolve_path(collected, path, module_path) {
        Some(Target::Local(m, n)) => {
            match collected
                .ecis
                .iter()
                .position(|eci| eci.module_path == m && eci.name == n)
            {
                Some(idx) => idx,
                None => {
                    let eci_name = path
                        .segments
                        .last()
                        .map(|seg| seg.ident.to_string())
                        .unwrap_or_default();
                    panic!(
                        "{}: {kind} `{item_name}`: compilation_info `{eci_name}` not found",
                        file_path.display(),
                    )
                }
            }
        }
        Some(Target::Extern(_)) => {
            panic!(
                "{}: {kind} `{item_name}`: compilation_info `{}` is outside this crate",
                file_path.display(),
                path_text(path)
            )
        }
        None => {
            let eci_name = path
                .segments
                .last()
                .map(|seg| seg.ident.to_string())
                .unwrap_or_default();
            panic!(
                "{}: {kind} `{item_name}`: compilation_info `{eci_name}` not found",
                file_path.display(),
            )
        }
    }
}

fn is_majit_rlib_rffi_module(module: &[String]) -> bool {
    std::env::var("CARGO_PKG_NAME").ok().as_deref() == Some("majit-rlib") && module == ["rffi"]
}

/// `llexternal_use_eci` `compilation_info` must name a collected
/// `external_compilation_info!` const, the same lookup `llexternal` uses.
fn resolve_llexternal_use_ecis(collected: &CrateItems) {
    for item in &collected.llexternal_use_ecis {
        let resolved = match expr_as_path(&item.head.compilation_info) {
            Some(path) => match resolve_path(collected, path, &item.module_path) {
                Some(Target::Local(m, n)) => collected
                    .ecis
                    .iter()
                    .any(|eci| eci.module_path == m && eci.name == n),
                _ => false,
            },
            None => false,
        };
        if !resolved {
            panic!(
                "{}: llexternal_use_eci `{}`: compilation_info must name an external_compilation_info! const",
                item.file_path.display(),
                item.head.name
            );
        }
    }
}

/// Push each `libc` name in `RFFI_TYPES` or `SIMPLE_TYPES` that `ty` names.
/// Walks the `syn::Type` variants `cdecl::gettype` descends into.
fn collect_macro_inttypes(
    collected: &CrateItems,
    ty: &Type,
    module: &[String],
    names: &mut Vec<String>,
) {
    collect_macro_inttypes_in(collected, ty, module, names, &mut Vec::new());
}

fn collect_macro_inttypes_in(
    collected: &CrateItems,
    ty: &Type,
    module: &[String],
    names: &mut Vec<String>,
    visited: &mut Vec<(Vec<String>, String)>,
) {
    match ty {
        Type::Ptr(ptr) => collect_macro_inttypes_in(collected, &ptr.elem, module, names, visited),
        Type::Paren(paren) => {
            collect_macro_inttypes_in(collected, &paren.elem, module, names, visited)
        }
        Type::Group(group) => {
            collect_macro_inttypes_in(collected, &group.elem, module, names, visited)
        }
        Type::Array(arr) => collect_macro_inttypes_in(collected, &arr.elem, module, names, visited),
        Type::BareFn(bare) => {
            for input in &bare.inputs {
                collect_macro_inttypes_in(collected, &input.ty, module, names, visited);
            }
            if let syn::ReturnType::Type(_, ty) = &bare.output {
                collect_macro_inttypes_in(collected, ty, module, names, visited);
            }
        }
        Type::Path(type_path) if type_path.qself.is_none() => {
            if let Some(inner) = crate::cdecl::option_of_bare_fn(&type_path.path) {
                collect_macro_inttypes_in(collected, inner, module, names, visited);
                return;
            }
            match resolve_path(collected, &type_path.path, module) {
                Some(Target::Local(m, n)) => {
                    if let Some(alias) = collected
                        .aliases
                        .iter()
                        .find(|a| a.module_path == m && a.name == n)
                    {
                        let key = (alias.module_path.clone(), alias.name.clone());
                        if visited.contains(&key) {
                            return;
                        }
                        visited.push(key);
                        collect_macro_inttypes_in(
                            collected,
                            &alias.ty,
                            &alias.module_path,
                            names,
                            visited,
                        );
                    }
                }
                Some(Target::Extern(p)) if p.len() == 2 && p[0] == "libc" => {
                    let n = &p[1];
                    let known = RFFI_TYPES.contains(&n.as_str())
                        || SIMPLE_TYPES.iter().any(|(name, _)| *name == n);
                    if known && !names.contains(n) {
                        names.push(n.clone());
                    }
                }
                _ => {}
            }
        }
        _ => {}
    }
}

/// `rffi.py` `populate_inttypes` sign of a `SizeOf` name.
fn populate_inttypes_signed(name: &str) -> bool {
    if name.starts_with("uint") || name.starts_with("__uint") || name == "size_t" {
        return false;
    }
    if name == "wchar_t" {
        let windows = match std::env::var("CARGO_CFG_TARGET_OS") {
            Ok(os) => os == "windows",
            Err(_) => cfg!(windows),
        };
        if windows {
            return false;
        }
    }
    true
}

/// `rfficache.ask_gcc` includes (`stdlib.h`, `stdio.h`, `sys/types.h`,
/// plus `inttypes.h` and `stddef.h` off MSVC). Always the rfficache set.
fn rfficache_includes() -> Vec<String> {
    [
        "stdlib.h",
        "stdio.h",
        "sys/types.h",
        "inttypes.h",
        "stddef.h",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect()
}

/// `rffi.py` `TYPES` (`rfficache.sizeof_c_type`, default headers) keyed by
/// name, and `rposix.py` / `_rsocket_rffi.py` `CConfig` `SimpleType`
/// measurements keyed by `(eci_idx, name)`.
fn measure_macro_wrapper_inttypes(
    collected: &CrateItems,
    extra: &ExternalCompilationInfo,
    llexternals: &[CollectedLlexternal],
    eci_idxs: &[Option<usize>],
) -> (
    Vec<(String, crate::rffi_platform::IntType)>,
    Vec<((usize, String), crate::rffi_platform::IntType)>,
) {
    let mut sites: Vec<(Vec<&syn::Type>, &[String], usize)> = Vec::new();
    for (item, eci_idx) in llexternals.iter().zip(eci_idxs) {
        if item.head.macro_.is_none() {
            continue;
        }
        let eci_idx = eci_idx.expect("macro llexternal eci_idx");
        let mut types: Vec<&syn::Type> = item.head.args.iter().collect();
        types.push(&item.head.result);
        sites.push((types, item.module_path.as_slice(), eci_idx));
    }
    measure_inttypes_for_type_sites(
        collected,
        extra,
        sites
            .iter()
            .map(|(types, module_path, eci_idx)| (types.as_slice(), *module_path, *eci_idx)),
    )
}

/// Split `libc` names at each type site into `RFFI_TYPES` and per-ECI
/// `SIMPLE_TYPES` groups. Empty groups mean no `rffi_platform.configure`.
fn collect_inttype_groups_for_sites<'a>(
    collected: &CrateItems,
    sites: impl IntoIterator<Item = (&'a [&'a syn::Type], &'a [String], usize)>,
) -> (Vec<String>, Vec<(usize, Vec<String>)>) {
    let mut rffi_names = Vec::new();
    let mut simple_groups: Vec<(usize, Vec<String>)> = Vec::new();
    for (types, module_path, eci_idx) in sites {
        let mut names = Vec::new();
        for ty in types {
            collect_macro_inttypes(collected, ty, module_path, &mut names);
        }
        for name in names {
            if RFFI_TYPES.contains(&name.as_str()) {
                if !rffi_names.contains(&name) {
                    rffi_names.push(name);
                }
            } else if SIMPLE_TYPES.iter().any(|(n, _)| *n == name) {
                match simple_groups.iter_mut().find(|(idx, _)| *idx == eci_idx) {
                    Some((_, group)) => {
                        if !group.contains(&name) {
                            group.push(name);
                        }
                    }
                    None => simple_groups.push((eci_idx, vec![name])),
                }
            }
        }
    }
    (rffi_names, simple_groups)
}

fn measure_inttypes_for_type_sites<'a>(
    collected: &CrateItems,
    extra: &ExternalCompilationInfo,
    sites: impl IntoIterator<Item = (&'a [&'a syn::Type], &'a [String], usize)>,
) -> (
    Vec<(String, crate::rffi_platform::IntType)>,
    Vec<((usize, String), crate::rffi_platform::IntType)>,
) {
    let (rffi_names, simple_groups) = collect_inttype_groups_for_sites(collected, sites);
    measure_collected_inttypes(collected, extra, rffi_names, simple_groups)
}

fn measure_collected_inttypes(
    collected: &CrateItems,
    extra: &ExternalCompilationInfo,
    rffi_names: Vec<String>,
    simple_groups: Vec<(usize, Vec<String>)>,
) -> (
    Vec<(String, crate::rffi_platform::IntType)>,
    Vec<((usize, String), crate::rffi_platform::IntType)>,
) {
    let measured_rffi = if rffi_names.is_empty() {
        Vec::new()
    } else {
        let entries: Vec<(String, crate::rffi_platform::CConfigEntry)> = rffi_names
            .iter()
            .map(|name| {
                (
                    name.clone(),
                    crate::rffi_platform::CConfigEntry::SizeOf(name.clone()),
                )
            })
            .collect();
        let cconfig = crate::rffi_platform::CConfig {
            compilation_info: ExternalCompilationInfo {
                includes: rfficache_includes(),
                ..ExternalCompilationInfo::default()
            },
            entries,
            single_entries: Vec::new(),
        };
        let results = crate::rffi_platform::configure(&cconfig, false).unwrap_or_else(|err| {
            panic!("rffi_platform.configure for the macro-wrapper types {rffi_names:?}: {err}")
        });
        inttypes_from_configure_results(&rffi_names, results, None)
    };

    let mut measured_simple = Vec::new();
    for (eci_idx, names) in &simple_groups {
        let eci_name = collected.ecis[*eci_idx].name.clone();
        let mut includes = rfficache_includes();
        for name in names {
            if let Some((_, header)) = SIMPLE_TYPES.iter().copied().find(|(n, _)| n == name)
                && !includes.iter().any(|h| h == header)
            {
                includes.push(header.to_string());
            }
        }
        let headers = ExternalCompilationInfo {
            includes,
            ..ExternalCompilationInfo::default()
        };
        let compilation_info = collected.ecis[*eci_idx].eci.merge(&[extra, &headers]);
        let entries: Vec<(String, crate::rffi_platform::CConfigEntry)> = names
            .iter()
            .map(|name| {
                (
                    name.clone(),
                    crate::rffi_platform::CConfigEntry::simple_type(name.clone()),
                )
            })
            .collect();
        let cconfig = crate::rffi_platform::CConfig {
            compilation_info,
            entries,
            single_entries: Vec::new(),
        };
        let results = crate::rffi_platform::configure(&cconfig, false).unwrap_or_else(|err| {
            panic!(
                "rffi_platform.configure for the macro-wrapper types {names:?}: {err} (ECI `{eci_name}`)"
            )
        });
        for (key, t) in inttypes_from_configure_results(names, results, Some(&eci_name)) {
            measured_simple.push(((*eci_idx, key), t));
        }
    }

    (measured_rffi, measured_simple)
}

fn inttypes_from_configure_results(
    names: &[String],
    results: Vec<(String, crate::rffi_platform::ConfigValue)>,
    eci_name: Option<&str>,
) -> Vec<(String, crate::rffi_platform::IntType)> {
    let mut measured = Vec::new();
    for (key, value) in results {
        let t = match value {
            crate::rffi_platform::ConfigValue::Type(t) => t,
            crate::rffi_platform::ConfigValue::Size(size) => crate::rffi_platform::IntType {
                signed: populate_inttypes_signed(&key),
                bits: (size as u32) * 8,
            },
            crate::rffi_platform::ConfigValue::Bool(_) => match eci_name {
                Some(eci_name) => {
                    panic!(
                        "rffi_platform.configure for the macro-wrapper types {names:?}: Bool (ECI `{eci_name}`)"
                    )
                }
                None => {
                    panic!("rffi_platform.configure for the macro-wrapper types {names:?}: Bool")
                }
            },
            crate::rffi_platform::ConfigValue::Int(_) => match eci_name {
                Some(eci_name) => {
                    panic!(
                        "rffi_platform.configure for the macro-wrapper types {names:?}: Int (ECI `{eci_name}`)"
                    )
                }
                None => {
                    panic!("rffi_platform.configure for the macro-wrapper types {names:?}: Int")
                }
            },
            other => match eci_name {
                Some(eci_name) => {
                    panic!(
                        "rffi_platform.configure for the macro-wrapper types {names:?}: {other:?} (ECI `{eci_name}`)"
                    )
                }
                None => {
                    panic!(
                        "rffi_platform.configure for the macro-wrapper types {names:?}: {other:?}"
                    )
                }
            },
        };
        measured.push((key, t));
    }
    measured
}

fn macro_c_name(expr: &Expr, c_name: &str) -> Option<String> {
    match expr {
        Expr::Lit(lit) => match &lit.lit {
            Lit::Bool(value) if value.value() => Some(c_name.to_string()),
            Lit::Str(value) => Some(value.value()),
            _ => None,
        },
        _ => None,
    }
}

fn expr_as_path(expr: &Expr) -> Option<&syn::Path> {
    match expr {
        Expr::Path(path) => Some(&path.path),
        _ => None,
    }
}

fn path_text(path: &syn::Path) -> String {
    let mut s = String::new();
    if path.leading_colon.is_some() {
        s.push_str("::");
    }
    for (i, seg) in path.segments.iter().enumerate() {
        if i > 0 {
            s.push_str("::");
        }
        s.push_str(&unraw_ident(&seg.ident));
    }
    s
}

fn is_module(collected: &CrateItems, path: &[String]) -> bool {
    collected.modules.iter().any(|m| m.as_slice() == path)
}

fn defines_name(collected: &CrateItems, module: &[String], name: &str) -> bool {
    collected
        .ecis
        .iter()
        .any(|e| e.module_path.as_slice() == module && e.name == name)
        || collected
            .aliases
            .iter()
            .any(|a| a.module_path.as_slice() == module && a.name == name)
        || collected
            .structs
            .iter()
            .any(|s| s.module_path.as_slice() == module && s.name == name)
}

fn find_binding_use(
    collected: &CrateItems,
    module: &[String],
    name: &str,
    active: &[usize],
) -> Option<usize> {
    collected.uses.iter().enumerate().position(|(i, u)| {
        !active.contains(&i)
            && u.module_path.as_slice() == module
            && u.binding.as_deref() == Some(name)
    })
}

fn with_active_use<R>(
    active: &mut Vec<usize>,
    use_idx: usize,
    f: impl FnOnce(&mut Vec<usize>) -> Option<R>,
) -> Option<R> {
    if active.contains(&use_idx) {
        return None;
    }
    active.push(use_idx);
    let result = f(active);
    active.pop();
    result
}

fn resolve_path(collected: &CrateItems, path: &syn::Path, module: &[String]) -> Option<Target> {
    let segs: Vec<String> = path
        .segments
        .iter()
        .map(|s| unraw_ident(&s.ident))
        .collect();
    let mut active = Vec::new();
    resolve_segs(
        collected,
        &segs,
        path.leading_colon.is_some(),
        module,
        &mut active,
    )
}

fn resolve_use_target(
    collected: &CrateItems,
    use_idx: usize,
    active: &mut Vec<usize>,
) -> Option<Target> {
    with_active_use(active, use_idx, |active| {
        let u = &collected.uses[use_idx];
        let segs = u.target.clone();
        let leading = u.leading_colon;
        let module = u.module_path.clone();
        resolve_segs(collected, &segs, leading, &module, active)
    })
}

fn resolve_segs(
    collected: &CrateItems,
    segs: &[String],
    leading_colon: bool,
    module: &[String],
    active: &mut Vec<usize>,
) -> Option<Target> {
    if segs.is_empty() {
        return None;
    }
    if leading_colon {
        return Some(Target::Extern(segs.to_vec()));
    }
    if segs.len() == 1 && !matches!(segs[0].as_str(), "crate" | "self" | "super") {
        return lookup_name(collected, module, &segs[0], active);
    }
    let last = &segs[segs.len() - 1];
    match resolve_module(
        collected,
        &segs[..segs.len() - 1],
        leading_colon,
        module,
        active,
    ) {
        Some(ModuleTarget::Local(m)) => lookup_name(collected, &m, last, active),
        Some(ModuleTarget::Extern(mut p)) => {
            p.push(last.clone());
            Some(Target::Extern(p))
        }
        None => None,
    }
}

/// `cur + [seg]` through the glob `use`s of `cur`: the first local glob
/// target `g` with `g + [seg]` a module gives `Local(g + [seg])`; failing
/// that, the first extern glob target `p` gives `Extern(p + [seg])`.
/// A local glob target is searched like a qualified path: its child modules,
/// its `use` bindings, then its own globs; `visited` keeps each module to one
/// search.
fn glob_child_module(
    collected: &CrateItems,
    cur: &[String],
    seg: &str,
    active: &mut Vec<usize>,
    visited: &mut Vec<Vec<String>>,
) -> Option<ModuleTarget> {
    // An extern crate's exports are not visible to the scanner, so a local glob
    // that defines the name wins over an extern glob.
    if visited.iter().any(|m| m.as_slice() == cur) {
        return None;
    }
    visited.push(cur.to_vec());
    let mut extern_glob = None;
    for (i, u) in collected.uses.iter().enumerate() {
        if u.binding.is_some() || u.module_path.as_slice() != cur {
            continue;
        }
        match with_active_use(active, i, |active| {
            resolve_module(
                collected,
                &u.target,
                u.leading_colon,
                &u.module_path,
                active,
            )
        }) {
            Some(ModuleTarget::Local(g)) => {
                let mut nested = g.clone();
                nested.push(seg.to_string());
                if is_module(collected, &nested) {
                    return Some(ModuleTarget::Local(nested));
                }
                if let Some(idx) = find_binding_use(collected, &g, seg, active) {
                    match binding_module(collected, &g, idx, active) {
                        Some(ModuleTarget::Local(m)) => {
                            return Some(ModuleTarget::Local(m));
                        }
                        Some(ModuleTarget::Extern(p)) => {
                            if extern_glob.is_none() {
                                extern_glob = Some(p);
                            }
                        }
                        None => {}
                    }
                } else if let Some(found) = glob_child_module(collected, &g, seg, active, visited) {
                    match found {
                        ModuleTarget::Local(m) => return Some(ModuleTarget::Local(m)),
                        ModuleTarget::Extern(p) => {
                            if extern_glob.is_none() {
                                extern_glob = Some(p);
                            }
                        }
                    }
                }
            }
            Some(ModuleTarget::Extern(mut p)) => {
                if extern_glob.is_none() {
                    p.push(seg.to_string());
                    extern_glob = Some(p);
                }
            }
            None => {}
        }
    }
    extern_glob.map(ModuleTarget::Extern)
}

fn binding_module(
    collected: &CrateItems,
    module: &[String],
    idx: usize,
    active: &mut Vec<usize>,
) -> Option<ModuleTarget> {
    with_active_use(active, idx, |active| {
        let u = &collected.uses[idx];
        let target = u.target.clone();
        let leading = u.leading_colon;
        resolve_module(collected, &target, leading, module, active)
    })
}

fn walk_module_seg(
    collected: &CrateItems,
    cur: &[String],
    seg: &str,
    after: &[String],
    active: &mut Vec<usize>,
) -> Option<ModuleTarget> {
    let mut child = cur.to_vec();
    child.push(seg.to_string());
    if is_module(collected, &child) {
        return Some(ModuleTarget::Local(child));
    }
    if let Some(idx) = find_binding_use(collected, cur, seg, active) {
        return match binding_module(collected, cur, idx, active) {
            Some(ModuleTarget::Extern(mut p)) => {
                p.extend(after.iter().cloned());
                Some(ModuleTarget::Extern(p))
            }
            other => other,
        };
    }
    let mut visited = Vec::new();
    match glob_child_module(collected, cur, seg, active, &mut visited) {
        Some(ModuleTarget::Extern(mut p)) => {
            p.extend(after.iter().cloned());
            Some(ModuleTarget::Extern(p))
        }
        other => other,
    }
}

fn resolve_module(
    collected: &CrateItems,
    segs: &[String],
    leading_colon: bool,
    module: &[String],
    active: &mut Vec<usize>,
) -> Option<ModuleTarget> {
    if leading_colon {
        return Some(ModuleTarget::Extern(segs.to_vec()));
    }
    if segs.is_empty() {
        return Some(ModuleTarget::Local(module.to_vec()));
    }
    let (cur, rest): (Vec<String>, &[String]) = match segs[0].as_str() {
        "crate" => (Vec::new(), &segs[1..]),
        "self" => (module.to_vec(), &segs[1..]),
        "super" => {
            let mut cur = module.to_vec();
            let mut i = 0;
            while i < segs.len() && segs[i] == "super" {
                cur.pop();
                i += 1;
            }
            return walk_module_rest(collected, cur, &segs[i..], active);
        }
        _ => {
            let x = &segs[0];
            let mut child = module.to_vec();
            child.push(x.clone());
            if is_module(collected, &child) {
                (child, &segs[1..])
            } else if let Some(idx) = find_binding_use(collected, module, x, active) {
                return with_active_use(active, idx, |active| {
                    let mut spliced = collected.uses[idx].target.clone();
                    spliced.extend(segs[1..].iter().cloned());
                    let leading = collected.uses[idx].leading_colon;
                    resolve_module(collected, &spliced, leading, module, active)
                });
            } else {
                let mut visited = Vec::new();
                if let Some(ModuleTarget::Local(m)) =
                    glob_child_module(collected, module, x, active, &mut visited)
                {
                    (m, &segs[1..])
                } else {
                    // A first segment not found locally names an extern crate; an
                    // extern glob must not capture it (`use libc::*;` must not turn
                    // `std::ptr` into `libc::std::ptr`).
                    return Some(ModuleTarget::Extern(segs.to_vec()));
                }
            }
        }
    };
    walk_module_rest(collected, cur, rest, active)
}

fn walk_module_rest(
    collected: &CrateItems,
    mut cur: Vec<String>,
    rest: &[String],
    active: &mut Vec<usize>,
) -> Option<ModuleTarget> {
    for i in 0..rest.len() {
        let after = &rest[i + 1..];
        match walk_module_seg(collected, &cur, &rest[i], after, active)? {
            ModuleTarget::Local(next) => cur = next,
            ModuleTarget::Extern(p) => return Some(ModuleTarget::Extern(p)),
        }
    }
    Some(ModuleTarget::Local(cur))
}

fn lookup_name(
    collected: &CrateItems,
    module: &[String],
    name: &str,
    active: &mut Vec<usize>,
) -> Option<Target> {
    let mut visited = Vec::new();
    let mut extern_glob = None;
    lookup_name_in(
        collected,
        module,
        name,
        active,
        &mut visited,
        &mut extern_glob,
    )
    .or_else(|| {
        // An extern crate's exports are not visible to the scanner, so a local glob
        // that defines the name wins over an extern glob.
        extern_glob.map(|mut p| {
            p.push(name.to_string());
            Target::Extern(p)
        })
    })
}

/// Definite resolutions only: a definition in `module`, a `use` binding, or a
/// local glob target that resolves the name (recursively). The first extern glob
/// target met anywhere in the walk is recorded in `extern_glob`; it is consulted
/// by `lookup_name` only after the whole local search fails. `visited` holds the
/// modules already searched for this name, so each module is searched once.
fn lookup_name_in(
    collected: &CrateItems,
    module: &[String],
    name: &str,
    active: &mut Vec<usize>,
    visited: &mut Vec<Vec<String>>,
    extern_glob: &mut Option<Vec<String>>,
) -> Option<Target> {
    if visited.iter().any(|m| m.as_slice() == module) {
        return None;
    }
    visited.push(module.to_vec());
    if defines_name(collected, module, name) {
        return Some(Target::Local(module.to_vec(), name.to_string()));
    }
    if let Some(idx) = find_binding_use(collected, module, name, active) {
        return resolve_use_target(collected, idx, active);
    }
    for (i, u) in collected.uses.iter().enumerate() {
        if u.binding.is_some() || u.module_path.as_slice() != module {
            continue;
        }
        if let Some(t) = with_active_use(active, i, |active| {
            match resolve_module(collected, &u.target, u.leading_colon, module, active) {
                Some(ModuleTarget::Local(m)) => {
                    lookup_name_in(collected, &m, name, active, visited, extern_glob)
                }
                Some(ModuleTarget::Extern(p)) => {
                    if extern_glob.is_none() {
                        *extern_glob = Some(p);
                    }
                    None
                }
                None => None,
            }
        }) {
            return Some(t);
        }
    }
    None
}

fn eci_libname(module_path: &[String], const_name: &str) -> String {
    let mut parts: Vec<&str> = module_path.iter().map(String::as_str).collect();
    parts.push(const_name);
    let joined = parts.join("_");
    let mut out = String::from("eci_");
    for c in joined.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    out.push_str(&format!(
        "_{:016x}",
        fnv1a64(format!("{}::{}", module_path.join("::"), const_name).as_bytes())
    ));
    out
}

fn resolve_against(manifest: &Path, p: &str) -> PathBuf {
    let path = Path::new(p);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        manifest.join(path)
    }
}

fn submodule_dir_for_file(path: &Path) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
    match name.as_deref() {
        Some("lib.rs") | Some("mod.rs") | Some("main.rs") => path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf(),
        _ => path.with_extension(""),
    }
}

fn walk_file(file_path: &Path, submodule_dir: &Path, mod_path: &[String], out: &mut CrateItems) {
    println!("cargo:rerun-if-changed={}", file_path.display());
    let src = std::fs::read_to_string(file_path).unwrap_or_else(|err| {
        panic!("{}: {err}", file_path.display());
    });
    let file = syn::parse_file(&src).unwrap_or_else(|err| {
        panic!("{}: {err}", file_path.display());
    });
    if !attrs_cfgs_hold(&file.attrs, file_path) {
        return;
    }
    walk_items(&file.items, file_path, submodule_dir, mod_path, out);
}

fn walk_items(
    items: &[Item],
    file_path: &Path,
    submodule_dir: &Path,
    mod_path: &[String],
    out: &mut CrateItems,
) {
    for item in items {
        if !item_cfgs_hold(item, file_path) {
            continue;
        }
        match item {
            Item::Type(alias) if alias.generics.params.is_empty() => {
                out.aliases.push(CollectedAlias {
                    module_path: mod_path.to_vec(),
                    name: unraw_ident(&alias.ident),
                    ty: (*alias.ty).clone(),
                });
            }
            Item::Struct(item) => {
                out.structs.push(CollectedStruct {
                    module_path: mod_path.to_vec(),
                    name: unraw_ident(&item.ident),
                    c_name: struct_c_name(&item.attrs),
                });
            }
            Item::Use(item) => {
                flatten_use(
                    mod_path,
                    item.leading_colon.is_some(),
                    &item.tree,
                    Vec::new(),
                    &mut out.uses,
                );
            }
            Item::Macro(mac) => {
                let last = mac
                    .mac
                    .path
                    .segments
                    .last()
                    .map(|seg| seg.ident.to_string());
                match last.as_deref() {
                    Some("external_compilation_info") => {
                        let parsed: EciInput =
                            syn::parse2(mac.mac.tokens.clone()).unwrap_or_else(|err| {
                                panic!("{}: {err}", file_path.display());
                            });
                        let eci = parsed.to_eci().unwrap_or_else(|err| {
                            panic!("{}: {err}", file_path.display());
                        });
                        out.ecis.push(CollectedEci {
                            module_path: mod_path.to_vec(),
                            name: unraw_ident(&parsed.name),
                            eci,
                        });
                    }
                    Some("llexternal") => {
                        let parsed: LlexternalHead = syn::parse2(mac.mac.tokens.clone())
                            .unwrap_or_else(|err| {
                                panic!("{}: {err}", file_path.display());
                            });
                        if attrs_cfgs_hold(&parsed.attrs, file_path) && parsed.macro_.is_some() {
                            out.llexternals.push(CollectedLlexternal {
                                file_path: file_path.to_path_buf(),
                                module_path: mod_path.to_vec(),
                                head: parsed,
                            });
                        }
                    }
                    Some("cextern_variable") => {
                        let parsed: CExternVariableHead = syn::parse2(mac.mac.tokens.clone())
                            .unwrap_or_else(|err| {
                                panic!("{}: {err}", file_path.display());
                            });
                        if attrs_cfgs_hold(&parsed.attrs, file_path) {
                            out.cextern_variables.push(CollectedCExternVariable {
                                file_path: file_path.to_path_buf(),
                                module_path: mod_path.to_vec(),
                                head: parsed,
                            });
                        }
                    }
                    Some("copaque_ptr") => {
                        let parsed: COpaquePtrHead = syn::parse2(mac.mac.tokens.clone())
                            .unwrap_or_else(|err| {
                                panic!("{}: {err}", file_path.display());
                            });
                        if attrs_cfgs_hold(&parsed.attrs, file_path) {
                            let name = unraw_ident(&parsed.name);
                            let to_name = format!("{name}_TO");
                            let ty: Type = syn::parse_str(&format!("*mut {to_name}"))
                                .unwrap_or_else(|err| {
                                    panic!("{}: copaque_ptr `{name}`: {err}", file_path.display());
                                });
                            out.structs.push(CollectedStruct {
                                module_path: mod_path.to_vec(),
                                name: to_name,
                                c_name: Some(parsed.c_name.clone()),
                            });
                            out.aliases.push(CollectedAlias {
                                module_path: mod_path.to_vec(),
                                name,
                                ty,
                            });
                            out.copaque_ptrs.push(CollectedCOpaquePtr {
                                file_path: file_path.to_path_buf(),
                                module_path: mod_path.to_vec(),
                                head: parsed,
                            });
                        }
                    }
                    Some("llexternal_use_eci") => {
                        let parsed: LlexternalUseEciHead = syn::parse2(mac.mac.tokens.clone())
                            .unwrap_or_else(|err| {
                                panic!("{}: {err}", file_path.display());
                            });
                        if attrs_cfgs_hold(&parsed.attrs, file_path) {
                            out.llexternal_use_ecis.push(CollectedLlexternalUseEci {
                                file_path: file_path.to_path_buf(),
                                module_path: mod_path.to_vec(),
                                head: parsed,
                            });
                        }
                    }
                    Some("include") => {
                        if let Some(included) = out_dir_include_path(&mac.mac)
                            && included.exists()
                        {
                            walk_included_file(&included, submodule_dir, mod_path, out);
                        }
                    }
                    _ => {}
                }
            }
            Item::Mod(module) => {
                let name = unraw_ident(&module.ident);
                let mut child_path = mod_path.to_vec();
                child_path.push(name.clone());
                out.modules.push(child_path.clone());
                match &module.content {
                    Some((_, items)) => {
                        let nested_dir = submodule_dir.join(&name);
                        walk_items(items, file_path, &nested_dir, &child_path, out);
                    }
                    None => {
                        let child_file = resolve_mod_file(
                            file_path,
                            submodule_dir,
                            &name,
                            path_attr(&module.attrs, file_path),
                        );
                        let child_dir = submodule_dir_for_file(&child_file);
                        walk_file(&child_file, &child_dir, &child_path, out);
                    }
                }
            }
            _ => {}
        }
    }
}

/// rustc `include!(concat!(env!("OUT_DIR"), "<literal>"))` — paste generated
/// items into this module the way rustc `include!` does.
fn out_dir_include_path(mac: &syn::Macro) -> Option<PathBuf> {
    let last = mac.path.segments.last()?;
    if last.ident != "include" {
        return None;
    }
    let expr: Expr = syn::parse2(mac.tokens.clone()).ok()?;
    let Expr::Macro(concat_expr) = expr else {
        return None;
    };
    if concat_expr.mac.path.segments.last()?.ident != "concat" {
        return None;
    }
    let args = Punctuated::<Expr, Token![,]>::parse_terminated
        .parse2(concat_expr.mac.tokens.clone())
        .ok()?;
    if args.len() != 2 {
        return None;
    }
    let Expr::Macro(env_expr) = &args[0] else {
        return None;
    };
    if env_expr.mac.path.segments.last()?.ident != "env" {
        return None;
    }
    let env_lit: Lit = syn::parse2(env_expr.mac.tokens.clone()).ok()?;
    let Lit::Str(env_key) = env_lit else {
        return None;
    };
    if env_key.value() != "OUT_DIR" {
        return None;
    }
    let Expr::Lit(lit) = &args[1] else {
        return None;
    };
    let Lit::Str(s) = &lit.lit else {
        return None;
    };
    let literal = s.value();
    let out_dir = std::env::var("OUT_DIR").ok()?;
    let mut path = PathBuf::from(out_dir);
    let rel = literal.trim_start_matches('/');
    if rel.is_empty() {
        return None;
    }
    path.push(rel);
    Some(path)
}

fn walk_included_file(
    file_path: &Path,
    submodule_dir: &Path,
    mod_path: &[String],
    out: &mut CrateItems,
) {
    // `file_path` sits under OUT_DIR: the running build script wrote it, so it
    // is an output, not a rerun trigger. Registering it would leave the
    // package dirty on every build, its mtime being newer than the run.
    let src = std::fs::read_to_string(file_path).unwrap_or_else(|err| {
        panic!("{}: {err}", file_path.display());
    });
    let file = syn::parse_file(&src).unwrap_or_else(|err| {
        panic!("{}: {err}", file_path.display());
    });
    if !attrs_cfgs_hold(&file.attrs, file_path) {
        return;
    }
    walk_items(&file.items, file_path, submodule_dir, mod_path, out);
}

/// `rffi.CStruct` `hints['c_name']` from `#[doc = "c_name: …"]`.
fn struct_c_name(attrs: &[Attribute]) -> Option<String> {
    for attr in attrs {
        let Meta::NameValue(nv) = &attr.meta else {
            continue;
        };
        if !nv.path.is_ident("doc") {
            continue;
        }
        let Expr::Lit(expr_lit) = &nv.value else {
            continue;
        };
        let Lit::Str(s) = &expr_lit.lit else {
            continue;
        };
        let trimmed = s.value();
        let trimmed = trimmed.trim();
        if let Some(rest) = trimmed.strip_prefix("c_name:") {
            let c_name = rest.trim();
            if !c_name.is_empty() {
                return Some(c_name.to_string());
            }
        }
    }
    None
}

/// rustc spells a keyword module `r#struct`; the file is still `struct.rs`.
fn unraw_ident(ident: &syn::Ident) -> String {
    let name = ident.to_string();
    match name.strip_prefix("r#") {
        Some(stem) => stem.to_string(),
        None => name,
    }
}

fn flatten_use(
    module_path: &[String],
    leading_colon: bool,
    tree: &UseTree,
    prefix: Vec<String>,
    out: &mut Vec<CollectedUse>,
) {
    match tree {
        UseTree::Path(p) => {
            let mut prefix = prefix;
            prefix.push(unraw_ident(&p.ident));
            flatten_use(module_path, leading_colon, &p.tree, prefix, out);
        }
        UseTree::Name(n) => {
            if n.ident == "self" {
                if let Some(binding) = prefix.last().cloned() {
                    out.push(CollectedUse {
                        module_path: module_path.to_vec(),
                        binding: Some(binding),
                        target: prefix,
                        leading_colon,
                    });
                }
            } else {
                let ident = unraw_ident(&n.ident);
                let mut target = prefix;
                target.push(ident.clone());
                out.push(CollectedUse {
                    module_path: module_path.to_vec(),
                    binding: Some(ident),
                    target,
                    leading_colon,
                });
            }
        }
        UseTree::Rename(r) => {
            let binding = unraw_ident(&r.rename);
            let mut target = prefix;
            if r.ident != "self" {
                target.push(unraw_ident(&r.ident));
            }
            out.push(CollectedUse {
                module_path: module_path.to_vec(),
                binding: Some(binding),
                target,
                leading_colon,
            });
        }
        UseTree::Glob(_) => {
            out.push(CollectedUse {
                module_path: module_path.to_vec(),
                binding: None,
                target: prefix,
                leading_colon,
            });
        }
        UseTree::Group(g) => {
            for tree in &g.items {
                flatten_use(module_path, leading_colon, tree, prefix.clone(), out);
            }
        }
    }
}

fn resolve_mod_file(
    current_file: &Path,
    submodule_dir: &Path,
    name: &str,
    path_attr: Option<String>,
) -> PathBuf {
    if let Some(p) = path_attr {
        let path = current_file
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(p);
        if !path.exists() {
            panic!("{}", path.display());
        }
        return path;
    }
    let rs = submodule_dir.join(format!("{name}.rs"));
    if rs.exists() {
        return rs;
    }
    let mod_rs = submodule_dir.join(name).join("mod.rs");
    if mod_rs.exists() {
        return mod_rs;
    }
    panic!("{}", rs.display());
}

fn path_attr(attrs: &[Attribute], file_path: &Path) -> Option<String> {
    for meta in expand_cfg_attr(attrs, file_path) {
        if !meta.path().is_ident("path") {
            continue;
        }
        let Meta::NameValue(nv) = meta else {
            continue;
        };
        if let Expr::Lit(expr_lit) = nv.value
            && let Lit::Str(s) = expr_lit.lit
        {
            return Some(s.value());
        }
    }
    None
}

fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(item) => &item.attrs,
        Item::Enum(item) => &item.attrs,
        Item::ExternCrate(item) => &item.attrs,
        Item::Fn(item) => &item.attrs,
        Item::ForeignMod(item) => &item.attrs,
        Item::Impl(item) => &item.attrs,
        Item::Macro(item) => &item.attrs,
        Item::Mod(item) => &item.attrs,
        Item::Static(item) => &item.attrs,
        Item::Struct(item) => &item.attrs,
        Item::Trait(item) => &item.attrs,
        Item::TraitAlias(item) => &item.attrs,
        Item::Type(item) => &item.attrs,
        Item::Union(item) => &item.attrs,
        Item::Use(item) => &item.attrs,
        _ => &[],
    }
}

fn item_cfgs_hold(item: &Item, file_path: &Path) -> bool {
    attrs_cfgs_hold(item_attrs(item), file_path)
}

fn expand_cfg_attr(attrs: &[Attribute], file_path: &Path) -> Vec<Meta> {
    let mut out = Vec::new();
    for attr in attrs {
        expand_meta(&attr.meta, file_path, &mut out);
    }
    out
}

fn expand_meta(meta: &Meta, file_path: &Path, out: &mut Vec<Meta>) {
    if meta.path().is_ident("cfg_attr") {
        let Meta::List(list) = meta else {
            return;
        };
        let nested =
            match Punctuated::<Meta, Token![,]>::parse_terminated.parse2(list.tokens.clone()) {
                Ok(p) => p,
                Err(err) => panic!("{}: {err}", file_path.display()),
            };
        let mut iter = nested.into_iter();
        let Some(pred) = iter.next() else {
            return;
        };
        if cfg_holds(&pred) {
            for inner in iter {
                expand_meta(&inner, file_path, out);
            }
        }
    } else {
        out.push(meta.clone());
    }
}

fn attrs_cfgs_hold(attrs: &[Attribute], file_path: &Path) -> bool {
    for meta in expand_cfg_attr(attrs, file_path) {
        if !meta.path().is_ident("cfg") {
            continue;
        }
        let Meta::List(list) = meta else {
            return false;
        };
        let pred = syn::parse2::<Meta>(list.tokens).unwrap_or_else(|err| {
            panic!("{}: {err}", file_path.display());
        });
        if !cfg_holds(&pred) {
            return false;
        }
    }
    true
}

fn cfg_holds(meta: &Meta) -> bool {
    match meta {
        Meta::Path(path) => {
            let Some(ident) = path.get_ident() else {
                return false;
            };
            let name = ident.to_string();
            if name == "test" || name == "doc" {
                return false;
            }
            std::env::var_os(format!("CARGO_CFG_{}", env_key(&name))).is_some()
        }
        Meta::NameValue(nv) => {
            let Some(ident) = nv.path.get_ident() else {
                return false;
            };
            let key = ident.to_string();
            let Expr::Lit(expr_lit) = &nv.value else {
                return false;
            };
            let Lit::Str(value) = &expr_lit.lit else {
                return false;
            };
            let value = value.value();
            if key == "feature" {
                return std::env::var_os(format!("CARGO_FEATURE_{}", env_key(&value))).is_some();
            }
            match std::env::var(format!("CARGO_CFG_{}", env_key(&key))) {
                Ok(v) => v.split(',').any(|item| item == value),
                Err(_) => false,
            }
        }
        Meta::List(list) => {
            let Some(ident) = list.path.get_ident() else {
                return false;
            };
            let nested =
                match Punctuated::<Meta, Token![,]>::parse_terminated.parse2(list.tokens.clone()) {
                    Ok(p) => p,
                    Err(_) => return false,
                };
            match ident.to_string().as_str() {
                "all" => nested.iter().all(cfg_holds),
                "any" => nested.iter().any(cfg_holds),
                "not" => nested.len() == 1 && !cfg_holds(&nested[0]),
                _ => false,
            }
        }
    }
}

fn env_key(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c == '-' {
                '_'
            } else {
                c.to_ascii_uppercase()
            }
        })
        .collect()
}

#[cfg(test)]
mod classify_cextern_rffi_type_tests {
    use super::{
        CIntDataModel, CexternDefaultCTypeError, CexternRffiCType, CollectedCExternVariable,
        CrateItems, cextern_c_type, cextern_default_c_type, cextern_template_is_ambiguous_int,
        classify_cextern_rffi_type, collect_inttype_groups_for_sites,
    };
    use std::path::PathBuf;

    fn path(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| (*s).to_string()).collect()
    }

    fn collected(src: &str) -> CollectedCExternVariable {
        CollectedCExternVariable {
            file_path: PathBuf::from("test.rs"),
            module_path: Vec::new(),
            head: syn::parse_str(src).unwrap_or_else(|err| panic!("{src}: {err}")),
        }
    }

    fn resolve_as_extern(
        path: &syn::Path,
        _module_path: &[String],
    ) -> Option<crate::cdecl::Resolved> {
        Some(crate::cdecl::Resolved::Extern(
            path.segments.iter().map(|s| s.ident.to_string()).collect(),
        ))
    }

    fn assert_ambiguous(model: &CIntDataModel, cases: &[(&str, &str, bool)]) {
        for (name, template, expected) in cases {
            assert_eq!(
                cextern_template_is_ambiguous_int(template, model),
                *expected,
                "{name} template {template} under {model:?}"
            );
        }
    }

    #[test]
    fn classifies_rffi_aliases() {
        assert_eq!(
            classify_cextern_rffi_type(&path(&["majit_rlib", "rffi", "CCHARPP"])),
            Some(CexternRffiCType::CharPP)
        );
        assert_eq!(
            classify_cextern_rffi_type(&path(&["majit_rlib", "rffi", "CCHARP"])),
            Some(CexternRffiCType::CharP)
        );
        assert_eq!(
            classify_cextern_rffi_type(&path(&["majit_rlib", "rffi", "INT"])),
            None
        );
        assert_eq!(
            classify_cextern_rffi_type(&path(&["majit_rlib", "rffi", "LONG"])),
            None
        );
    }

    #[test]
    fn ignores_paths_that_only_end_in_int() {
        assert_eq!(
            classify_cextern_rffi_type(&path(&["majit_rlib", "rffi", "UINT"])),
            None
        );
        assert_eq!(classify_cextern_rffi_type(&path(&["other", "INT"])), None);
        assert_eq!(
            classify_cextern_rffi_type(&path(&["majit_rlib", "rffi", "VOIDP"])),
            None
        );
    }

    #[test]
    fn from_cfg_lp64_llp64_ilp32() {
        let lp64 = CIntDataModel::from_cfg("linux", 64);
        assert_eq!(
            lp64,
            CIntDataModel {
                int_bits: 32,
                long_bits: 64,
                ptr_bits: 64
            }
        );
        let llp64 = CIntDataModel::from_cfg("windows", 64);
        assert_eq!(
            llp64,
            CIntDataModel {
                int_bits: 32,
                long_bits: 32,
                ptr_bits: 64
            }
        );
        let ilp32 = CIntDataModel::from_cfg("linux", 32);
        assert_eq!(
            ilp32,
            CIntDataModel {
                int_bits: 32,
                long_bits: 32,
                ptr_bits: 32
            }
        );
    }

    #[test]
    fn lp64_signed_int_and_long_classes_are_ambiguous() {
        let model = CIntDataModel::from_cfg("linux", 64);
        assert_ambiguous(
            &model,
            &[
                ("INT", "int @", true),
                ("LONG", "Signed @", true),
                ("LONGLONG", "Signed @", true),
                ("SIGNED", "Signed @", true),
                ("i32", "int @", true),
                ("i64", "Signed @", true),
                ("isize", "Signed @", true),
                ("std::ffi::c_long", "Signed @", true),
                ("UINT", "unsigned int @", false),
                ("ULONG", "size_t @", false),
                ("SHORT", "short @", false),
                ("CHAR", "char @", false),
                ("u32", "unsigned int @", false),
                ("u64", "size_t @", false),
                ("usize", "size_t @", false),
            ],
        );
    }

    #[test]
    fn llp64_only_signed_32_is_ambiguous() {
        let model = CIntDataModel::from_cfg("windows", 64);
        assert_ambiguous(
            &model,
            &[
                ("INT", "int @", true),
                ("LONG", "int @", true),
                ("i32", "int @", true),
                ("LONGLONG", "Signed @", false),
                ("SIGNED", "Signed @", false),
                ("i64", "Signed @", false),
                ("isize", "Signed @", false),
            ],
        );
    }

    #[test]
    fn cextern_c_type_ccharpp_feeds_generate_cextern_variable() {
        let item = collected(
            r#"pub os_get_environ, pub _os_set_environ = "environ", majit_rlib::rffi::CCHARPP, compilation_info = ECI"#,
        );
        let c_type = cextern_c_type(&item, &resolve_as_extern);
        assert_eq!(c_type, "char **");
        let eci = crate::generate_cextern_variable("environ", &c_type, false, false, &[]);
        assert!(
            eci.separate_module_sources[0].contains("char ** get_environ () { return environ; }"),
            "{:?}",
            eci.separate_module_sources
        );
    }

    #[test]
    fn cextern_c_type_keeps_explicit_int() {
        let item = collected(
            r#"pub _get_errno, pub _set_errno = "errno", majit_rlib::rffi::INT, compilation_info = ECI, c_type = "int""#,
        );
        assert_eq!(cextern_c_type(&item, &resolve_as_extern), "int");
    }

    #[test]
    fn cextern_c_type_short_is_not_ambiguous() {
        let item = collected(
            r#"pub get_x, pub set_x = "x", majit_rlib::rffi::SHORT, compilation_info = ECI"#,
        );
        assert_eq!(cextern_c_type(&item, &resolve_as_extern), "short");
    }

    #[test]
    #[should_panic(expected = "ambiguous type on 32-bit machines: give a c_type")]
    fn cextern_c_type_int_without_c_type_is_ambiguous() {
        let item = collected(
            r#"pub get_x, pub set_x = "x", majit_rlib::rffi::INT, compilation_info = ECI"#,
        );
        let _ = cextern_c_type(&item, &resolve_as_extern);
    }

    #[test]
    #[should_panic(expected = "ambiguous type on 32-bit machines: give a c_type")]
    fn cextern_c_type_i32_without_c_type_is_ambiguous() {
        let item = collected(r#"pub get_x, pub set_x = "x", i32, compilation_info = ECI"#);
        let _ = cextern_c_type(&item, &resolve_as_extern);
    }

    #[test]
    fn cextern_default_c_type_accepts_primitives() {
        let model = CIntDataModel::from_cfg("linux", 64);
        assert_eq!(
            cextern_default_c_type("double @", &model, false),
            Ok("double".into())
        );
        assert_eq!(
            cextern_default_c_type("float @", &model, false),
            Ok("float".into())
        );
        assert_eq!(
            cextern_default_c_type("char @", &model, false),
            Ok("char".into())
        );
        assert_eq!(
            cextern_default_c_type("void @", &model, false),
            Ok("void".into())
        );
        assert_eq!(
            cextern_default_c_type("unsigned int @", &model, false),
            Ok("unsigned int".into())
        );
        assert_eq!(
            cextern_default_c_type("int @", &model, false),
            Err(CexternDefaultCTypeError::AmbiguousInt)
        );
    }

    #[test]
    fn cextern_default_c_type_rejects_non_primitives() {
        let model = CIntDataModel::from_cfg("linux", 64);
        for template in ["void *@", "struct foo @", "pid_t @", "const char *@"] {
            assert_eq!(
                cextern_default_c_type(template, &model, false),
                Err(CexternDefaultCTypeError::NoPrimitive),
                "{template}"
            );
        }
    }

    #[test]
    fn cextern_default_c_type_accepts_char_pointer_templates() {
        let model = CIntDataModel::from_cfg("linux", 64);
        assert_eq!(
            cextern_default_c_type("char *@", &model, false),
            Ok("char *".into())
        );
        assert_eq!(
            cextern_default_c_type("char **@", &model, false),
            Ok("char **".into())
        );
        assert_eq!(
            cextern_default_c_type("const char *@", &model, false),
            Err(CexternDefaultCTypeError::NoPrimitive)
        );
        assert_eq!(
            cextern_default_c_type("char *@", &model, true),
            Err(CexternDefaultCTypeError::NoPrimitive)
        );
        assert_eq!(
            cextern_default_c_type("char **@", &model, true),
            Err(CexternDefaultCTypeError::NoPrimitive)
        );
    }

    #[test]
    fn cextern_type_site_collects_measurable_libc_names() {
        let collected = CrateItems::default();
        let uid: syn::Type = syn::parse_str("libc::uid_t").unwrap();
        let gid: syn::Type = syn::parse_str("libc::gid_t").unwrap();
        let pid: syn::Type = syn::parse_str("libc::pid_t").unwrap();
        let time: syn::Type = syn::parse_str("libc::time_t").unwrap();
        let sock: syn::Type = syn::parse_str("libc::socklen_t").unwrap();
        let ino: syn::Type = syn::parse_str("libc::ino_t").unwrap();
        let charp: syn::Type = syn::parse_str("*mut std::ffi::c_char").unwrap();
        let uid_ty: [&syn::Type; 1] = [&uid];
        let gid_ty: [&syn::Type; 1] = [&gid];
        let pid_ty: [&syn::Type; 1] = [&pid];
        let time_ty: [&syn::Type; 1] = [&time];
        let sock_ty: [&syn::Type; 1] = [&sock];
        let ino_ty: [&syn::Type; 1] = [&ino];
        let charp_ty: [&syn::Type; 1] = [&charp];
        let empty: &[String] = &[];
        let (rffi_names, simple_groups) = collect_inttype_groups_for_sites(
            &collected,
            [
                (uid_ty.as_slice(), empty, 0usize),
                (gid_ty.as_slice(), empty, 0),
                (pid_ty.as_slice(), empty, 1),
                (time_ty.as_slice(), empty, 1),
                (sock_ty.as_slice(), empty, 0),
                (ino_ty.as_slice(), empty, 0),
                (charp_ty.as_slice(), empty, 0),
            ],
        );
        assert_eq!(rffi_names, vec!["pid_t".to_string(), "time_t".to_string()]);
        assert_eq!(
            simple_groups,
            vec![(
                0usize,
                vec![
                    "uid_t".to_string(),
                    "gid_t".to_string(),
                    "socklen_t".to_string()
                ]
            )]
        );
    }

    #[test]
    fn cextern_c_type_uint_is_not_ambiguous() {
        let item = collected(
            r#"pub get_x, pub set_x = "x", majit_rlib::rffi::UINT, compilation_info = ECI"#,
        );
        assert_eq!(cextern_c_type(&item, &resolve_as_extern), "unsigned int");
    }

    #[test]
    fn cextern_c_type_double_is_primitive() {
        let item = collected(
            r#"pub get_x, pub set_x = "x", majit_rlib::rffi::DOUBLE, compilation_info = ECI"#,
        );
        assert_eq!(cextern_c_type(&item, &resolve_as_extern), "double");
    }

    #[test]
    #[should_panic(expected = "no primitive C type for this type: give a c_type")]
    fn cextern_c_type_voidp_needs_c_type() {
        let item = collected(
            r#"pub get_x, pub set_x = "x", majit_rlib::rffi::VOIDP, compilation_info = ECI"#,
        );
        let _ = cextern_c_type(&item, &resolve_as_extern);
    }

    #[test]
    fn cextern_c_type_unmeasured_extern_typedef_keeps_c_name() {
        let ino = collected(r#"pub get_x, pub set_x = "x", libc::ino_t, compilation_info = ECI"#);
        assert_eq!(cextern_c_type(&ino, &resolve_as_extern), "ino_t");
        // Unmeasured via this helper; ambiguity needs measurement, which
        // `merge_cextern_variables` performs for SIMPLE_TYPES names.
        let pid = collected(r#"pub get_x, pub set_x = "x", libc::pid_t, compilation_info = ECI"#);
        assert_eq!(cextern_c_type(&pid, &resolve_as_extern), "pid_t");
        let pid_bare = collected(r#"pub get_x, pub set_x = "x", pid_t, compilation_info = ECI"#);
        assert_eq!(cextern_c_type(&pid_bare, &resolve_as_extern), "pid_t");
    }

    #[test]
    #[should_panic(expected = "no primitive C type for this type: give a c_type")]
    fn cextern_c_type_struct_needs_c_type() {
        let item = collected(r#"pub get_x, pub set_x = "x", stat, compilation_info = ECI"#);
        let _ = cextern_c_type(&item, &resolve_as_extern);
    }

    #[test]
    #[should_panic(expected = "no primitive C type for this type: give a c_type")]
    fn cextern_c_type_local_struct_needs_c_type() {
        let item = collected(r#"pub get_x, pub set_x = "x", Foo, compilation_info = ECI"#);
        let resolve = |path: &syn::Path, _module_path: &[String]| {
            Some(crate::cdecl::Resolved::LocalStruct {
                name: path.segments.last().unwrap().ident.to_string(),
                c_name: None,
            })
        };
        let _ = cextern_c_type(&item, &resolve);
    }

    #[test]
    #[should_panic(expected = "no primitive C type for this type: give a c_type")]
    fn cextern_c_type_pointer_to_char_array_is_not_ccharp() {
        let item = collected(
            r#"pub get_x, pub set_x = "x", *mut [std::ffi::c_char; 4], compilation_info = ECI"#,
        );
        let _ = cextern_c_type(&item, &resolve_as_extern);
    }

    #[test]
    fn cextern_c_type_char_pointer_is_ccharp() {
        let item = collected(
            r#"pub get_x, pub set_x = "x", *mut std::ffi::c_char, compilation_info = ECI"#,
        );
        assert_eq!(cextern_c_type(&item, &resolve_as_extern), "char *");
    }
}
