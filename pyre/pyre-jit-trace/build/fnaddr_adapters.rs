//! Build-time word-ABI adapters for symbolic residual callees.
//!
//! RPython analog: `rtyper.py` `getfunctionptr(graph)` — one compiled C
//! function per nameable graph. Each selected `SymbolicFnaddrTarget` becomes
//! an `extern "C"` trampoline that rebuilds typed arguments from registers
//! (`JitWordArg`) and converts the result back (`JitWordRet`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use majit_ir::descr::ArrayFlag;
use majit_ir::helper_fnaddr::NATIVE_ENTRY_SUFFIX;
use majit_translate::fnaddr_publication::{
    AdapterPlan, ArgConversion, CallPathError, PlannedArg, ResultConversion, RtypedShape,
    SliceElem, adapter_call_path, arg_reject_detail, arity_reject_detail, fn_ptr_rust_type,
    is_pyerror_adt, is_unsized_spelling, parse_abi, plan_adapter, plan_fn_ptr_stub,
    record_result_is_drop_unowned, result_needs_gc_ctor, result_needs_pyerror_word,
    result_reject_detail, spell_instance_arg, spell_rtyped_copy_ty, unnameable_call_reason,
};
use majit_translate::jitcode::{BhFieldSpec, BhSizeSpec};
use majit_translate::pipeline::{
    FnPtrSignature, GraphIdentity, SourceParamSlot, SymbolicFnaddrTarget, SymbolicTargetDecl,
    TyShape,
};
use serde::Serialize;

/// Generator schema hashed into the extraction-owned publication key.
/// Bump when `manifest.json` / `targets.json` fields change meaning.
pub const FNADDR_PUBLICATION_SCHEMA: &str = "16";

/// Crate stamps whose `source=`/config identity lines join the combined key.
/// Order matches `scripts/llbc_extract.py` `FNADDR_PUBLICATION_CRATES`.
const FNADDR_PUBLICATION_CRATES: &[&str] = &[
    "majit-rlib",
    "pyre-object",
    "pyre-interpreter",
    "pyre-module",
    "pyre-jit",
];

/// Stamp fields that form one crate's publication identity. Matches
/// `scripts/llbc_extract.py` `FNADDR_PUBLICATION_STAMP_KEYS`: `source=` plus
/// configuration, excluding `closure=` (residual detector) and `artefacts=`
/// (output bytes).
const FNADDR_PUBLICATION_STAMP_KEYS: &[&str] = &[
    "crate",
    "platform",
    "charon",
    "fingerprint_schema",
    "extraction_abi",
    "features",
    "flags",
    "charon_flags",
    "layout_targets",
    "layout_flags",
    "layout_rustflags",
    "source",
    "external",
];

// pyre-jit-trace has no runtime dependency on pyre-module, so its graphs are not adapted here.
const ALLOWED_CRATES: &[&str] = &["pyre_object", "pyre_interpreter", "majit_rlib"];

/// First-failing skip reasons, in check order.
const SKIP_REASONS: &[&str] = &[
    "no-abi",
    "no-decl",
    "not-public",
    "not-local",
    "generic",
    "crate",
    "arity",
    "arg-shape",
    "ret-shape",
    "arg-fat-layout",
    "ret-fat-layout",
    "closure-unnameable",
    "nested-fn",
    "path",
];

/// Strict and reserved keywords (Rust 2024). A path segment that matches
/// one is written as a raw identifier (`type` → `r#type`).
fn is_rust_keyword(seg: &str) -> bool {
    matches!(
        seg,
        "abstract"
            | "as"
            | "async"
            | "await"
            | "become"
            | "box"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "do"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "final"
            | "fn"
            | "for"
            | "gen"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "macro"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "override"
            | "priv"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "try"
            | "type"
            | "typeof"
            | "unsafe"
            | "unsized"
            | "use"
            | "virtual"
            | "where"
            | "while"
            | "yield"
    )
}

fn skip_index(reason: &str) -> usize {
    SKIP_REASONS
        .iter()
        .position(|&r| r == reason)
        .expect("skip reason is in SKIP_REASONS")
}

fn crate_head(path: &str) -> Option<&str> {
    let head = path.split("::").next().filter(|s| !s.is_empty())?;
    Some(head)
}

/// `(cargo dir name, rust crate, src prefix)` for owner crates.
const CRATE_SRC: &[(&str, &str, &str)] = &[
    ("majit-rlib", "majit_rlib", "majit/majit-rlib/src/"),
    ("pyre-object", "pyre_object", "pyre/pyre-object/src/"),
    (
        "pyre-interpreter",
        "pyre_interpreter",
        "pyre/pyre-interpreter/src/",
    ),
    ("pyre-module", "pyre_module", "pyre/pyre-module/src/"),
    ("pyre-jit", "pyre_jit", "pyre/pyre-jit/src/"),
];

fn rust_ident(seg: &str) -> Option<String> {
    if seg.is_empty()
        || !seg
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        || !seg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return None;
    }
    if is_rust_keyword(seg) {
        Some(format!("r#{seg}"))
    } else {
        Some(seg.to_string())
    }
}

fn normalize_source_path(source: &str) -> std::borrow::Cow<'_, str> {
    if source.contains('\\') {
        std::borrow::Cow::Owned(source.replace('\\', "/"))
    } else {
        std::borrow::Cow::Borrowed(source)
    }
}

fn file_module_path(source: &str) -> Option<(&'static str, Vec<String>)> {
    let source = normalize_source_path(source);
    for &(cargo, rust_name, prefix) in CRATE_SRC {
        let Some(rest) = source.strip_prefix(prefix) else {
            continue;
        };
        let rest = rest
            .strip_suffix("/mod.rs")
            .or_else(|| rest.strip_suffix(".rs"))?;
        let mut segs = vec![rust_name.to_string()];
        if rest != "lib" {
            segs.extend(
                rest.split('/')
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
            );
        }
        return Some((cargo, segs));
    }
    None
}

fn module_key(module: &[String]) -> String {
    module.join("__")
}

fn has_inline_mod(text: &str, name: &str) -> bool {
    text.contains(&format!("mod {name} {{"))
}

fn is_real_owner_module(repo: &Path, source: &str, module: &[String]) -> bool {
    let source = normalize_source_path(source);
    let Some((_, file_mod)) = file_module_path(source.as_ref()) else {
        return false;
    };
    if module == file_mod.as_slice() {
        return true;
    }
    if module.len() <= file_mod.len() || module[..file_mod.len()] != file_mod {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(repo.join(source.as_ref())) else {
        return false;
    };
    module[file_mod.len()..]
        .iter()
        .all(|seg| has_inline_mod(&text, seg))
}

fn is_owner_crate_item(target: &SymbolicFnaddrTarget) -> bool {
    let rust_decl_path = target.decl_path.as_deref().unwrap_or(&target.path);
    crate_head(rust_decl_path).is_some_and(|head| ALLOWED_CRATES.contains(&head))
}

/// Marker crate that publishes a `register_external!` adapter. Generic and
/// method targets keep the ordinary skip path.
fn registered_external_owner(decl: &SymbolicTargetDecl) -> Option<&str> {
    if !decl.registered_external || decl.is_generic || decl.is_method {
        return None;
    }
    decl.registered_external_owner
        .as_deref()
        .filter(|owner| ALLOWED_CRATES.contains(owner))
}

fn crate_src_for_rust(rust_name: &str) -> Option<(&'static str, &'static str, &'static str)> {
    CRATE_SRC
        .iter()
        .copied()
        .find(|(_, rust, _)| *rust == rust_name)
}

fn crate_src_prefix(rust_name: &str) -> Option<&'static str> {
    CRATE_SRC
        .iter()
        .find(|(_, rust, _)| *rust == rust_name)
        .map(|(_, _, prefix)| *prefix)
}

fn crate_lib_rs(cargo: &str) -> Option<(&'static str, String)> {
    CRATE_SRC
        .iter()
        .find(|(name, _, _)| *name == cargo)
        .map(|(_, rust, prefix)| (*rust, format!("{prefix}lib.rs")))
}

fn walk_rs_files(dir: &Path, acc: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_rs_files(&path, acc);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            acc.push(path);
        }
    }
}

fn extract_include_keys(text: &str) -> Vec<String> {
    // `env!("MAJIT_FNADDR_PUBLICATION_DIR")` quotes the env name first.
    // Take the `"/<key>.rs"` operand of the concat, not those quotes.
    let mut keys = Vec::new();
    let marker = "MAJIT_FNADDR_PUBLICATION_DIR";
    let mut rest = text;
    while let Some(idx) = rest.find(marker) {
        let after = &rest[idx + marker.len()..];
        if let Some(slash) = after.find("\"/") {
            let quoted = &after[slash + 2..];
            if let Some(end) = quoted.find(".rs\"") {
                let name = &quoted[..end];
                if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    keys.push(name.to_string());
                }
            }
        }
        rest = &rest[idx + marker.len()..];
    }
    keys
}

/// `(repo-relative source file, module key)` for each `__majit_fnaddr` include.
fn scan_fnaddr_anchors(repo: &Path) -> BTreeMap<(String, String), ()> {
    let mut out = BTreeMap::new();
    for &(_cargo, rust_name, prefix) in CRATE_SRC {
        let src_dir = repo.join(prefix);
        let mut files = Vec::new();
        walk_rs_files(&src_dir, &mut files);
        for path in files {
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            if !text.contains("__majit_fnaddr") {
                continue;
            }
            let rel = path
                .strip_prefix(repo)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            for include_key in extract_include_keys(&text) {
                let module_key = if include_key == "__index" {
                    rust_name.to_string()
                } else {
                    include_key
                };
                out.insert((rel.clone(), module_key), ());
            }
        }
    }
    out
}

/// A file module is declared `mod name;` and an inline one `mod name {`.
/// `mod host_seam_stub;` must not match `host_seam`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ModForm {
    File,
    Inline,
}

fn strip_mod_visibility(trimmed: &str) -> &str {
    if let Some(rest) = trimmed.strip_prefix("pub ") {
        return rest;
    }
    if let Some(rest) = trimmed.strip_prefix("pub(crate) ") {
        return rest;
    }
    if let Some(rest) = trimmed.strip_prefix("pub(super) ") {
        return rest;
    }
    if let Some(after) = trimmed.strip_prefix("pub(in ") {
        if let Some(close) = after.find(')') {
            let rest = &after[close + 1..];
            if let Some(rest) = rest.strip_prefix(' ') {
                return rest;
            }
        }
    }
    trimmed
}

fn line_is_pyre_module_init_decl(trimmed: &str, name: &str) -> bool {
    let Some(idx) = trimmed.find("pyre_module_init!") else {
        return false;
    };
    let prefix = trimmed[..idx].trim();
    if !prefix.is_empty() && !prefix.ends_with("::") {
        return false;
    }
    let after_macro = trimmed[idx + "pyre_module_init!".len()..].trim_start();
    let Some(after_paren) = after_macro.strip_prefix('(') else {
        return false;
    };
    let ident = after_paren.trim_start();
    let Some(after_name) = ident.strip_prefix(name) else {
        return false;
    };
    if after_name
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return false;
    }
    let after_close = after_name.trim_start().strip_prefix(')');
    after_close.is_some_and(|rest| rest.trim_start().starts_with(';'))
}

fn line_is_mod_decl(trimmed: &str, name: &str, form: ModForm) -> bool {
    if form == ModForm::File && line_is_pyre_module_init_decl(trimmed, name) {
        return true;
    }
    let Some(after_kw) = strip_mod_visibility(trimmed).strip_prefix("mod ") else {
        return false;
    };
    let after_kw = after_kw.trim_start();
    let ident = after_kw.strip_prefix("r#").unwrap_or(after_kw);
    let Some(after_name) = ident.strip_prefix(name) else {
        return false;
    };
    if after_name
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return false;
    }
    let after_name = after_name.trim_start();
    match form {
        ModForm::File => after_name.starts_with(';'),
        ModForm::Inline => after_name.starts_with('{'),
    }
}

fn cfg_before_mod(text: &str, name: &str, form: ModForm) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut found = None;
    for (i, line) in lines.iter().enumerate() {
        if line_is_mod_decl(line.trim(), name, form) {
            found = Some(i);
            break;
        }
    }
    let Some(idx) = found else {
        return Vec::new();
    };
    let mut cfgs = Vec::new();
    let mut j = idx;
    while j > 0 {
        j -= 1;
        let trimmed = lines[j].trim();
        if trimmed.is_empty() {
            continue;
        }
        // An attribute may span lines (`#[cfg(all(` ... `))]`); join it back
        // to the line that opens it.
        let Some(start) = attr_start_line(&lines, j) else {
            break;
        };
        let attr = lines[start..=j]
            .iter()
            .map(|line| line.trim())
            .collect::<Vec<_>>()
            .join(" ");
        j = start;
        if let Some(inner) = attr.strip_prefix("#[cfg(") {
            if let Some(inner) = inner.strip_suffix(")]") {
                cfgs.push(inner.to_string());
                continue;
            }
        }
        if attr.starts_with("#[") && attr.ends_with(']') {
            continue;
        }
        break;
    }
    cfgs.reverse();
    cfgs
}

/// The line opening the attribute that ends on `end`, or `None` when `end`
/// does not end an attribute.
fn attr_start_line(lines: &[&str], end: usize) -> Option<usize> {
    let last = lines[end].trim();
    if last.starts_with("#[") {
        return Some(end);
    }
    if !last.ends_with(']') {
        return None;
    }
    let mut k = end;
    while k > 0 {
        k -= 1;
        let trimmed = lines[k].trim();
        if trimmed.starts_with("#[") {
            return Some(k);
        }
        if trimmed.ends_with(';') || trimmed.ends_with('{') || trimmed.ends_with('}') {
            return None;
        }
    }
    None
}

fn child_source_file(parent_rs: &Path, seg: &str) -> Option<PathBuf> {
    let name = parent_rs.file_name()?.to_str()?;
    if name != "lib.rs" && name != "mod.rs" {
        return None;
    }
    let dir = parent_rs.parent()?;
    let as_dir = dir.join(seg).join("mod.rs");
    if as_dir.is_file() {
        return Some(as_dir);
    }
    Some(dir.join(format!("{seg}.rs")))
}

fn cfg_attrs_for_file_module(repo: &Path, rust_crate: &str, file_mod: &[String]) -> Vec<String> {
    let Some(prefix) = crate_src_prefix(rust_crate) else {
        return Vec::new();
    };
    let mut current = repo.join(prefix).join("lib.rs");
    let mut cfgs = Vec::new();
    for seg in file_mod.iter().skip(1) {
        let Ok(text) = std::fs::read_to_string(&current) else {
            break;
        };
        cfgs.extend(cfg_before_mod(&text, seg, ModForm::File));
        let Some(next) = child_source_file(&current, seg) else {
            break;
        };
        current = next;
    }
    cfgs
}

fn crate_item_path(file_mod: &[String]) -> Option<String> {
    if file_mod.len() <= 1 {
        return None;
    }
    let mut out = String::from("crate");
    for seg in &file_mod[1..] {
        let ident = rust_ident(seg)?;
        out.push_str("::");
        out.push_str(&ident);
    }
    Some(out)
}

fn escape_rust_string(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

const WORD_ADAPTER_SRC: &str = r#"use core::ptr::NonNull;

pub trait JitWordArg: Sized {
    type Reg: Copy;
    unsafe fn from_reg(reg: Self::Reg) -> Self;
}

#[allow(dead_code)]
pub trait JitWordRet {
    type Reg: Copy;
    fn into_reg(self) -> Self::Reg;
}

macro_rules! word_int {
    ($($t:ty),* $(,)?) => {
        $(
            impl JitWordArg for $t {
                type Reg = i64;
                unsafe fn from_reg(reg: Self::Reg) -> Self {
                    reg as $t
                }
            }
            impl JitWordRet for $t {
                type Reg = i64;
                fn into_reg(self) -> Self::Reg {
                    self as i64
                }
            }
        )*
    };
}

word_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl JitWordArg for bool {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        reg != 0
    }
}
impl JitWordRet for bool {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as i64
    }
}
impl JitWordArg for char {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        char::from_u32(reg as u32).unwrap_or('\0')
    }
}
impl JitWordRet for char {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as i64
    }
}
impl<T> JitWordArg for *const T {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        reg as usize as *const T
    }
}
impl<T> JitWordRet for *const T {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as usize as i64
    }
}
impl<T> JitWordArg for *mut T {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        reg as usize as *mut T
    }
}
impl<T> JitWordRet for *mut T {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as usize as i64
    }
}
impl<T: Sized> JitWordArg for Option<*const T> {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        let p = reg as usize as *const T;
        if p.is_null() { None } else { Some(p) }
    }
}
impl<T: Sized> JitWordRet for Option<*const T> {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self.map_or(0, |p| {
            debug_assert!(!p.is_null(), "Some(null) has no residual word");
            p as usize as i64
        })
    }
}
impl<T: Sized> JitWordArg for Option<*mut T> {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        let p = reg as usize as *mut T;
        if p.is_null() { None } else { Some(p) }
    }
}
impl<T: Sized> JitWordRet for Option<*mut T> {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self.map_or(0, |p| {
            debug_assert!(!p.is_null(), "Some(null) has no residual word");
            p as usize as i64
        })
    }
}
impl<T> JitWordArg for NonNull<T> {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        NonNull::new(reg as usize as *mut T).expect("null NonNull residual argument")
    }
}
impl<T> JitWordRet for NonNull<T> {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self.as_ptr() as usize as i64
    }
}
impl<T> JitWordArg for Option<NonNull<T>> {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        NonNull::new(reg as usize as *mut T)
    }
}
impl<T> JitWordRet for Option<NonNull<T>> {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self.map_or(0, |p| p.as_ptr() as usize as i64)
    }
}
impl<'a, T: Sized> JitWordArg for &'a T {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        unsafe { &*(reg as usize as *const T) }
    }
}
impl<'a, T: Sized> JitWordArg for &'a mut T {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        unsafe { &mut *(reg as usize as *mut T) }
    }
}
impl<'a, T: Sized> JitWordArg for Option<&'a T> {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        if reg == 0 {
            None
        } else {
            Some(unsafe { &*(reg as usize as *const T) })
        }
    }
}
impl<'a, T: Sized> JitWordArg for Option<&'a mut T> {
    type Reg = i64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        if reg == 0 {
            None
        } else {
            Some(unsafe { &mut *(reg as usize as *mut T) })
        }
    }
}
impl<'a, T: Sized> JitWordRet for &'a T {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as *const T as usize as i64
    }
}
impl<'a, T: Sized> JitWordRet for &'a mut T {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as *mut T as usize as i64
    }
}
impl JitWordArg for f64 {
    type Reg = f64;
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        reg
    }
}
impl JitWordRet for f64 {
    type Reg = f64;
    fn into_reg(self) -> Self::Reg {
        self
    }
}
impl JitWordRet for () {
    type Reg = ();
    fn into_reg(self) -> Self::Reg {}
}
/// `history.py` `getkind`: raw `Ptr(FuncType)` is one int word.
#[inline(always)]
#[allow(dead_code)]
pub unsafe fn fnptr_from_reg<F>(reg: i64) -> F {
    const { assert!(core::mem::size_of::<F>() == core::mem::size_of::<usize>()); }
    unsafe { core::mem::transmute_copy(&(reg as usize)) }
}
#[inline(always)]
#[allow(dead_code)]
pub fn fnptr_into_reg<F: Copy>(f: F) -> i64 {
    const { assert!(core::mem::size_of::<F>() == core::mem::size_of::<usize>()); }
    unsafe { core::mem::transmute_copy::<F, usize>(&f) as i64 }
}

const _: unsafe fn(i64) -> i64 = <i64 as JitWordArg>::from_reg;
"#;

struct SelectedAdapter<'a> {
    index: usize,
    path: &'a str,
    /// `SymbolicFnaddrTarget.native_entry`.
    native_entry: bool,
    rust_path: String,
    plan: AdapterPlan,
    crate_head: &'a str,
    cargo_dir: &'static str,
    owner_source_file: std::borrow::Cow<'a, str>,
    owner_module: Vec<String>,
    file_module: Vec<String>,
    instance_args: &'a [String],
    layouts: &'a [Arc<BhSizeSpec>],
    /// Per-source-parameter graph `MutRef<T>` stamp (`SymbolicFnaddrTarget.cell_args`).
    cells: Vec<bool>,
    /// `SymbolicFnaddrTarget::interior_args`.
    interior_args: &'a [(usize, usize)],
    /// `SymbolicTargetDecl::leaves_caller_roots`.
    leaves_caller_roots: bool,
    /// A call stub (`SymbolicFnaddrTarget::fn_ptr`): the formal `func` is the
    /// pointer `rust_path` calls.
    calls_fn_ptr: bool,
}

struct Skip {
    reason: &'static str,
    detail: Option<&'static str>,
}

impl From<&'static str> for Skip {
    fn from(reason: &'static str) -> Self {
        Self {
            reason,
            detail: None,
        }
    }
}

fn skip_detailed(reason: &'static str, detail: &'static str) -> Skip {
    Skip {
        reason,
        detail: Some(detail),
    }
}

fn path_identity_skip(target: &SymbolicFnaddrTarget) -> Skip {
    if target.identity.synthetic.is_some() {
        skip_detailed("path", "synthetic")
    } else {
        Skip::from("path")
    }
}

/// `descr.py CallDescr.create_call_stub`: the stub of one function-pointer
/// type. It calls the `func` it is given, so it has no owner module; it is
/// written beside the interpreter's adapters, whose `jit_publish_residual_error`
/// its exception arm needs.
fn select_fn_ptr_stub<'a>(
    index: usize,
    target: &'a SymbolicFnaddrTarget,
    signature: &FnPtrSignature,
    layouts: &'a [Arc<BhSizeSpec>],
) -> Result<SelectedAdapter<'a>, &'static str> {
    let plan = plan_fn_ptr_stub(target)?;
    attach_rtyped_layouts(&plan.result, layouts)?;
    let ty = fn_ptr_rust_type(signature)
        .ok_or("unspelled-type")?
        .replace("pyre_interpreter::", "crate::");
    let module = vec!["pyre_interpreter".to_string(), "gateway".to_string()];
    Ok(SelectedAdapter {
        native_entry: false,
        index,
        path: &target.path,
        rust_path: format!("(::core::mem::transmute::<usize, {ty}>(func as usize))"),
        cells: vec![false; plan.args.len()],
        plan,
        crate_head: "pyre_interpreter",
        cargo_dir: "pyre-interpreter",
        owner_source_file: std::borrow::Cow::Borrowed("pyre/pyre-interpreter/src/gateway.rs"),
        owner_module: module.clone(),
        file_module: module,
        instance_args: &[],
        layouts,
        leaves_caller_roots: false,
        interior_args: &[],
        calls_fn_ptr: true,
    })
}

/// Diagnostic wrapper over [`plan_adapter`]. First-failing bucket names
/// stay the census order: no-abi, no-decl, not-local, generic, crate,
/// then arity/arg-shape/ret-shape from the plan, then path.
fn select_target<'a>(
    index: usize,
    target: &'a SymbolicFnaddrTarget,
    repo: &Path,
    private_types: &BTreeSet<String>,
    layouts: &'a [Arc<BhSizeSpec>],
) -> Result<SelectedAdapter<'a>, Skip> {
    if target.abi.as_deref().and_then(parse_abi).is_none() {
        return Err(Skip::from("no-abi"));
    }
    let Some(decl) = target.decl.as_ref() else {
        return Err(Skip::from("no-decl"));
    };
    let registered_owner = registered_external_owner(decl);
    if !decl.is_local && !is_owner_crate_item(target) && registered_owner.is_none() {
        return Err(Skip::from("not-local"));
    }
    // A nonempty `identity.instance_args` names a concrete graph
    // (`FunctionDesc.cachedgraph`). The template with empty args is a
    // generic fn pointer (E0282); spellable instances get turbofish.
    if decl.is_generic {
        if target.identity.instance_args.is_empty() {
            return Err(skip_detailed("generic", "empty-instance-args"));
        }
        let rust_decl_path = target.decl_path.as_deref().unwrap_or(&target.path);
        let Some(head) = crate_head(rust_decl_path) else {
            return Err(Skip::from("crate"));
        };
        for arg in &target.identity.instance_args {
            if let Err(skip) = spell_instance_arg(arg, head) {
                return Err(skip_detailed("generic", skip.as_str()));
            }
        }
    }
    let rust_decl_path = target.decl_path.as_deref().unwrap_or(&target.path);
    let head = if let Some(owner) = registered_owner {
        owner
    } else {
        let Some(head) = crate_head(rust_decl_path) else {
            return Err(Skip::from("crate"));
        };
        if !ALLOWED_CRATES.contains(&head) {
            return Err(Skip::from("crate"));
        }
        head
    };
    if record_result_is_drop_unowned(&decl.output) {
        return Err(skip_detailed("ret-shape", "rtyped-drop-unowned"));
    }
    let plan = match plan_adapter(target) {
        Ok(plan) => plan,
        Err("arity") => return Err(skip_detailed("arity", arity_reject_detail(target))),
        Err("arg-shape") => return Err(skip_detailed("arg-shape", arg_reject_detail(target))),
        Err("arg-fat-layout") => return Err(Skip::from("arg-fat-layout")),
        Err("ret-fat-layout") => return Err(Skip::from("ret-fat-layout")),
        Err(reason) => return Err(Skip::from(reason)),
    };
    if let Err(detail) = attach_rtyped_arg_layouts(&plan.args, layouts) {
        return Err(skip_detailed("arg-shape", detail));
    }
    if let Err(detail) = spell_rtyped_arg_paths(&plan.args, head) {
        return Err(skip_detailed("arg-shape", detail));
    }
    if let Err(detail) = attach_rtyped_layouts(&plan.result, layouts) {
        return Err(skip_detailed("ret-shape", detail));
    }
    // `jit_publish_residual_error{,_ref}` / `JitWordArg for PyError` live
    // in the interpreter. rlib/object fragments inlined `__word.rs` cannot
    // name them.
    if head != "pyre_interpreter" {
        if matches!(plan.result, ResultConversion::ExceptionTransformed { .. })
            || is_pyerror_adt(&decl.output)
        {
            return Err(Skip::from("ret-shape"));
        }
        if plan.args.iter().any(|arg| {
            arg.pyerror_ref.is_some()
                || matches!(arg.conversion, ArgConversion::OptionPyErrorRef { .. })
        }) {
            return Err(skip_detailed("arg-shape", "arg-pyerror-ref"));
        }
        if decl.inputs.iter().any(|ty| is_pyerror_adt(ty)) {
            return Err(skip_detailed("arg-shape", "arg-pyerror"));
        }
    }
    // `gcarray_ref_items` / `PyObjectRef` live in pyre-object.
    if head == "majit_rlib"
        && plan
            .args
            .iter()
            .any(|arg| conversion_needs_pyobject(&arg.conversion))
    {
        return Err(skip_detailed("arg-shape", "arg-rlib-pyobject"));
    }
    if head == "majit_rlib"
        && plan
            .args
            .iter()
            .any(|arg| conversion_needs_wtf8(&arg.conversion))
    {
        return Err(skip_detailed("arg-shape", "arg-wtf8"));
    }
    if head == "majit_rlib" && result_needs_gc_ctor(&plan.result) {
        return Err(Skip::from("ret-shape"));
    }
    if head != "pyre_interpreter" && result_needs_pyerror_word(&plan.result, &decl.output) {
        return Err(Skip::from("ret-shape"));
    }
    if let Some(reason) = unnameable_call_reason(rust_decl_path, &target.path) {
        return Err(Skip::from(reason));
    }
    // A reconstructed graph (`GraphIdentity.synthetic`) has no FunDecl at
    // mint. Copying the path-fallback FunDecl's source file/module fills
    // `owner_source_file`, but the jitcode calldescr still belongs to the
    // synthetic graph (`TypeIdCell::get` u32 tid stored as a GCREF).
    if target.identity.synthetic.is_some() {
        return Err(path_identity_skip(target));
    }
    let (cargo_dir, source, owner_module, file_module, rust_path) =
        if let Some(owner) = registered_owner {
            let Some((cargo, _, prefix)) = crate_src_for_rust(owner) else {
                return Err(Skip::from("crate"));
            };
            let source = format!("{prefix}lib.rs");
            let module = vec![owner.to_string()];
            (
                cargo,
                std::borrow::Cow::Owned(source),
                module.clone(),
                module,
                format!("::{rust_decl_path}"),
            )
        } else {
            let Some(source) = target.identity.owner_source_file.as_deref() else {
                return Err(path_identity_skip(target));
            };
            let source = normalize_source_path(source);
            let Some(module) = target.identity.owner_module_path.as_deref() else {
                return Err(path_identity_skip(target));
            };
            let Some((cargo_dir, file_module)) = file_module_path(source.as_ref()) else {
                return Err(Skip::from("path"));
            };
            if !is_real_owner_module(repo, source.as_ref(), module) {
                return Err(Skip::from("path"));
            }
            let rust_path = adapter_call_path(
                head,
                module,
                rust_decl_path,
                &target.path,
                decl,
                &target.identity.instance_args,
                target.identity.instance_type_argc,
            )
            .map_err(skip_from_call_path)?;
            (cargo_dir, source, module.to_vec(), file_module, rust_path)
        };
    if call_path_names_private_sibling(&rust_path, head, &owner_module, private_types) {
        return Err(skip_detailed("generic", "private-type"));
    }
    let cells = if target.cell_args.is_empty() {
        vec![false; plan.args.len()]
    } else if target.cell_args.len() != decl.inputs.len() {
        return Err(Skip::from("arity"));
    } else {
        target.cell_args.clone()
    };
    if cells
        .iter()
        .zip(&decl.inputs)
        .any(|(cell, ty)| *cell && !is_handle_ref_cell_ty(ty))
    {
        return Err(Skip::from("arg-shape"));
    }
    let adapter = SelectedAdapter {
        index,
        path: &target.path,
        native_entry: target.native_entry,
        rust_path,
        plan,
        crate_head: head,
        cargo_dir,
        owner_source_file: source,
        owner_module,
        file_module,
        instance_args: &target.identity.instance_args,
        layouts,
        cells,
        interior_args: &target.interior_args,
        leaves_caller_roots: decl.leaves_caller_roots,
        calls_fn_ptr: false,
    };
    // The parameter is the parent pointer. It is one word and not a cell, and
    // no conversion reads it before the offset is added.
    if target.interior_args.iter().any(|&(arg, _)| {
        arg_first_slot(&adapter, arg).is_none_or(|slot| {
            let planned = &adapter.plan.args[arg];
            arg_formal_slots(&planned.conversion) != 1
                || arg_is_cell(&adapter, arg)
                || arg_local_name(planned, slot, false).is_some()
                || frame_anchor_binding(&planned.conversion).is_some()
                || borrowed_scalar_binding(&planned.conversion).is_some()
        })
    }) {
        return Err(skip_detailed("arg-shape", "arg-interior"));
    }
    Ok(adapter)
}

fn collect_private_type_paths(repo: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for &(_, _, prefix) in CRATE_SRC {
        let root = repo.join(prefix);
        let mut files = Vec::new();
        walk_rs_files(&root, &mut files);
        for path in files {
            let Ok(rel) = path.strip_prefix(repo) else {
                continue;
            };
            let rel = rel.to_string_lossy().replace('\\', "/");
            let Some((_, module)) = file_module_path(&rel) else {
                continue;
            };
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            for line in text.lines() {
                if line.starts_with(' ') || line.starts_with('\t') {
                    continue;
                }
                if let Some(name) = private_item_name(line) {
                    let mut full = module.join("::");
                    full.push_str("::");
                    full.push_str(name);
                    out.insert(full);
                }
            }
        }
    }
    out
}

fn private_item_name(line: &str) -> Option<&str> {
    let rest = if let Some(after) = line.strip_prefix("pub(") {
        if after.starts_with("crate)") {
            return None;
        }
        let close = after.find(')')?;
        after[close + 1..].trim_start()
    } else if line.starts_with("pub ") {
        return None;
    } else {
        line
    };
    for kw in ["struct ", "enum ", "trait ", "type "] {
        if let Some(name) = rest.strip_prefix(kw) {
            let name = name
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap_or("");
            if !name.is_empty() {
                return Some(name);
            }
        }
    }
    None
}

fn crate_type_paths(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = src;
    while let Some(at) = rest.find("crate::") {
        let tail = &rest[at..];
        let mut end = "crate::".len();
        let bytes = tail.as_bytes();
        while end < bytes.len() {
            let c = bytes[end] as char;
            if c.is_ascii_alphanumeric() || c == '_' || c == ':' {
                end += 1;
            } else {
                break;
            }
        }
        let mut path = &tail[..end];
        while path.ends_with(':') {
            path = &path[..path.len() - 1];
        }
        if path.starts_with("crate::") && path[7..].contains("::") {
            out.push(path.to_string());
        }
        rest = if end == 0 { &tail[1..] } else { &tail[end..] };
    }
    out
}

fn call_path_names_private_sibling(
    rust_path: &str,
    owner_crate: &str,
    owner_module: &[String],
    private_types: &BTreeSet<String>,
) -> bool {
    for crate_path in crate_type_paths(rust_path) {
        let full = format!("{owner_crate}{}", crate_path.trim_start_matches("crate"));
        if !private_types.contains(&full) {
            continue;
        }
        let segs: Vec<&str> = full.split("::").filter(|s| !s.is_empty()).collect();
        if segs.len() < 2 {
            continue;
        }
        let type_module = &segs[..segs.len() - 1];
        let owner: Vec<&str> = owner_module.iter().map(String::as_str).collect();
        if owner == type_module || owner.starts_with(type_module) {
            continue;
        }
        return true;
    }
    false
}

fn skip_from_call_path(err: CallPathError) -> Skip {
    Skip {
        reason: err.bucket(),
        detail: err.detail(),
    }
}

fn word_prefix(crate_head: &str) -> &'static str {
    if crate_head == "pyre_interpreter" {
        "crate::jit_word_adapter::"
    } else {
        ""
    }
}

fn crate_can_pin(crate_head: &str) -> bool {
    crate_head != "majit_rlib"
}

fn arg_formal_slots(conversion: &ArgConversion) -> usize {
    match conversion {
        ArgConversion::Erased => 0,
        ArgConversion::RawSlice { .. } => 2,
        ArgConversion::Receiver { inner, .. }
            if matches!(inner.as_ref(), ArgConversion::RawSlice { .. }) =>
        {
            2
        }
        _ => 1,
    }
}

/// First adapter formal of source parameter `arg`.
fn arg_first_slot(adapter: &SelectedAdapter<'_>, arg: usize) -> Option<usize> {
    let before = adapter.plan.args.get(..=arg)?.split_last()?.1;
    Some(
        before
            .iter()
            .map(|arg| arg_formal_slots(&arg.conversion))
            .sum(),
    )
}

/// Graph-cell arguments are `MutRef<T>`: a sized `&mut ADT` (or
/// `Option<&mut ADT>`) FunDecl input whose residual word is the GC cell, not
/// the handle (`getfunctionptr`).
fn is_handle_ref_cell_ty(ty: &TyShape) -> bool {
    let ty = match ty {
        TyShape::Adt { path, args, .. } if path == "core::option::Option" && args.len() == 1 => {
            &args[0]
        }
        _ => ty,
    };
    matches!(
        ty,
        TyShape::Ref {
            sized: true,
            pointee,
            ..
        } if matches!(pointee.as_ref(), TyShape::Adt { .. })
    )
}

fn arg_is_cell(adapter: &SelectedAdapter<'_>, index: usize) -> bool {
    adapter.cells.get(index).copied().unwrap_or(false)
}

fn borrowed_scalar_binding(conversion: &ArgConversion) -> Option<(bool, &str)> {
    match conversion {
        ArgConversion::BorrowedScalarAdt { mutable, path, .. } => Some((*mutable, path.as_str())),
        ArgConversion::Receiver { inner, .. } => borrowed_scalar_binding(inner),
        _ => None,
    }
}

fn borrowed_scalar_mut(conversion: &ArgConversion) -> Option<bool> {
    borrowed_scalar_binding(conversion).map(|(mutable, _)| mutable)
}

fn frame_anchor_mut(conversion: &ArgConversion) -> Option<bool> {
    match conversion {
        ArgConversion::FrameAnchorWord {
            by_ref: true,
            mutable,
            ..
        } => Some(*mutable),
        ArgConversion::Receiver { inner, .. } => frame_anchor_mut(inner),
        _ => None,
    }
}

fn frame_anchor_binding(conversion: &ArgConversion) -> Option<(bool, &str)> {
    match conversion {
        ArgConversion::FrameAnchorWord { mutable, path, .. } => Some((*mutable, path.as_str())),
        ArgConversion::Receiver { inner, .. } => frame_anchor_binding(inner),
        _ => None,
    }
}

fn arg_pass_mut(arg: &PlannedArg, is_cell: bool) -> Option<bool> {
    if matches!(arg.conversion, ArgConversion::OptionPyErrorRef { .. }) {
        return None;
    }
    if let Some(mutable) = arg.pyerror_ref {
        return Some(mutable);
    }
    if let Some(mutable) = borrowed_scalar_mut(&arg.conversion) {
        return Some(mutable);
    }
    if let Some(mutable) = frame_anchor_mut(&arg.conversion) {
        return Some(mutable);
    }
    if !is_cell {
        return None;
    }
    Some(match &arg.conversion {
        ArgConversion::Receiver { mutable, .. } => *mutable,
        _ => true,
    })
}

fn adapter_pin_slots(adapter: &SelectedAdapter<'_>) -> Vec<(usize, bool, bool)> {
    let mut slots: Vec<(usize, bool, bool)> = Vec::new();
    let mut abi = 0usize;
    for (i, arg) in adapter.plan.args.iter().enumerate() {
        let n = arg_formal_slots(&arg.conversion);
        if n > 0 {
            let is_cell = arg_is_cell(adapter, i);
            if is_cell || adapter.plan.roots.slots.contains(&abi) {
                let nullable =
                    is_cell && matches!(arg.conversion, ArgConversion::OptionPyErrorRef { .. });
                if !slots.iter().any(|(slot, _, _)| *slot == abi) {
                    slots.push((abi, is_cell, nullable));
                }
            }
        }
        abi += n;
    }
    // `rptr.py` `InteriorPtrRepr` keeps the parent pointer, so the parent is
    // the root and not the field address made from it.
    let parents = adapter
        .interior_args
        .iter()
        .filter_map(|&(arg, _)| arg_first_slot(adapter, arg));
    for slot in adapter.plan.roots.slots.iter().copied().chain(parents) {
        if !slots.iter().any(|(s, _, _)| *s == slot) {
            slots.push((slot, false, false));
        }
    }
    slots
}

fn adapter_mutable_cell_slots(adapter: &SelectedAdapter<'_>) -> Vec<usize> {
    let mut slots = Vec::new();
    let mut abi = 0usize;
    for (i, arg) in adapter.plan.args.iter().enumerate() {
        let n = arg_formal_slots(&arg.conversion);
        if arg_is_cell(adapter, i)
            && (arg_pass_mut(arg, true) == Some(true)
                || matches!(
                    arg.conversion,
                    ArgConversion::OptionPyErrorRef { mutable: true }
                ))
        {
            slots.push(abi);
        }
        abi += n;
    }
    slots
}

fn conversion_needs_pyobject(conversion: &ArgConversion) -> bool {
    match conversion {
        ArgConversion::EnumFromInt | ArgConversion::RtypedInstance { .. } => true,
        ArgConversion::GcArraySlice {
            elem: SliceElem::Object,
            ..
        }
        | ArgConversion::OwnedVec {
            elem: SliceElem::Object,
            ..
        } => true,
        ArgConversion::Receiver { inner, .. } => conversion_needs_pyobject(inner),
        _ => false,
    }
}

fn conversion_copies_object_gcarray_items(conversion: &ArgConversion) -> bool {
    match conversion {
        ArgConversion::GcArraySlice {
            elem: SliceElem::Object,
            ..
        }
        | ArgConversion::OwnedVec {
            elem: SliceElem::Object,
            gcarray: true,
        } => true,
        ArgConversion::Receiver { inner, .. } => conversion_copies_object_gcarray_items(inner),
        _ => false,
    }
}

fn conversion_needs_wtf8(conversion: &ArgConversion) -> bool {
    match conversion {
        ArgConversion::Str { wtf8: true, .. }
        | ArgConversion::OwnedStr { wtf8: true }
        | ArgConversion::RawSlice {
            elem: SliceElem::Wtf8,
            ..
        } => true,
        ArgConversion::Receiver { inner, .. } => conversion_needs_wtf8(inner),
        _ => false,
    }
}

fn raw_free_path(crate_head: &str) -> &'static str {
    if crate_head == "majit_rlib" {
        "crate::lltypesystem::rffi::raw_free"
    } else {
        "::majit_rlib::lltypesystem::rffi::raw_free"
    }
}

fn emit_word_from_reg(out: &mut String, prefix: &str, slot: usize) {
    out.push_str("unsafe { ");
    out.push_str(prefix);
    let _ = write!(out, "JitWordArg::from_reg(a{slot}) }}");
}

fn spell_borrowed_scalar_ty(path: &str, crate_head: &str) -> String {
    spell_instance_arg(path, crate_head)
        .unwrap_or_else(|_| panic!("BorrowedScalarAdt path {path} unspellable in {crate_head}"))
}

fn spell_frame_anchor_ty(path: &str, crate_head: &str) -> String {
    spell_instance_arg(path, crate_head)
        .unwrap_or_else(|_| panic!("FrameAnchor path {path} unspellable in {crate_head}"))
}

/// Rebuild a host `FrameAnchor` from the frame-pointer word.
/// `from_raw` pushes the slot that `Drop` pops; no `ManuallyDrop`.
fn emit_frame_anchor_binding(
    out: &mut String,
    name: &str,
    slot: usize,
    path: &str,
    crate_head: &str,
    mutable: bool,
) {
    let ty = spell_frame_anchor_ty(path, crate_head);
    out.push_str("    let ");
    if mutable {
        out.push_str("mut ");
    }
    let _ = writeln!(
        out,
        "{name} = unsafe {{ <{ty}>::from_raw(a{slot} as usize as *mut _) }};"
    );
}

fn emit_frame_anchor_bindings(out: &mut String, adapter: &SelectedAdapter<'_>) {
    let mut bind_slot = 0usize;
    for (i, arg) in adapter.plan.args.iter().enumerate() {
        if let Some((mutable, path)) = frame_anchor_binding(&arg.conversion) {
            let name = arg_local_name(arg, bind_slot, arg_is_cell(adapter, i))
                .expect("FrameAnchorWord binds a local");
            emit_frame_anchor_binding(out, &name, bind_slot, path, adapter.crate_head, mutable);
        }
        bind_slot += arg_formal_slots(&arg.conversion);
    }
}

fn is_borrowed_primitive_scalar(path: &str) -> bool {
    matches!(
        path,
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

/// Rebuild a payload-word scalar or ADT from the register. `ManuallyDrop` keeps
/// `Drop` from running on a reconstructed word that is not an owned value.
/// Primitive scalars cast directly from the register word (portable across
/// 64-bit native and 32-bit wasm, where `i64` is wider than `usize`). ADT
/// payloads are copied from the `i64` register, not from a `usize`: a `u64`
/// payload is wider than a wasm32 pointer. They may also be smaller (`u8`
/// fieldless enum); all supported targets are little-endian, so
/// `transmute_copy` from the register is the native layout. Bind after
/// `pin_roots` so a class-`r` slot reads the reloaded `aN`.
fn emit_borrowed_scalar_binding(
    out: &mut String,
    name: &str,
    slot: usize,
    path: &str,
    crate_head: &str,
    mutable: bool,
) {
    out.push_str("    let ");
    if mutable {
        out.push_str("mut ");
    }
    if is_borrowed_primitive_scalar(path) {
        let expr = match path {
            "bool" => format!("a{slot} != 0"),
            "char" => format!("unsafe {{ ::core::char::from_u32_unchecked(a{slot} as u32) }}"),
            _ => format!("a{slot} as {path}"),
        };
        let _ = writeln!(out, "{name} = ::core::mem::ManuallyDrop::new({expr});");
        return;
    }
    let ty = spell_borrowed_scalar_ty(path, crate_head);
    let _ = writeln!(
        out,
        "{name} = {{\n        const _: () = assert!(::core::mem::size_of::<{ty}>() <= ::core::mem::size_of::<i64>());\n        let __w: i64 = a{slot};\n        ::core::mem::ManuallyDrop::new(unsafe {{ ::core::mem::transmute_copy::<i64, {ty}>(&__w) }})\n    }};"
    );
}

fn emit_borrowed_scalar_bindings(out: &mut String, adapter: &SelectedAdapter<'_>) {
    let mut any_adt = false;
    let mut bind_slot = 0usize;
    for (i, arg) in adapter.plan.args.iter().enumerate() {
        if let Some((mutable, path)) = borrowed_scalar_binding(&arg.conversion) {
            if !is_borrowed_primitive_scalar(path) && !any_adt {
                out.push_str("    const _: () = assert!(cfg!(target_endian = \"little\"));\n");
                any_adt = true;
            }
            let name = arg_local_name(arg, bind_slot, arg_is_cell(adapter, i))
                .expect("BorrowedScalarAdt binds a local");
            emit_borrowed_scalar_binding(out, &name, bind_slot, path, adapter.crate_head, mutable);
        }
        bind_slot += arg_formal_slots(&arg.conversion);
    }
}

fn emit_rstr_payload(out: &mut String, slot: usize) {
    let _ = write!(
        out,
        "unsafe {{ ::majit_ir::helper_fnaddr::rstr_payload(a{slot}) }}"
    );
}

fn emit_str_borrow(out: &mut String, slot: usize, wtf8: bool) {
    if wtf8 {
        out.push_str("unsafe { ::rustpython_wtf8::Wtf8::from_bytes_unchecked(");
        emit_rstr_payload(out, slot);
        out.push_str(") }");
    } else {
        out.push_str("unsafe { ::core::str::from_utf8_unchecked(");
        emit_rstr_payload(out, slot);
        out.push_str(") }");
    }
}

fn emit_owned_str(out: &mut String, slot: usize, wtf8: bool) {
    if wtf8 {
        out.push_str("unsafe { ::rustpython_wtf8::Wtf8::from_bytes_unchecked(");
        emit_rstr_payload(out, slot);
        out.push_str(").to_owned() }");
    } else {
        out.push_str("unsafe { ::std::string::String::from_utf8_unchecked(");
        emit_rstr_payload(out, slot);
        out.push_str(".to_vec()) }");
    }
}

fn slice_elem_ty(elem: SliceElem) -> &'static str {
    match elem {
        SliceElem::Primitive(name) => name,
        SliceElem::Object => "pyre_object::PyObjectRef",
        SliceElem::Str | SliceElem::Wtf8 => "u8",
    }
}

fn emit_gcarray_slice(out: &mut String, slot: usize, elem: SliceElem) {
    let ty = slice_elem_ty(elem);
    let _ = write!(
        out,
        "unsafe {{ ::majit_ir::helper_fnaddr::object_gcarray_slice::<{ty}>(a{slot}) }}"
    );
}

fn emit_fixed_array(out: &mut String, slot: usize, by_ref: bool, mutable: bool) {
    let rebuild = if by_ref && mutable {
        "fixed_list_mut"
    } else {
        "fixed_list_ref"
    };
    let items = format!("::majit_ir::helper_fnaddr::{rebuild}(a{slot})");
    if by_ref {
        let _ = write!(out, "unsafe {{ {items} }}");
    } else {
        let _ = write!(out, "unsafe {{ ::core::ptr::read({items}) }}");
    }
}

fn emit_gcarray_object_vec(out: &mut String, slot: usize) {
    let _ = write!(
        out,
        "pyre_object::gc_roots::gcarray_ref_items(a{slot} as usize as *const pyre_object::object_array::GcTypedArray)"
    );
}

fn emit_raw_slice(
    out: &mut String,
    ptr_slot: usize,
    len_slot: usize,
    elem: SliceElem,
    mutable: bool,
) {
    match elem {
        SliceElem::Str => {
            let _ = write!(
                out,
                "if a{len_slot} == 0 {{ \"\" }} else {{ unsafe {{ ::core::str::from_utf8_unchecked(::core::slice::from_raw_parts(a{ptr_slot} as usize as *const u8, a{len_slot} as usize)) }} }}"
            );
        }
        SliceElem::Wtf8 => {
            let _ = write!(
                out,
                "if a{len_slot} == 0 {{ ::rustpython_wtf8::Wtf8::new(\"\") }} else {{ unsafe {{ ::rustpython_wtf8::Wtf8::from_bytes_unchecked(::core::slice::from_raw_parts(a{ptr_slot} as usize as *const u8, a{len_slot} as usize)) }} }}"
            );
        }
        _ if mutable => {
            let _ = write!(
                out,
                "if a{len_slot} == 0 {{ &mut [] }} else {{ unsafe {{ ::core::slice::from_raw_parts_mut(a{ptr_slot} as usize as *mut _, a{len_slot} as usize) }} }}"
            );
        }
        _ => {
            let _ = write!(
                out,
                "if a{len_slot} == 0 {{ &[] }} else {{ unsafe {{ ::core::slice::from_raw_parts(a{ptr_slot} as usize as *const _, a{len_slot} as usize) }} }}"
            );
        }
    }
}

fn emit_owned_vec(out: &mut String, slot: usize, elem: SliceElem, gcarray: bool, crate_head: &str) {
    if gcarray {
        emit_gcarray_slice(out, slot, elem);
        out.push_str(".to_vec()");
        return;
    }
    let free = raw_free_path(crate_head);
    let _ = write!(
        out,
        "if a{slot} == 0 {{ ::std::vec::Vec::new() }} else {{ let __fnaddr_vec = unsafe {{ ::core::ptr::read(a{slot} as usize as *const _) }}; {free}(a{slot} as usize); __fnaddr_vec }}"
    );
}

/// The word is the header `write_raw_owned_header` returned. The callee
/// takes the `String`, so the header block is freed here. A null word is
/// that function's failed allocation, with MemoryError pending.
fn emit_owned_string_header(out: &mut String, slot: usize, crate_head: &str) {
    let free = raw_free_path(crate_head);
    let _ = write!(
        out,
        "if a{slot} == 0 {{ ::std::string::String::new() }} else {{ let __fnaddr_string = unsafe {{ ::core::ptr::read(a{slot} as usize as *const ::std::string::String) }}; {free}(a{slot} as usize); __fnaddr_string }}"
    );
}

fn emit_conversion_value(
    out: &mut String,
    conversion: &ArgConversion,
    slot: usize,
    prefix: &str,
    crate_head: &str,
    local: Option<&str>,
    layouts: &[Arc<BhSizeSpec>],
) {
    let conversion = match conversion {
        ArgConversion::Receiver { inner, .. } => inner.as_ref(),
        other => other,
    };
    if let Some(name) = local {
        match conversion {
            ArgConversion::Str { wtf8: true, .. } => {
                // Owned copy lives until the adapter returns; extend to the
                // `'static` lie `rstr_payload` already uses so a callee
                // `&'static str` / `&'static Wtf8` type-checks.
                let _ = write!(
                    out,
                    "unsafe {{ &*({name}.as_ref() as *const ::rustpython_wtf8::Wtf8) }}"
                );
            }
            ArgConversion::Str { .. } => {
                let _ = write!(out, "unsafe {{ &*({name}.as_str() as *const str) }}");
            }
            ArgConversion::GcArraySlice { .. } => {
                let _ = write!(out, "unsafe {{ &*({name}.as_slice() as *const _) }}");
            }
            ArgConversion::OptionPyErrorRef { mutable: true } => {
                let _ = write!(out, "{name}.as_mut()");
            }
            ArgConversion::OptionPyErrorRef { mutable: false } => {
                let _ = write!(out, "{name}.as_ref()");
            }
            _ => out.push_str(name),
        }
        return;
    }
    match conversion {
        ArgConversion::Str { wtf8, .. } => emit_str_borrow(out, slot, *wtf8),
        ArgConversion::GcArraySlice {
            elem: SliceElem::Object,
            ..
        } if crate_can_pin(crate_head) => emit_gcarray_object_vec(out, slot),
        ArgConversion::GcArraySlice { elem, .. } => emit_gcarray_slice(out, slot, *elem),
        ArgConversion::RawSlice { elem, mutable } => {
            emit_raw_slice(out, slot, slot + 1, *elem, *mutable);
        }
        ArgConversion::FixedArray {
            by_ref, mutable, ..
        } => emit_fixed_array(out, slot, *by_ref, *mutable),
        ArgConversion::OwnedStr { wtf8: false } => {
            emit_owned_string_header(out, slot, crate_head);
        }
        ArgConversion::OwnedStr { wtf8: true } => emit_owned_str(out, slot, true),
        ArgConversion::OwnedVec { elem, gcarray } => {
            emit_owned_vec(out, slot, *elem, *gcarray, crate_head);
        }
        ArgConversion::EnumFromInt => emit_enum_from_int(out, slot),
        ArgConversion::RtypedInstance {
            intern_owner,
            shape,
            rust_path,
        } => emit_rtyped_arg(
            out,
            intern_owner,
            shape,
            rust_path,
            slot,
            crate_head,
            layouts,
        ),
        ArgConversion::BorrowedScalarAdt { path, .. } => {
            panic!("BorrowedScalarAdt {path} must be bound as a local")
        }
        ArgConversion::FrameAnchorWord { path, .. } => {
            panic!("FrameAnchorWord {path} must be bound as a local")
        }
        ArgConversion::FnPtr => {
            out.push_str("unsafe { ");
            out.push_str(prefix);
            let _ = write!(out, "fnptr_from_reg(a{slot}) }}");
        }
        _ => emit_word_from_reg(out, prefix, slot),
    }
}

fn conversion_local_name(conversion: &ArgConversion, slot: usize) -> Option<String> {
    match conversion {
        ArgConversion::Str {
            copy_owned: true, ..
        }
        | ArgConversion::GcArraySlice {
            copy_owned: true, ..
        }
        | ArgConversion::OwnedStr { .. }
        | ArgConversion::OwnedVec { .. } => Some(format!("__fnaddr_a{slot}")),
        ArgConversion::GcArraySlice {
            elem: SliceElem::Object,
            ..
        } => Some(format!("__fnaddr_a{slot}")),
        ArgConversion::BorrowedScalarAdt { .. } => Some(format!("__scalar_{slot}")),
        ArgConversion::FrameAnchorWord { .. } => Some(format!("__anchor_{slot}")),
        ArgConversion::OptionPyErrorRef { .. } => Some(format!("__fnaddr_a{slot}")),
        ArgConversion::Receiver { inner, .. } => conversion_local_name(inner, slot),
        _ => None,
    }
}

fn arg_local_name(arg: &PlannedArg, slot: usize, is_cell: bool) -> Option<String> {
    // Reconstruct the PyError / graph-cell handle, then borrow that local.
    // Inlining `&from_reg(...)` into a callee that returns a borrow is E0716.
    if frame_anchor_binding(&arg.conversion).is_some() {
        conversion_local_name(&arg.conversion, slot)
    } else if arg.pyerror_ref.is_some() || is_cell {
        Some(format!("__fnaddr_a{slot}"))
    } else {
        conversion_local_name(&arg.conversion, slot)
    }
}

fn emit_conversion_binding(
    out: &mut String,
    conversion: &ArgConversion,
    slot: usize,
    crate_head: &str,
    name: &str,
    prefix: &str,
    mutable: bool,
) {
    if let ArgConversion::Receiver { inner, .. } = conversion {
        emit_conversion_binding(out, inner, slot, crate_head, name, prefix, mutable);
        return;
    }
    if let ArgConversion::BorrowedScalarAdt { path, .. } = conversion {
        panic!("BorrowedScalarAdt {path} must be bound after pin_roots");
    }
    if let ArgConversion::FrameAnchorWord { path, .. } = conversion {
        panic!("FrameAnchorWord {path} must be bound after pin_roots");
    }
    out.push_str("    let ");
    if mutable {
        out.push_str("mut ");
    }
    out.push_str(name);
    out.push_str(" = ");
    match conversion {
        ArgConversion::Str { wtf8, .. } => {
            emit_owned_str(out, slot, *wtf8);
        }
        ArgConversion::OwnedStr { wtf8: false } => {
            emit_owned_string_header(out, slot, crate_head);
        }
        ArgConversion::OwnedStr { wtf8: true } => {
            emit_owned_str(out, slot, true);
        }
        ArgConversion::GcArraySlice {
            elem: SliceElem::Object,
            ..
        } if crate_can_pin(crate_head) => emit_gcarray_object_vec(out, slot),
        ArgConversion::GcArraySlice { elem, .. } => {
            emit_gcarray_slice(out, slot, *elem);
            out.push_str(".to_vec()");
        }
        ArgConversion::OwnedVec { elem, gcarray } => {
            emit_owned_vec(out, slot, *elem, *gcarray, crate_head);
        }
        _ => emit_word_from_reg(out, prefix, slot),
    }
    out.push_str(";\n");
}

fn emit_item_call(out: &mut String, adapter: &SelectedAdapter<'_>, prefix: &str) {
    out.push_str(&adapter.rust_path);
    if adapter.plan.args.is_empty() {
        out.push_str("()");
        return;
    }
    out.push_str("(\n");
    let mut abi_slot = 0usize;
    for (i, arg) in adapter.plan.args.iter().enumerate() {
        out.push_str("            ");
        if matches!(arg.conversion, ArgConversion::Erased) {
            out.push_str("(),\n");
            abi_slot += arg_formal_slots(&arg.conversion);
            continue;
        }
        let is_cell = arg_is_cell(adapter, i);
        match arg_pass_mut(arg, is_cell) {
            Some(true) => out.push_str("&mut "),
            Some(false) => out.push_str("&"),
            None => {}
        }
        let local = arg_local_name(arg, abi_slot, is_cell);
        emit_conversion_value(
            out,
            &arg.conversion,
            abi_slot,
            prefix,
            adapter.crate_head,
            local.as_deref(),
            adapter.layouts,
        );
        out.push_str(",\n");
        abi_slot += arg_formal_slots(&arg.conversion);
    }
    out.push_str("        )");
}

fn emit_exception_err_arm(out: &mut String, class: char, prefix: &str) {
    out.push_str("        Err(error) => ");
    match class {
        'r' => {
            out.push_str(prefix);
            out.push_str(
                "JitWordRet::into_reg(crate::runtime_ops::jit_publish_residual_error_ref(error)),\n",
            );
        }
        'f' | 'L' => {
            out.push_str("{\n");
            out.push_str("            crate::runtime_ops::jit_publish_residual_error(error);\n");
            out.push_str("            0.0\n");
            out.push_str("        }\n");
        }
        'v' => {
            out.push_str("{\n");
            out.push_str("            crate::runtime_ops::jit_publish_residual_error(error);\n");
            out.push_str("        }\n");
        }
        _ => {
            out.push_str("crate::runtime_ops::jit_publish_residual_error(error),\n");
        }
    }
}

fn result_inner(result: &ResultConversion) -> &ResultConversion {
    match result {
        ResultConversion::ExceptionTransformed { ok, .. } => ok,
        other => other,
    }
}

/// Trailing `ret_len_slot` formal (`flowcontext.rs` `ret_len_slot_local`).
fn ret_len_out_slot(plan: &AdapterPlan) -> Option<usize> {
    match result_inner(&plan.result) {
        ResultConversion::SliceOut { .. } | ResultConversion::FatDynOut => {
            plan.arg_abi.len().checked_sub(1)
        }
        _ => None,
    }
}

fn ret_len_slot_store_path(crate_head: &str, dyn_meta: bool) -> &'static str {
    match (crate_head == "majit_rlib", dyn_meta) {
        (true, false) => "crate::lltypesystem::rvec::ll_slice_len_slot_store",
        (true, true) => "crate::lltypesystem::rvec::ll_dyn_meta_slot_store",
        (false, false) => "::majit_rlib::lltypesystem::rvec::ll_slice_len_slot_store",
        (false, true) => "::majit_rlib::lltypesystem::rvec::ll_dyn_meta_slot_store",
    }
}

fn tuple_elem_keeps_native(conv: &ResultConversion) -> bool {
    matches!(
        result_inner(conv),
        ResultConversion::Void
            | ResultConversion::Word
            | ResultConversion::F64
            | ResultConversion::GcRef
            | ResultConversion::OptionNiche
    )
}

/// Option/Result GC shells: pointer-width signed discriminant, payload next.
///
/// Extract-host FieldDescr uses 8-byte Signed (`signed_size_for` is 8 on the
/// 64-bit host and for RPython Int on wasm32), so disc size 8 / payload
/// offset 8. The wasm32 prepass lays the enum tag out as `isize` (4) with
/// the first payload at 4 — `Option<bool>`, `Option<usize>`,
/// `Option<(usize, GCREF, GCREF)>`, `Result<…>`. Adapters compile in the
/// guest; `size_of::<isize>()` is the descr `GetfieldGcI` / `GetfieldGcR`
/// also use. On a 64-bit native target this is 8, same as the host descr.
fn tagged_payload_offset_expr() -> &'static str {
    "core::mem::size_of::<isize>()"
}

fn emit_store_tagged_disc(out: &mut String, obj: &str, expr: &str) {
    let _ = write!(
        out,
        "            unsafe {{ ({obj} as *mut u8 as *mut isize).write_unaligned({expr} as isize); }}\n"
    );
}

fn emit_load_tagged_disc(out: &mut String, obj: &str) {
    let _ = write!(
        out,
        "unsafe {{ ({obj} as *const isize).read_unaligned() as i64 }}"
    );
}

fn emit_reload_pinned_obj(out: &mut String) {
    out.push_str(
        "            let __obj = pyre_object::gc_roots::shadow_stack_get(__pin) as pyre_object::GCREF;\n",
    );
}

fn emit_push_result_roots(out: &mut String) {
    out.push_str("            let _result_roots = pyre_object::gc_roots::push_roots();\n");
}

fn emit_pin_result_obj(out: &mut String) {
    out.push_str(
        "            let __pin = pyre_object::gc_roots::pin_roots(&[__obj as usize as pyre_object::PyObjectRef]);\n",
    );
    emit_reload_pinned_obj(out);
}

/// Width of the pointee of `ptr_expr` (`*const T` / `*mut T`). Takes only a
/// raw pointer so `MaybeUninit` storage is never referenced.
fn emit_size_of_raw_ptr(out: &mut String, ptr_expr: &str) {
    let _ = write!(
        out,
        "{{ fn __sz<T>(_: *const T) -> usize {{ core::mem::size_of::<T>() }} __sz({ptr_expr}) }}"
    );
}

/// Top-level comma split of a generic argument list (`A,B<C,D>,[E;2]`).
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, c) in s.char_indices() {
        match c {
            '<' | '(' | '[' => depth += 1,
            '>' | ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn tuple_shell_type_args(owner: &str) -> Vec<&str> {
    owner
        .strip_prefix("Tuple<")
        .and_then(|rest| rest.strip_suffix('>'))
        .map(split_top_level_commas)
        .unwrap_or_default()
}

/// Storage of one tuple shell field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShellFieldWidth {
    /// `lltype.Void`: the field keeps the current offset and has no bytes.
    Zero,
    /// `size_of` of this Rust type on the target the adapter compiles for.
    SizeOf(&'static str),
}

/// One word: a GC reference, a thin pointer, or a word-sized integer.
const SHELL_WORD: ShellFieldWidth = ShellFieldWidth::SizeOf("usize");

fn option_spelling_payload(type_str: &str) -> Option<&str> {
    type_str.strip_prefix("Option<")?.strip_suffix('>')
}

/// `Option` spellings whose field is `{tag, payload}` on some target:
/// a raw pointer has no null niche, and `option_of_word_integer_payload_ty`
/// takes the 64-bit integers on a 64-bit target and the 32-bit ones on
/// wasm32. One adapter source serves both.
fn option_payload_may_be_tagged(payload: &str) -> bool {
    payload.starts_with('*') || matches!(payload, "usize" | "isize" | "u64" | "i64" | "u32" | "i32")
}

/// Whether `type_str` is a `&T` / `&mut T` of one word.
fn is_thin_ref_spelling(type_str: &str) -> bool {
    type_str
        .strip_prefix('&')
        .is_some_and(|referent| !is_unsized_spelling(referent.trim_start_matches("mut ")))
}

/// Width `StructLayout::from_type_strings_for_owner` gives a tuple field
/// spelled `type_str` whose element converts by `conv`.
///
/// `isize`/`usize` follow the target word; `i64`/`u64` stay 8
/// (`get_type_flag_known`). `None` is every spelling whose width the
/// conversion does not settle; such a tuple is not published.
fn shell_field_width(type_str: &str, conv: &ResultConversion) -> Option<ShellFieldWidth> {
    let type_str = type_str.trim();
    match conv {
        // `type_str_leaf_is_void_zst`. Any other argument-less ADT also
        // converts as Void, and its field is not empty.
        ResultConversion::Void => {
            matches!(type_str, "()" | "Infallible").then_some(ShellFieldWidth::Zero)
        }
        ResultConversion::Word => Some(match type_str {
            "u8" | "i8" | "bool" => ShellFieldWidth::SizeOf("u8"),
            "u16" | "i16" => ShellFieldWidth::SizeOf("u16"),
            "u32" | "i32" => ShellFieldWidth::SizeOf("u32"),
            "char" => ShellFieldWidth::SizeOf("char"),
            "u64" | "i64" => ShellFieldWidth::SizeOf("i64"),
            "usize" | "isize" | "PyError" => SHELL_WORD,
            _ => return None,
        }),
        ResultConversion::F64 => (type_str == "f64").then_some(ShellFieldWidth::SizeOf("f64")),
        ResultConversion::GcRef => (["*mut ", "*const ", "NonNull<"]
            .iter()
            .any(|prefix| type_str.starts_with(prefix))
            || is_thin_ref_spelling(type_str))
        .then_some(SHELL_WORD),
        ResultConversion::OptionNiche => option_spelling_payload(type_str)
            .is_some_and(|payload| payload == "PyError" || payload.starts_with("NonNull<"))
            .then_some(SHELL_WORD),
        ResultConversion::StringToStr { .. } => {
            matches!(type_str, "String" | "Wtf8Buf").then_some(SHELL_WORD)
        }
        ResultConversion::OptionScalar { .. } => {
            matches!(type_str, "Option<String>" | "Option<Wtf8Buf>").then_some(SHELL_WORD)
        }
        ResultConversion::RtypedInstance { shape, .. } => match shape {
            RtypedShape::Option { .. } => option_spelling_payload(type_str)
                .is_some_and(|payload| !option_payload_may_be_tagged(payload))
                .then_some(SHELL_WORD),
            RtypedShape::Result { .. } => type_str.starts_with("Result<").then_some(SHELL_WORD),
            RtypedShape::Tuple { .. } => type_str.starts_with("Tuple<").then_some(SHELL_WORD),
            RtypedShape::Record => None,
        },
        ResultConversion::FnPtr
        | ResultConversion::VecToGcList { .. }
        | ResultConversion::VecHeader
        | ResultConversion::StringHeader
        | ResultConversion::ArcHandle
        | ResultConversion::FrameInstance
        | ResultConversion::EnumToInt
        | ResultConversion::SliceOut { .. }
        | ResultConversion::FatDynOut
        | ResultConversion::ExceptionTransformed { .. } => None,
    }
}

/// Field widths of the tuple shell `owner`, or `None` when one is unknown.
fn tuple_field_widths(owner: &str, elems: &[ResultConversion]) -> Option<Vec<ShellFieldWidth>> {
    let type_args = tuple_shell_type_args(owner);
    if type_args.len() != elems.len() {
        return None;
    }
    type_args
        .iter()
        .zip(elems)
        .map(|(type_str, conv)| shell_field_width(type_str, conv))
        .collect()
}

/// `StructLayout::from_type_strings`: `off_0 = 0`,
/// `off_i = round_up(off_{i-1} + sz_{i-1}, min(sz_i, WORD))`. A Void field
/// takes the running offset as it is.
fn emit_decl_order_shell_lets(out: &mut String, widths: &[ShellFieldWidth]) {
    if widths.len() > 1 {
        out.push_str("            let __word = core::mem::size_of::<usize>();\n");
    }
    for (i, width) in widths.iter().enumerate() {
        let _ = match width {
            ShellFieldWidth::Zero => write!(out, "            let __sz{i} = 0usize;\n"),
            ShellFieldWidth::SizeOf(ty) => {
                write!(
                    out,
                    "            let __sz{i} = core::mem::size_of::<{ty}>();\n"
                )
            }
        };
        if i == 0 {
            out.push_str("            let __off0 = 0usize;\n");
            continue;
        }
        let prev = i - 1;
        if *width == ShellFieldWidth::Zero {
            let _ = write!(
                out,
                "            let __off{i} = __off{prev} + __sz{prev};\n"
            );
            continue;
        }
        let _ = write!(out, "            let __off{i} = {{\n");
        let _ = write!(
            out,
            "                let __al = if __sz{i} < __word {{ __sz{i} }} else {{ __word }};\n"
        );
        let _ = write!(out, "                let __o = __off{prev} + __sz{prev};\n");
        out.push_str("                (__o + __al - 1) & !(__al - 1)\n");
        out.push_str("            };\n");
    }
}

fn conv_is_native_gcref(conv: &ResultConversion) -> bool {
    matches!(
        result_inner(conv),
        ResultConversion::GcRef | ResultConversion::OptionNiche
    )
}

/// One GC reference held inside the native `value` an adapter boxes.
struct NativeGcPlace {
    /// Enclosing Option/Result payloads, outermost first: the scrutinee and
    /// the variant that holds the reference. Each one binds `__inner` for the
    /// scrutinees after it and for `place`.
    variants: Vec<(String, &'static str)>,
    /// Place expression of the reference.
    place: String,
}

impl NativeGcPlace {
    fn direct(place: String) -> Self {
        Self {
            variants: Vec::new(),
            place,
        }
    }

    /// Read of the reference, null when an enclosing variant is inactive.
    fn read_expr(&self) -> String {
        let read = format!(
            "core::ptr::read(core::ptr::addr_of!({}) as *const pyre_object::PyObjectRef)",
            self.place
        );
        self.variants
            .iter()
            .rev()
            .fold(read, |expr, (scrutinee, variant)| {
                format!(
                    "match &{scrutinee} {{ {variant}(__inner) => {expr}, _ => core::ptr::null_mut() }}"
                )
            })
    }

    /// Write of `expr` over the reference, nothing when an enclosing variant
    /// is inactive.
    fn write_stmt(&self, expr: &str) -> String {
        let write = format!(
            "(core::ptr::addr_of_mut!({}) as *mut pyre_object::PyObjectRef).write({expr});",
            self.place
        );
        self.variants
            .iter()
            .rev()
            .fold(write, |stmt, (scrutinee, variant)| {
                format!("if let {variant}(__inner) = &mut {scrutinee} {{ {stmt} }}")
            })
    }
}

fn record_gcref_places(
    spec: &BhSizeSpec,
    layouts: &[Arc<BhSizeSpec>],
    native: &str,
) -> Vec<String> {
    let mut out = Vec::new();
    for field in &spec.all_fielddescrs {
        let access = format!("{native}.{}", native_field_path(field));
        match field.field_flag {
            ArrayFlag::Struct => {
                if let Some(nested) = nested_spec_for(layouts, field) {
                    out.extend(record_gcref_places(nested, layouts, &access));
                }
            }
            ArrayFlag::Pointer => out.push(access),
            _ => {}
        }
    }
    out
}

/// Every GC reference the native value `root` holds, those of an enum payload
/// included.
fn native_gc_places(
    conv: &ResultConversion,
    root: &str,
    layouts: &[Arc<BhSizeSpec>],
) -> Vec<NativeGcPlace> {
    match result_inner(conv) {
        ResultConversion::GcRef | ResultConversion::OptionNiche => {
            vec![NativeGcPlace::direct(root.to_string())]
        }
        ResultConversion::RtypedInstance {
            intern_owner,
            shape,
        } => match shape {
            RtypedShape::Tuple { elems } => tuple_gc_places(elems, root, layouts),
            RtypedShape::Record => size_spec_for(layouts, intern_owner)
                .map(|spec| record_gcref_places(spec, layouts, root))
                .unwrap_or_default()
                .into_iter()
                .map(NativeGcPlace::direct)
                .collect(),
            RtypedShape::Option { some } => variant_gc_places(some, root, "Some", layouts),
            RtypedShape::Result { ok, err } => {
                let mut out = variant_gc_places(ok, root, "Ok", layouts);
                out.extend(variant_gc_places(err, root, "Err", layouts));
                out
            }
        },
        _ => Vec::new(),
    }
}

/// [`native_gc_places`] of the elements of the tuple `root`, in element order.
fn tuple_gc_places(
    elems: &[ResultConversion],
    root: &str,
    layouts: &[Arc<BhSizeSpec>],
) -> Vec<NativeGcPlace> {
    elems
        .iter()
        .enumerate()
        .flat_map(|(i, elem)| native_gc_places(elem, &format!("{root}.{i}"), layouts))
        .collect()
}

/// [`native_gc_places`] of the payload of the enum `root` in `variant`.
fn variant_gc_places(
    payload: &ResultConversion,
    root: &str,
    variant: &'static str,
    layouts: &[Arc<BhSizeSpec>],
) -> Vec<NativeGcPlace> {
    let mut out = native_gc_places(payload, "(*__inner)", layouts);
    for place in &mut out {
        place.variants.insert(0, (root.to_string(), variant));
    }
    out
}

fn emit_pin_places(out: &mut String, places: &[NativeGcPlace], base_name: &str) {
    let _ = write!(
        out,
        "            let {base_name} = pyre_object::gc_roots::pin_roots(&[\n"
    );
    for place in places {
        let _ = write!(out, "                unsafe {{ {} }},\n", place.read_expr());
    }
    out.push_str("            ]);\n");
}

/// Write the pinned references back into `places`. `first` is the slot of
/// `places[0]` counted from `base_name`.
fn emit_reload_places(out: &mut String, places: &[NativeGcPlace], base_name: &str, first: usize) {
    for (k, place) in places.iter().enumerate() {
        let idx = match first + k {
            0 => base_name.to_string(),
            slot => format!("{base_name} + {slot}"),
        };
        let slot = format!("pyre_object::gc_roots::shadow_stack_get({idx})");
        let _ = write!(
            out,
            "            unsafe {{ {} }}\n",
            place.write_stmt(&slot)
        );
    }
}

fn emit_store_shell_bits(out: &mut String, obj: &str, offset: &str, access: &str, size: &str) {
    let _ = write!(
        out,
        "            unsafe {{ pyre_object::rtyped_store_bits({obj} as *mut u8, {offset}, core::ptr::addr_of!({access}) as *const u8, {size}, {size}); }}\n"
    );
}

#[derive(Clone, Copy)]
struct RtypedFieldLayout {
    offset: usize,
    field_size: usize,
    kind: char,
    signed: bool,
}

struct ShellLayout {
    cache_key: u64,
    disc: Option<RtypedFieldLayout>,
    payloads: Vec<RtypedFieldLayout>,
}

fn spelling_candidates(owner: &str) -> Vec<String> {
    let mut out = vec![owner.to_string()];
    let mut push = |s: String| {
        if !out.iter().any(|e| e == &s) {
            out.push(s);
        }
    };
    // Graphs intern crate-stripped `option::` / `result::`; descr_layouts.bin
    // also holds a second `core::option::` / `core::result::` intern.
    if let Some(rest) = owner.strip_prefix("core::option::") {
        push(format!("option::{rest}"));
    }
    if let Some(rest) = owner.strip_prefix("option::") {
        push(format!("core::option::{rest}"));
    }
    if let Some(rest) = owner.strip_prefix("core::result::") {
        push(format!("result::{rest}"));
    }
    if let Some(rest) = owner.strip_prefix("result::") {
        push(format!("core::result::{rest}"));
    }
    out
}

fn field_kind(field: &BhFieldSpec) -> Result<char, &'static str> {
    match field.field_flag {
        ArrayFlag::Struct => Err("rtyped-inline-struct"),
        ArrayFlag::Void => Err("rtyped-owned-field"),
        ArrayFlag::Pointer => Ok('r'),
        ArrayFlag::Float => Ok('f'),
        ArrayFlag::Signed | ArrayFlag::Unsigned => Ok('i'),
    }
}

fn local_field_name(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

fn spec_matches_prefix(spec: &BhSizeSpec, prefix: &str, exclude: Option<&str>) -> bool {
    spec.all_fielddescrs.iter().any(|field| {
        field.name.starts_with(prefix) && exclude.is_none_or(|ex| !field.name.starts_with(ex))
    })
}

fn size_spec_for<'a>(layouts: &'a [Arc<BhSizeSpec>], owner: &str) -> Option<&'a BhSizeSpec> {
    for cand in spelling_candidates(owner) {
        let base_dot = format!("{cand}.");
        let var_colons = format!("{cand}::");
        if let Some(row) = layouts
            .iter()
            .find(|layout| spec_matches_prefix(layout, &base_dot, Some(&var_colons)))
        {
            return Some(row.as_ref());
        }
        if let Some(id) = majit_ir::descr::struct_id_for_name(&cand) {
            let key = id.as_u64();
            if let Some(row) = layouts.iter().find(|layout| layout.type_id == key) {
                if spec_matches_prefix(row, &base_dot, Some(&var_colons)) {
                    return Some(row.as_ref());
                }
            }
        }
    }
    None
}

fn variant_spec_for<'a>(
    layouts: &'a [Arc<BhSizeSpec>],
    owner: &str,
    variant: &str,
) -> Option<&'a BhSizeSpec> {
    for cand in spelling_candidates(owner) {
        let var_owner = format!("{cand}::{variant}");
        if let Some(spec) = size_spec_for(layouts, &var_owner) {
            return Some(spec);
        }
        let prefix = format!("{cand}::{variant}.");
        if let Some(row) = layouts
            .iter()
            .find(|layout| spec_matches_prefix(layout, &prefix, None))
        {
            return Some(row.as_ref());
        }
    }
    None
}

/// Discriminant row and the `__pos_N` rows sorted by `N`.
fn shell_rows(
    spec: &BhSizeSpec,
) -> Result<(Option<RtypedFieldLayout>, Vec<(usize, RtypedFieldLayout)>), &'static str> {
    let mut disc = None;
    let mut payloads = Vec::new();
    for field in &spec.all_fielddescrs {
        let kind = field_kind(field)?;
        // `Owner.inner.__pos_0` is a leaf of the inlined `inner`, not the
        // owner's own payload slot.
        let local = field.field_key();
        if local.contains('.') || field.declaring_struct_key != 0 {
            return Err("rtyped-layout-missing");
        }
        let layout = RtypedFieldLayout {
            offset: field.offset,
            field_size: field.field_size,
            kind,
            signed: field.is_field_signed,
        };
        if local == "__discriminant" {
            disc = Some(layout);
        } else if let Some(rest) = local.strip_prefix("__pos_") {
            let idx: usize = rest.parse().map_err(|_| "rtyped-layout-missing")?;
            payloads.push((idx, layout));
        } else {
            return Err("rtyped-layout-missing");
        }
    }
    payloads.sort_by_key(|(idx, _)| *idx);
    Ok((disc, payloads))
}

fn shell_from_spec(spec: &BhSizeSpec) -> Result<ShellLayout, &'static str> {
    let (disc, payloads) = shell_rows(spec)?;
    for (i, (idx, _)) in payloads.iter().enumerate() {
        if *idx != i {
            return Err("rtyped-layout-missing");
        }
    }
    Ok(ShellLayout {
        cache_key: spec.type_id,
        disc,
        payloads: payloads.into_iter().map(|(_, field)| field).collect(),
    })
}

fn payload_fields_ok(conv: &ResultConversion, fields: &[RtypedFieldLayout]) -> bool {
    match conv {
        ResultConversion::Void => fields.is_empty(),
        ResultConversion::Word | ResultConversion::FnPtr => {
            fields.len() == 1 && fields[0].kind == 'i'
        }
        ResultConversion::F64 => fields.len() == 1 && fields[0].kind == 'f',
        ResultConversion::GcRef
        | ResultConversion::OptionNiche
        | ResultConversion::OptionScalar { .. }
        | ResultConversion::StringToStr { .. }
        | ResultConversion::RtypedInstance { .. } => fields.len() == 1 && fields[0].kind == 'r',
        _ => false,
    }
}

fn enum_shells(
    layouts: &[Arc<BhSizeSpec>],
    owner: &str,
    payload: &ResultConversion,
    variant: &str,
) -> Result<(ShellLayout, ShellLayout), &'static str> {
    let base = size_spec_for(layouts, owner).ok_or("rtyped-layout-missing")?;
    let none = shell_from_spec(base)?;
    if none.disc.is_none() {
        return Err("rtyped-layout-missing");
    }
    let some_spec = match variant_spec_for(layouts, owner, variant) {
        Some(spec) => spec,
        None if matches!(payload, ResultConversion::Void) => base,
        None => return Err("rtyped-layout-missing"),
    };
    let some = shell_from_spec(some_spec)?;
    if some.disc.is_none() {
        return Err("rtyped-layout-missing");
    }
    if !payload_fields_ok(payload, &some.payloads) {
        return Err("rtyped-layout-missing");
    }
    Ok((none, some))
}

fn nested_spec_for<'a>(
    layouts: &'a [Arc<BhSizeSpec>],
    field: &BhFieldSpec,
) -> Option<&'a BhSizeSpec> {
    if field.declaring_struct_key == 0 {
        return None;
    }
    layouts
        .iter()
        .find(|layout| layout.type_id == field.declaring_struct_key)
        .map(|layout| layout.as_ref())
}

fn attach_record_fields(
    spec: &BhSizeSpec,
    layouts: &[Arc<BhSizeSpec>],
    nested: bool,
) -> Result<(), &'static str> {
    let locals: Vec<&str> = spec
        .all_fielddescrs
        .iter()
        .map(|field| local_field_name(&field.name))
        .collect();
    // InstanceRepr typeptr / mapdict extras are not native Record fields.
    if locals
        .iter()
        .any(|name| *name == "w_class" || *name == "__class__")
    {
        return Err("rtyped-layout-missing");
    }
    // Flattened `StrSize` (`bytes`/`chars`) plus a GCREF `encoding` is a
    // `&str` + nested struct, not a Record of those names.
    let encoding_is_gcref = spec.all_fielddescrs.iter().any(|field| {
        local_field_name(&field.name) == "encoding" && field.field_flag == ArrayFlag::Pointer
    });
    if encoding_is_gcref
        && locals.iter().any(|name| *name == "bytes")
        && locals.iter().any(|name| *name == "chars")
    {
        return Err("rtyped-owned-field");
    }
    for field in &spec.all_fielddescrs {
        let local = local_field_name(&field.name);
        if local == "__discriminant" {
            return Err(if nested {
                "rtyped-inline-struct"
            } else {
                "rtyped-layout-missing"
            });
        }
        // `Transformer::native_vec_word`: one word of an inline `Vec` header.
        // The record owns that buffer, and no native field has this name.
        if local.starts_with("__native_word_") {
            return Err("rtyped-owned-field");
        }
        match field.field_flag {
            ArrayFlag::Void => return Err("rtyped-owned-field"),
            ArrayFlag::Struct => {
                let nested_spec = nested_spec_for(layouts, field).ok_or("rtyped-inline-struct")?;
                attach_record_fields(nested_spec, layouts, true)?;
            }
            // A leaf of a STRUCT inlined at offset 0 is keyed on that STRUCT
            // (`descr.py` `get_field_descr`), so the row does not name the
            // field of the owner that holds it.
            _ if field.declaring_struct_key != 0 => return Err("rtyped-inline-struct"),
            ArrayFlag::Pointer if field.field_size != core::mem::size_of::<usize>() => {
                return Err("rtyped-owned-field");
            }
            _ => {
                field_kind(field)?;
            }
        }
    }
    Ok(())
}

fn attach_rtyped_layouts(
    result: &ResultConversion,
    layouts: &[Arc<BhSizeSpec>],
) -> Result<(), &'static str> {
    match result {
        ResultConversion::RtypedInstance {
            intern_owner,
            shape,
        } => attach_rtyped_shape(intern_owner, shape, layouts),
        ResultConversion::OptionScalar { some, .. } => attach_rtyped_layouts(some, layouts),
        ResultConversion::ExceptionTransformed { ok, .. } => attach_rtyped_layouts(ok, layouts),
        _ => Ok(()),
    }
}

fn arg_layout_detail(detail: &'static str) -> &'static str {
    match detail {
        "rtyped-layout-missing" => "arg-rtyped-layout-missing",
        "rtyped-owned-field" => "arg-owned-heap",
        "rtyped-inline-struct" => "arg-record-by-value",
        "rtyped-tuple-width" => "arg-rtyped-tuple-width",
        other => other,
    }
}

fn attach_rtyped_arg_conversion(
    conversion: &ArgConversion,
    layouts: &[Arc<BhSizeSpec>],
) -> Result<(), &'static str> {
    match conversion {
        ArgConversion::RtypedInstance {
            intern_owner,
            shape,
            ..
        } => {
            attach_rtyped_shape(intern_owner, shape, layouts).map_err(arg_layout_detail)?;
            // The rebuild copies field bits. The field of a converted element
            // or payload is a GCREF, which is not the native value's bits.
            match shape {
                RtypedShape::Tuple { elems } if !elems.iter().all(tuple_elem_keeps_native) => {
                    Err("arg-rtyped-tuple-width")
                }
                RtypedShape::Option { some } if !tuple_elem_keeps_native(some) => {
                    Err("arg-rtyped-payload")
                }
                RtypedShape::Result { ok, err }
                    if !tuple_elem_keeps_native(ok) || !tuple_elem_keeps_native(err) =>
                {
                    Err("arg-rtyped-payload")
                }
                _ => Ok(()),
            }
        }
        ArgConversion::Receiver { inner, .. } => attach_rtyped_arg_conversion(inner, layouts),
        _ => Ok(()),
    }
}

fn attach_rtyped_arg_layouts(
    args: &[PlannedArg],
    layouts: &[Arc<BhSizeSpec>],
) -> Result<(), &'static str> {
    for arg in args {
        attach_rtyped_arg_conversion(&arg.conversion, layouts)?;
    }
    Ok(())
}

fn attach_rtyped_shape(
    owner: &str,
    shape: &RtypedShape,
    layouts: &[Arc<BhSizeSpec>],
) -> Result<(), &'static str> {
    match shape {
        RtypedShape::Option { some } => {
            attach_rtyped_layouts(some, layouts)?;
            enum_shells(layouts, owner, some, "Some").map(|_| ())
        }
        RtypedShape::Result { ok, err } => {
            attach_rtyped_layouts(ok, layouts)?;
            attach_rtyped_layouts(err, layouts)?;
            enum_shells(layouts, owner, ok, "Ok")?;
            enum_shells(layouts, owner, err, "Err").map(|_| ())
        }
        RtypedShape::Tuple { elems } => {
            for elem in elems {
                attach_rtyped_layouts(elem, layouts)?;
            }
            let spec = size_spec_for(layouts, owner).ok_or("rtyped-layout-missing")?;
            let (disc, rows) = shell_rows(spec)?;
            let widths = tuple_field_widths(owner, elems).ok_or("rtyped-tuple-width")?;
            // `all_fielddescrs` skips Void, so only sized fields have a row.
            let stored: Vec<usize> = (0..elems.len())
                .filter(|&i| widths[i] != ShellFieldWidth::Zero)
                .collect();
            if disc.is_some() || !rows.iter().map(|(idx, _)| *idx).eq(stored) {
                return Err("rtyped-layout-missing");
            }
            for (idx, field) in &rows {
                if !payload_fields_ok(&elems[*idx], std::slice::from_ref(field)) {
                    return Err("rtyped-layout-missing");
                }
            }
            Ok(())
        }
        RtypedShape::Record => {
            let spec = size_spec_for(layouts, owner).ok_or("rtyped-layout-missing")?;
            attach_record_fields(spec, layouts, false)
        }
    }
}

fn emit_store_i(out: &mut String, obj: &str, offset: &str, field: &RtypedFieldLayout, expr: &str) {
    let size = field.field_size;
    let ty = match (size, field.signed) {
        (1, true) => "i8",
        (1, false) => "u8",
        (2, true) => "i16",
        (2, false) => "u16",
        (4, true) => "i32",
        (4, false) => "u32",
        (8, true) => "i64",
        (8, false) => "u64",
        _ => panic!("rtyped field_size {size}"),
    };
    let _ = write!(
        out,
        "            unsafe {{ let __p = ({obj} as *mut u8).add({offset}); "
    );
    if size == 1 {
        let _ = write!(out, "__p.write({expr} as {ty});");
    } else {
        let _ = write!(out, "(__p as *mut {ty}).write_unaligned({expr} as {ty});");
    }
    out.push_str(" }\n");
}

fn emit_store_named_bits(out: &mut String, obj: &str, native_root: &str, access: &str) {
    // Named Record field → rtyped GC shell. Offsets come from rustc
    // `ExactLayout` (`addr_of` of the native field in `native_root`).
    // Width is `size_of_val` of that field so a wasm32 pointer store is
    // `size_of::<usize>()` (`setfield_store_size_from_descr`).
    // `rtyped_store_bits` requires native_size == descr_size.
    let _ = write!(
        out,
        "            unsafe {{ let __off = core::ptr::addr_of!({access}) as usize - core::ptr::addr_of!({native_root}) as usize; pyre_object::rtyped_store_bits({obj} as *mut u8, __off, core::ptr::addr_of!({access}) as *const u8, core::mem::size_of_val(&{access}), core::mem::size_of_val(&{access})); }}\n"
    );
}

fn emit_store_f(out: &mut String, obj: &str, offset: &str, expr: &str) {
    let _ = write!(
        out,
        "            unsafe {{ (({obj} as *mut u8).add({offset}) as *mut f64).write_unaligned({expr}); }}\n"
    );
}

/// Copy native `access` bits into a rtyped GC field at `offset`.
///
/// Width is `size_of_val` of the native local (`setfield_store_size_from_descr`
/// pointer stores are `size_of::<usize>()`). Option/Result payload offsets
/// are [`tagged_payload_offset_expr`] (`isize`, 4 on wasm32 / 8 on native).
fn emit_store_value_at_offset(out: &mut String, obj: &str, offset: &str, access: &str) {
    let _ = write!(
        out,
        "            unsafe {{ pyre_object::rtyped_store_bits({obj} as *mut u8, {offset}, core::ptr::addr_of!({access}) as *const u8, core::mem::size_of_val(&{access}), core::mem::size_of_val(&{access})); }}\n"
    );
}

fn emit_store_r(out: &mut String, obj: &str, offset: &str, expr: &str) {
    // Converted GCREF payload (nested rtyped instance, `STR`, …). Width is
    // the native `PyObjectRef`; offset is the Option/Result payload slot
    // after the `isize` discriminant.
    let _ = write!(
        out,
        "            let __r = {expr} as pyre_object::PyObjectRef;\n"
    );
    emit_store_value_at_offset(out, obj, offset, "__r");
    let _ = write!(
        out,
        "            let _ = pyre_object::gc_hook::try_gc_write_barrier({obj} as pyre_object::GCREF);\n"
    );
}

fn emit_store_payload(
    out: &mut String,
    obj: &str,
    field: &RtypedFieldLayout,
    conv: &ResultConversion,
    prefix: &str,
    crate_head: &str,
    out_slot: Option<usize>,
    layouts: &[Arc<BhSizeSpec>],
    offset: &str,
    reload: bool,
) {
    let inner = result_inner(conv);
    if tuple_elem_keeps_native(inner) {
        emit_store_value_at_offset(out, obj, offset, "value");
        if field.kind == 'r' {
            let _ = write!(
                out,
                "            let _ = pyre_object::gc_hook::try_gc_write_barrier({obj} as pyre_object::GCREF);\n"
            );
        }
        return;
    }
    out.push_str("            let __payload = ");
    emit_result_reg(out, conv, prefix, crate_head, out_slot, layouts);
    out.push_str(";\n");
    if reload {
        emit_reload_pinned_obj(out);
    }
    match field.kind {
        'i' => emit_store_i(out, obj, offset, field, "__payload"),
        'f' => emit_store_f(out, obj, offset, "__payload"),
        'r' => emit_store_r(out, obj, offset, "__payload"),
        other => panic!("rtyped field kind {other}"),
    }
}

fn emit_alloc_shell(
    out: &mut String,
    shell: &ShellLayout,
    disc: Option<i64>,
    pin: bool,
    payload: Option<(&ResultConversion, &RtypedFieldLayout)>,
    elems: Option<&[(ResultConversion, RtypedFieldLayout)]>,
    prefix: &str,
    crate_head: &str,
    out_slot: Option<usize>,
    layouts: &[Arc<BhSizeSpec>],
) {
    let key = shell.cache_key;
    let pinned = pin && crate_can_pin(crate_head);
    let native_places = payload
        .map(|(conv, _)| native_gc_places(conv, "value", layouts))
        .unwrap_or_default();
    let native_pin = !native_places.is_empty() && crate_can_pin(crate_head);
    out.push_str("{\n");
    if native_pin || pinned {
        emit_push_result_roots(out);
    }
    if native_pin {
        out.push_str("            let mut value = value;\n");
        emit_pin_places(out, &native_places, "__live");
    }
    let _ = write!(
        out,
        "            let __obj = pyre_object::rtyped_alloc({key:#x});\n"
    );
    // Zero is inside `rtyped_alloc` (`gct_zero_gc_pointers_inside` /
    // `malloc_fixedsize_clear`). Pin after that so a collection during
    // `pin_roots` traces a null payload (`FrameBox::new_placed`).
    if pinned {
        emit_pin_result_obj(out);
    }
    // `pin_roots` queries the GC and can wait for another thread's
    // collection, so the native references are written back after it.
    if native_pin {
        emit_reload_places(out, &native_places, "__live", 0);
    }
    if let Some(tag) = disc {
        emit_store_tagged_disc(out, "__obj", &tag.to_string());
    }
    if let Some((conv, field)) = payload {
        emit_store_payload(
            out,
            "__obj",
            field,
            conv,
            prefix,
            crate_head,
            out_slot,
            layouts,
            tagged_payload_offset_expr(),
            pinned,
        );
    }
    if let Some(elems) = elems {
        for (i, (conv, field)) in elems.iter().enumerate() {
            let _ = write!(out, "            let value = e{i};\n");
            let elem_off = field.offset.to_string();
            emit_store_payload(
                out, "__obj", field, conv, prefix, crate_head, out_slot, layouts, &elem_off, pinned,
            );
        }
    }
    if pinned {
        emit_reload_pinned_obj(out);
    }
    out.push_str("            __obj as usize as i64\n");
    out.push_str("        }");
}

fn native_field_suffix(local: &str) -> String {
    if let Some(rest) = local.strip_prefix("__pos_") {
        rest.to_string()
    } else if let Some(ident) = rust_ident(local) {
        ident
    } else {
        panic!("rtyped record field {local}")
    }
}

/// Rust place path of a layout row below its owner: `hash_builder.fnkeyeq`,
/// or `inner.1` for `inner.__pos_1`.
///
/// `heaptracker.py` `all_fielddescrs` recurses into an inline STRUCT, and
/// `BhFieldSpec::field_key` has one segment per struct on the way to the
/// leaf. The printable `name` is `<Owner>.<key>` only for a leaf of the owner
/// itself: a dotted key is its own `name`, without the owner.
fn native_field_path(field: &BhFieldSpec) -> String {
    field
        .field_key()
        .split('.')
        .map(native_field_suffix)
        .collect::<Vec<_>>()
        .join(".")
}

fn emit_record_fields(
    out: &mut String,
    obj: &str,
    native_root: &str,
    native: &str,
    spec: &BhSizeSpec,
    layouts: &[Arc<BhSizeSpec>],
) {
    for field in &spec.all_fielddescrs {
        let access = format!("{native}.{}", native_field_path(field));
        match field.field_flag {
            ArrayFlag::Struct => {
                let nested = nested_spec_for(layouts, field).expect("rtyped inline struct layout");
                emit_record_fields(out, obj, native_root, &access, nested, layouts);
            }
            _ => match field_kind(field).expect("rtyped record field kind") {
                'i' | 'f' => emit_store_named_bits(out, obj, native_root, &access),
                'r' => {
                    // Named native field, not a converted payload: the
                    // Rust type may be `*mut T`, `PyObjectRef`, or a
                    // pointer-sized niche (`Option<PyError>`). Copy bits
                    // then barrier; do not `as PyObjectRef`.
                    emit_store_named_bits(out, obj, native_root, &access);
                    let _ = write!(
                        out,
                        "            let _ = pyre_object::gc_hook::try_gc_write_barrier({obj} as pyre_object::GCREF);\n"
                    );
                }
                other => panic!("rtyped record field kind {other}"),
            },
        }
    }
}

fn emit_tuple_fields(
    out: &mut String,
    obj: &str,
    intern_owner: &str,
    elems: &[ResultConversion],
    prefix: &str,
    crate_head: &str,
    out_slot: Option<usize>,
    layouts: &[Arc<BhSizeSpec>],
    pinned: bool,
    native_pin: bool,
) {
    let widths = tuple_field_widths(intern_owner, elems).expect("rtyped Tuple field widths");
    // `CallControl::layout_of` → `StructLayout::from_type_strings`:
    // declaration-order offsets, align = min(field_size, WORD). Native
    // `addr_of!(value.N)` is rustc layout and can disagree (wasm32 i64
    // align 8 vs shell align 4).
    emit_decl_order_shell_lets(out, &widths);
    for (i, conv) in elems.iter().enumerate() {
        if widths[i] == ShellFieldWidth::Zero || !tuple_elem_keeps_native(conv) {
            continue;
        }
        let access = format!("value.{i}");
        let offset = format!("__off{i}");
        let size = format!("__sz{i}");
        emit_store_shell_bits(out, obj, &offset, &access, &size);
        if conv_is_native_gcref(conv) {
            let _ = write!(
                out,
                "            let _ = pyre_object::gc_hook::try_gc_write_barrier({obj} as pyre_object::GCREF);\n"
            );
        }
    }
    // Slot of the next element's first reference, counted from `__live`.
    let mut slot = 0;
    let mut collected = false;
    for (i, conv) in elems.iter().enumerate() {
        let places = native_gc_places(conv, &format!("value.{i}"), layouts);
        let first = slot;
        slot += places.len();
        if tuple_elem_keeps_native(conv) {
            continue;
        }
        // An earlier element's conversion allocates, so the references this
        // element still holds may have moved since the outer reload.
        if native_pin && collected {
            emit_reload_places(out, &places, "__live", first);
        }
        collected |= result_needs_gc_ctor(conv);
        out.push_str("            {\n");
        let _ = write!(out, "            let __e{i} = {{\n");
        let _ = write!(out, "            let value = value.{i};\n");
        out.push_str("            ");
        emit_result_reg(out, conv, prefix, crate_head, out_slot, layouts);
        out.push_str("\n            };\n");
        if pinned {
            emit_reload_pinned_obj(out);
        }
        let _ = write!(
            out,
            "            let __r = __e{i} as pyre_object::PyObjectRef;\n"
        );
        emit_store_shell_bits(out, obj, &format!("__off{i}"), "__r", &format!("__sz{i}"));
        let _ = write!(
            out,
            "            let _ = pyre_object::gc_hook::try_gc_write_barrier({obj} as pyre_object::GCREF);\n"
        );
        out.push_str("            }\n");
    }
}

fn emit_enum_from_int(out: &mut String, slot: usize) {
    let _ = write!(
        out,
        "unsafe {{ pyre_object::rtyped_enum_from_int(a{slot}) }}"
    );
}

/// Rebuild a Copy payload by reading descr bits into a spelled `T`.
/// The turbofish is the E0282 fix: `__p as *mut u8` does not name the pointee.
/// Offset is the Option/Result payload slot after the `isize` discriminant;
/// copy width is `size_of` of the pointee of `__p` so a wasm32 `usize`
/// payload is 4 bytes and `MaybeUninit` storage is never referenced.
fn emit_load_copy_value(out: &mut String, obj: &str, rust_ty: &str) {
    let offset = tagged_payload_offset_expr();
    let _ = write!(
        out,
        "unsafe {{ pyre_object::rtyped_rebuild_copy::<{rust_ty}>(|__p| {{ fn __sz<T>(_: *const T) -> usize {{ core::mem::size_of::<T>() }} pyre_object::rtyped_load_bits({obj}, {offset}, __p as *mut u8, __sz(__p), __sz(__p)); }}) }}"
    );
}

fn emit_rtyped_arg_record(
    out: &mut String,
    intern_owner: &str,
    rust_path: &str,
    slot: usize,
    crate_head: &str,
    layouts: &[Arc<BhSizeSpec>],
    shape: &RtypedShape,
) {
    let spelled = spell_rtyped_copy_ty(rust_path, crate_head, None)
        .unwrap_or_else(|_| panic!("rtyped Record arg spelling {rust_path}"));
    let _ = write!(
        out,
        "unsafe {{ pyre_object::rtyped_rebuild::<{spelled}>(|__p| {{\n"
    );
    let _ = write!(
        out,
        "            let __shell = a{slot} as usize as *const u8;\n"
    );
    match shape {
        RtypedShape::Tuple { elems } => {
            emit_tuple_arg_fields(out, intern_owner, elems);
        }
        _ => {
            let spec = size_spec_for(layouts, intern_owner).expect("rtyped Record arg layout");
            emit_record_arg_fields(out, "__shell", spec, layouts, "(*__p)");
        }
    }
    out.push_str("        }) }");
}

fn emit_tuple_arg_fields(out: &mut String, intern_owner: &str, elems: &[ResultConversion]) {
    let widths = tuple_field_widths(intern_owner, elems).expect("rtyped Tuple arg field widths");
    emit_decl_order_shell_lets(out, &widths);
    for (i, width) in widths.iter().enumerate() {
        // A Void element has no bytes to initialize.
        if *width == ShellFieldWidth::Zero {
            continue;
        }
        let _ = write!(
            out,
            "            unsafe {{ pyre_object::rtyped_load_bits(__shell, __off{i}, core::ptr::addr_of_mut!((*__p).{i}) as *mut u8, __sz{i}, __sz{i}); }}\n"
        );
    }
}

fn emit_record_arg_fields(
    out: &mut String,
    obj: &str,
    spec: &BhSizeSpec,
    layouts: &[Arc<BhSizeSpec>],
    native: &str,
) {
    for field in &spec.all_fielddescrs {
        let access = format!("{native}.{}", native_field_path(field));
        match field.field_flag {
            ArrayFlag::Struct => {
                let nested = nested_spec_for(layouts, field).expect("rtyped inline struct layout");
                emit_record_arg_fields(out, obj, nested, layouts, &access);
            }
            _ => match field_kind(field).expect("rtyped record field kind") {
                'i' | 'f' | 'r' => {
                    let _ = write!(
                        out,
                        "            unsafe {{ let __off = core::ptr::addr_of!({access}) as usize - __p as usize; let __n = "
                    );
                    emit_size_of_raw_ptr(out, &format!("core::ptr::addr_of!({access})"));
                    let _ = write!(
                        out,
                        "; pyre_object::rtyped_load_bits({obj}, __off, core::ptr::addr_of_mut!({access}) as *mut u8, __n, __n); }}\n"
                    );
                }
                other => panic!("rtyped record field kind {other}"),
            },
        }
    }
}

fn emit_rtyped_arg_option(
    out: &mut String,
    intern_owner: &str,
    some: &ResultConversion,
    rust_path: &str,
    slot: usize,
    crate_head: &str,
    layouts: &[Arc<BhSizeSpec>],
) {
    let (_, some_shell) =
        enum_shells(layouts, intern_owner, some, "Some").expect("rtyped Option arg layout");
    out.push_str("{\n");
    let _ = write!(
        out,
        "            let __shell = a{slot} as usize as *const u8;\n"
    );
    out.push_str("            let __disc = ");
    emit_load_tagged_disc(out, "__shell");
    out.push_str(";\n            if __disc == 0 { None } else { Some(");
    if matches!(some, ResultConversion::Void) {
        out.push_str("()");
    } else if some_shell.payloads.first().is_some() {
        let ty = spell_rtyped_copy_ty(rust_path, crate_head, Some(0))
            .expect("rtyped Option payload spelling");
        emit_load_copy_value(out, "__shell", &ty);
    } else {
        out.push_str("()");
    }
    out.push_str(") }\n        }");
}

fn emit_rtyped_arg_result(
    out: &mut String,
    intern_owner: &str,
    ok: &ResultConversion,
    err: &ResultConversion,
    rust_path: &str,
    slot: usize,
    crate_head: &str,
    layouts: &[Arc<BhSizeSpec>],
) {
    let (_, ok_shell) =
        enum_shells(layouts, intern_owner, ok, "Ok").expect("rtyped Result Ok arg layout");
    let (_, err_shell) =
        enum_shells(layouts, intern_owner, err, "Err").expect("rtyped Result Err arg layout");
    out.push_str("{\n");
    let _ = write!(
        out,
        "            let __shell = a{slot} as usize as *const u8;\n"
    );
    out.push_str("            let __disc = ");
    emit_load_tagged_disc(out, "__shell");
    out.push_str(";\n            if __disc == 0 { Ok(");
    if matches!(ok, ResultConversion::Void) {
        out.push_str("()");
    } else if ok_shell.payloads.first().is_some() {
        let ty = spell_rtyped_copy_ty(rust_path, crate_head, Some(0))
            .expect("rtyped Result Ok payload spelling");
        emit_load_copy_value(out, "__shell", &ty);
    } else {
        out.push_str("()");
    }
    out.push_str(") } else { Err(");
    if matches!(err, ResultConversion::Void) {
        out.push_str("()");
    } else if err_shell.payloads.first().is_some() {
        let ty = spell_rtyped_copy_ty(rust_path, crate_head, Some(1))
            .expect("rtyped Result Err payload spelling");
        emit_load_copy_value(out, "__shell", &ty);
    } else {
        out.push_str("()");
    }
    out.push_str(") }\n        }");
}

fn emit_rtyped_arg(
    out: &mut String,
    intern_owner: &str,
    shape: &RtypedShape,
    rust_path: &str,
    slot: usize,
    crate_head: &str,
    layouts: &[Arc<BhSizeSpec>],
) {
    match shape {
        RtypedShape::Option { some } => {
            emit_rtyped_arg_option(
                out,
                intern_owner,
                some,
                rust_path,
                slot,
                crate_head,
                layouts,
            );
        }
        RtypedShape::Result { ok, err } => {
            emit_rtyped_arg_result(
                out,
                intern_owner,
                ok,
                err,
                rust_path,
                slot,
                crate_head,
                layouts,
            );
        }
        RtypedShape::Tuple { .. } | RtypedShape::Record => {
            emit_rtyped_arg_record(
                out,
                intern_owner,
                rust_path,
                slot,
                crate_head,
                layouts,
                shape,
            );
        }
    }
}

fn spell_rtyped_arg_paths(args: &[PlannedArg], crate_head: &str) -> Result<(), &'static str> {
    for arg in args {
        spell_rtyped_arg_conversion(&arg.conversion, crate_head)?;
    }
    Ok(())
}

fn spell_rtyped_arg_conversion(
    conversion: &ArgConversion,
    crate_head: &str,
) -> Result<(), &'static str> {
    match conversion {
        ArgConversion::RtypedInstance {
            rust_path, shape, ..
        } => match shape {
            RtypedShape::Record | RtypedShape::Tuple { .. } => {
                spell_rtyped_copy_ty(rust_path, crate_head, None).map(|_| ())
            }
            RtypedShape::Option { some } => {
                let index = if matches!(some.as_ref(), ResultConversion::Void) {
                    None
                } else {
                    Some(0)
                };
                spell_rtyped_copy_ty(rust_path, crate_head, index).map(|_| ())
            }
            RtypedShape::Result { ok, err } => {
                if !matches!(ok.as_ref(), ResultConversion::Void) {
                    spell_rtyped_copy_ty(rust_path, crate_head, Some(0))?;
                }
                if !matches!(err.as_ref(), ResultConversion::Void) {
                    spell_rtyped_copy_ty(rust_path, crate_head, Some(1))?;
                }
                Ok(())
            }
        },
        ArgConversion::Receiver { inner, .. } => spell_rtyped_arg_conversion(inner, crate_head),
        _ => Ok(()),
    }
}

fn emit_rtyped_record(
    out: &mut String,
    intern_owner: &str,
    crate_head: &str,
    layouts: &[Arc<BhSizeSpec>],
) {
    let spec = size_spec_for(layouts, intern_owner).expect("rtyped Record layout");
    let key = spec.type_id;
    let places: Vec<NativeGcPlace> = record_gcref_places(spec, layouts, "value")
        .into_iter()
        .map(NativeGcPlace::direct)
        .collect();
    let native_pin = !places.is_empty() && crate_can_pin(crate_head);
    out.push_str("{\n");
    let binding = if native_pin {
        "let mut value"
    } else {
        "let value"
    };
    let _ = write!(
        out,
        "            {binding} = core::mem::ManuallyDrop::new(value);\n"
    );
    if native_pin {
        emit_push_result_roots(out);
        emit_pin_places(out, &places, "__live");
    }
    let _ = write!(
        out,
        "            let __obj = pyre_object::rtyped_alloc({key:#x});\n"
    );
    if native_pin {
        emit_reload_places(out, &places, "__live", 0);
    }
    // Zero is inside `rtyped_alloc` (`gct_zero_gc_pointers_inside` /
    // `malloc_fixedsize_clear`). Field stores run on a null payload.
    emit_record_fields(out, "__obj", "value", "value", spec, layouts);
    out.push_str("            __obj as usize as i64\n");
    out.push_str("        }");
}

fn emit_rtyped_instance(
    out: &mut String,
    intern_owner: &str,
    shape: &RtypedShape,
    prefix: &str,
    crate_head: &str,
    out_slot: Option<usize>,
    layouts: &[Arc<BhSizeSpec>],
) {
    match shape {
        RtypedShape::Option { some } => {
            let (none, some_shell) =
                enum_shells(layouts, intern_owner, some, "Some").expect("rtyped Option layout");
            out.push_str("match value { None => ");
            emit_alloc_shell(
                out,
                &none,
                Some(0),
                false,
                None,
                None,
                prefix,
                crate_head,
                out_slot,
                layouts,
            );
            out.push_str(", Some(value) => ");
            let payload = some_shell
                .payloads
                .first()
                .map(|field| (some.as_ref(), field));
            let pin = result_needs_gc_ctor(some);
            emit_alloc_shell(
                out,
                &some_shell,
                Some(1),
                pin,
                payload,
                None,
                prefix,
                crate_head,
                out_slot,
                layouts,
            );
            out.push_str(" }");
        }
        RtypedShape::Result { ok, err } => {
            let (_, ok_shell) =
                enum_shells(layouts, intern_owner, ok, "Ok").expect("rtyped Result Ok layout");
            let (_, err_shell) =
                enum_shells(layouts, intern_owner, err, "Err").expect("rtyped Result Err layout");
            out.push_str("match value { Ok(value) => ");
            let ok_payload = ok_shell.payloads.first().map(|field| (ok.as_ref(), field));
            emit_alloc_shell(
                out,
                &ok_shell,
                Some(0),
                result_needs_gc_ctor(ok),
                ok_payload,
                None,
                prefix,
                crate_head,
                out_slot,
                layouts,
            );
            let err_pat = if matches!(err.as_ref(), ResultConversion::Void) {
                "Err(_)"
            } else {
                "Err(value)"
            };
            let _ = write!(out, ", {err_pat} => ");
            let err_payload = err_shell
                .payloads
                .first()
                .map(|field| (err.as_ref(), field));
            emit_alloc_shell(
                out,
                &err_shell,
                Some(1),
                result_needs_gc_ctor(err),
                err_payload,
                None,
                prefix,
                crate_head,
                out_slot,
                layouts,
            );
            out.push_str(" }");
        }
        RtypedShape::Tuple { elems } => {
            let spec = size_spec_for(layouts, intern_owner).expect("rtyped Tuple layout");
            let pinned = elems.iter().any(result_needs_gc_ctor) && crate_can_pin(crate_head);
            let native_places = tuple_gc_places(elems, "value", layouts);
            let native_pin = !native_places.is_empty() && crate_can_pin(crate_head);
            let key = spec.type_id;
            out.push_str("{\n");
            if native_pin || pinned {
                emit_push_result_roots(out);
            }
            if native_pin {
                out.push_str("            let mut value = value;\n");
                emit_pin_places(out, &native_places, "__live");
            }
            let _ = write!(
                out,
                "            let __obj = pyre_object::rtyped_alloc({key:#x});\n"
            );
            // Zero is inside `rtyped_alloc` (`gct_zero_gc_pointers_inside` /
            // `malloc_fixedsize_clear`). Pin after that so a collection during
            // `pin_roots` traces a null payload (`FrameBox::new_placed`).
            if pinned {
                emit_pin_result_obj(out);
            }
            // `pin_roots` queries the GC and can wait for another thread's
            // collection, so the native references are written back after it.
            if native_pin {
                emit_reload_places(out, &native_places, "__live", 0);
            }
            emit_tuple_fields(
                out,
                "__obj",
                intern_owner,
                elems,
                prefix,
                crate_head,
                out_slot,
                layouts,
                pinned,
                native_pin,
            );
            if pinned {
                emit_reload_pinned_obj(out);
            }
            out.push_str("            __obj as usize as i64\n");
            out.push_str("        }");
        }
        RtypedShape::Record => emit_rtyped_record(out, intern_owner, crate_head, layouts),
    }
}

/// Project the named `value` local onto the calldescr result register.
fn emit_result_reg(
    out: &mut String,
    result: &ResultConversion,
    prefix: &str,
    crate_head: &str,
    out_slot: Option<usize>,
    layouts: &[Arc<BhSizeSpec>],
) {
    let result = result_inner(result);
    match result {
        ResultConversion::Void
        | ResultConversion::Word
        | ResultConversion::F64
        | ResultConversion::GcRef => {
            out.push_str(prefix);
            out.push_str("JitWordRet::into_reg(value)");
        }
        ResultConversion::FnPtr => {
            out.push_str(prefix);
            out.push_str("fnptr_into_reg(value)");
        }
        ResultConversion::OptionNiche => {
            out.push_str("match value { Some(inner) => ");
            out.push_str(prefix);
            out.push_str("JitWordRet::into_reg(inner), None => 0 }");
        }
        ResultConversion::OptionScalar { none_word, some } => {
            out.push_str("match value { Some(value) => ");
            emit_result_reg(out, some, prefix, crate_head, out_slot, layouts);
            let _ = write!(out, ", None => {none_word} }}");
        }
        ResultConversion::ArcHandle => {
            out.push_str("std::sync::Arc::into_raw(value) as usize as i64");
        }
        ResultConversion::FrameInstance => {
            out.push_str("value.into_instance() as usize as i64");
        }
        ResultConversion::EnumToInt => out.push_str("value as i64"),
        ResultConversion::StringToStr { .. } => {
            // rstr `STR` (`rstr.py mallocstr` / `alloc_utf8_payload`), not a
            // `W_UnicodeObject` (`w_str_new`). `&str` / `String` / `&Wtf8` /
            // `Wtf8Buf` all expose the payload bytes as `as_bytes()`.
            out.push_str("pyre_object::alloc_utf8_payload(value.as_bytes(), true) as usize as i64");
        }
        ResultConversion::VecToGcList { .. } => {
            emit_vec_box(out, crate_head);
        }
        ResultConversion::VecHeader | ResultConversion::StringHeader => {
            out.push_str("::majit_rlib::lltypesystem::rffi::write_raw_owned_header(value) as i64");
        }
        ResultConversion::RtypedInstance {
            intern_owner,
            shape,
        } => {
            emit_rtyped_instance(
                out,
                intern_owner,
                shape,
                prefix,
                crate_head,
                out_slot,
                layouts,
            );
        }
        ResultConversion::SliceOut { elem } => {
            let slot = out_slot.expect("SliceOut consumes trailing ret_len_slot");
            let store = ret_len_slot_store_path(crate_head, false);
            out.push_str("{\n");
            match elem {
                SliceElem::Wtf8 => {
                    let _ = write!(
                        out,
                        "            {store}(a{slot} as usize, value.as_bytes().len());\n"
                    );
                    out.push_str("            value.as_bytes().as_ptr() as usize as i64\n");
                }
                _ => {
                    let _ = write!(out, "            {store}(a{slot} as usize, value.len());\n");
                    out.push_str("            value.as_ptr() as usize as i64\n");
                }
            }
            out.push_str("        }");
        }
        ResultConversion::FatDynOut => {
            let slot = out_slot.expect("FatDynOut consumes trailing ret_len_slot");
            let store = ret_len_slot_store_path(crate_head, true);
            out.push_str("{\n");
            out.push_str(
                "            let __words: [*const (); 2] = unsafe { ::core::mem::transmute_copy(&value) };\n",
            );
            let _ = write!(
                out,
                "            {store}(a{slot} as usize, __words[1] as usize as i64);\n"
            );
            out.push_str("            __words[0] as usize as i64\n");
            out.push_str("        }");
        }
        ResultConversion::ExceptionTransformed { .. } => {
            out.push_str(prefix);
            out.push_str("JitWordRet::into_reg(value)");
        }
    }
}

fn emit_vec_box(out: &mut String, crate_head: &str) {
    out.push_str("{\n");
    if crate_can_pin(crate_head) {
        out.push_str("            let _result_roots = pyre_object::gc_roots::push_roots();\n");
        out.push_str("            let __n = value.len();\n");
        out.push_str("            let __base = pyre_object::gc_roots::pin_roots(&value);\n");
        out.push_str("            let value: Vec<pyre_object::PyObjectRef> = (0..__n)\n");
        out.push_str(
            "                .map(|i| pyre_object::gc_roots::shadow_stack_get(__base + i))\n",
        );
        out.push_str("                .collect();\n");
    }
    out.push_str("            pyre_object::w_list_new(value) as i64\n");
    out.push_str("        }");
}

/// `getfunctionptr(graph)` trampoline: formals are the calldescr words,
/// GcRef args are rooted like `opcode_ops::jit_baseobjspace_setattr_via`,
/// and `ExceptionTransformer.create_exception_handling` is the Err arm.
fn icf_identity_key(adapter: &SelectedAdapter<'_>) -> String {
    if adapter.instance_args.is_empty() {
        adapter.path.to_string()
    } else {
        format!("{}::<{}>", adapter.path, adapter.instance_args.join(","))
    }
}

fn emit_shadow_stack_get(out: &mut String, slot: usize, index: usize, cell: bool, nullable: bool) {
    let index_expr = if index == 0 {
        "base".to_string()
    } else {
        format!("base + {index}")
    };
    if cell {
        let _ = write!(
            out,
            "    let a{slot}_cell = pyre_object::gc_roots::shadow_stack_get({index_expr});\n"
        );
        if nullable {
            let _ = write!(
                out,
                "    let a{slot} = if a{slot}_cell.is_null() {{ 0i64 }} else {{ unsafe {{ *(a{slot}_cell as *const usize) as i64 }} }};\n"
            );
        } else {
            let _ = write!(
                out,
                "    let a{slot} = unsafe {{ *(a{slot}_cell as *const usize) as i64 }};\n"
            );
        }
    } else {
        let _ = write!(
            out,
            "    let a{slot} = pyre_object::gc_roots::shadow_stack_get({index_expr}) as usize as i64;\n"
        );
    }
}

fn emit_cell_writebacks(out: &mut String, adapter: &SelectedAdapter<'_>, prefix: &str) {
    let mut abi = 0usize;
    for (i, arg) in adapter.plan.args.iter().enumerate() {
        let n = arg_formal_slots(&arg.conversion);
        if arg_is_cell(adapter, i) {
            if matches!(
                arg.conversion,
                ArgConversion::OptionPyErrorRef { mutable: true }
            ) {
                let _ = writeln!(
                    out,
                    "    if let Some(ref __err) = __fnaddr_a{abi} {{\n        if !a{abi}_cell.is_null() {{\n            let _ = pyre_object::gc_hook::try_gc_write_barrier(a{abi}_cell as pyre_object::GCREF);\n            unsafe {{ *(a{abi}_cell as *mut usize) = {prefix}JitWordHandle::handle_word(__err) as usize; }}\n        }}\n    }}"
                );
            } else if arg_pass_mut(arg, true) == Some(true) {
                let _ = writeln!(
                    out,
                    "    let _ = pyre_object::gc_hook::try_gc_write_barrier(a{abi}_cell as pyre_object::GCREF);"
                );
                let _ = writeln!(
                    out,
                    "    unsafe {{ *(a{abi}_cell as *mut usize) = {prefix}JitWordHandle::handle_word(&__fnaddr_a{abi}) as usize; }}"
                );
            }
        }
        abi += n;
    }
}

fn emit_adapter_result(
    out: &mut String,
    adapter: &SelectedAdapter<'_>,
    prefix: &str,
    bound: Option<&str>,
) {
    let plan = &adapter.plan;
    let out_slot = ret_len_out_slot(plan);
    match &plan.result {
        ResultConversion::ExceptionTransformed { class, .. } => {
            if let Some(name) = bound {
                let _ = write!(out, "    match {name} {{\n");
            } else {
                out.push_str("    match unsafe {\n        ");
                emit_item_call(out, adapter, prefix);
                out.push_str("\n    } {\n");
            }
            out.push_str("        Ok(value) => ");
            emit_result_reg(
                out,
                &plan.result,
                prefix,
                adapter.crate_head,
                out_slot,
                adapter.layouts,
            );
            out.push_str(",\n");
            emit_exception_err_arm(out, *class, prefix);
            out.push_str("    }\n");
        }
        ResultConversion::Void
        | ResultConversion::Word
        | ResultConversion::F64
        | ResultConversion::GcRef => {
            out.push_str("    ");
            out.push_str(prefix);
            if let Some(name) = bound {
                let _ = write!(out, "JitWordRet::into_reg({name})\n");
            } else {
                out.push_str("JitWordRet::into_reg(unsafe {\n        ");
                emit_item_call(out, adapter, prefix);
                out.push_str("\n    })\n");
            }
        }
        ResultConversion::FnPtr => {
            out.push_str("    ");
            out.push_str(prefix);
            if let Some(name) = bound {
                let _ = write!(out, "fnptr_into_reg({name})\n");
            } else {
                out.push_str("fnptr_into_reg(unsafe {\n        ");
                emit_item_call(out, adapter, prefix);
                out.push_str("\n    })\n");
            }
        }
        _ => {
            if let Some(name) = bound {
                let _ = write!(out, "    let value = {name};\n");
            } else {
                out.push_str("    let value = unsafe {\n        ");
                emit_item_call(out, adapter, prefix);
                out.push_str("\n    };\n");
            }
            out.push_str("    ");
            emit_result_reg(
                out,
                &plan.result,
                prefix,
                adapter.crate_head,
                out_slot,
                adapter.layouts,
            );
            out.push('\n');
        }
    }
}

fn emit_adapter(out: &mut String, adapter: &SelectedAdapter<'_>) {
    // The row is the function itself (`emit_rows_static`).
    if adapter.native_entry {
        return;
    }
    let prefix = word_prefix(adapter.crate_head);
    let plan = &adapter.plan;
    out.push_str("#[inline(never)]\n");
    out.push_str("#[allow(unused_unsafe, clippy::all)]\n");
    out.push_str("pub extern \"C\" fn __gen_fnaddr_adapter_");
    let _ = write!(out, "{}", adapter.index);
    out.push('(');
    if adapter.calls_fn_ptr {
        out.push_str("func: i64");
    }
    for (i, abi_char) in plan.arg_abi.chars().enumerate() {
        if i > 0 || adapter.calls_fn_ptr {
            out.push_str(", ");
        }
        let ty = match abi_char {
            'f' => "f64",
            _ => "i64",
        };
        let _ = write!(out, "a{i}: {ty}");
    }
    match plan.result_abi {
        'w' => out.push_str(") -> i64 {\n"),
        'f' => out.push_str(") -> f64 {\n"),
        _ => out.push_str(") {\n"),
    }
    out.push_str("    ::majit_ir::icf_identity!(\"");
    out.push_str(&escape_rust_string(&icf_identity_key(adapter)));
    out.push_str("\");\n");
    // Copy STR/u8 slice payloads before `pin_roots`, which may collect.
    // Object-element GcArray copies wait until after the pin reloads `aN`.
    // Graph-cell handles unpack after pin (`HandleRefPlan` / MutRef<T>).
    let delay_object_gcarray = crate_can_pin(adapter.crate_head);
    let mut bind_slot = 0usize;
    for (i, arg) in plan.args.iter().enumerate() {
        let is_cell = arg_is_cell(adapter, i);
        if !is_cell
            && frame_anchor_binding(&arg.conversion).is_none()
            && borrowed_scalar_binding(&arg.conversion).is_none()
            && !matches!(arg.conversion, ArgConversion::OptionPyErrorRef { .. })
            && !(delay_object_gcarray && conversion_copies_object_gcarray_items(&arg.conversion))
        {
            if let Some(name) = arg_local_name(arg, bind_slot, false) {
                emit_conversion_binding(
                    out,
                    &arg.conversion,
                    bind_slot,
                    adapter.crate_head,
                    &name,
                    prefix,
                    arg.pyerror_ref == Some(true),
                );
            }
        }
        bind_slot += arg_formal_slots(&arg.conversion);
    }
    // Root only interpreter fragments: `pin_roots` takes `PyObjectRef`.
    // majit-rlib has no `pyre_object`. Union GC slots with graph MutRef cells.
    // `RootScope::pin_roots`, `PyError::pin` and the like publish on the
    // caller's root bracket and answer slots the caller reads back. A bracket
    // of the adapter's own would sit under those pins and closing it would
    // truncate them away, so the handles go to the callee unrooted: nothing
    // collects before it has them on the stack.
    let pin_slots = adapter_pin_slots(adapter);
    let bracketed = !adapter.leaves_caller_roots;
    if crate_can_pin(adapter.crate_head) && !pin_slots.is_empty() {
        if bracketed {
            out.push_str("    let _roots = pyre_object::gc_roots::push_roots();\n");
            out.push_str("    let base = pyre_object::gc_roots::pin_roots(&[\n");
            for (slot, _, _) in &pin_slots {
                let _ = write!(
                    out,
                    "        a{slot} as usize as pyre_object::PyObjectRef,\n"
                );
            }
            out.push_str("    ]);\n");
            for (k, (slot, cell, nullable)) in pin_slots.iter().enumerate() {
                emit_shadow_stack_get(out, *slot, k, *cell, *nullable);
            }
        } else {
            for &(slot, cell, nullable) in &pin_slots {
                if cell {
                    let _ = write!(
                        out,
                        "    let a{slot}_cell = a{slot} as usize as pyre_object::PyObjectRef;\n"
                    );
                    if nullable {
                        let _ = write!(
                            out,
                            "    let a{slot} = if a{slot}_cell.is_null() {{ 0i64 }} else {{ unsafe {{ *(a{slot}_cell as *const usize) as i64 }} }};\n"
                        );
                    } else {
                        let _ = write!(
                            out,
                            "    let a{slot} = unsafe {{ *(a{slot}_cell as *const usize) as i64 }};\n"
                        );
                    }
                }
            }
        }
    }
    // From the reloaded parent: pinning may move it.
    for &(arg, words) in adapter.interior_args {
        let slot = arg_first_slot(adapter, arg).expect("select_target checked the parameter");
        let _ = writeln!(
            out,
            "    let a{slot} = a{slot} + {words} * core::mem::size_of::<usize>() as i64;"
        );
    }
    bind_slot = 0;
    for (i, arg) in plan.args.iter().enumerate() {
        let is_option_pyerror = matches!(arg.conversion, ArgConversion::OptionPyErrorRef { .. });
        if (arg_is_cell(adapter, i) || is_option_pyerror)
            && frame_anchor_binding(&arg.conversion).is_none()
            && borrowed_scalar_binding(&arg.conversion).is_none()
        {
            let name = format!("__fnaddr_a{bind_slot}");
            if let ArgConversion::OptionPyErrorRef { mutable } = arg.conversion {
                let mut_kw = if mutable { "mut " } else { "" };
                let _ = writeln!(
                    out,
                    "    let {mut_kw}{name}: Option<crate::error::PyError> = if a{bind_slot} == 0 {{ None }} else {{ Some(unsafe {{ {prefix}JitWordArg::from_reg(a{bind_slot}) }}) }};"
                );
            } else {
                emit_conversion_binding(
                    out,
                    &arg.conversion,
                    bind_slot,
                    adapter.crate_head,
                    &name,
                    prefix,
                    arg_pass_mut(arg, true) == Some(true),
                );
            }
        }
        bind_slot += arg_formal_slots(&arg.conversion);
    }
    // After pin_roots so a class-`r` payload reads the rebound `aN`, and
    // so `from_raw`'s push sits above the pinned slots and drops first.
    emit_borrowed_scalar_bindings(out, adapter);
    emit_frame_anchor_bindings(out, adapter);
    // The array GCREF is the livevar: `framework.py` `gct_fv_gc_malloc`
    // `push_roots` / `pop_roots` first, then copy items from the reloaded `aN`.
    // Nothing that can collect sits between this copy and the native call.
    if delay_object_gcarray {
        let mut bind_slot = 0usize;
        for (i, arg) in plan.args.iter().enumerate() {
            if !arg_is_cell(adapter, i) && conversion_copies_object_gcarray_items(&arg.conversion) {
                if let Some(name) = arg_local_name(arg, bind_slot, false) {
                    emit_conversion_binding(
                        out,
                        &arg.conversion,
                        bind_slot,
                        adapter.crate_head,
                        &name,
                        prefix,
                        arg.pyerror_ref == Some(true),
                    );
                }
            }
            bind_slot += arg_formal_slots(&arg.conversion);
        }
    }
    let writebacks =
        crate_can_pin(adapter.crate_head) && !adapter_mutable_cell_slots(adapter).is_empty();
    if writebacks {
        out.push_str("    let __fnaddr_result = unsafe {\n        ");
        emit_item_call(out, adapter, prefix);
        out.push_str("\n    };\n");
        emit_cell_writebacks(out, adapter, prefix);
        emit_adapter_result(out, adapter, prefix, Some("__fnaddr_result"));
    } else {
        emit_adapter_result(out, adapter, prefix, None);
    }
    out.push_str("}\n\n");
}

fn emit_fnaddr_newtype(out: &mut String) {
    out.push_str("#[repr(transparent)]\n");
    out.push_str("#[derive(Clone, Copy)]\n");
    out.push_str("pub(crate) struct FnAddr(*const ());\n");
    out.push_str("unsafe impl Sync for FnAddr {}\n\n");
}

fn emit_rows_static(out: &mut String, adapters: &[&SelectedAdapter<'_>]) {
    emit_fnaddr_newtype(out);
    // `(path, entry, function)`: `rtyper.py` `getfunctionptr(graph)` is the
    // entry; interpreter data such as `BuiltinCode.func__args__` stores the
    // function itself. `helper_fnaddr.word_entry` maps the second to the
    // first, and `pyjitpl.py` `setup_indirectcalltargets` keys both onto the
    // same jitcode.
    out.push_str("pub(crate) static ROWS: &[(&str, FnAddr, FnAddr)] = &[\n");
    for adapter in adapters {
        out.push_str("    (\"");
        out.push_str(&escape_rust_string(adapter.path));
        let (suffix, entry) = if adapter.native_entry {
            (NATIVE_ENTRY_SUFFIX, adapter.rust_path.clone())
        } else {
            ("", format!("__gen_fnaddr_adapter_{}", adapter.index))
        };
        // A call stub (`descr.py CallDescr.create_call_stub`) enters the
        // pointer it is given. No stored function maps to it.
        let function = if adapter.calls_fn_ptr {
            entry.as_str()
        } else {
            adapter.rust_path.as_str()
        };
        let _ = write!(
            out,
            "{suffix}\", FnAddr({entry} as *const ()), FnAddr({function} as *const ())),\n",
        );
    }
    out.push_str("];\n\n");
}

fn emit_rows_to_vec(out: &mut String) {
    out.push_str("    for &(path, FnAddr(entry), FnAddr(real)) in ROWS {\n");
    out.push_str("        out.push((path, entry as usize as i64, real as usize as i64));\n");
    out.push_str("    }\n");
}

fn emit_collected_rows(out: &mut String, children: &[(String, Vec<String>)]) {
    out.push_str("pub(crate) fn collected_rows() -> Vec<(&'static str, i64, i64)> {\n");
    out.push_str("    let mut out = Vec::new();\n");
    emit_rows_to_vec(out);
    for (child, cfgs) in children {
        for cfg in cfgs {
            let _ = write!(out, "    #[cfg({cfg})]\n");
        }
        let _ = write!(
            out,
            "    out.extend(super::{child}::__majit_fnaddr::collected_rows());\n"
        );
    }
    out.push_str("    out\n}\n");
}

fn inline_child_cfgs(repo: &Path, source: &str, name: &str) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(repo.join(source)) else {
        return Vec::new();
    };
    cfg_before_mod(&text, name, ModForm::Inline)
}

fn push_nested_child(
    nested_children: &mut BTreeMap<(String, String), Vec<(String, Vec<String>)>>,
    parent_key: (String, String),
    ident: String,
    cfgs: Vec<String>,
) {
    let kids = nested_children.entry(parent_key).or_default();
    if !kids.iter().any(|(name, _)| name == &ident) {
        kids.push((ident, cfgs));
    }
}

fn format_skip_counts(counts: &[usize], details: &BTreeMap<String, usize>) -> String {
    let mut parts = Vec::new();
    for (reason, count) in SKIP_REASONS.iter().zip(counts.iter()) {
        if *count > 0 {
            parts.push(format!("{reason}={count}"));
            if *reason == "arg-shape" {
                for (detail, n) in details {
                    if *n > 0 {
                        parts.push(format!("{detail}={n}"));
                    }
                }
            }
        }
    }
    parts.join(" ")
}

struct PublicationRow<'a> {
    target: &'a SymbolicFnaddrTarget,
    status: &'static str,
}

#[derive(Serialize)]
struct PublicationManifest<'a> {
    schema: &'a str,
    key: &'a str,
    triple: &'a str,
    fingerprints: &'a [String],
    targets: usize,
    emitted: usize,
    skipped: usize,
    anchors: usize,
    skip_reasons: BTreeMap<String, usize>,
    skip_details: &'a BTreeMap<String, usize>,
    identity_missing: usize,
    decl_by_path_fallback: usize,
    abi_by_path_fallback: usize,
}

#[derive(Serialize)]
struct PublicationTargetRow<'a> {
    path: &'a str,
    decl_path: Option<&'a str>,
    abi: Option<&'a str>,
    exception_transformed: bool,
    decl_present: bool,
    public: Option<bool>,
    local: Option<bool>,
    generic: Option<bool>,
    status: &'a str,
    identity: &'a GraphIdentity,
    decl_by_path_fallback: bool,
    abi_by_path_fallback: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_params: Option<&'a [SourceParamSlot]>,
}

/// Classified symbolic targets: the census summary and the extraction-owned
/// publication directory share this walk.
///
/// Upstream analog: `CallControl.get_jitcode_calldescr` storing
/// `getfunctionptr(graph)` for every JitCode.
pub struct FnaddrPublicationWriter<'a> {
    selected: Vec<SelectedAdapter<'a>>,
    skip_counts: Vec<usize>,
    skip_details: BTreeMap<String, usize>,
    skipped_lines: Vec<String>,
    rows: Vec<PublicationRow<'a>>,
    repo: PathBuf,
}

impl<'a> FnaddrPublicationWriter<'a> {
    pub fn from_targets(
        targets: &'a [SymbolicFnaddrTarget],
        repo: &Path,
        layouts: &'a [Arc<BhSizeSpec>],
    ) -> Self {
        let mut skip_counts = vec![0usize; SKIP_REASONS.len()];
        let mut skip_details: BTreeMap<String, usize> = BTreeMap::new();
        let mut skipped_lines = Vec::new();
        let mut selected = Vec::new();
        let mut rows = Vec::with_capacity(targets.len());
        let private_types = collect_private_type_paths(repo);
        // rtyper RPythonTyper.getcallable / codewriter
        // CallControl.get_jitcode_calldescr publish the graph's callable.
        // The translator supplies target declarations on cross builds, so an
        // absent target function reaches select_target with decl=None.
        for (index, fn_target) in targets.iter().enumerate() {
            // A calldescr already names the stub. Without it the call would
            // run the raw pointer.
            if let Some(signature) = &fn_target.fn_ptr {
                let stub = select_fn_ptr_stub(index, fn_target, signature, layouts).unwrap_or_else(
                    |reason| panic!("call stub {} for {signature:?}: {reason}", fn_target.path),
                );
                selected.push(stub);
                rows.push(PublicationRow {
                    target: fn_target,
                    status: "emitted",
                });
                continue;
            }
            match select_target(index, fn_target, repo, &private_types, layouts) {
                Ok(adapter) => {
                    selected.push(adapter);
                    rows.push(PublicationRow {
                        target: fn_target,
                        status: "emitted",
                    });
                }
                Err(skip) => {
                    skip_counts[skip_index(skip.reason)] += 1;
                    if skip.reason == "arg-shape" {
                        let detail = skip.detail.unwrap_or_else(|| arg_reject_detail(fn_target));
                        *skip_details.entry(detail.to_string()).or_insert(0) += 1;
                        skipped_lines.push(format!("{} arg-shape {detail}", fn_target.path));
                    } else if skip.reason == "ret-shape" {
                        if let Some(detail) = skip.detail {
                            skipped_lines.push(format!("{} ret-shape {detail}", fn_target.path));
                        } else if let Some(decl) = fn_target.decl.as_ref() {
                            skipped_lines.push(format!(
                                "{} ret-shape {}",
                                fn_target.path,
                                result_reject_detail(&decl.output)
                            ));
                        } else {
                            skipped_lines.push(format!("{} {}", fn_target.path, skip.reason));
                        }
                    } else if let Some(detail) = skip.detail {
                        skipped_lines
                            .push(format!("{} {} {}", fn_target.path, skip.reason, detail));
                    } else {
                        skipped_lines.push(format!("{} {}", fn_target.path, skip.reason));
                    }
                    rows.push(PublicationRow {
                        target: fn_target,
                        status: skip.reason,
                    });
                }
            }
        }
        Self {
            selected,
            skip_counts,
            skip_details,
            skipped_lines,
            rows,
            repo: repo.to_path_buf(),
        }
    }

    fn skip_reasons_map(&self) -> BTreeMap<String, usize> {
        let mut reasons = BTreeMap::new();
        for (reason, count) in SKIP_REASONS.iter().zip(self.skip_counts.iter()) {
            if *count > 0 {
                reasons.insert((*reason).to_string(), *count);
            }
        }
        reasons
    }

    /// Write the skip census. Adapter Rust lives in owner-module fragments.
    pub fn write_out_dir_adapters(&self, out_dir: &str) {
        let emitted = self.selected.len();
        let skipped = self.skipped_lines.len();
        let reasons = format_skip_counts(&self.skip_counts, &self.skip_details);
        let abi_by_path_fallback = self
            .rows
            .iter()
            .filter(|row| row.target.abi_by_path_fallback)
            .count();
        let summary = format!(
            "[pyre-jit-trace build.rs] generated fnaddr adapters: {emitted} emitted, {skipped} skipped ({reasons}) abi_by_path_fallback={abi_by_path_fallback}"
        );
        eprintln!("{summary}");

        let mut summary_txt = String::new();
        summary_txt.push_str(&summary);
        summary_txt.push('\n');
        for line in &self.skipped_lines {
            summary_txt.push_str(line);
            summary_txt.push('\n');
        }
        std::fs::write(
            format!("{out_dir}/generated_fnaddr_adapters.summary.txt"),
            summary_txt,
        )
        .unwrap();
    }

    /// Atomically install `manifest.json` and `targets.json` at `dest`.
    ///
    /// Writes `<dest>.tmp/` then renames onto `dest`. `key` is `dest`'s last
    /// component, the combined hash the extraction driver computed.
    pub fn write_publication_dir(
        &self,
        dest: &Path,
        schema: &str,
        triple: &str,
        fingerprints: &[String],
    ) {
        let key = dest
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        let tmp_name = format!("{key}.tmp");
        let tmp = dest.with_file_name(&tmp_name);
        if tmp.exists() {
            std::fs::remove_dir_all(&tmp).unwrap_or_else(|err| {
                panic!(
                    "fnaddr publication: remove interrupted {} : {err}",
                    tmp.display()
                )
            });
        }
        std::fs::create_dir_all(&tmp)
            .unwrap_or_else(|err| panic!("fnaddr publication: create {} : {err}", tmp.display()));
        let identity_missing = self
            .rows
            .iter()
            .filter(|row| row.target.identity.is_missing())
            .count();
        let decl_by_path_fallback = self
            .rows
            .iter()
            .filter(|row| row.target.decl_by_path_fallback)
            .count();
        let abi_by_path_fallback = self
            .rows
            .iter()
            .filter(|row| row.target.abi_by_path_fallback)
            .count();
        let anchors = scan_fnaddr_anchors(&self.repo);
        self.fail_if_missing_anchors(&anchors);
        let manifest = PublicationManifest {
            schema,
            key,
            triple,
            fingerprints,
            targets: self.rows.len(),
            emitted: self.selected.len(),
            skipped: self.skipped_lines.len(),
            anchors: anchors.len(),
            skip_reasons: self.skip_reasons_map(),
            skip_details: &self.skip_details,
            identity_missing,
            decl_by_path_fallback,
            abi_by_path_fallback,
        };
        let manifest_json = serde_json::to_string_pretty(&manifest)
            .expect("fnaddr publication manifest serializes")
            + "\n";
        std::fs::write(tmp.join("manifest.json"), manifest_json).unwrap();

        let target_rows: Vec<PublicationTargetRow<'_>> = self
            .rows
            .iter()
            .map(|row| {
                let decl = row.target.decl.as_ref();
                PublicationTargetRow {
                    path: &row.target.path,
                    decl_path: row.target.decl_path.as_deref(),
                    abi: row.target.abi.as_deref(),
                    exception_transformed: row.target.exception_transformed,
                    decl_present: decl.is_some(),
                    public: decl.map(|decl| decl.public),
                    local: decl.map(|decl| decl.is_local),
                    generic: decl.map(|decl| decl.is_generic),
                    status: row.status,
                    identity: &row.target.identity,
                    decl_by_path_fallback: row.target.decl_by_path_fallback,
                    abi_by_path_fallback: row.target.abi_by_path_fallback,
                    source_params: row
                        .target
                        .lowered
                        .as_ref()
                        .and_then(|signature| signature.source_params.as_deref()),
                }
            })
            .collect();
        let targets_json = serde_json::to_string_pretty(&target_rows)
            .expect("fnaddr publication targets serializes")
            + "\n";
        std::fs::write(tmp.join("targets.json"), targets_json).unwrap();
        self.write_crate_fragments(&tmp, &anchors);

        if dest.exists() {
            std::fs::remove_dir_all(dest).unwrap_or_else(|err| {
                panic!("fnaddr publication: remove {} : {err}", dest.display())
            });
        }
        std::fs::rename(&tmp, dest).unwrap_or_else(|err| {
            panic!(
                "fnaddr publication: rename {} -> {} : {err}",
                tmp.display(),
                dest.display()
            )
        });
        eprintln!(
            "[pyre-jit-trace build.rs] fnaddr publication: wrote {} (targets={} emitted={} skipped={} anchors={})",
            dest.display(),
            self.rows.len(),
            self.selected.len(),
            self.skipped_lines.len(),
            anchors.len()
        );
    }

    fn fail_if_missing_anchors(&self, anchors: &BTreeMap<(String, String), ()>) {
        let mut missing = Vec::new();
        let mut crates_needed = BTreeSet::new();
        for adapter in &self.selected {
            crates_needed.insert(adapter.cargo_dir);
            let owner_key = module_key(&adapter.owner_module);
            if !anchors.contains_key(&(adapter.owner_source_file.to_string(), owner_key)) {
                missing.push(format!(
                    "  {} :: {}",
                    adapter.owner_source_file,
                    adapter.owner_module.join("::")
                ));
            }
            let file_key = module_key(&adapter.file_module);
            if !anchors.contains_key(&(adapter.owner_source_file.to_string(), file_key)) {
                missing.push(format!(
                    "  {} :: {} (file-level)",
                    adapter.owner_source_file,
                    adapter.file_module.join("::")
                ));
            }
        }
        for cargo in crates_needed {
            let Some((rust_name, lib_rs)) = crate_lib_rs(cargo) else {
                continue;
            };
            if !anchors.contains_key(&(lib_rs.clone(), rust_name.to_string())) {
                missing.push(format!("  {lib_rs} :: {rust_name} (crate-root __index)"));
            }
        }
        if missing.is_empty() {
            return;
        }
        missing.sort();
        missing.dedup();
        println!(
            "cargo::error=fnaddr publication: owner module has no __majit_fnaddr anchor (run python3 scripts/fnaddr_anchors.py --write):"
        );
        for line in &missing {
            println!("cargo::error={line}");
        }
        std::process::exit(1);
    }

    fn write_crate_fragments(&self, dest: &Path, anchors: &BTreeMap<(String, String), ()>) {
        let mut by_key: BTreeMap<(String, String), Vec<&SelectedAdapter<'_>>> = BTreeMap::new();
        for adapter in &self.selected {
            let key = (
                adapter.cargo_dir.to_string(),
                module_key(&adapter.owner_module),
            );
            by_key.entry(key).or_default().push(adapter);
        }
        let mut nested_children: BTreeMap<(String, String), Vec<(String, Vec<String>)>> =
            BTreeMap::new();
        for adapter in &self.selected {
            if adapter.owner_module.len() <= adapter.file_module.len() {
                continue;
            }
            if adapter.owner_module[..adapter.file_module.len()] != adapter.file_module {
                continue;
            }
            let extra = &adapter.owner_module[adapter.file_module.len()..];
            let mut parent = adapter.file_module.clone();
            for seg in extra {
                let parent_key = (adapter.cargo_dir.to_string(), module_key(&parent));
                if let Some(ident) = rust_ident(seg) {
                    let cfgs =
                        inline_child_cfgs(&self.repo, adapter.owner_source_file.as_ref(), seg);
                    push_nested_child(&mut nested_children, parent_key, ident, cfgs);
                }
                parent.push(seg.clone());
            }
        }
        for ((file, key), _) in anchors {
            let Some(cargo) = cargo_dir_for_file(file) else {
                continue;
            };
            let Some((_, file_mod)) = file_module_path(file) else {
                continue;
            };
            by_key.entry((cargo.to_string(), key.clone())).or_default();
            let file_key = module_key(&file_mod);
            if key.as_str() == file_key {
                continue;
            }
            let prefix = format!("{file_key}__");
            let Some(rest) = key.strip_prefix(&prefix) else {
                continue;
            };
            let (parent_key, ident) = match rest.rsplit_once("__") {
                Some((parent_rest, ident)) => (format!("{file_key}__{parent_rest}"), ident),
                None => (file_key, rest),
            };
            if let Some(ident) = rust_ident(ident) {
                let cfgs = inline_child_cfgs(&self.repo, file, ident.trim_start_matches("r#"));
                push_nested_child(
                    &mut nested_children,
                    (cargo.to_string(), parent_key),
                    ident,
                    cfgs,
                );
            }
        }
        for &(cargo, rust_name, _) in CRATE_SRC {
            let crate_dir = dest.join(cargo);
            std::fs::create_dir_all(&crate_dir).unwrap_or_else(|err| {
                panic!("fnaddr publication: create {} : {err}", crate_dir.display())
            });
            std::fs::write(crate_dir.join("__word.rs"), WORD_ADAPTER_SRC).unwrap();
            let crate_root_adapters: Vec<&SelectedAdapter<'_>> = by_key
                .get(&(cargo.to_string(), rust_name.to_string()))
                .cloned()
                .unwrap_or_default();
            let mut index = String::from(
                "// @generated by pyre-jit-trace/build/fnaddr_adapters.rs. Do not edit.\n\n",
            );
            if rust_name != "pyre_interpreter" && !crate_root_adapters.is_empty() {
                index.push_str("include!(concat!(env!(\"MAJIT_FNADDR_PUBLICATION_DIR\"), \"/__word.rs\"));\n\n");
            }
            for adapter in &crate_root_adapters {
                emit_adapter(&mut index, adapter);
            }
            emit_rows_static(&mut index, &crate_root_adapters);
            index.push_str("pub fn generated_fnaddr_rows() -> Vec<(&'static str, i64, i64)> {\n");
            index.push_str("    let mut out = Vec::new();\n");
            emit_rows_to_vec(&mut index);
            let mut file_level_keys: BTreeSet<(Vec<String>, String, String)> = BTreeSet::new();
            for adapter in &self.selected {
                if adapter.cargo_dir != cargo {
                    continue;
                }
                if adapter.file_module.len() <= 1 {
                    continue;
                }
                file_level_keys.insert((
                    adapter.file_module.clone(),
                    adapter.owner_source_file.to_string(),
                    adapter.crate_head.to_string(),
                ));
            }
            for ((file, key), _) in anchors {
                if cargo_dir_for_file(file) != Some(cargo) {
                    continue;
                }
                if key == rust_name {
                    continue;
                }
                if let Some((_, file_mod)) = file_module_path(file)
                    && file_mod.len() > 1
                    && module_key(&file_mod) == *key
                {
                    file_level_keys.insert((file_mod, file.clone(), rust_name.to_string()));
                }
            }
            let file_mod_set: BTreeSet<Vec<String>> =
                file_level_keys.iter().map(|(m, _, _)| m.clone()).collect();
            let parent_source: BTreeMap<Vec<String>, String> = file_level_keys
                .iter()
                .map(|(m, source, _)| (m.clone(), source.clone()))
                .collect();
            for (file_mod, _source, crate_head) in &file_level_keys {
                if file_mod.len() < 2 {
                    continue;
                }
                let parent_mod = &file_mod[..file_mod.len() - 1];
                if !file_mod_set.contains(parent_mod) {
                    continue;
                }
                let Some(ident) = rust_ident(file_mod.last().expect("len >= 2")) else {
                    continue;
                };
                let cfgs = parent_source
                    .get(parent_mod)
                    .and_then(|parent_file| {
                        std::fs::read_to_string(self.repo.join(parent_file)).ok()
                    })
                    .map(|text| {
                        cfg_before_mod(&text, ident.trim_start_matches("r#"), ModForm::File)
                    })
                    .unwrap_or_else(|| cfg_attrs_for_file_module(&self.repo, crate_head, file_mod));
                push_nested_child(
                    &mut nested_children,
                    (cargo.to_string(), module_key(parent_mod)),
                    ident,
                    cfgs,
                );
            }
            for (file_mod, _source, crate_head) in &file_level_keys {
                if file_mod.len() >= 2 {
                    let parent_mod = &file_mod[..file_mod.len() - 1];
                    if file_mod_set.contains(parent_mod) {
                        continue;
                    }
                }
                let Some(item_path) = crate_item_path(file_mod) else {
                    continue;
                };
                let cfgs = cfg_attrs_for_file_module(&self.repo, crate_head, file_mod);
                for cfg in &cfgs {
                    let _ = write!(index, "    #[cfg({cfg})]\n");
                }
                if cfgs.is_empty() {
                    let _ = write!(
                        index,
                        "    out.extend({item_path}::__majit_fnaddr::collected_rows());\n"
                    );
                } else {
                    let _ = write!(
                        index,
                        "    {{ out.extend({item_path}::__majit_fnaddr::collected_rows()); }}\n"
                    );
                }
            }
            // `__index.rs` is the crate root's fragment, so the inline modules
            // of `lib.rs` are collected here. A file module of the same name
            // for another target (`host_seam`) is in the loop above, under its
            // own `cfg`.
            for (ident, cfgs) in nested_children
                .get(&(cargo.to_string(), rust_name.to_string()))
                .into_iter()
                .flatten()
            {
                for cfg in cfgs {
                    let _ = write!(index, "    #[cfg({cfg})]\n");
                }
                let _ = write!(
                    index,
                    "    {{ out.extend(crate::{ident}::__majit_fnaddr::collected_rows()); }}\n"
                );
            }
            index.push_str("    out\n}\n");
            std::fs::write(crate_dir.join("__index.rs"), index).unwrap();

            let mut module_keys_for_crate: BTreeSet<String> = BTreeSet::new();
            for ((c, key), _) in &by_key {
                if c == cargo && key != rust_name {
                    module_keys_for_crate.insert(key.clone());
                }
            }
            for ((file, key), _) in anchors {
                if cargo_dir_for_file(file) == Some(cargo) && key != rust_name {
                    module_keys_for_crate.insert(key.clone());
                }
            }
            for key in module_keys_for_crate {
                let adapters = by_key
                    .get(&(cargo.to_string(), key.clone()))
                    .cloned()
                    .unwrap_or_default();
                let mut children = nested_children
                    .get(&(cargo.to_string(), key.clone()))
                    .cloned()
                    .unwrap_or_default();
                children.sort_by(|a, b| a.0.cmp(&b.0));
                let crate_head = adapters.first().map(|a| a.crate_head).unwrap_or(rust_name);
                let mut src = String::from(
                    "// @generated by pyre-jit-trace/build/fnaddr_adapters.rs. Do not edit.\n\n",
                );
                if crate_head != "pyre_interpreter" && !adapters.is_empty() {
                    src.push_str(
                        "include!(concat!(env!(\"MAJIT_FNADDR_PUBLICATION_DIR\"), \"/__word.rs\"));\n\n",
                    );
                }
                for adapter in &adapters {
                    emit_adapter(&mut src, adapter);
                }
                emit_rows_static(&mut src, &adapters);
                emit_collected_rows(&mut src, &children);
                std::fs::write(crate_dir.join(format!("{key}.rs")), src).unwrap();
            }
        }
    }
}

fn cargo_dir_for_file(file: &str) -> Option<&'static str> {
    CRATE_SRC
        .iter()
        .find(|(_, _, prefix)| file.starts_with(prefix))
        .map(|(cargo, _, _)| *cargo)
}

fn stamp_identity(text: &str) -> Result<String, String> {
    let parsed: Vec<(&str, &str)> = text
        .lines()
        .filter_map(|line| line.split_once('='))
        .collect();
    let mut parts = Vec::with_capacity(FNADDR_PUBLICATION_STAMP_KEYS.len());
    for key in FNADDR_PUBLICATION_STAMP_KEYS {
        let value = parsed
            .iter()
            .rev()
            .find(|(name, _)| name == key)
            .map(|(_, value)| *value)
            .ok_or_else(|| format!("fingerprint missing {key}"))?;
        parts.push(format!("{key}={value}"));
    }
    Ok(parts.join("\n"))
}

fn read_publication_fingerprints(repo_root: &str) -> Result<Vec<String>, String> {
    let llbc = Path::new(repo_root).join("target").join("llbc");
    let mut identities = Vec::with_capacity(FNADDR_PUBLICATION_CRATES.len());
    for crate_name in FNADDR_PUBLICATION_CRATES {
        let path = llbc.join(format!("{crate_name}.ullbc.fingerprint"));
        let text = std::fs::read_to_string(&path)
            .map_err(|err| format!("read {} : {err}", path.display()))?;
        identities.push(stamp_identity(&text)?);
    }
    Ok(identities)
}

fn fnaddr_bootstrap_dest() -> Option<PathBuf> {
    let value = std::env::var_os("MAJIT_FNADDR_BOOTSTRAP")?;
    if value.is_empty() {
        return None;
    }
    Some(PathBuf::from(value))
}

/// Write the skip census and, when `MAJIT_FNADDR_BOOTSTRAP` names a
/// directory and `out_dir` is this build's `OUT_DIR`, the extraction-owned
/// publication (JSON plus owner-module fragments).
///
/// One `select_target` walk feeds both products.
pub fn write_generated_fnaddr_adapters(
    out_dir: &str,
    targets: &[SymbolicFnaddrTarget],
    layouts: &[Arc<BhSizeSpec>],
) {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let repo = PathBuf::from(format!("{manifest_dir}/../.."));
    let writer = FnaddrPublicationWriter::from_targets(targets, &repo, layouts);
    writer.write_out_dir_adapters(out_dir);
    let Some(dest) = fnaddr_bootstrap_dest() else {
        return;
    };
    let real_out = std::env::var("OUT_DIR").unwrap_or_default();
    if out_dir != real_out {
        return;
    }
    let fingerprints = match read_publication_fingerprints(&repo.to_string_lossy()) {
        Ok(identities) => identities,
        Err(err) => {
            println!("cargo::error=fnaddr publication: {err}");
            std::process::exit(1);
        }
    };
    let triple = std::env::var("TARGET").unwrap_or_default();
    writer.write_publication_dir(&dest, FNADDR_PUBLICATION_SCHEMA, &triple, &fingerprints);
}

/// Emit one adapter body for tests. `rust_path` is the source call spelling.
#[cfg(test)]
pub fn emit_adapter_source(
    target: &SymbolicFnaddrTarget,
    rust_path: &str,
    crate_head: &'static str,
    layouts: &[Arc<BhSizeSpec>],
) -> String {
    let plan = plan_adapter(target).expect("plan");
    let instance_args: &[String] = &[];
    let cells = if target.cell_args.is_empty() {
        vec![false; plan.args.len()]
    } else {
        target.cell_args.clone()
    };
    let adapter = SelectedAdapter {
        native_entry: false,
        index: 0,
        path: &target.path,
        rust_path: rust_path.to_string(),
        plan,
        crate_head,
        cargo_dir: "pyre-object",
        owner_source_file: std::borrow::Cow::Borrowed("pyre/pyre-object/src/bytesobject.rs"),
        owner_module: Vec::new(),
        file_module: Vec::new(),
        instance_args,
        layouts,
        cells,
        interior_args: &target.interior_args,
        leaves_caller_roots: target
            .decl
            .as_ref()
            .is_some_and(|decl| decl.leaves_caller_roots),
        calls_fn_ptr: false,
    };
    let mut out = String::new();
    emit_adapter(&mut out, &adapter);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use majit_translate::fnaddr_publication::{fn_ptr_stub_target, intern_owner_of};
    use majit_translate::pipeline::{
        LoweredSignature, SourceParamSlot, SymbolicTargetDecl, TyShape,
    };

    fn typeidcell_get_target(synthetic: bool, with_source: bool) -> SymbolicFnaddrTarget {
        let identity = GraphIdentity {
            synthetic: synthetic.then(|| "lltype::TypeIdCell::get".to_string()),
            owner_source_file: with_source.then(|| "pyre/pyre-object/src/lltype.rs".to_string()),
            owner_module_path: with_source
                .then(|| vec!["pyre_object".to_string(), "lltype".to_string()]),
            ..GraphIdentity::default()
        };
        SymbolicFnaddrTarget {
            path: "lltype::TypeIdCell::get".to_string(),
            abi: Some("w>w".to_string()),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: true,
                is_unsafe: false,
                inputs: vec![TyShape::Ref {
                    mutable: false,
                    sized: true,
                    pointee: Box::new(TyShape::Adt {
                        path: "pyre_object::lltype::TypeIdCell".to_string(),
                        args: Vec::new(),
                        unsized_pointee_field: false,
                    }),
                }],
                inputs_copy: Vec::new(),
                output: TyShape::Int {
                    signed: false,
                    bits: 32,
                    pointer_sized: false,
                },
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-object/src/lltype.rs".to_string()),
                owner_module_path: Some(vec!["pyre_object".to_string(), "lltype".to_string()]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_object::lltype::TypeIdCell::get".to_string()),
            identity,
            decl_by_path_fallback: true,
            ..Default::default()
        }
    }

    /// Copied FunDecl source identity must not name a reconstructed graph.
    /// `TypeIdCell::get` → `u32` with a synthetic identity is the pickle
    /// SIGSEGV (`memoryview.view == 0x2`).
    #[test]
    fn synthetic_typeidcell_get_is_path_synthetic_even_with_source() {
        let directory = std::env::temp_dir().join(format!(
            "fnaddr-synthetic-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&directory).unwrap();
        write_generated_fnaddr_adapters(
            directory.to_str().unwrap(),
            &[typeidcell_get_target(true, true)],
            &[],
        );
        let summary =
            std::fs::read_to_string(directory.join("generated_fnaddr_adapters.summary.txt"))
                .unwrap();
        assert!(
            summary.contains("lltype::TypeIdCell::get path synthetic"),
            "{summary}"
        );
        assert!(
            summary.contains("0 emitted, 1 skipped") && summary.contains("path=1"),
            "{summary}"
        );
        std::fs::remove_dir_all(&directory).unwrap();
    }

    fn record_arg_target() -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: "pyframe::FrameBox::new".to_string(),
            abi: Some("w>w".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            }),
            exception_transformed: true,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![TyShape::Adt {
                    path: "pyre_interpreter::pyframe::PyFrame".to_string(),
                    args: Vec::new(),
                    unsized_pointee_field: false,
                }],
                inputs_copy: Vec::new(),
                output: TyShape::Adt {
                    path: "pyre_interpreter::pyframe::FrameBox".to_string(),
                    args: Vec::new(),
                    unsized_pointee_field: false,
                },
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-interpreter/src/pyframe.rs".to_string()),
                owner_module_path: Some(vec![
                    "pyre_interpreter".to_string(),
                    "pyframe".to_string(),
                ]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_interpreter::pyframe::FrameBox::new".to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn arg_shape_summary_names_sub_reason() {
        let directory = std::env::temp_dir().join(format!(
            "fnaddr-arg-shape-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&directory).unwrap();
        write_generated_fnaddr_adapters(directory.to_str().unwrap(), &[record_arg_target()], &[]);
        let summary =
            std::fs::read_to_string(directory.join("generated_fnaddr_adapters.summary.txt"))
                .unwrap();
        assert!(
            summary.contains("pyframe::FrameBox::new arg-shape arg-record-drop"),
            "{summary}"
        );
        assert!(
            summary.contains("arg-shape=1") && summary.contains("arg-record-drop=1"),
            "{summary}"
        );
        std::fs::remove_dir_all(&directory).unwrap();
    }

    fn raw_ptr() -> TyShape {
        TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(TyShape::Adt {
                path: "pyre_object::pyobject::PyObject".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        }
    }

    fn slice_u8() -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Slice {
                elem: Box::new(TyShape::Int {
                    signed: false,
                    bits: 8,
                    pointer_sized: false,
                }),
            }),
        }
    }

    fn dyn_ref() -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Other),
        }
    }

    fn slice_return_target() -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: "pyre_object::bytesobject::bytes_like_data".to_string(),
            abi: Some("ww>w".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r', 'i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            }),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: true,
                inputs: vec![raw_ptr()],
                inputs_copy: Vec::new(),
                output: slice_u8(),
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-object/src/bytesobject.rs".to_string()),
                owner_module_path: Some(vec!["pyre_object".to_string(), "bytesobject".to_string()]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_object::bytesobject::bytes_like_data".to_string()),
            ..Default::default()
        }
    }

    fn emit_plan(
        target: &SymbolicFnaddrTarget,
        rust_path: &str,
        crate_head: &'static str,
        layouts: &[Arc<BhSizeSpec>],
    ) -> String {
        emit_adapter_source(target, rust_path, crate_head, layouts)
    }

    /// The adapter's own bracket sits under whatever the callee pins on its
    /// caller's bracket, so closing it would drop those slots as well.
    #[test]
    fn callee_leaving_roots_for_its_caller_gets_no_adapter_bracket() {
        let mut target = slice_return_target();
        let bracket = "let _roots = pyre_object::gc_roots::push_roots();";
        let src = emit_plan(&target, "super::bytes_like_data", "pyre_object", &[]);
        assert!(src.contains(bracket), "{src}");
        target.decl.as_mut().expect("decl").leaves_caller_roots = true;
        let src = emit_plan(&target, "super::bytes_like_data", "pyre_object", &[]);
        assert!(!src.contains(bracket), "{src}");
        assert!(src.contains("super::bytes_like_data("), "{src}");
    }

    #[test]
    fn cell_adapter_unpacks_handle_after_pin() {
        let pyerror = adt_ty("pyre_interpreter::error::PyError");
        let target = SymbolicFnaddrTarget {
            path: "error::PyError::get_w_value".to_string(),
            abi: Some("ww>w".to_string()),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: true,
                is_unsafe: false,
                inputs: vec![
                    TyShape::Ref {
                        mutable: true,
                        sized: true,
                        pointee: Box::new(pyerror),
                    },
                    raw_ptr(),
                ],
                inputs_copy: Vec::new(),
                output: raw_ptr(),
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-interpreter/src/error.rs".to_string()),
                owner_module_path: Some(vec!["pyre_interpreter".to_string(), "error".to_string()]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_interpreter::error::PyError::get_w_value".to_string()),
            cell_args: vec![true, false],
            ..Default::default()
        };
        let src = emit_plan(
            &target,
            "super::PyError::get_w_value",
            "pyre_interpreter",
            &[],
        );
        let pin = src.find("pin_roots(&[").expect(&src);
        let unpack = src.find("*(a0_cell as *const usize) as i64").expect(&src);
        let from_reg = src.find("JitWordArg::from_reg(a0)").expect(&src);
        let write_back = src
            .find("*(a0_cell as *mut usize) = crate::jit_word_adapter::JitWordHandle::handle_word(&__fnaddr_a0) as usize")
            .expect(&src);
        assert!(pin < unpack, "{src}");
        assert!(unpack < from_reg, "{src}");
        assert!(from_reg < write_back, "{src}");
        assert!(src.contains("&mut __fnaddr_a0"), "{src}");
        assert!(src.contains("try_gc_write_barrier(a0_cell"), "{src}");
    }

    /// `bytes_like_data` / `w_bytearray_data`: data pointer is the result
    /// word; length goes through `ll_slice_len_slot_store`.
    #[test]
    fn slice_out_adapter_stores_ret_len_slot() {
        let src = emit_plan(
            &slice_return_target(),
            "super::bytes_like_data",
            "pyre_object",
            &[],
        );
        assert!(
            src.contains("ll_slice_len_slot_store(a1 as usize, value.len())"),
            "{src}"
        );
        assert!(src.contains("value.as_ptr() as usize as i64"), "{src}");
        assert!(src.contains("a0: i64, a1: i64) -> i64"), "{src}");
    }

    fn str_ref() -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Str),
        }
    }

    fn wtf8_ref() -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Adt {
                path: "rustpython_wtf8::Wtf8".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        }
    }

    fn str_result_target(path: &str, output: TyShape) -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: path.to_string(),
            abi: Some("w>w".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            }),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![raw_ptr()],
                inputs_copy: Vec::new(),
                output,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-object/src/unicodeobject.rs".to_string()),
                owner_module_path: Some(vec![
                    "pyre_object".to_string(),
                    "unicodeobject".to_string(),
                ]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some(path.to_string()),
            ..Default::default()
        }
    }

    /// `&str` without `ret_len_slot` is one rstr `STR` word (`rstr.py mallocstr`).
    #[test]
    fn str_ref_result_emits_alloc_utf8_payload() {
        let src = emit_plan(
            &str_result_target("pyre_object::unicodeobject::text_w", str_ref()),
            "super::text_w",
            "pyre_object",
            &[],
        );
        assert!(
            src.contains("pyre_object::alloc_utf8_payload(value.as_bytes(), true) as usize as i64"),
            "{src}"
        );
        assert!(!src.contains("w_str_new"), "{src}");
    }

    /// `&Wtf8` without `ret_len_slot` is the same STR allocation.
    #[test]
    fn wtf8_ref_result_emits_alloc_utf8_payload() {
        let src = emit_plan(
            &str_result_target("pyre_object::unicodeobject::text_w_wtf8", wtf8_ref()),
            "super::text_w_wtf8",
            "pyre_object",
            &[],
        );
        assert!(
            src.contains("pyre_object::alloc_utf8_payload(value.as_bytes(), true) as usize as i64"),
            "{src}"
        );
        assert!(!src.contains("w_str_from_wtf8"), "{src}");
    }

    #[test]
    fn fat_dyn_out_adapter_stores_vtable_word() {
        let mut target = slice_return_target();
        if let Some(decl) = target.decl.as_mut() {
            decl.output = dyn_ref();
        }
        let src = emit_plan(&target, "super::w_dict_get_strategy", "pyre_object", &[]);
        assert!(
            src.contains("ll_dyn_meta_slot_store(a1 as usize, __words[1] as usize as i64)"),
            "{src}"
        );
        assert!(src.contains("transmute_copy(&value)"), "{src}");
        assert!(src.contains("__words[0] as usize as i64"), "{src}");
    }

    /// Reconstructed portal graph: empty overlay vs nonempty FunDecl.
    #[test]
    fn reconstructed_portal_is_arity_reconstructed() {
        let directory = std::env::temp_dir().join(format!(
            "fnaddr-arity-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&directory).unwrap();
        let target = SymbolicFnaddrTarget {
            path: "interp_generators::generatorentry_portal_portal".to_string(),
            abi: Some("www>w".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r', 'r', 'r'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(Vec::new()),
            }),
            exception_transformed: true,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![raw_ptr(), raw_ptr(), raw_ptr()],
                inputs_copy: Vec::new(),
                output: raw_ptr(),
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: None,
                owner_module_path: None,
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some(
                "pyre_interpreter::interp_generators::generatorentry_portal".to_string(),
            ),
            ..Default::default()
        };
        write_generated_fnaddr_adapters(directory.to_str().unwrap(), &[target], &[]);
        let summary =
            std::fs::read_to_string(directory.join("generated_fnaddr_adapters.summary.txt"))
                .unwrap();
        assert!(
            summary.contains("generatorentry_portal_portal arity reconstructed"),
            "{summary}"
        );
        assert!(
            summary.contains("0 emitted, 1 skipped") && summary.contains("arity=1"),
            "{summary}"
        );
        std::fs::remove_dir_all(&directory).unwrap();
    }

    fn usize_ty() -> TyShape {
        TyShape::Int {
            signed: false,
            bits: usize::BITS,
            pointer_sized: true,
        }
    }

    fn option_of(inner: TyShape) -> TyShape {
        TyShape::Adt {
            path: "core::option::Option".to_string(),
            args: vec![inner],
            unsized_pointee_field: false,
        }
    }

    fn option_usize_target() -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: "pyre_object::dictmultiobject::w_dict_next_slot".to_string(),
            abi: Some("ww>w".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r', 'i'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![
                    SourceParamSlot::Word { class: 'r' },
                    SourceParamSlot::Word { class: 'i' },
                ]),
            }),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: true,
                inputs: vec![raw_ptr(), usize_ty()],
                inputs_copy: Vec::new(),
                output: option_of(usize_ty()),
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-object/src/dictmultiobject.rs".to_string()),
                owner_module_path: Some(vec![
                    "pyre_object".to_string(),
                    "dictmultiobject".to_string(),
                ]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_object::dictmultiobject::w_dict_next_slot".to_string()),
            ..Default::default()
        }
    }

    /// Row of `<Owner>.<key>`, named as `bh_field_spec_from_parts` names it:
    /// a dotted key drops the owner from the printable name.
    fn field_spec(
        row: &str,
        offset: usize,
        size: usize,
        flag: ArrayFlag,
        signed: bool,
    ) -> BhFieldSpec {
        let (_, key) = row.split_once('.').expect("<Owner>.<key>");
        BhFieldSpec {
            index: 0,
            field_key: key.to_string(),
            declaring_struct_key: 0,
            name: if key.contains('.') { key } else { row }.to_string(),
            offset,
            field_size: size,
            field_type: match flag {
                ArrayFlag::Pointer => majit_ir::value::Type::Ref,
                ArrayFlag::Float => majit_ir::value::Type::Float,
                _ => majit_ir::value::Type::Int,
            },
            field_flag: flag,
            is_field_signed: signed,
            is_immutable: false,
            is_quasi_immutable: false,
            index_in_parent: 0,
            is_class_word: Some(false),
            load_is_acquire: false,
            store_is_release: false,
        }
    }

    fn size_spec(type_id: u64, size: usize, fields: Vec<BhFieldSpec>) -> Arc<BhSizeSpec> {
        Arc::new(BhSizeSpec {
            size,
            type_id,
            vtable: 0,
            owner: String::new(),
            is_gc_managed: true,
            headerless: false,
            is_immutable: false,
            all_fielddescrs: fields,
        })
    }

    fn option_usize_layouts() -> Vec<Arc<BhSizeSpec>> {
        vec![
            size_spec(
                0x2637df878177761f,
                8,
                vec![field_spec(
                    "option::Option<usize>.__discriminant",
                    0,
                    8,
                    ArrayFlag::Signed,
                    true,
                )],
            ),
            size_spec(
                0x8191b0930ece137d,
                16,
                vec![
                    field_spec(
                        "option::Option<usize>::Some.__discriminant",
                        0,
                        8,
                        ArrayFlag::Signed,
                        true,
                    ),
                    field_spec(
                        "option::Option<usize>::Some.__pos_0",
                        8,
                        8,
                        ArrayFlag::Unsigned,
                        false,
                    ),
                ],
            ),
        ]
    }

    #[test]
    fn rtyped_option_usize_needs_layout_rows() {
        let plan = plan_adapter(&option_usize_target()).expect("plan");
        assert!(attach_rtyped_layouts(&plan.result, &[]).is_err());
        let layouts = option_usize_layouts();
        assert!(attach_rtyped_layouts(&plan.result, &layouts).is_ok());
    }

    #[test]
    fn rtyped_option_usize_adapter_emits_alloc() {
        let layouts = option_usize_layouts();
        let src = emit_plan(
            &option_usize_target(),
            "super::w_dict_next_slot",
            "pyre_object",
            &layouts,
        );
        assert!(
            src.contains("pyre_object::rtyped_alloc(0x2637df878177761f)"),
            "{src}"
        );
        assert!(
            src.contains("pyre_object::rtyped_alloc(0x8191b0930ece137d)"),
            "{src}"
        );
        assert!(src.contains("match value { None =>"), "{src}");
        assert!(src.contains("Some(value) =>"), "{src}");
        assert!(
            src.contains("as *mut isize).write_unaligned(0 as isize)"),
            "{src}"
        );
        assert!(
            src.contains("as *mut isize).write_unaligned(1 as isize)"),
            "{src}"
        );
        assert!(
            src.contains("rtyped_store_bits(__obj as *mut u8, core::mem::size_of::<isize>(),"),
            "{src}"
        );
        assert!(!src.contains("*mut i64"), "{src}");
        assert!(!src.contains("memcpy"), "{src}");
        assert!(
            !src.contains("rtyped_store_bits(__obj as *mut u8, 8,"),
            "{src}"
        );
    }

    fn option_usize_arg_target() -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: "pyre_object::rordereddict::RDict::setitem_lookup_done".to_string(),
            abi: Some("w>v".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r'],
                result: 'v',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            }),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![option_of(usize_ty())],
                inputs_copy: Vec::new(),
                output: TyShape::Unit,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-object/src/rordereddict.rs".to_string()),
                owner_module_path: Some(vec![
                    "pyre_object".to_string(),
                    "rordereddict".to_string(),
                ]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_object::rordereddict::RDict::setitem_lookup_done".to_string()),
            ..Default::default()
        }
    }

    fn compare_op_arg_target() -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: "pyre_interpreter::objspace::descroperation::compare".to_string(),
            abi: Some("www>w".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r', 'r', 'i'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(vec![
                    SourceParamSlot::Word { class: 'r' },
                    SourceParamSlot::Word { class: 'r' },
                    SourceParamSlot::Word { class: 'i' },
                ]),
            }),
            exception_transformed: true,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![
                    raw_ptr(),
                    raw_ptr(),
                    adt_ty("pyre_interpreter::objspace::descroperation::CompareOp"),
                ],
                inputs_copy: vec![true, true, true],
                output: TyShape::Adt {
                    path: "core::result::Result".to_string(),
                    args: vec![raw_ptr(), adt_ty("pyre_interpreter::error::PyError")],
                    unsized_pointee_field: false,
                },
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some(
                    "pyre/pyre-interpreter/src/objspace/descroperation.rs".to_string(),
                ),
                owner_module_path: Some(vec![
                    "pyre_interpreter".to_string(),
                    "objspace".to_string(),
                    "descroperation".to_string(),
                ]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_interpreter::objspace::descroperation::compare".to_string()),
            ..Default::default()
        }
    }

    fn object_key_arg_target() -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: "pyre_object::rordereddict::RDict::insert_with_hash".to_string(),
            abi: Some("w>w".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            }),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![adt_ty("pyre_object::dictmultiobject::ObjectKey")],
                inputs_copy: vec![true],
                output: option_of(raw_ptr()),
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-object/src/rordereddict.rs".to_string()),
                owner_module_path: Some(vec![
                    "pyre_object".to_string(),
                    "rordereddict".to_string(),
                ]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_object::rordereddict::RDict::insert_with_hash".to_string()),
            ..Default::default()
        }
    }

    fn object_key_layouts() -> Vec<Arc<BhSizeSpec>> {
        vec![size_spec(
            0x1111111111111111,
            8,
            vec![field_spec(
                "dictmultiobject::ObjectKey.__pos_0",
                0,
                8,
                ArrayFlag::Pointer,
                false,
            )],
        )]
    }

    #[test]
    fn rtyped_option_usize_arg_reads_discriminant() {
        let layouts = option_usize_layouts();
        let plan = plan_adapter(&option_usize_arg_target()).expect("plan");
        assert_eq!(attach_rtyped_arg_layouts(&plan.args, &[]).is_err(), true);
        assert_eq!(attach_rtyped_arg_layouts(&plan.args, &layouts), Ok(()));
        let src = emit_plan(
            &option_usize_arg_target(),
            "super::take_option",
            "pyre_object",
            &layouts,
        );
        assert!(src.contains("if __disc == 0 { None }"), "{src}");
        assert!(src.contains("Some("), "{src}");
        assert!(src.contains("rtyped_rebuild_copy::<usize>"), "{src}");
        assert!(src.contains("rtyped_load_bits"), "{src}");
        assert!(
            src.contains("fn __sz<T>(_: *const T) -> usize { core::mem::size_of::<T>() }"),
            "{src}"
        );
        assert!(src.contains("__sz(__p)"), "{src}");
        assert!(!src.contains("size_of_val(&*__p)"), "{src}");
        assert!(
            src.contains("as *const isize).read_unaligned() as i64"),
            "{src}"
        );
        assert!(
            src.contains("rtyped_load_bits(__shell, core::mem::size_of::<isize>(),"),
            "{src}"
        );
        assert!(!src.contains("*const i64"), "{src}");
        assert!(!src.contains("JitWordArg::from_reg(a0)"), "{src}");
        assert!(!src.contains("*mut _"), "{src}");
    }

    #[test]
    fn option_raw_ptr_arg_is_gcref_from_reg() {
        let target = SymbolicFnaddrTarget {
            path: "pyre_object::rordereddict::RDict::take_ptr".to_string(),
            abi: Some("w>v".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r'],
                result: 'v',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            }),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![option_of(raw_ptr())],
                inputs_copy: vec![true],
                output: TyShape::Unit,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-object/src/rordereddict.rs".to_string()),
                owner_module_path: Some(vec![
                    "pyre_object".to_string(),
                    "rordereddict".to_string(),
                ]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_object::rordereddict::RDict::take_ptr".to_string()),
            ..Default::default()
        };
        let plan = plan_adapter(&target).expect("plan");
        match &plan.args[0].conversion {
            ArgConversion::GcRef { rooted: true } => {}
            other => panic!("{other:?}"),
        }
        assert_eq!(attach_rtyped_arg_layouts(&plan.args, &[]), Ok(()));
        let src = emit_plan(&target, "super::take_ptr", "pyre_object", &[]);
        assert!(src.contains("JitWordArg::from_reg(a0)"), "{src}");
        assert!(!src.contains("rtyped_rebuild_copy"), "{src}");
        assert!(!src.contains("*mut _"), "{src}");
    }

    #[test]
    fn enum_from_int_arg_emits_helper() {
        let src = emit_plan(
            &compare_op_arg_target(),
            "super::compare",
            "pyre_interpreter",
            &[],
        );
        assert!(
            src.contains("pyre_object::rtyped_enum_from_int(a2)"),
            "{src}"
        );
        assert!(src.contains("a0: i64, a1: i64, a2: i64) -> i64"), "{src}");
    }

    #[test]
    fn rtyped_record_arg_loads_named_fields() {
        let layouts = object_key_layouts();
        let plan = plan_adapter(&object_key_arg_target()).expect("plan");
        assert_eq!(attach_rtyped_arg_layouts(&plan.args, &layouts), Ok(()));
        let src = emit_plan(
            &object_key_arg_target(),
            "super::insert_key",
            "pyre_object",
            &layouts,
        );
        assert!(
            src.contains("rtyped_rebuild::<crate::dictmultiobject::ObjectKey>"),
            "{src}"
        );
        assert!(src.contains("rtyped_load_bits"), "{src}");
        assert!(src.contains("core::ptr::addr_of_mut!((*__p).0)"), "{src}");
        assert!(
            src.contains("fn __sz<T>(_: *const T) -> usize { core::mem::size_of::<T>() }"),
            "{src}"
        );
        assert!(src.contains("__sz(core::ptr::addr_of!((*__p).0))"), "{src}");
        assert!(!src.contains("size_of_val(&(*__p)"), "{src}");
        assert!(
            !src.contains("as *const dictmultiobject::ObjectKey"),
            "{src}"
        );
    }

    fn noncopy_arg_target(path: &str, ty: TyShape, class: char) -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: path.to_string(),
            abi: Some("w>w".to_string()),
            lowered: Some(LoweredSignature {
                args: vec![class],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class }]),
            }),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![ty],
                inputs_copy: Vec::new(),
                output: TyShape::Int {
                    signed: true,
                    bits: 64,
                    pointer_sized: false,
                },
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-interpreter/src/baseobjspace.rs".to_string()),
                owner_module_path: Some(vec![
                    "pyre_interpreter".to_string(),
                    "baseobjspace".to_string(),
                ]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some(format!("pyre_interpreter::{path}")),
            ..Default::default()
        }
    }

    /// A copy that takes the parent pointer calls the original with the
    /// address of the field.
    #[test]
    fn adapter_of_an_interior_copy_adds_the_field_offset() {
        let mut target = noncopy_arg_target(
            "baseobjspace::wait__p0_fi_1_lock_Lock",
            TyShape::Ref {
                mutable: false,
                sized: true,
                pointee: Box::new(adt_ty("majit_rlib::rthread::ThreadLock")),
            },
            'r',
        );
        let original = emit_adapter_source(&target, "super::wait", "pyre_interpreter", &[]);
        assert!(!original.contains("let a0 = a0 +"), "{original}");
        target.interior_args = vec![(0, 2)];
        let copy = emit_adapter_source(&target, "super::wait", "pyre_interpreter", &[]);
        let add = copy
            .find("let a0 = a0 + 2 * core::mem::size_of::<usize>() as i64;")
            .expect("offset");
        let call = copy.find("super::wait(").expect("call");
        assert!(add < call, "{copy}");
        // The parent is the root: the address is made from the reloaded word.
        let reload = copy
            .find("let a0 = pyre_object::gc_roots::shadow_stack_get(base)")
            .expect("reload");
        assert!(copy.find("pin_roots(&[").expect("pin") < reload, "{copy}");
        assert!(reload < add, "{copy}");
    }

    #[test]
    fn noncopy_arg_summary_is_by_value() {
        for (dir_tag, path, ty, kind, needle) in [
            (
                "fnaddr-noncopy-enum",
                "baseobjspace::map_set_update_error",
                "pyre_object::setobject::SetUpdateError",
                'i',
                "map_set_update_error arg-shape arg-enum-by-value",
            ),
            (
                "fnaddr-noncopy-record",
                "builtins::_retry_to_w_long",
                "majit_rlib::rbigint::NumberStringParser",
                'r',
                "_retry_to_w_long arg-shape arg-record-by-value",
            ),
        ] {
            let directory = std::env::temp_dir().join(format!(
                "{dir_tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir(&directory).unwrap();
            write_generated_fnaddr_adapters(
                directory.to_str().unwrap(),
                &[noncopy_arg_target(path, adt_ty(ty), kind)],
                &[],
            );
            let summary =
                std::fs::read_to_string(directory.join("generated_fnaddr_adapters.summary.txt"))
                    .unwrap();
            assert!(summary.contains(needle), "{dir_tag}: {summary}");
            std::fs::remove_dir_all(&directory).unwrap();
        }
    }

    #[test]
    fn option_raw_ptr_to_unnamed_pointee_arg_is_skipped() {
        let directory = std::env::temp_dir().join(format!(
            "fnaddr-unspellable-ptr-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&directory).unwrap();
        let pointee = TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(TyShape::Other),
        };
        write_generated_fnaddr_adapters(
            directory.to_str().unwrap(),
            &[noncopy_arg_target(
                "baseobjspace::unspellable_ptr_arg",
                option_of(pointee),
                'r',
            )],
            &[],
        );
        let summary =
            std::fs::read_to_string(directory.join("generated_fnaddr_adapters.summary.txt"))
                .unwrap();
        assert!(
            summary.contains("unspellable_ptr_arg arg-shape arg-enum-by-value"),
            "{summary}"
        );
        std::fs::remove_dir_all(&directory).unwrap();
    }

    fn adt_ty(path: &str) -> TyShape {
        TyShape::Adt {
            path: path.to_string(),
            args: Vec::new(),
            unsized_pointee_field: false,
        }
    }

    fn record_target(path: &str, output: TyShape) -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: path.to_string(),
            abi: Some(">w".to_string()),
            lowered: Some(LoweredSignature {
                args: Vec::new(),
                result: 'r',
                exception_transformed: false,
                source_params: Some(Vec::new()),
            }),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: Vec::new(),
                inputs_copy: Vec::new(),
                output,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-interpreter/src/call.rs".to_string()),
                owner_module_path: Some(vec!["pyre_interpreter".to_string(), "call".to_string()]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some(path.to_string()),
            ..Default::default()
        }
    }

    fn field_spec_declaring(
        name: &str,
        offset: usize,
        size: usize,
        flag: ArrayFlag,
        signed: bool,
        declaring: u64,
    ) -> BhFieldSpec {
        let mut field = field_spec(name, offset, size, flag, signed);
        field.declaring_struct_key = declaring;
        field
    }

    fn plain_record_layouts() -> Vec<Arc<BhSizeSpec>> {
        vec![size_spec(
            0x8c0978305b7e0d76,
            24,
            vec![
                field_spec("call::PlainRecord.home", 0, 8, ArrayFlag::Pointer, false),
                field_spec(
                    "call::PlainRecord.prev_root",
                    8,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                ),
                field_spec(
                    "call::PlainRecord.saved_depth",
                    16,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                ),
            ],
        )]
    }

    #[test]
    fn rtyped_plain_record_adapter_emits_named_stores() {
        let target = record_target(
            "pyre_interpreter::call::plain_record",
            adt_ty("pyre_interpreter::call::PlainRecord"),
        );
        let plan = plan_adapter(&target).expect("plan");
        assert!(attach_rtyped_layouts(&plan.result, &[]).is_err());
        let layouts = plain_record_layouts();
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(&target, "super::plain_record", "pyre_interpreter", &layouts);
        assert!(
            src.contains("pyre_object::rtyped_alloc(0x8c0978305b7e0d76)"),
            "{src}"
        );
        assert!(src.contains("core::mem::ManuallyDrop::new(value)"), "{src}");
        assert!(src.contains("value.home"), "{src}");
        assert!(src.contains("value.prev_root"), "{src}");
        assert!(src.contains("value.saved_depth"), "{src}");
        assert!(src.contains("rtyped_store_bits"), "{src}");
        assert!(
            src.contains("core::ptr::addr_of!(value.prev_root)"),
            "{src}"
        );
        assert!(src.contains("try_gc_write_barrier"), "{src}");
        assert!(!src.contains("memcpy"), "{src}");
    }

    #[test]
    fn rtyped_record_gcref_field_uses_write_barrier() {
        let layouts = plain_record_layouts();
        let src = emit_plan(
            &record_target(
                "pyre_interpreter::call::plain_record",
                adt_ty("pyre_interpreter::call::PlainRecord"),
            ),
            "super::plain_record",
            "pyre_interpreter",
            &layouts,
        );
        assert!(src.contains("core::ptr::addr_of!(value.home)"), "{src}");
        assert!(src.contains("rtyped_store_bits"), "{src}");
        assert!(src.contains("try_gc_write_barrier"), "{src}");
        assert!(
            !src.contains("value.home as pyre_object::PyObjectRef"),
            "{src}"
        );
    }

    fn two_ptr_tuple_ty() -> TyShape {
        TyShape::Tuple {
            elems: vec![raw_ptr(), raw_ptr()],
        }
    }

    fn two_ptr_tuple_layouts() -> Vec<Arc<BhSizeSpec>> {
        vec![size_spec(
            0xa23fd72d642ba8e1,
            16,
            vec![
                field_spec(
                    "Tuple<*mut PyObject,*mut PyObject>.__pos_0",
                    0,
                    8,
                    ArrayFlag::Pointer,
                    false,
                ),
                field_spec(
                    "Tuple<*mut PyObject,*mut PyObject>.__pos_1",
                    8,
                    8,
                    ArrayFlag::Pointer,
                    false,
                ),
            ],
        )]
    }

    #[test]
    fn rtyped_tuple_adapter_stores_decl_order_offsets() {
        let target = record_target(
            "pyre_interpreter::baseobjspace::filter_owner_fields",
            two_ptr_tuple_ty(),
        );
        let layouts = two_ptr_tuple_layouts();
        let plan = plan_adapter(&target).expect("plan");
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(
            &target,
            "super::filter_owner_fields",
            "pyre_interpreter",
            &layouts,
        );
        assert!(src.contains("rtyped_alloc(0xa23fd72d642ba8e1)"), "{src}");
        let pin = src.find("pin_roots(&[").expect(&src);
        let alloc = src.find("rtyped_alloc(0xa23fd72d642ba8e1)").expect(&src);
        assert!(pin < alloc, "{src}");
        assert!(src.contains("shadow_stack_get(__live)"), "{src}");
        assert!(
            src.contains("let __sz0 = core::mem::size_of::<usize>();"),
            "{src}"
        );
        assert!(src.contains("let __off0 = 0usize;"), "{src}");
        assert!(src.contains("let __off1 = {"), "{src}");
        assert!(src.contains("(__o + __al - 1) & !(__al - 1)"), "{src}");
        assert!(src.contains("rtyped_store_bits"), "{src}");
        assert!(
            !src.contains("addr_of!(value.0) as usize - core::ptr::addr_of!(value)"),
            "{src}"
        );
        assert!(!src.contains("let (e0, e1) = value"), "{src}");
        assert!(
            !src.contains(".add(8).cast::<pyre_object::PyObjectRef>()"),
            "{src}"
        );
    }

    fn usize_ptr_ptr_tuple_ty() -> TyShape {
        TyShape::Tuple {
            elems: vec![
                TyShape::Int {
                    signed: false,
                    bits: 64,
                    pointer_sized: true,
                },
                raw_ptr(),
                raw_ptr(),
            ],
        }
    }

    #[test]
    fn rtyped_tuple_usize_then_ptrs_uses_decl_order_offsets() {
        let target = record_target(
            "pyre_object::dictmultiobject::w_dict_next_item",
            usize_ptr_ptr_tuple_ty(),
        );
        let layouts = vec![size_spec(
            0x1ac40b6548fd3530,
            24,
            vec![
                field_spec(
                    "Tuple<usize,*mut PyObject,*mut PyObject>.__pos_0",
                    0,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                ),
                field_spec(
                    "Tuple<usize,*mut PyObject,*mut PyObject>.__pos_1",
                    8,
                    8,
                    ArrayFlag::Pointer,
                    false,
                ),
                field_spec(
                    "Tuple<usize,*mut PyObject,*mut PyObject>.__pos_2",
                    16,
                    8,
                    ArrayFlag::Pointer,
                    false,
                ),
            ],
        )];
        let plan = plan_adapter(&target).expect("plan");
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(&target, "super::w_dict_next_item", "pyre_object", &layouts);
        assert!(
            src.contains("let __sz0 = core::mem::size_of::<usize>();"),
            "{src}"
        );
        assert!(src.contains("let __off0 = 0usize;"), "{src}");
        assert!(src.contains("let __off1 = {"), "{src}");
        assert!(src.contains("let __off2 = {"), "{src}");
        assert!(src.contains("(__o + __al - 1) & !(__al - 1)"), "{src}");
        assert!(
            !src.contains("addr_of!(value.0) as usize - core::ptr::addr_of!(value)"),
            "{src}"
        );
        assert!(!src.contains("as *mut u64"), "{src}");
        assert!(!src.contains(".add(16)"), "{src}");
    }

    fn wtf8buf_ty() -> TyShape {
        adt_ty("rustpython_wtf8::Wtf8Buf")
    }

    fn two_wtf8buf_tuple_ty() -> TyShape {
        TyShape::Tuple {
            elems: vec![wtf8buf_ty(), wtf8buf_ty()],
        }
    }

    fn two_wtf8buf_tuple_layouts() -> Vec<Arc<BhSizeSpec>> {
        vec![size_spec(
            0x1111222233334444,
            16,
            vec![
                field_spec(
                    "Tuple<Wtf8Buf,Wtf8Buf>.__pos_0",
                    0,
                    8,
                    ArrayFlag::Pointer,
                    false,
                ),
                field_spec(
                    "Tuple<Wtf8Buf,Wtf8Buf>.__pos_1",
                    8,
                    8,
                    ArrayFlag::Pointer,
                    false,
                ),
            ],
        )]
    }

    #[test]
    fn rtyped_tuple_converted_elems_store_each_before_next_conversion() {
        let target = record_target(
            "pyre_interpreter::baseobjspace::two_strings",
            two_wtf8buf_tuple_ty(),
        );
        let layouts = two_wtf8buf_tuple_layouts();
        let plan = plan_adapter(&target).expect("plan");
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(&target, "super::two_strings", "pyre_interpreter", &layouts);
        let first_conv = src.find("let value = value.0;").expect(&src);
        let first_store = src[first_conv..].find("try_gc_write_barrier").expect(&src) + first_conv;
        let second_conv = src.find("let value = value.1;").expect(&src);
        assert!(first_store < second_conv, "{src}");
        assert!(src.contains("pin_roots(&["), "{src}");
        assert!(src.contains("shadow_stack_get(__pin)"), "{src}");
        assert!(src.contains("alloc_utf8_payload"), "{src}");
        assert!(src.contains("let __off0 = 0usize;"), "{src}");
        assert!(
            src.contains("rtyped_store_bits(__obj as *mut u8, __off0,"),
            "{src}"
        );
        assert!(
            src.contains("rtyped_store_bits(__obj as *mut u8, __off1,"),
            "{src}"
        );
        assert!(!src.contains("let __pack"), "{src}");
        assert!(
            !src.contains("addr_of!(__pack.0) as usize - core::ptr::addr_of!(__pack)"),
            "{src}"
        );
        let after_first = &src[first_conv..];
        assert!(
            after_first.matches("shadow_stack_get(__pin)").count() >= 2,
            "{src}"
        );
    }

    #[test]
    fn rtyped_tuple_arity_one_converted_uses_decl_order_offset() {
        let target = record_target(
            "pyre_interpreter::baseobjspace::one_string",
            TyShape::Tuple {
                elems: vec![wtf8buf_ty()],
            },
        );
        let layouts = vec![size_spec(
            0x5555666677778888,
            8,
            vec![field_spec(
                "Tuple<Wtf8Buf>.__pos_0",
                0,
                8,
                ArrayFlag::Pointer,
                false,
            )],
        )];
        let plan = plan_adapter(&target).expect("plan");
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(&target, "super::one_string", "pyre_interpreter", &layouts);
        assert!(!src.contains("let __pack"), "{src}");
        assert!(src.contains("let value = value.0;"), "{src}");
        assert!(src.contains("alloc_utf8_payload"), "{src}");
        assert!(src.contains("let __off0 = 0usize;"), "{src}");
        assert!(
            src.contains("rtyped_store_bits(__obj as *mut u8, __off0,"),
            "{src}"
        );
        assert!(
            !src.contains("addr_of!(__pack.0) as usize - core::ptr::addr_of!(__pack)"),
            "{src}"
        );
    }

    #[test]
    fn rtyped_tuple_mixed_width_uses_decl_order_not_addr_of() {
        let target = record_target(
            "pyre_interpreter::baseobjspace::mixed_width_tuple",
            TyShape::Tuple {
                elems: vec![
                    TyShape::Int {
                        signed: false,
                        bits: 64,
                        pointer_sized: true,
                    },
                    TyShape::Int {
                        signed: true,
                        bits: 64,
                        pointer_sized: false,
                    },
                ],
            },
        );
        let layouts = vec![size_spec(
            0x2222333344445555,
            16,
            vec![
                field_spec("Tuple<usize,i64>.__pos_0", 0, 8, ArrayFlag::Unsigned, false),
                field_spec("Tuple<usize,i64>.__pos_1", 8, 8, ArrayFlag::Signed, true),
            ],
        )];
        let plan = plan_adapter(&target).expect("plan");
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(
            &target,
            "super::mixed_width_tuple",
            "pyre_interpreter",
            &layouts,
        );
        assert!(
            intern_owner_of(&target.decl.as_ref().unwrap().output).as_deref()
                == Some("Tuple<usize,i64>"),
            "{:?}",
            intern_owner_of(&target.decl.as_ref().unwrap().output)
        );
        assert!(
            src.contains("let __sz0 = core::mem::size_of::<usize>();"),
            "{src}"
        );
        assert!(
            src.contains("let __sz1 = core::mem::size_of::<i64>();"),
            "{src}"
        );
        assert!(src.contains("let __off0 = 0usize;"), "{src}");
        assert!(
            src.contains("let __word = core::mem::size_of::<usize>();"),
            "{src}"
        );
        assert!(
            src.contains("let __al = if __sz1 < __word { __sz1 } else { __word };"),
            "{src}"
        );
        assert!(src.contains("let __o = __off0 + __sz0;"), "{src}");
        assert!(src.contains("(__o + __al - 1) & !(__al - 1)"), "{src}");
        assert!(
            src.contains("rtyped_store_bits(__obj as *mut u8, __off0,"),
            "{src}"
        );
        assert!(
            src.contains("rtyped_store_bits(__obj as *mut u8, __off1,"),
            "{src}"
        );
        assert!(
            !src.contains("addr_of!(value.0) as usize - core::ptr::addr_of!(value)"),
            "{src}"
        );
        assert!(
            !src.contains("addr_of!(value.1) as usize - core::ptr::addr_of!(value)"),
            "{src}"
        );
        assert!(!src.contains("addr_of!(value.N)"), "{src}");
    }

    fn tuple_of(elems: Vec<TyShape>) -> TyShape {
        TyShape::Tuple { elems }
    }

    fn u8_ty() -> TyShape {
        TyShape::Int {
            signed: false,
            bits: 8,
            pointer_sized: false,
        }
    }

    /// One Copy argument, no result.
    fn copy_arg_target(input: TyShape) -> SymbolicFnaddrTarget {
        let mut target = option_usize_arg_target();
        let decl = target.decl.as_mut().unwrap();
        decl.inputs = vec![input];
        decl.inputs_copy = vec![true];
        target
    }

    fn void_then_usize_layouts() -> Vec<Arc<BhSizeSpec>> {
        vec![size_spec(
            0x7001,
            8,
            vec![field_spec(
                "Tuple<(),usize>.__pos_1",
                0,
                8,
                ArrayFlag::Unsigned,
                false,
            )],
        )]
    }

    fn usize_void_u8_layouts() -> Vec<Arc<BhSizeSpec>> {
        vec![size_spec(
            0x7002,
            16,
            vec![
                field_spec(
                    "Tuple<usize,(),u8>.__pos_0",
                    0,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                ),
                field_spec(
                    "Tuple<usize,(),u8>.__pos_2",
                    8,
                    1,
                    ArrayFlag::Unsigned,
                    false,
                ),
            ],
        )]
    }

    const VOID_THEN_USIZE_LETS: &str = "            let __word = core::mem::size_of::<usize>();
            let __sz0 = 0usize;
            let __off0 = 0usize;
            let __sz1 = core::mem::size_of::<usize>();
            let __off1 = {
                let __al = if __sz1 < __word { __sz1 } else { __word };
                let __o = __off0 + __sz0;
                (__o + __al - 1) & !(__al - 1)
            };
";

    const USIZE_VOID_U8_LETS: &str = "            let __word = core::mem::size_of::<usize>();
            let __sz0 = core::mem::size_of::<usize>();
            let __off0 = 0usize;
            let __sz1 = 0usize;
            let __off1 = __off0 + __sz0;
            let __sz2 = core::mem::size_of::<u8>();
            let __off2 = {
                let __al = if __sz2 < __word { __sz2 } else { __word };
                let __o = __off1 + __sz1;
                (__o + __al - 1) & !(__al - 1)
            };
";

    #[test]
    fn rtyped_tuple_void_element_result_has_no_bytes_and_no_store() {
        for (ty, layouts, lets, stores) in [
            (
                tuple_of(vec![TyShape::Unit, usize_ty()]),
                void_then_usize_layouts(),
                VOID_THEN_USIZE_LETS,
                "            unsafe { pyre_object::rtyped_store_bits(__obj as *mut u8, __off1, core::ptr::addr_of!(value.1) as *const u8, __sz1, __sz1); }
",
            ),
            (
                tuple_of(vec![usize_ty(), TyShape::Unit, u8_ty()]),
                usize_void_u8_layouts(),
                USIZE_VOID_U8_LETS,
                "            unsafe { pyre_object::rtyped_store_bits(__obj as *mut u8, __off0, core::ptr::addr_of!(value.0) as *const u8, __sz0, __sz0); }
            unsafe { pyre_object::rtyped_store_bits(__obj as *mut u8, __off2, core::ptr::addr_of!(value.2) as *const u8, __sz2, __sz2); }
",
            ),
        ] {
            let target = record_target("pyre_interpreter::call::void_tuple", ty);
            let plan = plan_adapter(&target).expect("plan");
            assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
            let src = emit_plan(&target, "super::void_tuple", "pyre_interpreter", &layouts);
            let body = format!("{lets}{stores}            __obj as usize as i64\n");
            assert!(src.contains(&body), "{src}");
        }
    }

    #[test]
    fn rtyped_tuple_void_element_arg_has_no_bytes_and_no_load() {
        for (ty, layouts, lets, loads) in [
            (
                tuple_of(vec![TyShape::Unit, usize_ty()]),
                void_then_usize_layouts(),
                VOID_THEN_USIZE_LETS,
                "            unsafe { pyre_object::rtyped_load_bits(__shell, __off1, core::ptr::addr_of_mut!((*__p).1) as *mut u8, __sz1, __sz1); }
",
            ),
            (
                tuple_of(vec![usize_ty(), TyShape::Unit, u8_ty()]),
                usize_void_u8_layouts(),
                USIZE_VOID_U8_LETS,
                "            unsafe { pyre_object::rtyped_load_bits(__shell, __off0, core::ptr::addr_of_mut!((*__p).0) as *mut u8, __sz0, __sz0); }
            unsafe { pyre_object::rtyped_load_bits(__shell, __off2, core::ptr::addr_of_mut!((*__p).2) as *mut u8, __sz2, __sz2); }
",
            ),
        ] {
            let target = copy_arg_target(ty);
            let plan = plan_adapter(&target).expect("plan");
            assert_eq!(attach_rtyped_arg_layouts(&plan.args, &layouts), Ok(()));
            assert_eq!(spell_rtyped_arg_paths(&plan.args, "pyre_object"), Ok(()));
            let src = emit_plan(&target, "super::void_tuple_arg", "pyre_object", &layouts);
            let body = format!("{lets}{loads}        }}) }}");
            assert!(src.contains(&body), "{src}");
        }
    }

    fn skip_summary(target: SymbolicFnaddrTarget, layouts: &[Arc<BhSizeSpec>]) -> String {
        static SEQUENCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "fnaddr-tuple-width-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&directory).unwrap();
        write_generated_fnaddr_adapters(directory.to_str().unwrap(), &[target], layouts);
        let summary =
            std::fs::read_to_string(directory.join("generated_fnaddr_adapters.summary.txt"))
                .unwrap();
        std::fs::remove_dir_all(&directory).unwrap();
        summary
    }

    /// `(elem, usize)` whose first field is a one-word pointer row.
    fn ptr_row_then_usize_layouts(elem: &str) -> Vec<Arc<BhSizeSpec>> {
        vec![size_spec(
            0x7003,
            16,
            vec![
                field_spec(
                    &format!("Tuple<{elem},usize>.__pos_0"),
                    0,
                    8,
                    ArrayFlag::Pointer,
                    false,
                ),
                field_spec(
                    &format!("Tuple<{elem},usize>.__pos_1"),
                    8,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                ),
            ],
        )]
    }

    #[test]
    fn rtyped_tuple_unknown_width_element_is_skipped() {
        // An argument-less ADT converts as Void but is not `()`;
        // `Option<*mut T>` is tagged.
        for (elem, spelling) in [
            (adt_ty("pyre_interpreter::call::Mode"), "Mode"),
            (option_of(raw_ptr()), "Option<*mut PyObject>"),
        ] {
            let layouts = ptr_row_then_usize_layouts(spelling);
            let ty = tuple_of(vec![elem, usize_ty()]);
            let result = record_target("pyre_interpreter::call::unknown_width", ty.clone());
            let summary = skip_summary(result, &layouts);
            assert!(
                summary
                    .contains("pyre_interpreter::call::unknown_width ret-shape rtyped-tuple-width"),
                "{spelling}: {summary}"
            );
        }
        let layouts = ptr_row_then_usize_layouts("Mode");
        let ty = tuple_of(vec![adt_ty("pyre_interpreter::call::Mode"), usize_ty()]);
        let summary = skip_summary(copy_arg_target(ty), &layouts);
        assert!(
            summary.contains("setitem_lookup_done arg-shape arg-rtyped-tuple-width"),
            "{summary}"
        );
    }

    #[test]
    fn rtyped_tuple_converted_element_arg_is_skipped() {
        // The field is a GCREF to an Option shell; the native element is an
        // inline `Option<bool>`.
        let mut layouts = ptr_row_then_usize_layouts("Option<bool>");
        layouts.push(size_spec(
            0x7004,
            8,
            vec![field_spec(
                "option::Option<bool>.__discriminant",
                0,
                8,
                ArrayFlag::Signed,
                true,
            )],
        ));
        layouts.push(size_spec(
            0x7005,
            16,
            vec![
                field_spec(
                    "option::Option<bool>::Some.__discriminant",
                    0,
                    8,
                    ArrayFlag::Signed,
                    true,
                ),
                field_spec(
                    "option::Option<bool>::Some.__pos_0",
                    8,
                    1,
                    ArrayFlag::Unsigned,
                    false,
                ),
            ],
        ));
        let ty = tuple_of(vec![option_of(TyShape::Bool), usize_ty()]);
        let result = record_target("pyre_interpreter::call::option_pair", ty.clone());
        let plan = plan_adapter(&result).expect("plan");
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let summary = skip_summary(copy_arg_target(ty), &layouts);
        assert!(
            summary.contains("setitem_lookup_done arg-shape arg-rtyped-tuple-width"),
            "{summary}"
        );
    }

    #[test]
    fn shell_field_width_is_closed() {
        let word = Some(SHELL_WORD);
        let shell = |shape| ResultConversion::RtypedInstance {
            intern_owner: String::new(),
            shape,
        };
        let option = || {
            shell(RtypedShape::Option {
                some: Box::new(ResultConversion::Word),
            })
        };
        let str_conv = || ResultConversion::StringToStr {
            wtf8: true,
            owned: true,
        };
        for (spelling, conv, expected) in [
            ("()", ResultConversion::Void, Some(ShellFieldWidth::Zero)),
            ("Mode", ResultConversion::Void, None),
            (
                "bool",
                ResultConversion::Word,
                Some(ShellFieldWidth::SizeOf("u8")),
            ),
            (
                "i64",
                ResultConversion::Word,
                Some(ShellFieldWidth::SizeOf("i64")),
            ),
            ("usize", ResultConversion::Word, word),
            ("Mode", ResultConversion::Word, None),
            ("*mut PyObject", ResultConversion::GcRef, word),
            ("*const PyObject", ResultConversion::GcRef, word),
            ("&AbstractAttribute", ResultConversion::GcRef, word),
            ("&mut AbstractAttribute", ResultConversion::GcRef, word),
            ("&[u8]", ResultConversion::GcRef, None),
            ("&mut [u8]", ResultConversion::GcRef, None),
            ("&str", ResultConversion::GcRef, None),
            (
                "Option<NonNull<PyObject>>",
                ResultConversion::OptionNiche,
                word,
            ),
            ("Option<*mut PyObject>", ResultConversion::OptionNiche, None),
            ("Wtf8Buf", str_conv(), word),
            (
                "Option<Wtf8Buf>",
                ResultConversion::OptionScalar {
                    none_word: 0,
                    some: Box::new(str_conv()),
                },
                word,
            ),
            ("Option<bool>", option(), word),
            ("Option<usize>", option(), None),
            ("Option<i64>", option(), None),
            // Two words on wasm32, one GCREF on a 64-bit host.
            ("Option<u32>", option(), None),
            ("PlainRecord", shell(RtypedShape::Record), None),
            ("fn(i64) -> i64", ResultConversion::FnPtr, None),
        ] {
            assert_eq!(shell_field_width(spelling, &conv), expected, "{spelling}");
        }
    }

    fn word_int(signed: bool, pointer_sized: bool) -> TyShape {
        TyShape::Int {
            signed,
            bits: 64,
            pointer_sized,
        }
    }

    /// `Option<(PyObjectRef, T, PyObjectRef)>` rows, spelled with `int`.
    fn option_ptr_int_ptr_layouts(int: &str) -> Vec<Arc<BhSizeSpec>> {
        let option = format!("option::Option<(*mut PyObject,{int},*mut PyObject)>");
        let tuple = format!("Tuple<*mut PyObject,{int},*mut PyObject>");
        let disc = |owner: &str| {
            field_spec(
                &format!("{owner}.__discriminant"),
                0,
                8,
                ArrayFlag::Signed,
                true,
            )
        };
        let ptr = |name: String, offset| field_spec(&name, offset, 8, ArrayFlag::Pointer, false);
        let (flag, signed) = if int.starts_with('i') {
            (ArrayFlag::Signed, true)
        } else {
            (ArrayFlag::Unsigned, false)
        };
        vec![
            size_spec(0x7101, 8, vec![disc(&option)]),
            size_spec(
                0x7102,
                16,
                vec![
                    disc(&format!("{option}::Some")),
                    ptr(format!("{option}::Some.__pos_0"), 8),
                ],
            ),
            size_spec(
                0x7103,
                24,
                vec![
                    ptr(format!("{tuple}.__pos_0"), 0),
                    field_spec(&format!("{tuple}.__pos_1"), 8, 8, flag, signed),
                    ptr(format!("{tuple}.__pos_2"), 16),
                ],
            ),
        ]
    }

    const WORD_INTS: [(&str, bool, bool); 4] = [
        ("usize", false, true),
        ("u64", false, false),
        ("isize", true, true),
        ("i64", true, false),
    ];

    #[test]
    fn rtyped_tuple_int_field_width_follows_the_declared_type() {
        for (int, signed, pointer_sized) in WORD_INTS {
            let target = record_target(
                "pyre_interpreter::baseobjspace::load_method_fast_path",
                option_of(tuple_of(vec![
                    raw_ptr(),
                    word_int(signed, pointer_sized),
                    raw_ptr(),
                ])),
            );
            let layouts = option_ptr_int_ptr_layouts(int);
            let plan = plan_adapter(&target).expect("plan");
            assert_eq!(
                attach_rtyped_layouts(&plan.result, &layouts),
                Ok(()),
                "{int}"
            );
            let src = emit_plan(
                &target,
                "super::load_method_fast_path",
                "pyre_interpreter",
                &layouts,
            );
            let width = if pointer_sized { "usize" } else { "i64" };
            assert!(
                src.contains(&format!("let __sz1 = core::mem::size_of::<{width}>();")),
                "{int}: {src}"
            );
            for ptr in ["__sz0", "__sz2"] {
                assert!(
                    src.contains(&format!("let {ptr} = core::mem::size_of::<usize>();")),
                    "{int}: {src}"
                );
            }
        }
    }

    #[test]
    fn rtyped_tuple_layout_is_not_borrowed_from_another_integer_spelling() {
        for (int, signed, pointer_sized) in WORD_INTS {
            let target = record_target(
                "pyre_interpreter::baseobjspace::load_method_fast_path",
                option_of(tuple_of(vec![
                    raw_ptr(),
                    word_int(signed, pointer_sized),
                    raw_ptr(),
                ])),
            );
            let plan = plan_adapter(&target).expect("plan");
            for (other, ..) in WORD_INTS {
                let expected = if other == int {
                    Ok(())
                } else {
                    Err("rtyped-layout-missing")
                };
                assert_eq!(
                    attach_rtyped_layouts(&plan.result, &option_ptr_int_ptr_layouts(other)),
                    expected,
                    "{int} against {other}"
                );
            }
        }
    }

    #[test]
    fn rtyped_tuple_without_its_exact_layout_is_skipped() {
        for (int, signed, pointer_sized) in WORD_INTS {
            let tuple = tuple_of(vec![raw_ptr(), word_int(signed, pointer_sized), raw_ptr()]);
            let path = "pyre_interpreter::call::tuple_layout";
            for (other, ..) in WORD_INTS {
                if other == int {
                    continue;
                }
                let other_rows = option_ptr_int_ptr_layouts(other);
                // The Option shells are found, the tuple they hold is not.
                let mut option_rows = option_ptr_int_ptr_layouts(int);
                option_rows[2] = other_rows[2].clone();
                for (target, layouts, reason) in [
                    (
                        record_target(path, tuple.clone()),
                        &other_rows,
                        "tuple_layout ret-shape rtyped-layout-missing",
                    ),
                    (
                        record_target(path, option_of(tuple.clone())),
                        &option_rows,
                        "tuple_layout ret-shape rtyped-layout-missing",
                    ),
                    (
                        copy_arg_target(tuple.clone()),
                        &other_rows,
                        "setitem_lookup_done arg-shape arg-rtyped-layout-missing",
                    ),
                ] {
                    let summary = skip_summary(target, layouts);
                    assert!(summary.contains(reason), "{int} against {other}: {summary}");
                }
            }
        }
    }

    #[test]
    fn rtyped_tuple_with_usize_and_u64_finds_its_layout() {
        let target = record_target(
            "pyre_interpreter::pyopcode::decode_instruction_forward_dispatch",
            tuple_of(vec![word_int(false, true), word_int(false, false)]),
        );
        let layouts = vec![size_spec(
            0x7104,
            16,
            vec![
                field_spec("Tuple<usize,u64>.__pos_0", 0, 8, ArrayFlag::Unsigned, false),
                field_spec("Tuple<usize,u64>.__pos_1", 8, 8, ArrayFlag::Unsigned, false),
            ],
        )];
        let plan = plan_adapter(&target).expect("plan");
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(
            &target,
            "super::decode_instruction_forward_dispatch",
            "pyre_interpreter",
            &layouts,
        );
        assert!(
            src.contains("let __sz0 = core::mem::size_of::<usize>();"),
            "{src}"
        );
        assert!(
            src.contains("let __sz1 = core::mem::size_of::<i64>();"),
            "{src}"
        );
    }

    #[test]
    fn slice_param_element_is_the_declared_integer() {
        for (int, signed, pointer_sized) in WORD_INTS {
            let target = public_target(
                "pyre_interpreter::takes_ints",
                "w>v",
                vec![shared_slice(word_int(signed, pointer_sized))],
                TyShape::Unit,
            );
            let src = emit_plan(
                &target,
                "::pyre_interpreter::takes_ints",
                "pyre_interpreter",
                &[],
            );
            assert!(
                src.contains(&format!("object_gcarray_slice::<{int}>(a0)")),
                "{src}"
            );
        }
    }

    /// Rows of `owner` and of its variants. Each variant is `(name, payload
    /// flag)`; a converted payload is one GCREF field.
    fn tagged_layouts(owner: &str, variants: &[(&str, ArrayFlag)]) -> Vec<Arc<BhSizeSpec>> {
        let disc = |owner: &str| {
            field_spec(
                &format!("{owner}.__discriminant"),
                0,
                8,
                ArrayFlag::Signed,
                true,
            )
        };
        let mut layouts = vec![size_spec(0x7201, 8, vec![disc(owner)])];
        for (i, (variant, flag)) in variants.iter().enumerate() {
            let owner = format!("{owner}::{variant}");
            layouts.push(size_spec(
                0x7202 + i as u64,
                16,
                vec![
                    disc(&owner),
                    field_spec(
                        &format!("{owner}.__pos_0"),
                        8,
                        8,
                        flag.clone(),
                        matches!(flag, ArrayFlag::Signed),
                    ),
                ],
            ));
        }
        layouts
    }

    fn result_of(ok: TyShape, err: TyShape) -> TyShape {
        TyShape::Adt {
            path: "core::result::Result".to_string(),
            args: vec![ok, err],
            unsized_pointee_field: false,
        }
    }

    #[test]
    fn rtyped_arg_with_a_shell_payload_is_skipped() {
        let pair = || tuple_of(vec![raw_ptr(), raw_ptr()]);
        let int = || word_int(true, false);
        let (shell, word) = (ArrayFlag::Pointer, ArrayFlag::Signed);
        for (ty, variants) in [
            (option_of(pair()), vec![("Some", shell.clone())]),
            (
                option_of(option_of(TyShape::Bool)),
                vec![("Some", shell.clone())],
            ),
            (
                result_of(pair(), int()),
                vec![("Ok", shell.clone()), ("Err", word.clone())],
            ),
            (
                result_of(int(), pair()),
                vec![("Ok", word.clone()), ("Err", shell.clone())],
            ),
        ] {
            let owner = intern_owner_of(&ty).unwrap();
            let mut layouts = tagged_layouts(&owner, &variants);
            layouts.extend(two_ptr_tuple_layouts());
            layouts.extend(tagged_layouts(
                "option::Option<bool>",
                &[("Some", ArrayFlag::Unsigned)],
            ));
            let target = copy_arg_target(ty);
            let plan = plan_adapter(&target).expect("plan");
            assert_eq!(
                attach_rtyped_arg_layouts(&plan.args, &layouts),
                Err("arg-rtyped-payload"),
                "{owner}"
            );
            let summary = skip_summary(target, &layouts);
            assert!(
                summary.contains("setitem_lookup_done arg-shape arg-rtyped-payload"),
                "{owner}: {summary}"
            );
        }
    }

    #[test]
    fn rtyped_arg_with_a_native_payload_is_planned() {
        let int = || word_int(true, false);
        let (word, ptr) = (ArrayFlag::Signed, ArrayFlag::Pointer);
        for (ty, variants) in [
            (option_of(int()), vec![("Some", word.clone())]),
            (
                result_of(int(), raw_ptr()),
                vec![("Ok", word.clone()), ("Err", ptr.clone())],
            ),
            (
                result_of(raw_ptr(), int()),
                vec![("Ok", ptr.clone()), ("Err", word.clone())],
            ),
        ] {
            let owner = intern_owner_of(&ty).unwrap();
            let layouts = tagged_layouts(&owner, &variants);
            let plan = plan_adapter(&copy_arg_target(ty)).expect("plan");
            assert_eq!(
                attach_rtyped_arg_layouts(&plan.args, &layouts),
                Ok(()),
                "{owner}"
            );
        }
    }

    /// Row of the tuple shell `owner`, every field one word.
    fn word_tuple_layout(type_id: u64, owner: &str, flags: &[ArrayFlag]) -> Arc<BhSizeSpec> {
        let fields = flags.iter().enumerate().map(|(i, flag)| {
            field_spec(&format!("{owner}.__pos_{i}"), i * 8, 8, flag.clone(), false)
        });
        size_spec(type_id, flags.len() * 8, fields.collect())
    }

    /// Adapter text of a function returning `output`.
    fn emit_result(output: TyShape, layouts: &[Arc<BhSizeSpec>]) -> String {
        let target = record_target("pyre_interpreter::baseobjspace::nested_refs", output);
        let plan = plan_adapter(&target).expect("plan");
        assert_eq!(attach_rtyped_layouts(&plan.result, layouts), Ok(()));
        emit_plan(&target, "super::nested_refs", "pyre_interpreter", layouts)
    }

    fn assert_in_order(src: &str, parts: &[&str]) {
        let mut at = 0;
        for part in parts {
            let found = src[at..]
                .find(part)
                .unwrap_or_else(|| panic!("no `{part}` after byte {at} of\n{src}"));
            at += found + part.len();
        }
    }

    const PTR_PAIR: &str = "(*mut PyObject,*mut PyObject)";

    #[test]
    fn rtyped_tuple_roots_the_references_of_an_enum_element() {
        let mut layouts = two_ptr_tuple_layouts();
        layouts.extend(tagged_layouts(
            &format!("option::Option<{PTR_PAIR}>"),
            &[("Some", ArrayFlag::Pointer)],
        ));
        layouts.push(word_tuple_layout(
            0x7301,
            &format!("Tuple<Option<{PTR_PAIR}>,usize>"),
            &[ArrayFlag::Pointer, ArrayFlag::Unsigned],
        ));
        let src = emit_result(
            tuple_of(vec![option_of(two_ptr_tuple_ty()), usize_ty()]),
            &layouts,
        );
        assert_in_order(
            &src,
            &[
                "let __live = pyre_object::gc_roots::pin_roots(&[",
                "unsafe { match &value.0 { Some(__inner) => core::ptr::read(core::ptr::addr_of!((*__inner).0) as *const pyre_object::PyObjectRef), _ => core::ptr::null_mut() } },",
                "unsafe { match &value.0 { Some(__inner) => core::ptr::read(core::ptr::addr_of!((*__inner).1) as *const pyre_object::PyObjectRef), _ => core::ptr::null_mut() } },",
                "rtyped_alloc(0x7301)",
                "let __pin = pyre_object::gc_roots::pin_roots(&[__obj",
                "unsafe { if let Some(__inner) = &mut value.0 { (core::ptr::addr_of_mut!((*__inner).0) as *mut pyre_object::PyObjectRef).write(pyre_object::gc_roots::shadow_stack_get(__live)); } }",
                "unsafe { if let Some(__inner) = &mut value.0 { (core::ptr::addr_of_mut!((*__inner).1) as *mut pyre_object::PyObjectRef).write(pyre_object::gc_roots::shadow_stack_get(__live + 1)); } }",
                "let value = value.0;",
            ],
        );
        // Nothing allocates between the outer reload and the first conversion.
        assert_eq!(src.matches("= &mut value.0 {").count(), 2, "{src}");
    }

    #[test]
    fn rtyped_option_roots_both_variants_of_a_result_payload() {
        let result = "Result<*mut PyObject,*mut PyObject>";
        let mut layouts = tagged_layouts(
            &format!("result::{result}"),
            &[("Ok", ArrayFlag::Pointer), ("Err", ArrayFlag::Pointer)],
        );
        layouts.extend(tagged_layouts(
            &format!("option::Option<{result}>"),
            &[("Some", ArrayFlag::Pointer)],
        ));
        layouts.push(word_tuple_layout(
            0x7302,
            &format!("Tuple<usize,Option<{result}>>"),
            &[ArrayFlag::Unsigned, ArrayFlag::Pointer],
        ));
        let option = option_of(result_of(raw_ptr(), raw_ptr()));
        // The payload is `value` itself here, and one variant deeper in the
        // tuple.
        assert_in_order(
            &emit_result(option.clone(), &layouts),
            &[
                "Some(value) => ",
                "unsafe { match &value { Ok(__inner) => core::ptr::read(core::ptr::addr_of!((*__inner)) as *const pyre_object::PyObjectRef), _ => core::ptr::null_mut() } },",
                "unsafe { match &value { Err(__inner) => core::ptr::read(core::ptr::addr_of!((*__inner)) as *const pyre_object::PyObjectRef), _ => core::ptr::null_mut() } },",
                "rtyped_alloc(",
                "let __pin = pyre_object::gc_roots::pin_roots(&[__obj",
                "unsafe { if let Ok(__inner) = &mut value { (core::ptr::addr_of_mut!((*__inner)) as *mut pyre_object::PyObjectRef).write(pyre_object::gc_roots::shadow_stack_get(__live)); } }",
                "unsafe { if let Err(__inner) = &mut value { (core::ptr::addr_of_mut!((*__inner)) as *mut pyre_object::PyObjectRef).write(pyre_object::gc_roots::shadow_stack_get(__live + 1)); } }",
                "let __payload = match value { Ok(value) => ",
            ],
        );
        assert_in_order(
            &emit_result(tuple_of(vec![usize_ty(), option]), &layouts),
            &[
                "unsafe { match &value.1 { Some(__inner) => match &(*__inner) { Ok(__inner) => core::ptr::read(core::ptr::addr_of!((*__inner)) as *const pyre_object::PyObjectRef), _ => core::ptr::null_mut() }, _ => core::ptr::null_mut() } },",
                "unsafe { match &value.1 { Some(__inner) => match &(*__inner) { Err(__inner) => core::ptr::read(core::ptr::addr_of!((*__inner)) as *const pyre_object::PyObjectRef), _ => core::ptr::null_mut() }, _ => core::ptr::null_mut() } },",
                "rtyped_alloc(0x7302)",
                "unsafe { if let Some(__inner) = &mut value.1 { if let Ok(__inner) = &mut (*__inner) { (core::ptr::addr_of_mut!((*__inner)) as *mut pyre_object::PyObjectRef).write(pyre_object::gc_roots::shadow_stack_get(__live)); } } }",
                "unsafe { if let Some(__inner) = &mut value.1 { if let Err(__inner) = &mut (*__inner) { (core::ptr::addr_of_mut!((*__inner)) as *mut pyre_object::PyObjectRef).write(pyre_object::gc_roots::shadow_stack_get(__live + 1)); } } }",
                "let value = value.1;",
            ],
        );
    }

    /// The first conversion allocates after the outer reload, so the second
    /// element's references are written back again before it converts.
    #[test]
    fn rtyped_tuple_reloads_an_element_after_an_earlier_conversion() {
        let mut layouts = two_ptr_tuple_layouts();
        layouts.extend(tagged_layouts(
            &format!("option::Option<{PTR_PAIR}>"),
            &[("Some", ArrayFlag::Pointer)],
        ));
        layouts.push(word_tuple_layout(
            0x7303,
            &format!("Tuple<*mut PyObject,Wtf8Buf,Option<{PTR_PAIR}>>"),
            &[ArrayFlag::Pointer, ArrayFlag::Pointer, ArrayFlag::Pointer],
        ));
        let src = emit_result(
            tuple_of(vec![raw_ptr(), wtf8buf_ty(), option_of(two_ptr_tuple_ty())]),
            &layouts,
        );
        let reload = "if let Some(__inner) = &mut value.2 { (core::ptr::addr_of_mut!((*__inner).1) as *mut pyre_object::PyObjectRef).write(pyre_object::gc_roots::shadow_stack_get(__live + 2)); }";
        assert_in_order(
            &src,
            &[
                "rtyped_alloc(0x7303)",
                reload,
                "let value = value.1;",
                "alloc_utf8_payload",
                "if let Some(__inner) = &mut value.2 { (core::ptr::addr_of_mut!((*__inner).0) as *mut pyre_object::PyObjectRef).write(pyre_object::gc_roots::shadow_stack_get(__live + 1)); }",
                reload,
                "let value = value.2;",
            ],
        );
    }

    #[test]
    fn rtyped_tuple_scalar_only_adapter_body_is_fixed() {
        let i64_ty = || word_int(true, false);
        let target = record_target(
            "pyre_interpreter::type_methods::prefix_byte_window",
            tuple_of(vec![i64_ty(), i64_ty()]),
        );
        let layouts = vec![size_spec(
            0x70a462803f53984c,
            16,
            vec![
                field_spec("Tuple<i64,i64>.__pos_0", 0, 8, ArrayFlag::Signed, true),
                field_spec("Tuple<i64,i64>.__pos_1", 8, 8, ArrayFlag::Signed, true),
            ],
        )];
        let plan = plan_adapter(&target).expect("plan");
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(
            &target,
            "super::prefix_byte_window",
            "pyre_interpreter",
            &layouts,
        );
        let body = "    {
            let __obj = pyre_object::rtyped_alloc(0x70a462803f53984c);
            let __word = core::mem::size_of::<usize>();
            let __sz0 = core::mem::size_of::<i64>();
            let __off0 = 0usize;
            let __sz1 = core::mem::size_of::<i64>();
            let __off1 = {
                let __al = if __sz1 < __word { __sz1 } else { __word };
                let __o = __off0 + __sz0;
                (__o + __al - 1) & !(__al - 1)
            };
            unsafe { pyre_object::rtyped_store_bits(__obj as *mut u8, __off0, core::ptr::addr_of!(value.0) as *const u8, __sz0, __sz0); }
            unsafe { pyre_object::rtyped_store_bits(__obj as *mut u8, __off1, core::ptr::addr_of!(value.1) as *const u8, __sz1, __sz1); }
            __obj as usize as i64
        }
";
        assert!(src.contains(body), "{src}");
    }

    #[test]
    fn rtyped_drop_record_is_rtyped_drop_unowned() {
        let target = record_target(
            "pyre_interpreter::call::enter_native_dispatch",
            adt_ty("pyre_interpreter::call::RecursionDepthGuard"),
        );
        assert!(record_result_is_drop_unowned(
            &target.decl.as_ref().unwrap().output
        ));
        let err = plan_adapter(&target).expect_err("Drop record unpublished");
        assert_eq!(err, "ret-shape");
        assert_eq!(
            result_reject_detail(&target.decl.as_ref().unwrap().output),
            "rtyped-drop-unowned"
        );
    }

    #[test]
    fn rtyped_inline_struct_without_nested_layout_is_rejected() {
        let target = record_target(
            "pyre_interpreter::call::inline_guard",
            adt_ty("pyre_interpreter::call::InlineGuard"),
        );
        let plan = plan_adapter(&target).expect("plan");
        let layouts = vec![size_spec(
            0xb4c1020a6a05c38c,
            40,
            vec![
                field_spec(
                    "call::InlineGuard.owner_root",
                    0,
                    24,
                    ArrayFlag::Struct,
                    false,
                ),
                field_spec("call::InlineGuard.ptr", 24, 8, ArrayFlag::Pointer, false),
                field_spec(
                    "call::InlineGuard.borrowed",
                    32,
                    1,
                    ArrayFlag::Unsigned,
                    false,
                ),
            ],
        )];
        assert_eq!(
            attach_rtyped_layouts(&plan.result, &layouts),
            Err("rtyped-inline-struct")
        );
    }

    /// `baseobjspace.py` `createframe` returns the `PyFrame`: the adapter
    /// hands back that pointer and allocates no shell for the handle.
    #[test]
    fn frame_box_result_is_released_to_the_frame_pointer() {
        let src = emit_result(adt_ty("pyre_interpreter::pyframe::FrameBox"), &[]);
        assert!(
            src.contains("value.into_instance() as usize as i64"),
            "{src}"
        );
        assert!(!src.contains("rtyped_alloc"), "{src}");
    }

    #[test]
    fn rtyped_inline_struct_with_nested_layout_emits_field_access() {
        let target = record_target(
            "pyre_interpreter::call::plain_pair",
            adt_ty("pyre_interpreter::call::PlainPair"),
        );
        let plan = plan_adapter(&target).expect("plan");
        let inner_key = 0x1111u64;
        let layouts = vec![
            size_spec(
                0x2222,
                16,
                vec![
                    field_spec_declaring(
                        "call::PlainPair.inner",
                        0,
                        8,
                        ArrayFlag::Struct,
                        false,
                        inner_key,
                    ),
                    field_spec("call::PlainPair.flag", 8, 8, ArrayFlag::Unsigned, false),
                ],
            ),
            size_spec(
                inner_key,
                8,
                vec![field_spec(
                    "call::PlainInner.x",
                    0,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                )],
            ),
        ];
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(&target, "super::plain_pair", "pyre_interpreter", &layouts);
        assert!(src.contains("value.inner.x"), "{src}");
        assert!(src.contains("value.flag"), "{src}");
        assert!(!src.contains("memcpy"), "{src}");
    }

    #[test]
    fn native_field_path_keeps_the_inline_struct_segments() {
        for (row, name, path) in [
            ("call::PlainPair.flag", "call::PlainPair.flag", "flag"),
            (
                "rordereddict::RDict<K, (), H>.hash_builder.fnkeyeq",
                "hash_builder.fnkeyeq",
                "hash_builder.fnkeyeq",
            ),
            ("Owner.__pos_0", "Owner.__pos_0", "0"),
            ("Owner.inner.__pos_1", "inner.__pos_1", "inner.1"),
        ] {
            let field = field_spec(row, 0, 8, ArrayFlag::Unsigned, false);
            assert_eq!(field.name, name);
            assert_eq!(native_field_path(&field), path, "{row}");
        }
    }

    /// The row of a STRUCT inlined at offset 0 names that STRUCT, not the
    /// owner field that holds it, so there is no place to spell.
    #[test]
    fn rtyped_record_rejects_a_leaf_declared_by_an_offset_zero_struct() {
        let target = record_target(
            "pyre_interpreter::call::plain_pair",
            adt_ty("pyre_interpreter::call::PlainPair"),
        );
        let plan = plan_adapter(&target).expect("plan");
        let layouts = vec![size_spec(
            0x7777,
            16,
            vec![
                field_spec_declaring(
                    "call::PlainInner.x",
                    0,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                    0x1111,
                ),
                field_spec("call::PlainPair.flag", 8, 8, ArrayFlag::Unsigned, false),
            ],
        )];
        assert_eq!(
            attach_rtyped_layouts(&plan.result, &layouts),
            Err("rtyped-inline-struct")
        );
    }

    #[test]
    fn shell_rejects_a_payload_slot_of_an_inlined_struct() {
        let shell = |name: &str| {
            shell_from_spec(&size_spec(
                0x4444,
                8,
                vec![field_spec(name, 0, 8, ArrayFlag::Pointer, false)],
            ))
            .map(|shell| shell.payloads.len())
        };
        assert_eq!(shell("Owner.__pos_0"), Ok(1));
        assert_eq!(shell("Owner.inner.__pos_0"), Err("rtyped-layout-missing"));
        assert_eq!(shell("Owner.__pos_0.__pos_0"), Err("rtyped-layout-missing"));
    }

    /// `RDict`-shaped record: a scalar field and an inlined hasher STRUCT
    /// flattened into its two leaves.
    fn inlined_hasher_layouts(owner: &str) -> Vec<Arc<BhSizeSpec>> {
        vec![size_spec(
            0x5555,
            24,
            vec![
                field_spec(&format!("{owner}.count"), 0, 8, ArrayFlag::Unsigned, false),
                field_spec(
                    &format!("{owner}.hash_builder.fnkeyeq"),
                    8,
                    8,
                    ArrayFlag::Signed,
                    true,
                ),
                field_spec(
                    &format!("{owner}.hash_builder.fnkeyhash"),
                    16,
                    8,
                    ArrayFlag::Signed,
                    true,
                ),
            ],
        )]
    }

    #[test]
    fn rtyped_record_arg_loads_inlined_leaf_through_its_struct() {
        let mut target = object_key_arg_target();
        target.decl.as_mut().unwrap().inputs = vec![adt_ty("pyre_object::rordereddict::Table")];
        let plan = plan_adapter(&target).expect("plan");
        let layouts = inlined_hasher_layouts("rordereddict::Table");
        assert_eq!(attach_rtyped_arg_layouts(&plan.args, &layouts), Ok(()));
        let src = emit_plan(&target, "super::take_table", "pyre_object", &layouts);
        assert!(src.contains("(*__p).count"), "{src}");
        for leaf in ["fnkeyeq", "fnkeyhash"] {
            assert!(
                src.contains(&format!("(*__p).hash_builder.{leaf}")),
                "{src}"
            );
            assert!(!src.contains(&format!("(*__p).{leaf}")), "{src}");
        }
    }

    #[test]
    fn rtyped_record_result_stores_inlined_leaf_through_its_struct() {
        let target = record_target(
            "pyre_interpreter::call::table",
            adt_ty("pyre_interpreter::call::Table"),
        );
        let plan = plan_adapter(&target).expect("plan");
        let layouts = inlined_hasher_layouts("call::Table");
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(&target, "super::table", "pyre_interpreter", &layouts);
        assert!(src.contains("value.count"), "{src}");
        for leaf in ["fnkeyeq", "fnkeyhash"] {
            assert!(src.contains(&format!("value.hash_builder.{leaf}")), "{src}");
            assert!(!src.contains(&format!("value.{leaf}")), "{src}");
        }
    }

    /// A GC reference inside an inlined STRUCT is pinned and reloaded at its
    /// place below that struct (`heaptracker.py` `all_fielddescrs`).
    #[test]
    fn rtyped_record_result_pins_inlined_gc_leaf_through_its_struct() {
        let target = record_target(
            "pyre_interpreter::call::holder",
            adt_ty("pyre_interpreter::call::Holder"),
        );
        let plan = plan_adapter(&target).expect("plan");
        let layouts = vec![size_spec(
            0x6666,
            16,
            vec![
                field_spec("call::Holder.count", 0, 8, ArrayFlag::Unsigned, false),
                field_spec("call::Holder.inner.w_ref", 8, 8, ArrayFlag::Pointer, false),
            ],
        )];
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
        let src = emit_plan(&target, "super::holder", "pyre_interpreter", &layouts);
        assert!(
            src.contains("ptr::addr_of!(value.inner.w_ref) as *const pyre_object::PyObjectRef"),
            "{src}"
        );
        assert!(
            src.contains("ptr::addr_of_mut!(value.inner.w_ref) as *mut pyre_object::PyObjectRef"),
            "{src}"
        );
        assert!(!src.contains("value.w_ref"), "{src}");
    }

    #[test]
    fn rtyped_rejected_fields_are_owned() {
        for (path, adt, id, size, field, flag) in [
            (
                "pyre_interpreter::call::owned",
                "pyre_interpreter::call::OwnedRecord",
                0x3333_u64,
                8_usize,
                "call::OwnedRecord.raw",
                ArrayFlag::Void,
            ),
            (
                "pyre_interpreter::call::fat",
                "pyre_interpreter::call::FatPtrRecord",
                0x6666_u64,
                16_usize,
                "call::FatPtrRecord.slice",
                ArrayFlag::Pointer,
            ),
        ] {
            let target = record_target(path, adt_ty(adt));
            let plan = plan_adapter(&target).expect(path);
            let layouts = vec![size_spec(
                id,
                size,
                vec![field_spec(field, 0, size, flag, false)],
            )];
            assert_eq!(
                attach_rtyped_layouts(&plan.result, &layouts),
                Err("rtyped-owned-field"),
                "{field}"
            );
        }
    }

    /// The words of an inline `Vec` header are integers to the collector, so
    /// each one alone looks like a plain field.
    #[test]
    fn rtyped_inline_vec_header_words_are_rejected() {
        let target = record_target("example::holder_items", adt_ty("example::Holder"));
        let plan = plan_adapter(&target).expect("plan");
        let word = |part: usize| {
            let name = format!("example::Holder.items.__native_word_{}", 8 * part);
            field_spec(&name, 8 * part, 8, ArrayFlag::Unsigned, false)
        };
        // The dotted word rows carry no owner; the plain field names it.
        let items_ptr = field_spec(
            "example::Holder.items_ptr",
            24,
            8,
            ArrayFlag::Pointer,
            false,
        );
        let layouts = vec![size_spec(
            0x7777,
            32,
            vec![word(0), word(1), word(2), items_ptr],
        )];
        assert_eq!(
            attach_rtyped_layouts(&plan.result, &layouts),
            Err("rtyped-owned-field")
        );
    }

    #[test]
    fn rtyped_instance_w_class_field_is_rejected() {
        let target = record_target(
            "pyre_object::module::module_value",
            adt_ty("pyre_object::module::Module"),
        );
        let plan = plan_adapter(&target).expect("plan");
        let layouts = vec![size_spec(
            0x4444,
            16,
            vec![
                field_spec("module::Module.w_class", 8, 8, ArrayFlag::Pointer, false),
                field_spec("module::Module.w_name", 16, 8, ArrayFlag::Pointer, false),
            ],
        )];
        assert_eq!(
            attach_rtyped_layouts(&plan.result, &layouts),
            Err("rtyped-layout-missing")
        );
    }

    #[test]
    fn rtyped_fat_encoding_record_is_rejected() {
        let target = record_target(
            "pyre_interpreter::codec_engine::pinned",
            adt_ty("pyre_interpreter::codec_engine::PyreEncodeContext"),
        );
        let plan = plan_adapter(&target).expect("plan");
        let layouts = vec![size_spec(
            0x5555,
            40,
            vec![
                field_spec(
                    "codec_engine::PyreEncodeContext.encoding",
                    0,
                    8,
                    ArrayFlag::Pointer,
                    false,
                ),
                field_spec(
                    "codec_engine::PyreEncodeContext.bytes",
                    16,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                ),
                field_spec(
                    "codec_engine::PyreEncodeContext.chars",
                    24,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                ),
                field_spec(
                    "codec_engine::PyreEncodeContext.source_slot",
                    32,
                    8,
                    ArrayFlag::Unsigned,
                    false,
                ),
            ],
        )];
        assert_eq!(
            attach_rtyped_layouts(&plan.result, &layouts),
            Err("rtyped-owned-field")
        );
    }

    #[test]
    fn rtyped_option_tuple_attaches_paren_intern() {
        let ty = TyShape::Adt {
            path: "core::option::Option".to_string(),
            args: vec![TyShape::Tuple {
                elems: vec![
                    TyShape::RawPtr {
                        mutable: true,
                        sized: true,
                        pointee: Box::new(adt_ty("pyre_object::pyobject::PyObject")),
                    },
                    TyShape::RawPtr {
                        mutable: true,
                        sized: true,
                        pointee: Box::new(adt_ty("pyre_object::pyobject::PyObject")),
                    },
                ],
            }],
            unsized_pointee_field: false,
        };
        let target = record_target("pyre_interpreter::baseobjspace::lookup_where", ty);
        let plan = plan_adapter(&target).expect("plan");
        let layouts = vec![
            size_spec(
                0xf3f3e1a57ca0cd43,
                8,
                vec![field_spec(
                    "option::Option<(*mut PyObject,*mut PyObject)>.__discriminant",
                    0,
                    8,
                    ArrayFlag::Signed,
                    true,
                )],
            ),
            size_spec(
                0x76571205839fea29,
                16,
                vec![
                    field_spec(
                        "option::Option<(*mut PyObject,*mut PyObject)>::Some.__discriminant",
                        0,
                        8,
                        ArrayFlag::Signed,
                        true,
                    ),
                    field_spec(
                        "option::Option<(*mut PyObject,*mut PyObject)>::Some.__pos_0",
                        8,
                        8,
                        ArrayFlag::Pointer,
                        false,
                    ),
                ],
            ),
            size_spec(
                0xabcdu64,
                16,
                vec![
                    field_spec(
                        "Tuple<*mut PyObject,*mut PyObject>.__pos_0",
                        0,
                        8,
                        ArrayFlag::Pointer,
                        false,
                    ),
                    field_spec(
                        "Tuple<*mut PyObject,*mut PyObject>.__pos_1",
                        8,
                        8,
                        ArrayFlag::Pointer,
                        false,
                    ),
                ],
            ),
        ];
        assert_eq!(attach_rtyped_layouts(&plan.result, &layouts), Ok(()));
    }

    fn word_ptr() -> TyShape {
        TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(TyShape::Other),
        }
    }

    fn shared_slice(item: TyShape) -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Slice {
                elem: Box::new(item),
            }),
        }
    }

    fn public_target(
        path: &str,
        abi: &str,
        inputs: Vec<TyShape>,
        output: TyShape,
    ) -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: path.to_string(),
            abi: Some(abi.to_string()),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs,
                inputs_copy: Vec::new(),
                output,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: None,
                owner_module_path: None,
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some(path.to_string()),
            cell_args: Vec::new(),
            ..Default::default()
        }
    }

    fn fn_ptr_stub_source(signature: &FnPtrSignature, arg_classes: &str, result: char) -> String {
        let transformed =
            matches!(&signature.output, TyShape::Adt { path, .. } if path.ends_with("::Result"));
        let lowered = LoweredSignature::from_arg_classes(arg_classes, result, transformed);
        let target = fn_ptr_stub_target("__fn_ptr_stub::0".to_string(), signature, Some(lowered));
        let stub = select_fn_ptr_stub(0, &target, signature, &[]).expect("stub");
        let mut out = String::new();
        emit_adapter(&mut out, &stub);
        out
    }

    /// `descr.py CallDescr.create_call_stub`: `func` first, then the
    /// arguments. `exceptiontransform.py` turns the `Err` into the published
    /// exception and the null result.
    #[test]
    fn a_call_stub_calls_the_pointer_it_is_given() {
        let object = || TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(adt_ty("pyre_object::pyobject::PyObject")),
        };
        let result = |ok| TyShape::Adt {
            path: "core::result::Result".to_string(),
            args: vec![ok, adt_ty("pyre_interpreter::error::PyError")],
            unsized_pointee_field: false,
        };
        let signature = |inputs, output| FnPtrSignature {
            abi: "Rust".to_string(),
            is_unsafe: false,
            inputs,
            exception_transformed: matches!(
                &output,
                TyShape::Adt { path, .. } if path == "core::result::Result"
            ),
            output,
        };
        let src = fn_ptr_stub_source(&signature(vec![object()], result(object())), "r", 'r');
        for part in [
            "(func: i64, a0: i64) -> i64 {",
            "::core::mem::transmute::<usize, fn(*mut pyre_object::pyobject::PyObject) -> \
             core::result::Result<*mut pyre_object::pyobject::PyObject, crate::error::PyError>>\
             (func as usize)",
            "pin_roots",
            "Ok(value) =>",
            "Err(error) =>",
            "jit_publish_residual_error_ref(error)",
        ] {
            assert!(src.contains(part), "{part} not in {src}");
        }

        let src = fn_ptr_stub_source(&signature(Vec::new(), result(TyShape::Unit)), "", 'v');
        assert!(src.contains("(func: i64) {"), "{src}");
        assert!(src.contains("jit_publish_residual_error(error)"), "{src}");

        let kind = TyShape::FieldlessEnum {
            path: "pyre_object::dictmultiobject::StrategyKind".to_string(),
        };
        let src = fn_ptr_stub_source(&signature(vec![object()], kind), "r", 'i');
        assert!(src.contains("value as i64"), "{src}");
    }

    #[test]
    fn target_decl_emits_adapter_and_absent_host_decl_is_skipped() {
        let portable = public_target("pyre_object::portable", ">w", Vec::new(), TyShape::Bool);
        let src = emit_plan(&portable, "::pyre_object::portable", "pyre_object", &[]);
        assert!(src.contains("::pyre_object::portable"), "{src}");
    }

    #[test]
    fn emit_rows_static_records_adapter_and_real_fn() {
        let target = public_target("pyre_object::portable", ">w", Vec::new(), TyShape::Bool);
        let plan = plan_adapter(&target).expect("plan");
        let mut adapter = SelectedAdapter {
            index: 0,
            path: &target.path,
            native_entry: false,
            rust_path: "::pyre_object::portable".to_string(),
            plan,
            crate_head: "pyre_object",
            cargo_dir: "pyre-object",
            owner_source_file: std::borrow::Cow::Borrowed("pyre/pyre-object/src/bytesobject.rs"),
            owner_module: Vec::new(),
            file_module: Vec::new(),
            instance_args: &[],
            interior_args: &[],
            layouts: &[],
            cells: Vec::new(),
            leaves_caller_roots: false,
            calls_fn_ptr: false,
        };
        let mut out = String::new();
        emit_rows_static(&mut out, &[&adapter]);
        assert!(
            out.contains("FnAddr(__gen_fnaddr_adapter_0 as *const ())"),
            "{out}"
        );
        assert!(
            out.contains("FnAddr(::pyre_object::portable as *const ())"),
            "{out}"
        );
        adapter.index = 1;
        adapter.calls_fn_ptr = true;
        adapter.rust_path = "(::core::mem::transmute::<usize, fn(i64)>(func as usize))".to_string();
        let mut stub_out = String::new();
        emit_rows_static(&mut stub_out, &[&adapter]);
        assert!(
            stub_out.contains(
                "FnAddr(__gen_fnaddr_adapter_1 as *const ()), FnAddr(__gen_fnaddr_adapter_1 as *const ())"
            ),
            "{stub_out}"
        );
        assert!(!stub_out.contains("func as usize"), "{stub_out}");
    }

    #[test]
    fn cell_adapter_publishes_every_root_before_unpacking_handles() {
        let pyerror = adt_ty("pyre_interpreter::error::PyError");
        let cell_ref = || TyShape::Ref {
            mutable: true,
            sized: true,
            pointee: Box::new(pyerror.clone()),
        };
        let target = SymbolicFnaddrTarget {
            path: "pyre_interpreter::two_cell_args".to_string(),
            abi: Some("ww>v".to_string()),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs: vec![cell_ref(), cell_ref()],
                inputs_copy: Vec::new(),
                output: TyShape::Unit,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: None,
                owner_module_path: None,
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: None,
            cell_args: vec![true, true],
            ..Default::default()
        };
        let src = emit_plan(
            &target,
            "::pyre_interpreter::two_cell_args",
            "pyre_interpreter",
            &[],
        );
        let publish = src.find("pin_roots(&[").expect(&src);
        let second_root = src
            .find("a1 as usize as pyre_object::PyObjectRef")
            .expect(&src);
        let first_unpack = src.find("let mut __fnaddr_a0").expect(&src);
        assert!(publish < second_root, "{src}");
        assert!(second_root < first_unpack, "{src}");
        assert!(src.contains("shadow_stack_get(base)"), "{src}");
        assert!(src.contains("shadow_stack_get(base + 1)"), "{src}");
    }

    #[test]
    fn word_slice_param_emits_gcarray_copy_adapter() {
        let target = public_target(
            "pyre_interpreter::call::call_builtin_code_positional",
            "ww>w",
            vec![word_ptr(), shared_slice(word_ptr())],
            TyShape::Bool,
        );
        let src = emit_plan(
            &target,
            "::pyre_interpreter::call::call_builtin_code_positional",
            "pyre_interpreter",
            &[],
        );
        assert!(
            src.contains("::pyre_interpreter::call::call_builtin_code_positional"),
            "{src}"
        );
        assert!(
            src.contains("::majit_ir::helper_fnaddr::object_gcarray_slice"),
            "{src}"
        );
        assert!(
            src.contains("crate::jit_word_adapter::JitWordArg::from_reg(a0)"),
            "{src}"
        );
    }

    #[test]
    fn pyerror_refs_use_shared_handles_and_mutable_native_slots() {
        let error_ref = |mutable| TyShape::Ref {
            mutable,
            sized: true,
            pointee: Box::new(adt_ty("pyre_interpreter::error::PyError")),
        };
        let target = public_target(
            "pyre_interpreter::takes_error_refs_and_items",
            "www>v",
            vec![error_ref(false), shared_slice(word_ptr()), error_ref(true)],
            TyShape::Unit,
        );
        let src = emit_plan(
            &target,
            "::pyre_interpreter::takes_error_refs_and_items",
            "pyre_interpreter",
            &[],
        );
        assert!(
            src.contains(
                "let __fnaddr_a0 = unsafe { crate::jit_word_adapter::JitWordArg::from_reg("
            ),
            "{src}"
        );
        assert!(src.contains("&__fnaddr_a0,"), "{src}");
        assert!(
            src.contains("::majit_ir::helper_fnaddr::object_gcarray_slice"),
            "{src}"
        );
        assert!(
            src.contains(
                "let mut __fnaddr_a2 = unsafe { crate::jit_word_adapter::JitWordArg::from_reg("
            ),
            "{src}"
        );
        assert!(src.contains("&mut __fnaddr_a2,"), "{src}");
    }

    #[test]
    fn option_pyerror_ref_cell_and_value_handle_null_safely() {
        let opt_err_ref = |mutable| TyShape::Adt {
            path: "core::option::Option".to_string(),
            args: vec![TyShape::Ref {
                mutable,
                sized: true,
                pointee: Box::new(adt_ty("pyre_interpreter::error::PyError")),
            }],
            unsized_pointee_field: false,
        };
        let mut cell_target = public_target(
            "pyre_interpreter::executioncontext::ExecutionContext::_trace",
            "w>v",
            vec![opt_err_ref(true)],
            TyShape::Unit,
        );
        cell_target.cell_args = vec![true];
        cell_target.lowered = Some(LoweredSignature {
            args: vec!['r'],
            result: 'v',
            exception_transformed: false,
            source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
        });
        let cell_src = emit_plan(
            &cell_target,
            "::pyre_interpreter::executioncontext::ExecutionContext::_trace",
            "pyre_interpreter",
            &[],
        );
        assert!(
            cell_src.contains("if a0_cell.is_null() { 0i64 }"),
            "{cell_src}"
        );
        assert!(
            cell_src.contains("let mut __fnaddr_a0: Option<crate::error::PyError> = if a0 == 0"),
            "{cell_src}"
        );
        assert!(cell_src.contains("__fnaddr_a0.as_mut(),"), "{cell_src}");
        assert!(
            cell_src.contains("if let Some(ref __err) = __fnaddr_a0"),
            "{cell_src}"
        );

        let val_target = public_target(
            "pyre_interpreter::takes_opt_err",
            "w>v",
            vec![opt_err_ref(false)],
            TyShape::Unit,
        );
        let val_src = emit_plan(
            &val_target,
            "::pyre_interpreter::takes_opt_err",
            "pyre_interpreter",
            &[],
        );
        assert!(
            val_src.contains("let __fnaddr_a0: Option<crate::error::PyError> = if a0 == 0"),
            "{val_src}"
        );
        assert!(val_src.contains("__fnaddr_a0.as_ref(),"), "{val_src}");
        assert!(!val_src.contains("handle_word"), "{val_src}");
    }

    #[test]
    fn borrowed_scalar_adt_reconstructs_from_the_payload_word() {
        let shared = public_target(
            "pyre_object::gc_roots::RootScope::base",
            "w>w",
            vec![TyShape::BorrowedScalarAdt {
                mutable: false,
                path: "pyre_object::gc_roots::RootScope".to_string(),
            }],
            TyShape::Int {
                signed: false,
                bits: 64,
                pointer_sized: true,
            },
        );
        let exclusive = public_target(
            "pyre_object::gc_roots::root_scope_close",
            "w>v",
            vec![TyShape::BorrowedScalarAdt {
                mutable: true,
                path: "pyre_object::gc_roots::RootScope".to_string(),
            }],
            TyShape::Unit,
        );
        let shared_src = emit_plan(
            &shared,
            "::pyre_object::gc_roots::RootScope::base",
            "pyre_object",
            &[],
        );
        let exclusive_src = emit_plan(
            &exclusive,
            "::pyre_object::gc_roots::root_scope_close",
            "pyre_object",
            &[],
        );
        assert!(
            shared_src.contains("::pyre_object::gc_roots::RootScope::base"),
            "{shared_src}"
        );
        assert!(
            exclusive_src.contains("::pyre_object::gc_roots::root_scope_close"),
            "{exclusive_src}"
        );
        assert!(
            shared_src.contains("cfg!(target_endian = \"little\")"),
            "{shared_src}"
        );
        assert!(
            shared_src.contains("transmute_copy::<i64, crate::gc_roots::RootScope>(&__w)"),
            "{shared_src}"
        );
        assert!(shared_src.contains("let __w: i64 = a0;"), "{shared_src}");
        assert!(shared_src.contains("&__scalar_0"), "{shared_src}");
        assert!(
            !shared_src.contains("JitWordArg::from_reg(a0)"),
            "{shared_src}"
        );
        assert!(
            exclusive_src.contains("transmute_copy::<i64, crate::gc_roots::RootScope>(&__w)"),
            "{exclusive_src}"
        );
        assert!(exclusive_src.contains("&mut __scalar_0"), "{exclusive_src}");
        assert!(
            !exclusive_src.contains("JitWordArg::from_reg(a0)"),
            "{exclusive_src}"
        );
    }

    #[test]
    fn borrowed_scalar_adt_gc_payload_rebuilds_from_the_pinned_word() {
        let mut target = public_target(
            "pyre_object::dictmultiobject::index_of_with_hash",
            "w>w",
            vec![TyShape::BorrowedScalarAdt {
                mutable: false,
                path: "pyre_object::dictmultiobject::ObjectKey".to_string(),
            }],
            TyShape::Int {
                signed: false,
                bits: 64,
                pointer_sized: true,
            },
        );
        target.lowered = Some(LoweredSignature {
            args: vec!['r'],
            result: 'i',
            exception_transformed: false,
            source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
        });
        let src = emit_plan(
            &target,
            "::pyre_object::dictmultiobject::index_of_with_hash",
            "pyre_object",
            &[],
        );
        let pin = src
            .find("pin_roots")
            .unwrap_or_else(|| panic!("pin_roots in {src}"));
        let reload = src
            .find("shadow_stack_get")
            .unwrap_or_else(|| panic!("shadow_stack_get in {src}"));
        let rebuild = src
            .find("transmute_copy::<i64, crate::dictmultiobject::ObjectKey>(&__w)")
            .unwrap_or_else(|| panic!("transmute_copy from pinned word in {src}"));
        assert!(reload > pin, "{src}");
        assert!(rebuild > reload, "{src}");
        assert!(src.contains("let __w: i64 = a0;"), "{src}");
        assert!(src.contains("&__scalar_0"), "{src}");
        assert!(!src.contains("JitWordArg::from_reg(a0)"), "{src}");
        assert!(src.contains("cfg!(target_endian = \"little\")"), "{src}");
    }

    #[test]
    fn borrowed_primitive_scalar_rebuilds_directly_from_reg() {
        let mut target = public_target(
            "pyre_object::rordereddict::RDict::lookup_for_store",
            "ww>w",
            vec![
                TyShape::BorrowedScalarAdt {
                    mutable: false,
                    path: "i64".to_string(),
                },
                TyShape::BorrowedScalarAdt {
                    mutable: true,
                    path: "bool".to_string(),
                },
            ],
            TyShape::Int {
                signed: false,
                bits: 64,
                pointer_sized: false,
            },
        );
        target.lowered = Some(LoweredSignature {
            args: vec!['i', 'i'],
            result: 'i',
            exception_transformed: false,
            source_params: Some(vec![
                SourceParamSlot::Word { class: 'i' },
                SourceParamSlot::Word { class: 'i' },
            ]),
        });
        let src = emit_plan(
            &target,
            "::pyre_object::rordereddict::RDict::lookup_for_store::<i64>",
            "pyre_object",
            &[],
        );
        assert!(
            src.contains("::core::mem::ManuallyDrop::new(a0 as i64)"),
            "{src}"
        );
        assert!(src.contains("&__scalar_0"), "{src}");
        assert!(
            src.contains("let mut __scalar_1 = ::core::mem::ManuallyDrop::new(a1 != 0);"),
            "{src}"
        );
        assert!(src.contains("&mut __scalar_1"), "{src}");
        assert!(!src.contains("JitWordArg::from_reg(a0)"), "{src}");
        assert!(!src.contains("transmute_copy"), "{src}");
    }

    #[test]
    fn frame_anchor_ref_reconstructs_from_the_frame_word() {
        let recv = TyShape::Ref {
            mutable: false,
            sized: true,
            pointee: Box::new(adt_ty("pyre_interpreter::eval::FrameAnchor")),
        };
        let target = SymbolicFnaddrTarget {
            path: "pyre_interpreter::eval::push_anchored".to_string(),
            abi: Some("w>v".to_string()),
            lowered: Some(LoweredSignature {
                args: vec!['r'],
                result: 'v',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Receiver { class: 'r' }]),
            }),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: true,
                is_generic: false,
                is_method: true,
                is_unsafe: false,
                inputs: vec![recv],
                inputs_copy: Vec::new(),
                output: TyShape::Unit,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: Some("pyre/pyre-interpreter/src/eval.rs".to_string()),
                owner_module_path: Some(vec!["pyre_interpreter".to_string(), "eval".to_string()]),
                registered_external: false,
                registered_external_owner: None,
                leaves_caller_roots: false,
            }),
            decl_path: Some("pyre_interpreter::eval::push_anchored".to_string()),
            ..Default::default()
        };
        let src = emit_adapter_source(
            &target,
            "<crate::pyframe::PyFrame as crate::shared_opcode::SharedOpcodeHandler>::push_anchored",
            "pyre_interpreter",
            &[],
        );
        assert!(
            src.contains("FrameAnchor>::from_raw(a0 as usize as *mut _)"),
            "{src}"
        );
        assert!(src.contains("&__anchor_0"), "{src}");
        assert!(!src.contains("JitWordArg::from_reg(a0)"), "{src}");
    }

    #[test]
    fn tagged_option_raw_ptr_adapter_plan_rejects_word_abi() {
        for (path, sig, err) in [
            ("pyre_interpreter::takes_tagged_option", "ww>v", "arity"),
            (
                "pyre_interpreter::takes_tagged_option_one_word",
                "w>v",
                "arg-shape",
            ),
        ] {
            let opt = TyShape::Adt {
                path: "core::option::Option".to_string(),
                args: vec![word_ptr()],
                unsized_pointee_field: false,
            };
            let target = public_target(path, sig, vec![opt], TyShape::Unit);
            assert_eq!(plan_adapter(&target), Err(err), "{path}");
        }
    }

    #[test]
    fn owned_string_argument_is_moved_out_of_its_raw_header() {
        let emit = |wtf8: bool| {
            let mut out = String::new();
            emit_conversion_binding(
                &mut out,
                &ArgConversion::OwnedStr { wtf8 },
                0,
                "pyre_interpreter",
                "__fnaddr_a0",
                "",
                false,
            );
            out
        };
        let string_src = emit(false);
        assert!(
            string_src.contains("::core::ptr::read(a0 as usize as *const ::std::string::String)"),
            "{string_src}"
        );
        assert!(string_src.contains("raw_free(a0 as usize)"), "{string_src}");
        assert!(!string_src.contains("rstr_payload(a0)"), "{string_src}");
        let wtf8_src = emit(true);
        assert!(wtf8_src.contains("rstr_payload(a0)"), "{wtf8_src}");
        assert!(!wtf8_src.contains("raw_free"), "{wtf8_src}");
    }

    #[test]
    fn owned_word_vec_result_emits_native_header_conversion() {
        let target = public_target(
            "pyre_interpreter::native_slice_copy",
            "w>w",
            vec![shared_slice(word_ptr())],
            TyShape::Adt {
                path: "alloc::vec::Vec".into(),
                args: vec![word_ptr()],
                unsized_pointee_field: false,
            },
        );
        assert_eq!(plan_adapter(&target), Err("ret-shape"));
    }

    #[test]
    fn cfg_before_mod_reads_pyre_module_init_macro() {
        let src = r#"
#[cfg(not(target_arch = "wasm32"))]
crate::pyre_module_init!(interp_posix);

#[cfg(all(target_arch = "wasm32", feature = "host_env"))]
crate::pyre_module_init!(interp_posix_wasm);
"#;
        assert_eq!(
            cfg_before_mod(src, "interp_posix", ModForm::File),
            vec!["not(target_arch = \"wasm32\")".to_string()]
        );
        assert_eq!(
            cfg_before_mod(src, "interp_posix_wasm", ModForm::File),
            vec!["all(target_arch = \"wasm32\", feature = \"host_env\")".to_string()]
        );
    }

    #[test]
    fn cfg_before_mod_joins_a_multi_line_cfg() {
        let src = r#"
pub mod builtins;
#[cfg(all(
    feature = "cpyext",
    not(feature = "sandbox"),
    any(target_os = "macos", target_os = "linux")
))]
pub mod cpyext;
"#;
        assert_eq!(
            cfg_before_mod(src, "cpyext", ModForm::File),
            vec![
                "all( feature = \"cpyext\", not(feature = \"sandbox\"), \
                 any(target_os = \"macos\", target_os = \"linux\") )"
                    .to_string()
            ]
        );
        assert!(cfg_before_mod(src, "builtins", ModForm::File).is_empty());
    }

    #[test]
    fn rtyped_instance_adapter_and_row_have_no_pointer_width_cfg() {
        let layouts = object_key_layouts();
        let rtyped = object_key_arg_target();
        let plain = public_target(
            "pyre_object::intobject::is_int",
            "w>w",
            vec![word_ptr()],
            TyShape::Int {
                signed: true,
                bits: 64,
                pointer_sized: false,
            },
        );
        let rtyped_plan = plan_adapter(&rtyped).expect("rtyped plan");
        let plain_plan = plan_adapter(&plain).expect("plain plan");
        let empty: &[String] = &[];
        let cells_r = vec![false; rtyped_plan.args.len()];
        let cells_p = vec![false; plain_plan.args.len()];
        let rtyped_selected = SelectedAdapter {
            native_entry: false,
            index: 1,
            path: &rtyped.path,
            rust_path: "super::insert_key".to_string(),
            plan: rtyped_plan,
            crate_head: "pyre_object",
            cargo_dir: "pyre-object",
            owner_source_file: std::borrow::Cow::Borrowed(
                "pyre/pyre-object/src/dictmultiobject.rs",
            ),
            owner_module: Vec::new(),
            file_module: Vec::new(),
            instance_args: empty,
            layouts: &layouts,
            cells: cells_r,
            leaves_caller_roots: false,
            interior_args: &[],
            calls_fn_ptr: false,
        };
        let plain_selected = SelectedAdapter {
            native_entry: false,
            index: 2,
            path: &plain.path,
            rust_path: "super::is_int".to_string(),
            plan: plain_plan,
            crate_head: "pyre_object",
            cargo_dir: "pyre-object",
            owner_source_file: std::borrow::Cow::Borrowed("pyre/pyre-object/src/intobject.rs"),
            owner_module: Vec::new(),
            file_module: Vec::new(),
            instance_args: empty,
            layouts: &layouts,
            cells: cells_p,
            leaves_caller_roots: false,
            interior_args: &[],
            calls_fn_ptr: false,
        };
        let mut out = String::new();
        emit_adapter(&mut out, &rtyped_selected);
        emit_adapter(&mut out, &plain_selected);
        emit_rows_static(&mut out, &[&rtyped_selected, &plain_selected]);
        assert!(out.contains(
            "#[inline(never)]\n#[allow(unused_unsafe, clippy::all)]\npub extern \"C\" fn __gen_fnaddr_adapter_1"
        ));
        assert!(out.contains(
            "#[inline(never)]\n#[allow(unused_unsafe, clippy::all)]\npub extern \"C\" fn __gen_fnaddr_adapter_2"
        ));
        assert!(out.contains(&format!("    (\"{}\"", rtyped.path)));
        assert!(out.contains("    (\"pyre_object::intobject::is_int\""));
        assert!(
            !out.contains("target_pointer_width"),
            "RtypedInstance adapter must publish on wasm32: {out}"
        );
    }

    #[test]
    fn windows_backslash_owner_source_file_selects_and_emits_adapter() {
        assert_eq!(
            file_module_path("pyre\\pyre-interpreter\\src\\opcode_ops.rs"),
            Some((
                "pyre-interpreter",
                vec!["pyre_interpreter".to_string(), "opcode_ops".to_string()],
            ))
        );
        let mut target = public_target(
            "pyre_object::lltype::typeid_win_path",
            "w>w",
            vec![TyShape::Int {
                signed: false,
                bits: 64,
                pointer_sized: false,
            }],
            TyShape::Int {
                signed: false,
                bits: 64,
                pointer_sized: false,
            },
        );
        target.identity.owner_source_file = Some("pyre\\pyre-object\\src\\lltype.rs".to_string());
        target.identity.owner_module_path =
            Some(vec!["pyre_object".to_string(), "lltype".to_string()]);
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let repo = PathBuf::from(format!("{manifest_dir}/../.."));
        let selected = match select_target(0, &target, &repo, &BTreeSet::new(), &[]) {
            Ok(selected) => selected,
            Err(skip) => panic!(
                "Windows backslash owner_source_file should select, skipped: {} ({:?})",
                skip.reason, skip.detail
            ),
        };
        assert_eq!(
            selected.owner_source_file.as_ref(),
            "pyre/pyre-object/src/lltype.rs"
        );
        assert_eq!(selected.file_module, ["pyre_object", "lltype"]);
    }

    fn registered_external_target(
        path: &str,
        inputs: Vec<TyShape>,
        output: TyShape,
        registered: bool,
    ) -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: path.to_string(),
            abi: Some("w>w".to_string()),
            exception_transformed: false,
            decl: Some(SymbolicTargetDecl {
                public: true,
                is_local: false,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                inputs,
                inputs_copy: Vec::new(),
                output,
                impl_self_ty: None,
                impl_trait: None,
                impl_type_argc: 0,
                owner_source_file: None,
                owner_module_path: None,
                registered_external: registered,
                registered_external_owner: registered.then(|| "pyre_interpreter".to_string()),
                leaves_caller_roots: false,
            }),
            decl_path: Some(path.to_string()),
            cell_args: Vec::new(),
            ..Default::default()
        }
    }

    fn select_registered(target: &SymbolicFnaddrTarget) -> Result<SelectedAdapter<'_>, Skip> {
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let repo = PathBuf::from(format!("{manifest_dir}/../.."));
        select_target(0, target, &repo, &BTreeSet::new(), &[])
    }

    #[test]
    fn registered_external_char_to_bool_selects_owner_crate_root() {
        let target = registered_external_target(
            "rustpython_unicode::classify::is_decimal",
            vec![TyShape::Char],
            TyShape::Bool,
            true,
        );
        let selected = match select_registered(&target) {
            Ok(selected) => selected,
            Err(skip) => panic!(
                "registered external should select, skipped: {} ({:?})",
                skip.reason, skip.detail
            ),
        };
        assert_eq!(selected.crate_head, "pyre_interpreter");
        assert_eq!(selected.cargo_dir, "pyre-interpreter");
        assert_eq!(selected.owner_module, ["pyre_interpreter"]);
        assert_eq!(
            selected.owner_source_file.as_ref(),
            "pyre/pyre-interpreter/src/lib.rs"
        );
        assert_eq!(
            selected.rust_path,
            "::rustpython_unicode::classify::is_decimal"
        );
        let mut src = String::new();
        emit_adapter(&mut src, &selected);
        assert!(
            src.contains("::rustpython_unicode::classify::is_decimal("),
            "{src}"
        );
    }

    /// A function's own entry is published as the function, not an adapter.
    #[test]
    fn native_entry_row_names_the_function_itself() {
        let mut target = registered_external_target(
            "rustpython_unicode::classify::is_decimal",
            vec![TyShape::Char],
            TyShape::Bool,
            true,
        );
        target.native_entry = true;
        let Ok(selected) = select_registered(&target) else {
            panic!("registered external should select");
        };
        let mut src = String::new();
        emit_adapter(&mut src, &selected);
        assert_eq!(src, "");
        emit_rows_static(&mut src, &[&selected]);
        assert!(
            src.contains(
                "(\"rustpython_unicode::classify::is_decimal$native\", FnAddr(::rustpython_unicode::classify::is_decimal as *const ()), FnAddr(::rustpython_unicode::classify::is_decimal as *const ())),"
            ),
            "{src}"
        );
    }

    #[test]
    fn unmarked_foreign_char_to_bool_skips_not_local() {
        let target = registered_external_target(
            "rustpython_unicode::classify::is_decimal",
            vec![TyShape::Char],
            TyShape::Bool,
            false,
        );
        match select_registered(&target) {
            Err(skip) => assert_eq!(skip.reason, "not-local"),
            Ok(selected) => panic!(
                "unmarked foreign should skip, selected {}",
                selected.rust_path
            ),
        }
    }

    #[test]
    fn registered_external_char_to_char_selects_owner_crate_root() {
        let target = registered_external_target(
            "rustpython_unicode::case::simple_lowercase",
            vec![TyShape::Char],
            TyShape::Char,
            true,
        );
        let selected = match select_registered(&target) {
            Ok(selected) => selected,
            Err(skip) => panic!(
                "registered external should select, skipped: {} ({:?})",
                skip.reason, skip.detail
            ),
        };
        assert_eq!(selected.crate_head, "pyre_interpreter");
        assert_eq!(selected.cargo_dir, "pyre-interpreter");
        assert_eq!(
            selected.rust_path,
            "::rustpython_unicode::case::simple_lowercase"
        );
        let mut src = String::new();
        emit_adapter(&mut src, &selected);
        assert!(
            src.contains("::rustpython_unicode::case::simple_lowercase("),
            "{src}"
        );
    }
}
