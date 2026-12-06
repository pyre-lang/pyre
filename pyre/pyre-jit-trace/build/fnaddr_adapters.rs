//! Build-time word-ABI adapters for symbolic residual callees.
//!
//! RPython analog: `rtyper.py` `getfunctionptr(graph)` — one compiled C
//! function per nameable graph. Each selected `SymbolicFnaddrTarget` becomes
//! an `extern "C"` trampoline that rebuilds typed arguments from registers
//! (`JitWordArg`) and converts the result back (`JitWordRet`).

use std::fmt::Write as _;

use majit_translate::pipeline::{SymbolicFnaddrTarget, SymbolicTargetDecl, TyShape};

/// Charon `item_meta.name_path()` for these ADTs, taken from the live
/// TypeDecl name arrays in `target/llbc/{pyre-object,pyre-interpreter}.ullbc`.
const RESULT_PATH: &str = "core::result::Result";
const OPTION_PATH: &str = "core::option::Option";
const NONNULL_PATH: &str = "core::ptr::non_null::NonNull";
const PYERROR_PATH: &str = "pyre_interpreter::error::PyError";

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

/// `calldescr_abi_for_path`: argument chars, `>`, result char (`w`/`f`/`v`).
fn parse_abi(abi: &str) -> Option<(&str, char)> {
    let (args, rest) = abi.split_once('>')?;
    let mut chars = rest.chars();
    let result = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    if !matches!(result, 'w' | 'f' | 'v') {
        return None;
    }
    if !args.chars().all(|c| matches!(c, 'w' | 'f')) {
        return None;
    }
    Some((args, result))
}

fn is_nonnull_adt(ty: &TyShape) -> bool {
    matches!(ty,
        TyShape::Adt { path, args }
            if path == NONNULL_PATH
                && args.len() == 1
                && !matches!(args.first(), Some(TyShape::Other)))
}

fn is_option_nonnull(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt { path, args } if path == OPTION_PATH && args.len() == 1 => {
            is_nonnull_adt(&args[0])
        }
        _ => false,
    }
}

fn is_result_adt(ty: &TyShape) -> Option<(&TyShape, &TyShape)> {
    match ty {
        TyShape::Adt { path, args } if path == RESULT_PATH && args.len() == 2 => {
            Some((&args[0], &args[1]))
        }
        _ => None,
    }
}

fn is_pyerror_adt(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Adt { path, .. } if path == PYERROR_PATH)
}

fn pyerror_ref_mutability(ty: &TyShape) -> Option<bool> {
    match ty {
        TyShape::Ref {
            mutable, pointee, ..
        } if is_pyerror_adt(pointee) => Some(*mutable),
        _ => None,
    }
}

fn shape_fits_word(ty: &TyShape) -> bool {
    match ty {
        TyShape::Bool | TyShape::Char => true,
        TyShape::Int { bits, .. } => *bits <= 64,
        TyShape::RawPtr { sized: true, .. } => true,
        TyShape::Ref { sized: true, .. } => true,
        TyShape::BorrowedScalarAdt { .. } => true,
        _ => is_nonnull_adt(ty) || is_option_nonnull(ty),
    }
}

/// `&T` whose register is T's one stored word (`tyref_is_borrowed_rootscope_word`).
fn borrowed_scalar_adt(ty: &TyShape) -> Option<(bool, &str)> {
    match ty {
        TyShape::BorrowedScalarAdt { mutable, path } => Some((*mutable, path.as_str())),
        _ => None,
    }
}

/// One machine-word slice item: a thin pointer.
///
/// Integer items are excluded: the one-Ref-word array is the object-pointer
/// GcArray, and an integer slice is not known to share that layout (`&[u8]`
/// is the pair-slice arity skip).
fn shape_is_machine_word_item(ty: &TyShape) -> bool {
    match ty {
        TyShape::RawPtr { sized: true, .. } => true,
        TyShape::Ref { sized: true, .. } => true,
        _ => is_nonnull_adt(ty) || is_option_nonnull(ty),
    }
}

/// Shared `&[T]` whose item is one ABI word: the one-Ref-word object GcArray
/// (`tyref_is_object_pointer_gcarray_slice` / `gcarray_from_pyobject_vec`).
fn is_word_slice_param(ty: &TyShape) -> bool {
    match ty {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee,
        } => match pointee.as_ref() {
            TyShape::Slice { item } => shape_is_machine_word_item(item),
            _ => false,
        },
        _ => false,
    }
}

fn shape_fits_abi_arg(ty: &TyShape, abi: char) -> bool {
    match abi {
        'w' => shape_fits_word(ty) || is_word_slice_param(ty),
        'f' => matches!(ty, TyShape::Float { bits: 64 }),
        _ => false,
    }
}

fn shape_fits_abi_ret(ty: &TyShape, abi: char) -> bool {
    match abi {
        'v' => matches!(ty, TyShape::Unit),
        'w' => shape_fits_word(ty) || is_pyerror_adt(ty),
        'f' => matches!(ty, TyShape::Float { bits: 64 }),
        _ => false,
    }
}

fn crate_head(path: &str) -> Option<&str> {
    let head = path.split("::").next().filter(|s| !s.is_empty())?;
    Some(head)
}

fn rust_path_from_canonical(path: &str) -> Option<String> {
    if path.is_empty() {
        return None;
    }
    let mut out = String::from("::");
    for (i, seg) in path.split("::").enumerate() {
        if seg.contains('<') || seg.contains('{') || seg.contains('#') || seg.contains(' ') {
            return None;
        }
        // Private `mod` segments Charon keeps in `name_path`. The parent
        // `pub use`s them, so `::crate::mod::imp::f` is not nameable from
        // another crate even though `f` is `pub`.
        if matches!(seg, "imp" | "posix" | "winsock") {
            return None;
        }
        if seg.is_empty()
            || !seg
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            || !seg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return None;
        }
        if i > 0 {
            out.push_str("::");
        }
        if is_rust_keyword(seg) {
            out.push_str("r#");
        }
        out.push_str(seg);
    }
    Some(out)
}

struct SelectedAdapter<'a> {
    index: usize,
    path: &'a str,
    rust_path: String,
    arg_abi: &'a str,
    result_abi: char,
    handle_refs: Vec<Option<bool>>,
    inputs: &'a [TyShape],
}

fn select_target<'a>(
    index: usize,
    target: &'a SymbolicFnaddrTarget,
) -> Result<SelectedAdapter<'a>, &'static str> {
    let Some(abi) = target.abi.as_deref() else {
        return Err("no-abi");
    };
    let Some((arg_abi, result_abi)) = parse_abi(abi) else {
        return Err("no-abi");
    };
    let Some(decl) = target.decl.as_ref() else {
        return Err("no-decl");
    };
    if !decl.public {
        return Err("not-public");
    }
    if !decl.is_local {
        return Err("not-local");
    }
    if decl.is_generic {
        return Err("generic");
    }
    let rust_decl_path = target.decl_path.as_deref().unwrap_or(&target.path);
    let Some(head) = crate_head(rust_decl_path) else {
        return Err("crate");
    };
    if !ALLOWED_CRATES.contains(&head) {
        return Err("crate");
    }
    if decl.inputs.len() != arg_abi.len() {
        return Err("arity");
    }
    for (ty, abi_char) in decl.inputs.iter().zip(arg_abi.chars()) {
        if !shape_fits_abi_arg(ty, abi_char) {
            return Err("arg-shape");
        }
        if let Some((_, path)) = borrowed_scalar_adt(ty)
            && rust_path_from_canonical(path).is_none()
        {
            return Err("arg-shape");
        }
    }
    if !ret_shape_ok(decl, target.exception_transformed, result_abi) {
        return Err("ret-shape");
    }
    let Some(rust_path) = rust_path_from_canonical(rust_decl_path) else {
        return Err("path");
    };
    Ok(SelectedAdapter {
        index,
        path: &target.path,
        rust_path,
        arg_abi,
        result_abi,
        handle_refs: decl.inputs.iter().map(pyerror_ref_mutability).collect(),
        inputs: &decl.inputs,
    })
}

fn ret_shape_ok(decl: &SymbolicTargetDecl, exception_transformed: bool, result_abi: char) -> bool {
    let mut ret = &decl.output;
    if exception_transformed {
        let Some((ok, err)) = is_result_adt(ret) else {
            return false;
        };
        if !is_pyerror_adt(err) {
            return false;
        }
        ret = ok;
    } else if is_result_adt(ret).is_some() {
        return false;
    }
    shape_fits_abi_ret(ret, result_abi)
}

fn emit_adapter(out: &mut String, adapter: &SelectedAdapter<'_>) {
    out.push_str("#[allow(unused_unsafe, clippy::all)]\n");
    out.push_str("pub extern \"C\" fn __gen_fnaddr_adapter_");
    let _ = write!(out, "{}", adapter.index);
    out.push('(');
    for (i, abi_char) in adapter.arg_abi.chars().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let ty = match abi_char {
            'f' => "f64",
            _ => "i64",
        };
        let _ = write!(out, "a{i}: {ty}");
    }
    match adapter.result_abi {
        'w' => out.push_str(") -> i64 {\n"),
        'f' => out.push_str(") -> f64 {\n"),
        _ => out.push_str(") {\n"),
    }
    out.push_str("    ::pyre_interpreter::jit_word_adapter::JitWordRet::into_reg(unsafe {\n");
    // Word-item `&[T]` is one GcArray Ref word. Copy into a local Vec so
    // the callee sees non-moving memory (`gcarray_copy_items`).
    for (i, ty) in adapter.inputs.iter().enumerate() {
        if is_word_slice_param(ty) {
            let _ = write!(
                out,
                "        let __gcarray_{i} = ::pyre_interpreter::jit_word_adapter::gcarray_copy_items(a{i});\n"
            );
        } else if borrowed_scalar_adt(ty).is_some() {
            // The register is the payload word, not an address of a slot.
            // A local `usize` viewed as `repr(transparent)` T is borrowed for
            // the call; an owned T would run Drop and rewind the shadow stack.
            let _ = write!(out, "        let mut __word_{i} = a{i} as usize;\n");
        }
    }
    out.push_str("        ");
    out.push_str(&adapter.rust_path);
    out.push('(');
    if adapter.arg_abi.is_empty() {
        out.push(')');
    } else {
        out.push('\n');
        for (i, ty) in adapter.inputs.iter().enumerate() {
            if is_word_slice_param(ty) {
                let _ = write!(out, "            &__gcarray_{i}[..],\n");
            } else if let Some((mutable, path)) = borrowed_scalar_adt(ty) {
                let rust_ty = rust_path_from_canonical(path)
                    .expect("borrowed scalar ADT path checked in select_target");
                if mutable {
                    let _ = write!(
                        out,
                        "            __borrow_scalar_word_mut::<{rust_ty}>(&mut __word_{i}),\n"
                    );
                } else {
                    let _ = write!(
                        out,
                        "            __borrow_scalar_word::<{rust_ty}>(&__word_{i}),\n"
                    );
                }
            } else {
                // A `&PyError` parameter borrows a handle rebuilt from the word (`JitWordArg for PyError`).
                match adapter.handle_refs.get(i) {
                    Some(&Some(true)) => out.push_str("            &mut "),
                    Some(&Some(false)) => out.push_str("            &"),
                    _ => out.push_str("            "),
                }
                out.push_str(
                    "unsafe { ::pyre_interpreter::jit_word_adapter::JitWordArg::from_reg(a",
                );
                let _ = write!(out, "{i}) }},\n");
            }
        }
        out.push_str("        )");
    }
    out.push_str("\n    })\n}\n\n");
}

fn any_borrowed_scalar_adt(selected: &[SelectedAdapter<'_>]) -> bool {
    selected.iter().any(|adapter| {
        adapter
            .inputs
            .iter()
            .any(|ty| borrowed_scalar_adt(ty).is_some())
    })
}

fn emit_scalar_word_helpers(out: &mut String) {
    // `tyref_is_borrowed_rootscope_word`: the residual register is T's one
    // stored word. T is `repr(transparent)` over `usize` (`RootScope.save_point`).
    out.push_str(
        r#"unsafe fn __borrow_scalar_word<T>(word: &usize) -> &T {
    debug_assert_eq!(::core::mem::size_of::<T>(), ::core::mem::size_of::<usize>());
    debug_assert_eq!(::core::mem::align_of::<T>(), ::core::mem::align_of::<usize>());
    &*(word as *const usize as *const T)
}

unsafe fn __borrow_scalar_word_mut<T>(word: &mut usize) -> &mut T {
    debug_assert_eq!(::core::mem::size_of::<T>(), ::core::mem::size_of::<usize>());
    debug_assert_eq!(::core::mem::align_of::<T>(), ::core::mem::align_of::<usize>());
    &mut *(word as *mut usize as *mut T)
}

"#,
    );
}

fn emit_table(out: &mut String, selected: &[SelectedAdapter<'_>]) {
    out.push_str("pub fn generated_fnaddr_adapters() -> Vec<(&'static str, i64)> {\n");
    out.push_str("    let mut rows = Vec::new();\n");
    for adapter in selected {
        out.push_str("    rows.push((\"");
        out.push_str(adapter.path);
        out.push_str("\", __gen_fnaddr_adapter_");
        let _ = write!(out, "{} as *const () as usize as i64));\n", adapter.index);
    }
    out.push_str("    rows\n}\n");
}

fn format_skip_counts(counts: &[usize]) -> String {
    let mut parts = Vec::new();
    for (reason, count) in SKIP_REASONS.iter().zip(counts.iter()) {
        if *count > 0 {
            parts.push(format!("{reason}={count}"));
        }
    }
    parts.join(" ")
}

/// Write `OUT_DIR/generated_fnaddr_adapters.rs` and a skip summary.
pub fn write_generated_fnaddr_adapters(out_dir: &str, targets: &[SymbolicFnaddrTarget]) {
    let mut skip_counts = vec![0usize; SKIP_REASONS.len()];
    let mut skipped_lines = Vec::new();
    let mut selected = Vec::new();
    // rtyper RPythonTyper.getcallable / codewriter
    // CallControl.get_jitcode_calldescr publish the graph's callable.
    // The translator supplies target declarations on cross builds, so an
    // absent target function reaches select_target with decl=None.
    for (index, fn_target) in targets.iter().enumerate() {
        match select_target(index, fn_target) {
            Ok(adapter) => selected.push(adapter),
            Err(reason) => {
                skip_counts[skip_index(reason)] += 1;
                skipped_lines.push(format!("{} {reason}", fn_target.path));
            }
        }
    }

    let mut src = String::new();
    src.push_str("// @generated by pyre-jit-trace/build/fnaddr_adapters.rs. Do not edit.\n\n");
    if any_borrowed_scalar_adt(&selected) {
        emit_scalar_word_helpers(&mut src);
    }
    for adapter in &selected {
        emit_adapter(&mut src, adapter);
    }
    emit_table(&mut src, &selected);

    std::fs::write(format!("{out_dir}/generated_fnaddr_adapters.rs"), src).unwrap();

    let emitted = selected.len();
    let skipped = skipped_lines.len();
    let reasons = format_skip_counts(&skip_counts);
    let summary = format!(
        "[pyre-jit-trace build.rs] generated fnaddr adapters: {emitted} emitted, {skipped} skipped ({reasons})"
    );
    eprintln!("{summary}");

    let mut summary_txt = String::new();
    summary_txt.push_str(&summary);
    summary_txt.push('\n');
    for line in &skipped_lines {
        summary_txt.push_str(line);
        summary_txt.push('\n');
    }
    std::fs::write(
        format!("{out_dir}/generated_fnaddr_adapters.summary.txt"),
        summary_txt,
    )
    .unwrap();
}
