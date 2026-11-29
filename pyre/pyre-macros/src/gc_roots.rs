//! Product-time GC root insertion, analogue of
//! `BaseFrameworkGCTransformer.gct_direct_call`.
//!
//! `CodeWriter.make_jitcodes` runs on the un-gctransformed graphs. When
//! `pyre-macros` itself was compiled with `MAJIT_LLBC_EXTRACTION` set, this
//! attribute leaves each body unchanged and adds `#[doc = " gc_roots"]` so
//! Charon's ULLBC still records which functions the product would wrap.

use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::parse_quote;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::visit_mut::{self, VisitMut};
use syn::{
    Block, Expr, FnArg, ImplItem, Item, ItemFn, ItemImpl, Local, Pat, PatIdent, Signature, Type,
};

const EXTRACTION: Option<&str> = option_env!("MAJIT_LLBC_EXTRACTION");

/// Doc-comment text Charon records as `{"DocComment": " gc_roots"}`.
const MARKER_DOC: &str = " gc_roots";

pub(crate) fn extraction_is_on() -> bool {
    EXTRACTION.is_some()
}

/// Extraction-mode expansion: keep bodies byte-identical and mark each
/// rewritten fn so the ULLBC gate can see `#[gc_roots]` without the
/// `with_roots!` brackets.
pub fn mark_extraction(item: Item) -> syn::Result<TokenStream> {
    match item {
        Item::Fn(mut func) => {
            prepend_marker_doc(&mut func.attrs);
            Ok(quote! { #func })
        }
        Item::Impl(mut imp) => {
            for item in &mut imp.items {
                if let ImplItem::Fn(method) = item {
                    prepend_marker_doc(&mut method.attrs);
                }
            }
            Ok(quote! { #imp })
        }
        other => Err(syn::Error::new_spanned(
            other,
            "#[gc_roots] applies to a free fn or an impl block",
        )),
    }
}

fn prepend_marker_doc(attrs: &mut Vec<syn::Attribute>) {
    if attrs.iter().any(is_marker_doc) {
        return;
    }
    attrs.insert(0, parse_quote!(#[doc = " gc_roots"]));
}

fn is_marker_doc(attr: &syn::Attribute) -> bool {
    if !attr.path().is_ident("doc") {
        return false;
    }
    let syn::Meta::NameValue(nv) = &attr.meta else {
        return false;
    };
    let syn::Expr::Lit(syn::ExprLit {
        lit: syn::Lit::Str(s),
        ..
    }) = &nv.value
    else {
        return false;
    };
    s.value() == MARKER_DOC
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct TableRow {
    pub file: String,
    pub func: String,
    pub func_key: String,
    pub fn_ident: String,
    pub impl_self: Option<String>,
    pub segment: String,
    pub ordinal: usize,
    pub segment_calls: usize,
    pub live: Vec<String>,
    pub line: u32,
    pub col: u32,
}

pub(crate) fn expand_item(item: Item) -> syn::Result<TokenStream> {
    let rows = load_table()?;
    let rewritten = match item {
        Item::Fn(func) => rewrite_fn(func, rows)?,
        Item::Impl(imp) => rewrite_impl(imp, rows)?,
        other => {
            return Err(syn::Error::new_spanned(
                other,
                "#[gc_roots] applies to a free fn or an impl block",
            ));
        }
    };
    let watch = table_watch_const();
    Ok(quote! {
        #watch
        #rewritten
    })
}

/// Watch the crate's `gc-roots.table.json` so cargo rebuilds when it changes.
/// Extraction never compiles this include: `#[gc_roots]` marks the item with
/// `#[doc = " gc_roots"]` when `pyre-macros` was built with
/// `MAJIT_LLBC_EXTRACTION`, so `CodeWriter.make_jitcodes` still sees the
/// unbracketed body.
fn table_watch_const() -> TokenStream {
    quote! {
        const _: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/gc-roots.table.json"));
    }
}

/// Rewrite a free `fn` against already-parsed table rows.
pub fn rewrite_fn(func: ItemFn, rows: &[TableRow]) -> syn::Result<TokenStream> {
    let ident = func.sig.ident.to_string();
    let loc = fn_loc(func.span());
    let matched: Vec<&TableRow> = rows
        .iter()
        .filter(|row| row_matches(row, &ident, None, &loc))
        .collect();
    let err_span = func.sig.ident.span();
    let mut func = func;
    apply_body(&mut func.sig, &mut func.block, &matched, err_span)?;
    Ok(quote! { #func })
}

/// Rewrite each method of an `impl` against already-parsed table rows.
pub fn rewrite_impl(imp: ItemImpl, rows: &[TableRow]) -> syn::Result<TokenStream> {
    let self_name = impl_self_name(&imp.self_ty);
    let self_name = self_name.as_deref();
    let mut owners: Vec<Vec<String>> = vec![Vec::new(); rows.len()];
    for item in &imp.items {
        let ImplItem::Fn(method) = item else {
            continue;
        };
        let ident = method.sig.ident.to_string();
        let loc = fn_loc(method.span());
        for (index, row) in rows.iter().enumerate() {
            if row_matches(row, &ident, self_name, &loc) {
                owners[index].push(ident.clone());
            }
        }
    }
    for (index, names) in owners.iter().enumerate() {
        if names.len() > 1 {
            return Err(syn::Error::new_spanned(
                &imp,
                format!(
                    "gc_roots table row {} matches both {} and {}",
                    rows[index].func_key, names[0], names[1]
                ),
            ));
        }
    }
    let mut imp = imp;
    for item in &mut imp.items {
        let ImplItem::Fn(method) = item else {
            continue;
        };
        let ident = method.sig.ident.to_string();
        let loc = fn_loc(method.span());
        let matched: Vec<&TableRow> = rows
            .iter()
            .filter(|row| row_matches(row, &ident, self_name, &loc))
            .collect();
        let err_span = method.sig.ident.span();
        apply_body(&mut method.sig, &mut method.block, &matched, err_span)?;
    }
    Ok(quote! { #imp })
}

struct FnLoc {
    local_file: Option<String>,
    start_line: u32,
    end_line: u32,
}

fn fn_loc(span: Span) -> FnLoc {
    let (start_line, end_line) = span_line_range(span);
    let local_file = local_file_of(span).map(|path| path.replace('\\', "/"));
    FnLoc {
        local_file,
        start_line,
        end_line,
    }
}

fn row_matches(row: &TableRow, fn_ident: &str, impl_self: Option<&str>, loc: &FnLoc) -> bool {
    if row.fn_ident != fn_ident {
        return false;
    }
    if row.impl_self.as_deref() != impl_self {
        return false;
    }
    if let Some(file) = &loc.local_file
        && !file_is_suffix(file, &row.file)
    {
        return false;
    }
    if (loc.start_line != 0 || loc.end_line != 0)
        && (row.line < loc.start_line || row.line > loc.end_line)
    {
        return false;
    }
    true
}

fn file_is_suffix(local_file: &str, row_file: &str) -> bool {
    if row_file.is_empty() {
        return true;
    }
    let row = row_file.replace('\\', "/");
    local_file == row || local_file.ends_with(&row)
}

fn impl_self_name(ty: &Type) -> Option<String> {
    match ty {
        Type::Group(group) => impl_self_name(&group.elem),
        Type::Paren(paren) => impl_self_name(&paren.elem),
        Type::Reference(reference) => impl_self_name(&reference.elem),
        Type::Path(path) => path
            .path
            .segments
            .last()
            .map(|segment| segment.ident.to_string()),
        _ => None,
    }
}

fn apply_body(
    sig: &mut Signature,
    block: &mut Block,
    rows: &[&TableRow],
    err_span: Span,
) -> syn::Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let mut collector = CallCollector::new();
    collector.collect_params(sig);
    collector.visit_block_mut(block);
    let calls = collector.finish();
    let mut wraps: Vec<Option<Vec<String>>> = vec![None; calls.len()];
    let mut mut_targets: Vec<Binding> = Vec::new();
    let report = std::env::var("PYRE_GC_ROOTS_REPORT").ok().as_deref() == Some("1");
    let mut err: Option<syn::Error> = None;
    for row in rows {
        match decide_row(row, &calls) {
            RowDecision::Apply { visit_index, live } => {
                if report {
                    eprintln!("{}", format_report(row, "applied"));
                }
                if let Some(slot) = wraps.get_mut(visit_index) {
                    *slot = Some(live);
                }
                if let Some(call) = calls.get(visit_index) {
                    for name in &row.live {
                        if let Some(binding) = nearest_binding(name, call, &call.bindings) {
                            mut_targets.push(binding.clone());
                        }
                    }
                }
            }
            RowDecision::Unapplied(reason) => {
                if report {
                    eprintln!("{}", format_report(row, &format!("unapplied({reason})")));
                }
                let this = syn::Error::new(
                    err_span,
                    format!(
                        "gc_roots table row does not apply: segment={} ordinal={} reason={reason}",
                        row.segment, row.ordinal
                    ),
                );
                match &mut err {
                    Some(acc) => acc.combine(this),
                    None => err = Some(this),
                }
            }
        }
    }
    if let Some(err) = err {
        return Err(err);
    }
    let mut rewriter = CallRewriter { wraps, index: 0 };
    rewriter.visit_block_mut(block);
    let mut mutator = MutBinder {
        targets: mut_targets,
    };
    mutator.visit_signature_mut(sig);
    mutator.visit_block_mut(block);
    Ok(())
}

enum RowDecision {
    Apply {
        visit_index: usize,
        live: Vec<String>,
    },
    Unapplied(String),
}

fn decide_row(row: &TableRow, calls: &[CollectedCall]) -> RowDecision {
    if row.live.is_empty() {
        return RowDecision::Unapplied("empty_live".to_string());
    }
    let of_segment: Vec<&CollectedCall> = calls
        .iter()
        .filter(|call| call.segment == row.segment)
        .collect();
    if of_segment.len() != row.segment_calls {
        return RowDecision::Unapplied("segment_calls".to_string());
    }
    let Some(call) = of_segment
        .iter()
        .find(|call| call.ordinal == row.ordinal)
        .copied()
    else {
        return RowDecision::Unapplied("ordinal".to_string());
    };
    let mut missing = Vec::new();
    for name in &row.live {
        if nearest_binding(name, call, &call.bindings).is_none() {
            missing.push(name.clone());
        }
    }
    if !missing.is_empty() {
        return RowDecision::Unapplied(format!("no_binding:{}", missing.join(",")));
    }
    RowDecision::Apply {
        visit_index: call.visit_index,
        live: row.live.clone(),
    }
}

fn nearest_binding(name: &str, call: &CollectedCall, bindings: &[Binding]) -> Option<Binding> {
    bindings
        .iter()
        .filter(|binding| {
            binding.name == name
                && (binding.line, binding.col) < (call.line, call.col)
                && !binding.hides(call.line, call.col)
        })
        .max_by_key(|binding| (binding.line, binding.col))
        .cloned()
}

fn format_report(row: &TableRow, status: &str) -> String {
    let impl_self = row.impl_self.as_deref().unwrap_or("null");
    let live = row.live.join(",");
    format!(
        "gc_roots: {status} file={} func={} func_key={} fn_ident={} impl_self={impl_self} segment={} ordinal={} segment_calls={} live={live} line={} col={}",
        row.file,
        row.func,
        row.func_key,
        row.fn_ident,
        row.segment,
        row.ordinal,
        row.segment_calls,
        row.line,
        row.col
    )
}

#[derive(Clone, Debug)]
struct Binding {
    name: String,
    line: u32,
    col: u32,
    hidden_in: Option<((u32, u32), (u32, u32))>,
}

impl Binding {
    fn hides(&self, line: u32, col: u32) -> bool {
        let Some((start, end)) = self.hidden_in else {
            return false;
        };
        let pos = (line, col);
        pos >= start && pos <= end
    }
}

struct CollectedCall {
    visit_index: usize,
    segment: String,
    ordinal: usize,
    line: u32,
    col: u32,
    bindings: Vec<Binding>,
}

struct CallCollector {
    calls: Vec<CollectedCall>,
    bindings: Vec<Binding>,
}

impl CallCollector {
    fn new() -> Self {
        Self {
            calls: Vec::new(),
            bindings: Vec::new(),
        }
    }

    fn collect_params(&mut self, sig: &Signature) {
        for input in &sig.inputs {
            if let FnArg::Typed(pat_type) = input {
                collect_pat_idents(&pat_type.pat, None, &mut self.bindings);
            }
        }
    }

    fn finish(mut self) -> Vec<CollectedCall> {
        let mut order: Vec<usize> = (0..self.calls.len()).collect();
        order.sort_by(|&left, &right| {
            self.calls[left]
                .line
                .cmp(&self.calls[right].line)
                .then(self.calls[left].col.cmp(&self.calls[right].col))
                .then(left.cmp(&right))
        });
        let mut seen: Vec<(String, usize)> = Vec::new();
        for index in order {
            let segment = self.calls[index].segment.clone();
            let ordinal = match seen.iter_mut().find(|(name, _)| *name == segment) {
                Some((_, count)) => {
                    let ordinal = *count;
                    *count += 1;
                    ordinal
                }
                None => {
                    seen.push((segment, 1));
                    0
                }
            };
            self.calls[index].ordinal = ordinal;
        }
        self.calls
    }
}

impl VisitMut for CallCollector {
    fn visit_item_mut(&mut self, item: &mut Item) {
        match item {
            Item::Fn(_) | Item::Impl(_) | Item::Trait(_) | Item::Mod(_) => {}
            _ => visit_mut::visit_item_mut(self, item),
        }
    }

    fn visit_local_mut(&mut self, local: &mut Local) {
        let hidden_in = local.init.as_ref().map(|init| {
            (
                span_line_col(init.expr.span()),
                span_end_line_col(init.expr.span()),
            )
        });
        collect_pat_idents(&local.pat, hidden_in, &mut self.bindings);
        visit_mut::visit_local_mut(self, local);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if is_opaque_expr(expr) {
            return;
        }
        if let Some(segment) = call_segment(expr) {
            let (line, col) = span_line_col(call_ident_span(expr));
            let visit_index = self.calls.len();
            self.calls.push(CollectedCall {
                visit_index,
                segment,
                ordinal: 0,
                line,
                col,
                bindings: self.bindings.clone(),
            });
        }
        visit_mut::visit_expr_mut(self, expr);
    }
}

struct CallRewriter {
    wraps: Vec<Option<Vec<String>>>,
    index: usize,
}

impl VisitMut for CallRewriter {
    fn visit_item_mut(&mut self, item: &mut Item) {
        match item {
            Item::Fn(_) | Item::Impl(_) | Item::Trait(_) | Item::Mod(_) => {}
            _ => visit_mut::visit_item_mut(self, item),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if is_opaque_expr(expr) {
            return;
        }
        let live = if call_segment(expr).is_some() {
            let index = self.index;
            self.index += 1;
            self.wraps.get(index).cloned().flatten()
        } else {
            None
        };
        visit_mut::visit_expr_mut(self, expr);
        if let Some(live) = live {
            wrap_call(expr, &live);
        }
    }
}

struct MutBinder {
    targets: Vec<Binding>,
}

impl VisitMut for MutBinder {
    fn visit_pat_ident_mut(&mut self, pat: &mut PatIdent) {
        let (line, col) = span_line_col(pat.ident.span());
        let name = pat.ident.to_string();
        if self
            .targets
            .iter()
            .any(|binding| binding.name == name && binding.line == line && binding.col == col)
        {
            pat.mutability = Some(Default::default());
        }
        visit_mut::visit_pat_ident_mut(self, pat);
    }
}

fn is_opaque_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Closure(_) | Expr::Async(_) | Expr::Const(_) | Expr::Macro(_)
    )
}

fn call_segment(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Call(call) => match &*call.func {
            Expr::Path(path) => path
                .path
                .segments
                .last()
                .map(|segment| segment.ident.to_string()),
            _ => None,
        },
        Expr::MethodCall(call) => Some(call.method.to_string()),
        _ => None,
    }
}

fn call_ident_span(expr: &Expr) -> Span {
    match expr {
        Expr::Call(call) => match &*call.func {
            Expr::Path(path) => path
                .path
                .segments
                .last()
                .map(|segment| segment.ident.span())
                .unwrap_or_else(|| call.func.span()),
            _ => call.func.span(),
        },
        Expr::MethodCall(call) => call.method.span(),
        _ => expr.span(),
    }
}

fn wrap_call(expr: &mut Expr, live: &[String]) {
    let inner = expr.clone();
    let names: Vec<syn::Ident> = live
        .iter()
        .map(|name| syn::Ident::new(name, Span::call_site()))
        .collect();
    *expr = syn::parse2(quote! { ::pyre_object::with_roots!(#(#names),* => #inner) })
        .expect("with_roots wrap parses as an expression");
}

fn collect_pat_idents(
    pat: &Pat,
    hidden_in: Option<((u32, u32), (u32, u32))>,
    out: &mut Vec<Binding>,
) {
    struct PatWalk<'a> {
        hidden_in: Option<((u32, u32), (u32, u32))>,
        out: &'a mut Vec<Binding>,
    }
    impl<'ast> Visit<'ast> for PatWalk<'_> {
        fn visit_pat_ident(&mut self, pat: &'ast PatIdent) {
            let (line, col) = span_line_col(pat.ident.span());
            self.out.push(Binding {
                name: pat.ident.to_string(),
                line,
                col,
                hidden_in: self.hidden_in,
            });
            visit::visit_pat_ident(self, pat);
        }
    }
    PatWalk { hidden_in, out }.visit_pat(pat);
}

fn load_table() -> syn::Result<&'static [TableRow]> {
    static TABLE: std::sync::OnceLock<Result<Vec<TableRow>, String>> = std::sync::OnceLock::new();
    let loaded = TABLE.get_or_init(|| {
        let manifest = std::env::var("CARGO_MANIFEST_DIR")
            .map_err(|err| format!("CARGO_MANIFEST_DIR: {err}"))?;
        let path = std::path::Path::new(&manifest).join("gc-roots.table.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|err| format!("missing gc-roots table {}: {err}", path.display()))?;
        parse_table(&text)
    });
    match loaded {
        Ok(rows) => Ok(rows.as_slice()),
        Err(err) => Err(syn::Error::new(Span::call_site(), err)),
    }
}

fn parse_table(text: &str) -> Result<Vec<TableRow>, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|err| format!("gc-roots table: {err}"))?;
    let rows = value
        .get("rows")
        .ok_or_else(|| "gc-roots table: missing rows".to_string())?;
    serde_json::from_value(rows.clone()).map_err(|err| format!("gc-roots table rows: {err}"))
}

fn local_file_of(span: Span) -> Option<String> {
    if proc_macro::is_available() {
        span.unwrap()
            .local_file()
            .map(|path| path.to_string_lossy().into_owned())
    } else {
        None
    }
}

fn span_line_range(span: Span) -> (u32, u32) {
    if proc_macro::is_available() {
        let span = span.unwrap();
        (span.line() as u32, span.end().line() as u32)
    } else {
        (span.start().line as u32, span.end().line as u32)
    }
}

fn span_line_col(span: Span) -> (u32, u32) {
    if proc_macro::is_available() {
        let span = span.unwrap();
        (span.line() as u32, span.column() as u32)
    } else {
        let start = span.start();
        (start.line as u32, start.column as u32)
    }
}

fn span_end_line_col(span: Span) -> (u32, u32) {
    if proc_macro::is_available() {
        let span = span.unwrap();
        let end = span.end();
        (end.line() as u32, end.column() as u32)
    } else {
        let end = span.end();
        (end.line as u32, end.column as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        fn_ident: &str,
        impl_self: Option<&str>,
        segment: &str,
        ordinal: usize,
        segment_calls: usize,
        live: &[&str],
    ) -> TableRow {
        TableRow {
            file: String::new(),
            func: fn_ident.to_string(),
            func_key: fn_ident.to_string(),
            fn_ident: fn_ident.to_string(),
            impl_self: impl_self.map(str::to_string),
            segment: segment.to_string(),
            ordinal,
            segment_calls,
            live: live.iter().map(|name| (*name).to_string()).collect(),
            line: 1,
            col: 0,
        }
    }

    fn parse_fn(src: &str) -> ItemFn {
        syn::parse_str(src).unwrap_or_else(|err| panic!("{err} in {src}"))
    }

    fn parse_impl(src: &str) -> ItemImpl {
        syn::parse_str(src).unwrap_or_else(|err| panic!("{err} in {src}"))
    }

    fn norm(tokens: TokenStream) -> String {
        tokens
            .to_string()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn single_wrap() {
        let func = parse_fn("fn f(a: T) { foo(a); }");
        let tokens = rewrite_fn(func, &[row("f", None, "foo", 0, 1, &["a"])]).unwrap();
        assert_eq!(
            norm(tokens),
            "fn f (mut a : T) { :: pyre_object :: with_roots ! (a => foo (a)) ; }"
        );
    }

    #[test]
    fn method_chain_wraps_second_call() {
        let imp = parse_impl("impl Foo { fn f(a: T) { a.foo().call(); } }");
        let tokens = rewrite_impl(imp, &[row("f", Some("Foo"), "call", 0, 1, &["a"])]).unwrap();
        assert_eq!(
            norm(tokens),
            "impl Foo { fn f (mut a : T) { :: pyre_object :: with_roots ! (a => a . foo () . call ()) ; } }"
        );
    }

    #[test]
    fn ordinal_one_of_two_same_name_calls() {
        let func = parse_fn("fn f(a: T) { foo(a); foo(a); }");
        let tokens = rewrite_fn(func, &[row("f", None, "foo", 1, 2, &["a"])]).unwrap();
        assert_eq!(
            norm(tokens),
            "fn f (mut a : T) { foo (a) ; :: pyre_object :: with_roots ! (a => foo (a)) ; }"
        );
    }

    #[test]
    fn segment_calls_mismatch_is_error() {
        let func = parse_fn("fn f(a: T) { foo(a); }");
        let err = rewrite_fn(func, &[row("f", None, "foo", 0, 2, &["a"])]).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("segment=foo"), "{msg}");
        assert!(msg.contains("ordinal=0"), "{msg}");
        assert!(msg.contains("reason=segment_calls"), "{msg}");
    }

    fn doc_values(attrs: &[syn::Attribute]) -> Vec<String> {
        attrs
            .iter()
            .filter_map(|attr| {
                if !attr.path().is_ident("doc") {
                    return None;
                }
                let syn::Meta::NameValue(nv) = &attr.meta else {
                    return None;
                };
                let syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Str(s),
                    ..
                }) = &nv.value
                else {
                    return None;
                };
                Some(s.value())
            })
            .collect()
    }

    #[test]
    fn extraction_marker_adds_doc_attr_and_keeps_body() {
        let func = parse_fn("fn f(a: T) { foo(a); }");
        let body_before = func.block.clone();
        let tokens = mark_extraction(Item::Fn(func)).unwrap();
        let marked: ItemFn = syn::parse2(tokens).unwrap();
        assert!(
            doc_values(&marked.attrs).contains(&MARKER_DOC.to_string()),
            "{:?}",
            doc_values(&marked.attrs)
        );
        let body_after = &marked.block;
        assert_eq!(norm(quote! { #body_after }), norm(quote! { #body_before }));
    }

    #[test]
    fn rewrite_impl_matches_w_random_and_mmap_pattern_table_rows() {
        let random = parse_impl(
            "impl W_Random { fn __new__(cls: T, w_anything: T) { check_user_subclass(cls); } }",
        );
        let random_tokens = rewrite_impl(
            random,
            &[row(
                "__new__",
                Some("W_Random"),
                "check_user_subclass",
                0,
                1,
                &["cls", "w_anything"],
            )],
        )
        .unwrap();
        let random_norm = norm(random_tokens);
        assert!(random_norm.contains("with_roots"), "{random_norm}");
        assert!(random_norm.contains("check_user_subclass"), "{random_norm}");

        let mmap = parse_impl(
            "impl MmapPattern { unsafe fn acquire(obj: T) { acquire_readbuf(obj).map_err(f); } }",
        );
        let mmap_tokens = rewrite_impl(
            mmap,
            &[
                row(
                    "acquire",
                    Some("MmapPattern"),
                    "acquire_readbuf",
                    0,
                    1,
                    &["obj"],
                ),
                row("acquire", Some("MmapPattern"), "map_err", 0, 1, &["obj"]),
            ],
        )
        .unwrap();
        let mmap_norm = norm(mmap_tokens);
        assert!(mmap_norm.contains("with_roots"), "{mmap_norm}");
        assert!(mmap_norm.contains("acquire_readbuf"), "{mmap_norm}");
        assert!(mmap_norm.contains("map_err"), "{mmap_norm}");
    }

    #[test]
    fn extraction_marker_marks_each_impl_method() {
        let imp = parse_impl("impl Foo { fn f(a: T) { foo(a); } fn g() { bar(); } }");
        let bodies: Vec<String> = imp
            .items
            .iter()
            .filter_map(|item| match item {
                ImplItem::Fn(method) => {
                    let body = &method.block;
                    Some(norm(quote! { #body }))
                }
                _ => None,
            })
            .collect();
        let tokens = mark_extraction(Item::Impl(imp)).unwrap();
        let marked: ItemImpl = syn::parse2(tokens).unwrap();
        let mut seen = 0usize;
        for (item, body) in marked.items.iter().zip(bodies.iter()) {
            let ImplItem::Fn(method) = item else {
                continue;
            };
            seen += 1;
            assert!(
                doc_values(&method.attrs).contains(&MARKER_DOC.to_string()),
                "{}",
                method.sig.ident
            );
            let after = &method.block;
            assert_eq!(norm(quote! { #after }), *body);
        }
        assert_eq!(seen, 2);
    }

    #[test]
    fn parameter_and_let_binding_made_mut() {
        let func = parse_fn("fn f(a: T) { let b = g(); foo(); }");
        let tokens = rewrite_fn(func, &[row("f", None, "foo", 0, 1, &["a", "b"])]).unwrap();
        assert_eq!(
            norm(tokens),
            "fn f (mut a : T) { let mut b = g () ; :: pyre_object :: with_roots ! (a , b => foo ()) ; }"
        );
    }

    #[test]
    fn nested_wraps_innermost_first() {
        let func = parse_fn("fn f(a: T) { outer(inner(a)); }");
        let tokens = rewrite_fn(
            func,
            &[
                row("f", None, "inner", 0, 1, &["a"]),
                row("f", None, "outer", 0, 1, &["a"]),
            ],
        )
        .unwrap();
        assert_eq!(
            norm(tokens),
            "fn f (mut a : T) { :: pyre_object :: with_roots ! (a => outer (:: pyre_object :: with_roots ! (a => inner (a)))) ; }"
        );
    }
}
