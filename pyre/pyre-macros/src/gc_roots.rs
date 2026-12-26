//! Product-time GC root insertion, analogue of
//! `BaseFrameworkGCTransformer.gct_direct_call`.
//!
//! `CodeWriter.make_jitcodes` runs on the un-gctransformed graphs. When
//! `pyre-macros` itself was compiled with `MAJIT_LLBC_EXTRACTION` set, this
//! attribute leaves each body unchanged and, for every table row the
//! product `row_matches` / `decide_row` path applies, prepends
//! `#[doc = " gc_roots <segment> <ordinal> <live>"]` so Charon's ULLBC records
//! the wrap the product would insert. `<live>` is that row's `live` names
//! sorted and joined with `,`. Every fn / impl method the attribute is on
//! also gets `#[doc = " gc_roots"]`, whether or not a row applied.

use proc_macro2::{Span, TokenStream, TokenTree};
use quote::{ToTokens, quote};
use syn::parse_quote;
use syn::visit::{self, Visit};
use syn::visit_mut::{self, VisitMut};
use syn::{
    Block, Expr, FnArg, ImplItem, Item, ItemFn, ItemImpl, Local, Pat, PatIdent, Signature, Type,
    Visibility,
};

const EXTRACTION: Option<&str> = option_env!("MAJIT_LLBC_EXTRACTION");

/// Prefix of each extraction-mode doc Charon records. The full text is
/// `" gc_roots {segment} {ordinal} {live}"` (single spaces) for every table row
/// `decide_row` applied, e.g. `" gc_roots raw_alloc 0 w_ctype"`. `{live}` is
/// the row's `live` names sorted and joined with `,` (no spaces). Every
/// annotated fn / impl method also carries the bare `" gc_roots"` prefix.
const MARKER_DOC: &str = " gc_roots";

pub(crate) fn extraction_is_on() -> bool {
    EXTRACTION.is_some()
}

/// Extraction-mode expansion: run the product `row_matches` selection and
/// `decide_row` decision, keep bodies unchanged, prepend
/// `#[doc = " gc_roots"]` on every fn / impl method, and prepend one
/// `#[doc = " gc_roots <segment> <ordinal> <live>"]` per applied row so the
/// ULLBC gate can see which wraps the product would insert. `<live>` is
/// the row's `live` names sorted and joined with `,`. A selected
/// row that does not apply is the same compile error as the product
/// build.
pub fn mark_extraction(item: Item) -> syn::Result<TokenStream> {
    let rows = load_table()?;
    mark_item(item, rows)
}

fn mark_item(item: Item, rows: &[TableRow]) -> syn::Result<TokenStream> {
    match item {
        Item::Fn(func) => expand_fn(func, rows, false),
        Item::Impl(imp) => expand_impl(imp, rows, false),
        other => Err(syn::Error::new_spanned(
            other,
            "#[gc_roots] applies to a free fn or an impl block",
        )),
    }
}

fn live_marker(live: &[String]) -> String {
    let mut names = live.to_vec();
    names.sort();
    names.join(",")
}

fn applied_marker_doc(segment: &str, ordinal: usize, live: &[String]) -> String {
    format!("{MARKER_DOC} {segment} {ordinal} {}", live_marker(live))
}

fn prepend_extraction_docs(attrs: &mut Vec<syn::Attribute>, applied: &[AppliedRow<'_>]) {
    let mut docs: Vec<syn::Attribute> = applied
        .iter()
        .map(|applied| {
            let text = applied_marker_doc(&applied.row.segment, applied.row.ordinal, &applied.live);
            parse_quote!(#[doc = #text])
        })
        .collect();
    let bare = MARKER_DOC;
    docs.insert(0, parse_quote!(#[doc = #bare]));
    for (index, doc) in docs.into_iter().enumerate() {
        attrs.insert(index, doc);
    }
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct TableRow {
    pub file: String,
    pub func_key: String,
    pub fn_ident: String,
    pub impl_self: Option<String>,
    pub segment: String,
    pub ordinal: usize,
    pub segment_calls: usize,
    /// GC locals live after the call (`livevars_after_op` / moving-GC
    /// `get_livevars_for_roots`), including arguments still used later.
    pub live: Vec<String>,
    pub line: u32,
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
/// Extraction never compiles this include: `#[gc_roots]` prepends
/// `#[doc = " gc_roots"]` on every annotated fn and one
/// `#[doc = " gc_roots <segment> <ordinal> <live>"]` per applied row when
/// `pyre-macros` was built with `MAJIT_LLBC_EXTRACTION`, so
/// `CodeWriter.make_jitcodes` still sees the unbracketed body.
fn table_watch_const() -> TokenStream {
    quote! {
        const _: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/gc-roots.table.json"));
    }
}

/// Rewrite a free `fn` against already-parsed table rows.
pub fn rewrite_fn(func: ItemFn, rows: &[TableRow]) -> syn::Result<TokenStream> {
    expand_fn(func, rows, true)
}

/// Rewrite each method of an `impl` against already-parsed table rows.
pub fn rewrite_impl(imp: ItemImpl, rows: &[TableRow]) -> syn::Result<TokenStream> {
    expand_impl(imp, rows, true)
}

fn expand_fn(mut func: ItemFn, rows: &[TableRow], wrap: bool) -> syn::Result<TokenStream> {
    let ident = func.sig.ident.to_string();
    let loc = fn_loc_of(&func.attrs, &func.vis, &func.sig, &func.block);
    let err_span = func.sig.ident.span();
    let applied = select_and_decide(&func.sig, &func.block, rows, &ident, None, &loc, err_span)?;
    if wrap {
        apply_applied(&mut func.sig, &mut func.block, &applied);
    } else {
        prepend_extraction_docs(&mut func.attrs, &applied);
    }
    Ok(quote! { #func })
}

fn expand_impl(imp: ItemImpl, rows: &[TableRow], wrap: bool) -> syn::Result<TokenStream> {
    let self_name = impl_self_name(&imp.self_ty);
    let self_name = self_name.as_deref();
    reject_ambiguous_impl_rows(&imp, rows, self_name)?;
    let mut imp = imp;
    for item in &mut imp.items {
        let ImplItem::Fn(method) = item else {
            continue;
        };
        let ident = method.sig.ident.to_string();
        let loc = fn_loc_of(&method.attrs, &method.vis, &method.sig, &method.block);
        let err_span = method.sig.ident.span();
        let applied = select_and_decide(
            &method.sig,
            &method.block,
            rows,
            &ident,
            self_name,
            &loc,
            err_span,
        )?;
        if wrap {
            apply_applied(&mut method.sig, &mut method.block, &applied);
        } else {
            prepend_extraction_docs(&mut method.attrs, &applied);
        }
    }
    Ok(quote! { #imp })
}

fn reject_ambiguous_impl_rows(
    imp: &ItemImpl,
    rows: &[TableRow],
    self_name: Option<&str>,
) -> syn::Result<()> {
    let mut owners: Vec<Vec<String>> = vec![Vec::new(); rows.len()];
    for item in &imp.items {
        let ImplItem::Fn(method) = item else {
            continue;
        };
        let ident = method.sig.ident.to_string();
        let loc = fn_loc_of(&method.attrs, &method.vis, &method.sig, &method.block);
        for (index, row) in rows.iter().enumerate() {
            if row_matches(row, &ident, self_name, &loc) {
                owners[index].push(ident.clone());
            }
        }
    }
    for (index, names) in owners.iter().enumerate() {
        if names.len() > 1 {
            return Err(syn::Error::new_spanned(
                imp,
                format!(
                    "gc_roots table row {} matches both {} and {}",
                    rows[index].func_key, names[0], names[1]
                ),
            ));
        }
    }
    Ok(())
}

struct FnLoc {
    local_file: Option<String>,
    start_line: u32,
    end_line: u32,
}

/// Stable rustc does not join proc-macro spans (`Span::join` is nightly).
/// `Spanned::span()` on a multi-token node is then the FIRST token only, so
/// a fn's `span()` is the header `fn`/`#` and `expr.span().end()` is the
/// first token of the expression. Every line/col used for `row_matches`
/// or call/binding order is taken from a single token.
///
/// Start is the `#` of the first remaining attribute (`#[gc_roots]` itself
/// is stripped before the item is parsed), else the `pub` token, else the
/// `fn` keyword. End is the closing `}` of the body.
fn fn_loc_of(attrs: &[syn::Attribute], vis: &Visibility, sig: &Signature, block: &Block) -> FnLoc {
    let start = item_start_span(attrs, vis, sig);
    let end = block.brace_token.span.close();
    FnLoc {
        local_file: local_file_of(start).map(|path| path.replace('\\', "/")),
        start_line: span_start_line(start),
        end_line: span_start_line(end),
    }
}

fn item_start_span(attrs: &[syn::Attribute], vis: &Visibility, sig: &Signature) -> Span {
    if let Some(attr) = attrs.first() {
        return attr.pound_token.span;
    }
    match vis {
        Visibility::Public(pub_token) => pub_token.span,
        Visibility::Restricted(restricted) => restricted.pub_token.span,
        Visibility::Inherited => sig.fn_token.span,
    }
}

fn row_matches(row: &TableRow, fn_ident: &str, impl_self: Option<&str>, loc: &FnLoc) -> bool {
    row_names_fn(row, fn_ident, impl_self, loc) && row_line_is_in(row, loc)
}

fn row_names_fn(row: &TableRow, fn_ident: &str, impl_self: Option<&str>, loc: &FnLoc) -> bool {
    row.fn_ident == fn_ident
        && row.impl_self.as_deref() == impl_self
        && loc
            .local_file
            .as_ref()
            .is_none_or(|file| file_is_suffix(file, &row.file))
}

fn row_line_is_in(row: &TableRow, loc: &FnLoc) -> bool {
    (loc.start_line == 0 && loc.end_line == 0)
        || (loc.start_line..=loc.end_line).contains(&row.line)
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

struct AppliedRow<'a> {
    row: &'a TableRow,
    visit_index: usize,
    live: Vec<String>,
    mut_bindings: Vec<Binding>,
}

/// The rows of one annotated fn.
///
/// `gct_direct_call` brackets every collecting call of the graph it is given,
/// so a row of this fn is never dropped in silence. The row's line is the one
/// of the tree the table was written from, and an edit above the fn moves the
/// fn away from it. The line therefore only chooses between fns that share a
/// name (`func_key` differs); when the name has one owner in the table, every
/// row of that owner is selected and `decide_row` checks it against the body.
fn matched_rows<'a>(
    rows: &'a [TableRow],
    fn_ident: &str,
    impl_self: Option<&str>,
    loc: &FnLoc,
) -> Vec<&'a TableRow> {
    let mut named: Vec<&TableRow> = rows
        .iter()
        .filter(|row| row_names_fn(row, fn_ident, impl_self, loc))
        .collect();
    if named
        .windows(2)
        .any(|pair| pair[0].func_key != pair[1].func_key)
    {
        named.retain(|row| row_line_is_in(row, loc));
    }
    named
}

/// Product selection (`row_matches`) plus `decide_row`. Shared by the
/// wrapping rewrite and the extraction-mode docs.
fn select_and_decide<'a>(
    sig: &Signature,
    block: &Block,
    rows: &'a [TableRow],
    fn_ident: &str,
    impl_self: Option<&str>,
    loc: &FnLoc,
    err_span: Span,
) -> syn::Result<Vec<AppliedRow<'a>>> {
    decide_matched(
        sig,
        block,
        &matched_rows(rows, fn_ident, impl_self, loc),
        err_span,
    )
}

fn decide_matched<'a>(
    sig: &Signature,
    block: &Block,
    matched: &[&'a TableRow],
    err_span: Span,
) -> syn::Result<Vec<AppliedRow<'a>>> {
    if matched.is_empty() {
        return Ok(Vec::new());
    }
    let mut collector = CallCollector::new();
    collector.collect_params(sig);
    collector.visit_block(block);
    let calls = collector.finish();
    let mut applied = Vec::new();
    let mut err: Option<syn::Error> = None;
    for row in matched {
        match decide_row(row, &calls) {
            RowDecision::Apply { visit_index, live } => {
                let mut mut_bindings = Vec::new();
                if let Some(call) = calls.get(visit_index) {
                    for name in &row.live {
                        if let Some(binding) = nearest_binding(name, call, &call.bindings) {
                            mut_bindings.push(binding);
                        }
                    }
                }
                applied.push(AppliedRow {
                    row,
                    visit_index,
                    live,
                    mut_bindings,
                });
            }
            RowDecision::Unapplied(reason) => {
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
    Ok(applied)
}

fn apply_applied(sig: &mut Signature, block: &mut Block, applied: &[AppliedRow<'_>]) {
    if applied.is_empty() {
        return;
    }
    let n = applied
        .iter()
        .map(|row| row.visit_index)
        .max()
        .map(|index| index + 1)
        .unwrap_or(0);
    let mut wraps: Vec<Option<Vec<String>>> = vec![None; n];
    let mut mut_targets: Vec<Binding> = Vec::new();
    for row in applied {
        if let Some(slot) = wraps.get_mut(row.visit_index) {
            *slot = Some(row.live.clone());
        }
        mut_targets.extend(row.mut_bindings.iter().cloned());
    }
    let mut rewriter = CallRewriter { wraps, index: 0 };
    rewriter.visit_block_mut(block);
    let mut mutator = MutBinder {
        targets: mut_targets,
    };
    mutator.visit_signature_mut(sig);
    mutator.visit_block_mut(block);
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

impl<'ast> Visit<'ast> for CallCollector {
    fn visit_item(&mut self, item: &'ast Item) {
        match item {
            Item::Fn(_) | Item::Impl(_) | Item::Trait(_) | Item::Mod(_) => {}
            _ => visit::visit_item(self, item),
        }
    }

    fn visit_local(&mut self, local: &'ast Local) {
        let hidden_in = local.init.as_ref().map(|init| {
            (
                span_line_col(first_token_span(&*init.expr)),
                span_end_line_col(last_token_span(&*init.expr)),
            )
        });
        collect_pat_idents(&local.pat, hidden_in, &mut self.bindings);
        visit::visit_local(self, local);
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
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
        visit::visit_expr(self, expr);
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
                .unwrap_or_else(|| first_token_span(&*call.func)),
            _ => first_token_span(&*call.func),
        },
        Expr::MethodCall(call) => call.method.span(),
        _ => first_token_span(expr),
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

fn tokens_of(node: &impl ToTokens) -> TokenStream {
    let mut tokens = TokenStream::new();
    node.to_tokens(&mut tokens);
    tokens
}

fn first_token_span(node: &impl ToTokens) -> Span {
    match tokens_of(node).into_iter().next() {
        Some(TokenTree::Group(group)) => group.delim_span().open(),
        Some(tt) => tt.span(),
        None => Span::call_site(),
    }
}

fn last_token_span(node: &impl ToTokens) -> Span {
    match tokens_of(node).into_iter().last() {
        Some(TokenTree::Group(group)) => group.delim_span().close(),
        Some(tt) => tt.span(),
        None => Span::call_site(),
    }
}

fn span_start_line(span: Span) -> u32 {
    if proc_macro::is_available() {
        span.unwrap().line() as u32
    } else {
        span.start().line as u32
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
            func_key: fn_ident.to_string(),
            fn_ident: fn_ident.to_string(),
            impl_self: impl_self.map(str::to_string),
            segment: segment.to_string(),
            ordinal,
            segment_calls,
            live: live.iter().map(|name| (*name).to_string()).collect(),
            line: 1,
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

    #[test]
    fn extraction_marks_applied_row_with_sorted_live_and_bare_marker() {
        let func = parse_fn("fn f(a: T, b: T) { foo(a); }");
        let tokens =
            mark_item(Item::Fn(func), &[row("f", None, "foo", 0, 1, &["b", "a"])]).unwrap();
        assert_eq!(
            norm(tokens),
            r#"# [doc = " gc_roots"] # [doc = " gc_roots foo 0 a,b"] fn f (a : T , b : T) { foo (a) ; }"#
        );
    }

    #[test]
    fn extraction_marks_bare_marker_when_no_row_applies() {
        let func = parse_fn("fn f(a: T) { foo(a); }");
        let tokens = mark_item(Item::Fn(func), &[]).unwrap();
        assert_eq!(
            norm(tokens),
            r#"# [doc = " gc_roots"] fn f (a : T) { foo (a) ; }"#
        );
    }

    #[test]
    fn extraction_marks_only_the_applied_row() {
        let func = parse_fn("fn f(a: T) { foo(a); }");
        let tokens = mark_item(
            Item::Fn(func),
            &[
                row("f", None, "foo", 0, 1, &["a"]),
                row("g", None, "foo", 0, 1, &["a"]),
            ],
        )
        .unwrap();
        assert_eq!(
            norm(tokens),
            r#"# [doc = " gc_roots"] # [doc = " gc_roots foo 0 a"] fn f (a : T) { foo (a) ; }"#
        );
    }

    #[test]
    fn fn_loc_covers_the_body_on_a_multiline_fn() {
        let func = parse_fn("fn f(a: T) {\n    foo(a);\n}");
        let loc = fn_loc_of(&func.attrs, &func.vis, &func.sig, &func.block);
        assert_eq!(loc.start_line, 1);
        assert_eq!(loc.end_line, 3);
        let mut body_row = row("f", None, "foo", 0, 1, &["a"]);
        body_row.line = 2;
        assert!(row_matches(&body_row, "f", None, &loc));
        let tokens = rewrite_fn(func, &[body_row]).unwrap();
        assert_eq!(
            norm(tokens),
            "fn f (mut a : T) { :: pyre_object :: with_roots ! (a => foo (a)) ; }"
        );
    }

    #[test]
    fn a_row_of_a_moved_fn_still_applies() {
        // The table was written when both calls were 4 lines higher, so the
        // first row's line is above the fn and the second one's is inside it.
        let func = parse_fn("\n\n\n\nfn f(a: T) {\n    foo(a);\n\n\n    bar(a);\n}");
        let mut first = row("f", None, "foo", 0, 1, &["a"]);
        first.line = 2;
        let mut second = row("f", None, "bar", 0, 1, &["a"]);
        second.line = 5;
        let tokens = rewrite_fn(func, &[first, second]).unwrap();
        assert_eq!(
            norm(tokens),
            "fn f (mut a : T) { :: pyre_object :: with_roots ! (a => foo (a)) ; \
             :: pyre_object :: with_roots ! (a => bar (a)) ; }"
        );
    }

    #[test]
    fn the_line_chooses_between_fns_that_share_a_name() {
        let func = parse_fn("fn f(a: T) {\n    foo(a);\n}");
        let mut here = row("f", None, "foo", 0, 1, &["a"]);
        here.func_key = "m::f@1".to_string();
        here.line = 2;
        let mut there = row("f", None, "bar", 0, 1, &["a"]);
        there.func_key = "m::f@9".to_string();
        there.line = 10;
        let tokens = rewrite_fn(func, &[here, there]).unwrap();
        assert_eq!(
            norm(tokens),
            "fn f (mut a : T) { :: pyre_object :: with_roots ! (a => foo (a)) ; }"
        );
    }

    #[test]
    fn select_and_decide_skips_non_matching_fn_ident() {
        let func = parse_fn("fn f(a: T) { foo(a); }");
        let rows = [
            row("f", None, "foo", 0, 1, &["a"]),
            row("g", None, "foo", 0, 1, &["a"]),
        ];
        let loc = fn_loc_of(&func.attrs, &func.vis, &func.sig, &func.block);
        let applied = select_and_decide(
            &func.sig,
            &func.block,
            &rows,
            "f",
            None,
            &loc,
            func.sig.ident.span(),
        )
        .unwrap();
        assert_eq!(applied.len(), 1);
        assert_eq!(applied[0].row.fn_ident, "f");
        assert_eq!(applied[0].row.segment, "foo");
        assert_eq!(applied[0].row.ordinal, 0);
        assert_eq!(
            applied_marker_doc(
                &applied[0].row.segment,
                applied[0].row.ordinal,
                &applied[0].live,
            ),
            " gc_roots foo 0 a"
        );
    }

    #[test]
    fn extraction_unapplied_row_is_error() {
        let func = parse_fn("fn f(a: T) { foo(a); }");
        let err = mark_item(Item::Fn(func), &[row("f", None, "foo", 0, 2, &["a"])]).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("segment=foo"), "{msg}");
        assert!(msg.contains("ordinal=0"), "{msg}");
        assert!(msg.contains("reason=segment_calls"), "{msg}");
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
        assert_eq!(
            norm(random_tokens),
            "impl W_Random { fn __new__ (mut cls : T , mut w_anything : T) { :: pyre_object :: with_roots ! (cls , w_anything => check_user_subclass (cls)) ; } }"
        );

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
        assert_eq!(
            norm(mmap_tokens),
            "impl MmapPattern { unsafe fn acquire (mut obj : T) { :: pyre_object :: with_roots ! (obj => :: pyre_object :: with_roots ! (obj => acquire_readbuf (obj)) . map_err (f)) ; } }"
        );
    }

    #[test]
    fn live_set_includes_call_argument_used_after() {
        let func = parse_fn("fn f(a: T) { foo(a); bar(a); }");
        let tokens = rewrite_fn(func, &[row("f", None, "foo", 0, 1, &["a"])]).unwrap();
        assert_eq!(
            norm(tokens),
            "fn f (mut a : T) { :: pyre_object :: with_roots ! (a => foo (a)) ; bar (a) ; }"
        );
    }

    #[test]
    fn extraction_marks_only_the_impl_method_with_an_applied_row() {
        let imp = parse_impl("impl Foo { fn f(a: T) { foo(a); } fn g() { bar(); } }");
        let tokens = mark_item(
            Item::Impl(imp),
            &[row("f", Some("Foo"), "foo", 0, 1, &["a"])],
        )
        .unwrap();
        assert_eq!(
            norm(tokens),
            r#"impl Foo { # [doc = " gc_roots"] # [doc = " gc_roots foo 0 a"] fn f (a : T) { foo (a) ; } # [doc = " gc_roots"] fn g () { bar () ; } }"#
        );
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
