//! Product-time GC root insertion, analogue of
//! `BaseFrameworkGCTransformer.gct_direct_call`.
//!
//! `CodeWriter.make_jitcodes` runs on the un-gctransformed graphs. When
//! `pyre-macros` itself was compiled with `MAJIT_LLBC_EXTRACTION` set, this
//! attribute leaves each body unchanged and, for every table row the
//! product `matched_rows` / `decide_row` path applies, prepends
//! `#[doc = " gc_roots <segment> <ordinal> <live>"]` so Charon's ULLBC records
//! the wrap the product would insert. `<live>` is that row's `live` names
//! sorted and joined with `,`. Every fn / impl method the attribute is on
//! also gets `#[doc = " gc_roots"]`, whether or not a row applied.

use proc_macro2::{LineColumn, Span, TokenStream, TokenTree};
use quote::{ToTokens, quote};
use syn::ext::IdentExt;
use syn::parse_quote;
use syn::visit::{self, Visit};
use syn::visit_mut::{self, VisitMut};
use syn::{
    Block, Expr, FnArg, ImplItem, Item, ItemFn, ItemImpl, Local, Pat, PatIdent, Signature, Type,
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

/// Extraction-mode expansion: run the product `matched_rows` selection and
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
    /// Which of the fns the file names `fn_ident` this is, from 0.
    #[serde(default)]
    pub fn_index: usize,
    /// How many of them the file had. The table names both only when there is
    /// more than one.
    #[serde(default = "one_fn")]
    pub fn_count: usize,
}

fn one_fn() -> usize {
    1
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
    let ident = func.sig.ident.unraw().to_string();
    let loc = fn_loc_of(&func.sig);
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
    let mut imp = imp;
    for item in &mut imp.items {
        let ImplItem::Fn(method) = item else {
            continue;
        };
        let ident = method.sig.ident.unraw().to_string();
        let loc = fn_loc_of(&method.sig);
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

struct FnLoc {
    local_file: Option<String>,
    /// Text of `local_file`.
    source: Option<String>,
    /// Start of the fn's name.
    at: LineColumn,
}

fn fn_loc_of(sig: &Signature) -> FnLoc {
    let span = sig.ident.span();
    let local_file = local_file_of(span);
    // `Span::local_file` names the file rustc is compiling, so it is readable
    // and an edit of it already expands the attribute again.
    let source = local_file
        .as_ref()
        .and_then(|path| std::fs::read_to_string(path).ok());
    FnLoc {
        local_file: local_file.map(|path| path.replace('\\', "/")),
        source,
        at: span.start(),
    }
}

fn row_names_fn(row: &TableRow, fn_ident: &str, impl_self: Option<&str>, loc: &FnLoc) -> bool {
    row.fn_ident == fn_ident
        && row.impl_self.as_deref() == impl_self
        && loc
            .local_file
            .as_ref()
            .is_none_or(|file| file_is_suffix(file, &row.file))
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
/// so a row of this fn is never dropped in silence, and never given to another
/// fn. A name that several fns of the file share (one per `cfg`, module or
/// impl) is told apart by the position of the fn among them, which an edit
/// elsewhere in the file does not change. A fn whose position no row names has
/// no call to bracket. When the file no longer has as many of them as the table
/// says, the table has to be written again.
fn matched_rows<'a>(
    rows: &'a [TableRow],
    fn_ident: &str,
    impl_self: Option<&str>,
    loc: &FnLoc,
    err_span: Span,
) -> syn::Result<Vec<&'a TableRow>> {
    let named: Vec<&TableRow> = rows
        .iter()
        .filter(|row| row_names_fn(row, fn_ident, impl_self, loc))
        .collect();
    if named.is_empty() {
        return Ok(named);
    }
    let names = match &loc.source {
        Some(source) => fn_names(source).ok_or_else(|| {
            syn::Error::new(
                err_span,
                "gc_roots: the file of this fn does not lex as Rust",
            )
        })?,
        None => Vec::new(),
    };
    let same: Vec<LineColumn> = names
        .into_iter()
        .filter(|(name, _)| name == fn_ident)
        .map(|(_, at)| at)
        .collect();
    let count = same.len().max(1);
    let index = match count {
        1 => Some(0),
        _ => same.iter().position(|at| *at == loc.at),
    };
    if let Some(index) = index
        && named.iter().all(|row| row.fn_count == count)
    {
        let owned: Vec<&TableRow> = named
            .into_iter()
            .filter(|row| row.fn_index == index)
            .collect();
        if owned
            .windows(2)
            .all(|pair| pair[0].func_key == pair[1].func_key)
        {
            return Ok(owned);
        }
    }
    Err(syn::Error::new(
        err_span,
        format!(
            "gc_roots: the table rows of {fn_ident} do not say which fn of that name owns them \
             ({count} in this file); write gc-roots.table.json again"
        ),
    ))
}

/// The name of every fn in `source`, in any module, impl, body or `cfg`, and
/// where it starts. `fn_names` of `liveness.rs` in majit-translate reads the
/// same list for the table's `fn_index` and `fn_count`.
fn fn_names(source: &str) -> Option<Vec<(String, LineColumn)>> {
    struct CompilerSpans;
    impl Drop for CompilerSpans {
        fn drop(&mut self) {
            proc_macro2::fallback::unforce();
        }
    }
    // The compiler gives every token of a parsed string the span of the
    // attribute; proc-macro2's own lexer keeps the position in the string.
    proc_macro2::fallback::force();
    let _compiler_spans = CompilerSpans;
    let mut names = Vec::new();
    push_fn_names(source.parse().ok()?, &mut names);
    Some(names)
}

fn push_fn_names(tokens: TokenStream, names: &mut Vec<(String, LineColumn)>) {
    let mut after_fn = false;
    for token in tokens {
        let is_fn = matches!(&token, TokenTree::Ident(word) if word == "fn");
        match token {
            TokenTree::Ident(name) if after_fn => {
                names.push((name.unraw().to_string(), name.span().start()));
            }
            TokenTree::Group(group) => push_fn_names(group.stream(), names),
            _ => {}
        }
        after_fn = is_fn;
    }
}

/// Product selection (`matched_rows`) plus `decide_row`. Shared by the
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
        &matched_rows(rows, fn_ident, impl_self, loc, err_span)?,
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
            fn_index: 0,
            fn_count: 1,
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

    /// The segments selected for the fn named `f` at `(line, column)` of
    /// `source`, from `(func_key, segment, fn_index, fn_count)` rows.
    fn select(
        source: &str,
        (line, column): (usize, usize),
        rows: &[(&str, &str, usize, usize)],
    ) -> Result<Vec<String>, String> {
        let rows: Vec<TableRow> = rows
            .iter()
            .map(|(func_key, segment, fn_index, fn_count)| {
                let mut row = row("f", None, segment, 0, 1, &["a"]);
                row.func_key = func_key.to_string();
                row.fn_index = *fn_index;
                row.fn_count = *fn_count;
                row
            })
            .collect();
        let loc = FnLoc {
            local_file: None,
            source: Some(source.to_string()),
            at: LineColumn { line, column },
        };
        matched_rows(&rows, "f", None, &loc, Span::call_site())
            .map(|rows| rows.iter().map(|row| row.segment.clone()).collect())
            .map_err(|err| err.to_string())
    }

    #[test]
    fn the_position_chooses_between_fns_that_share_a_name() {
        let source = "mod a { fn f() {} }\n\nmod b {\n fn f() {}\n}\nfn f() {}\n";
        let rows = [
            ("m::a::f", "foo", 0, 3),
            ("m::b::f", "bar", 1, 3),
            ("m::b::f", "baz", 1, 3),
        ];
        assert_eq!(select(source, (1, 11), &rows).unwrap(), ["foo"]);
        assert_eq!(select(source, (4, 4), &rows).unwrap(), ["bar", "baz"]);
        // No collecting call in the third one.
        assert!(select(source, (6, 3), &rows).unwrap().is_empty());
    }

    #[test]
    fn fns_that_share_a_name_and_a_line_are_told_apart() {
        let source = "impl A { fn f() {} } impl B { fn f() {} }\n";
        let rows = [("m::A::f", "foo", 0, 2), ("m::B::f", "bar", 1, 2)];
        assert_eq!(select(source, (1, 12), &rows).unwrap(), ["foo"]);
        assert_eq!(select(source, (1, 33), &rows).unwrap(), ["bar"]);
    }

    #[test]
    fn a_nested_fn_does_not_own_the_rows_of_the_outer_one() {
        let source = "fn f(a: T) {\n    fn f() {}\n    foo(a);\n}\n";
        let rows = [("m::f", "foo", 0, 2)];
        assert_eq!(select(source, (1, 3), &rows).unwrap(), ["foo"]);
        assert!(select(source, (2, 7), &rows).unwrap().is_empty());
    }

    #[test]
    fn rows_that_do_not_name_their_fn_are_an_error() {
        let two = "fn f() {}\nfn f() {}\n";
        for (source, rows) in [
            // The file had one `f`, then two; or two, then one.
            (two, vec![("m::f", "foo", 0, 1)]),
            ("fn f() {}\n", vec![("m::f", "foo", 0, 2)]),
            // Two owners for one position.
            (two, vec![("m::f", "foo", 0, 2), ("n::f", "bar", 0, 2)]),
            (
                "fn f() {}\n",
                vec![("m::f", "foo", 0, 1), ("n::f", "bar", 0, 1)],
            ),
        ] {
            assert!(
                select(source, (1, 3), &rows)
                    .unwrap_err()
                    .contains("which fn of that name owns them"),
                "{source:?} {rows:?}"
            );
        }
        // The fn is not in the list, or there is no list.
        assert!(select(two, (7, 3), &[("m::f", "foo", 0, 2)]).is_err());
        assert!(select("fn f() {", (1, 3), &[("m::f", "foo", 0, 1)]).is_err());
    }

    #[test]
    fn fn_names_reads_tokens() {
        let source = "fn f() {}\npub unsafe fn f<T>() {}\nfn ff() {}\nxfn!(f);\n\
                      // fn f()\nfn g() { f(); }\nfn\tr#f() {}\nfn\nf() {}\n\
                      fn /* c */ // d\n f() {}\ntype X = fn(f);\n\
                      /* fn f() {} /* fn f() {} */ fn f() {} */\n\
                      const S: [&str; 2] = [\"fn f() {}\", r#\"\" fn f() {}\"#];\n";
        let at = |ident: &str| -> Vec<(usize, usize)> {
            fn_names(source)
                .unwrap()
                .iter()
                .filter(|(name, _)| name == ident)
                .map(|(_, at)| (at.line, at.column))
                .collect()
        };
        assert_eq!(at("f"), [(1, 3), (2, 14), (7, 3), (9, 0), (11, 1)]);
        assert_eq!(at("ff"), [(3, 3)]);
        assert!(at("h").is_empty());
    }

    #[test]
    fn select_and_decide_skips_non_matching_fn_ident() {
        let func = parse_fn("fn f(a: T) { foo(a); }");
        let rows = [
            row("f", None, "foo", 0, 1, &["a"]),
            row("g", None, "foo", 0, 1, &["a"]),
        ];
        let loc = fn_loc_of(&func.sig);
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
