//! Generated residual-call shims — the genc analogue for policy-declined graphs.
//!
//! RPython's `getfunctionptr` / `handle_residual_call` give every residual
//! callee a callable address because genc `FunctionCodeGenerator` emits every
//! graph as a C function. pyre has no genc, so a policy-declined graph
//! (`look_inside_graph` reasons such as `loop-without-unroll_safe`) keeps a
//! `symbolic_fnaddr_for_path` hash unless a macro trampoline or hand list
//! bound one. This module collects those residual targets and emits
//! `extern "C"` shims whose ABI matches the calldescr the codewriter already
//! computed.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use syn::parse::Parser;

use majit_charon_reader::Llbc;
use majit_charon_reader::ullbc::{FunDecl, TyRef, TypeDeclKind};
use serde::{Deserialize, Serialize};

use crate::codewriter::call::{BoundFnAddr, CallDescriptor};
use crate::codewriter::fnaddr_publication::{self, type_to_turbofish_expr};
use crate::front::clause_spec::{decl_is_generic, fnaddr_impl_meta};
use crate::parse::CallPath;

/// One residual callee the pipeline may emit a shim for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidualShimTarget {
    /// CallPath spelling `symbolic_fnaddr_for_path` recorded.
    pub path: String,
    /// FunDecl `name_path` used as the Rust call.
    pub rust_path: String,
    /// `CallDescr.arg_classes`.
    pub arg_classes: String,
    /// `CallDescr.result_type`.
    pub result_type: char,
    /// Compilable Rust types for each ABI argument, parallel to `arg_classes`.
    pub arg_rust_types: Vec<String>,
    /// Compilable Rust return type (Ok payload when the FunDecl returns `Result`).
    pub ret_rust_type: String,
    /// The FunDecl returns `Result<T, E>`; the shim publishes `E` through
    /// `ResidualError`.
    pub result_is_exc: bool,
    pub is_unsafe: bool,
    pub is_generic: bool,
    pub is_method: bool,
    pub public: bool,
    pub crate_name: String,
    /// True when a parameter or result type cannot be converted.
    pub unsupported_type: bool,
    /// Call-site generic type arguments spelled as Rust paths. Empty when
    /// the residual names a monomorphic item. The shim instantiates
    /// `rust_path` with these args (`popvalues::<H>`).
    pub generic_rust_args: Vec<String>,
    /// The FunDecl lives in an impl block and `rust_path` is a nameable
    /// UFCS / inherent path. False rejects an Impl item the catalog could
    /// not rewrite — the LLBC `Impl` path element, not a rendered `"<Impl>"`.
    pub impl_callable: bool,
    /// Parallel to `arg_rust_types`: reconstruction for a nullable-STR enum
    /// argument, filled from the TypeDecl at catalog time.
    #[serde(default)]
    pub(crate) nullable_str_enum_args: Vec<Option<crate::front::mir::NullableStrEnum>>,
    /// Per argument word: the word is the `MutRef<T>` cell of an exclusive
    /// borrow, not the reference in it. The callers' ABI, which the Rust
    /// declaration does not state. Empty means no cell.
    #[serde(default)]
    pub cell_words: Vec<bool>,
}

/// Counts printed by the consuming build script.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidualShimCensus {
    pub emitted: usize,
    pub unnameable: usize,
    pub generic: usize,
    pub unsupported_type: usize,
}

impl ResidualShimCensus {
    pub fn line(&self) -> String {
        format!(
            "shim-emitted={} shim-unnameable={} shim-generic={} shim-unsupported-type={}",
            self.emitted, self.unnameable, self.generic, self.unsupported_type
        )
    }
}

/// FunDecl snapshot harvested from one loaded LLBC.
#[derive(Debug, Clone)]
pub struct LlbcFnCatalogEntry {
    pub path: String,
    /// `CallPath` the residual records (`registered_path_for_fun_decl`).
    /// Trait-impl methods register as `Owner::method`, not `<Impl>::method`.
    pub lookup_path: String,
    /// Rust item the generated shim calls: UFCS for a trait-impl method,
    /// `Owner::method` for an inherent impl, `name_path` for a free function.
    /// The owner of a generic impl keeps the impl's type variables
    /// (`Owner::<v0, v1>::method`); [`instantiated_callable_path`] fills them.
    pub callable_path: String,
    pub crate_name: String,
    pub public: bool,
    pub is_generic: bool,
    pub is_method: bool,
    pub is_unsafe: bool,
    pub arg_rust_types: Option<Vec<String>>,
    pub ret_rust_type: Option<ShimReturn>,
    /// The FunDecl's `item_meta.name` contains an `Impl` path element and
    /// `callable_path` was rewritten to UFCS or `Owner::method`. False when
    /// the Impl item could not be named in Rust.
    pub impl_callable: bool,
    pub(crate) nullable_str_enum_args: Vec<Option<crate::front::mir::NullableStrEnum>>,
    /// Parallel to the signature inputs: [`tyref_packs_instance_bits`].
    pub(crate) args_pack_instance_bits: Vec<bool>,
    /// Some signature input is a borrow the callee's graph receives as the
    /// borrowed word ([`tyref_borrows_a_word`]), where its Rust body reads an
    /// address. A `&mut` one is also an extra result of that graph.
    pub(crate) borrows_a_word: bool,
    /// [`result_lacks_instance_word`] of the result (`Ok` payload of a
    /// `Result`), or an items-base accessor, whose native result points past
    /// the header of the array its graph returns.
    pub(crate) ret_lacks_instance_word: bool,
    /// Leading type parameters that belong to the trait of a provided
    /// method: `Self` and the trait's own. `0` for every other FunDecl.
    pub(crate) trait_type_argc: usize,
}

/// Return side of a catalogued FunDecl.
#[derive(Debug, Clone)]
pub struct ShimReturn {
    pub rust_type: String,
    pub is_exc: bool,
}

/// Harvest every local FunDecl that could become a residual shim.
pub fn catalog_from_llbc(llbc: &Llbc) -> Vec<LlbcFnCatalogEntry> {
    let crate_name = llbc.crate_name().to_string();
    let mut entries = Vec::new();
    for fd in llbc.iter_fun_decls() {
        if !fd.item_meta.is_local {
            continue;
        }
        if fd.is_global_initializer().is_some() {
            continue;
        }
        let path = fd.item_meta.name_path();
        if path.is_empty() {
            continue;
        }
        if crate::front::mir::frame_anchor::fun_decl_erased_anchor_abi(fd, llbc)
            || crate::front::mir::frame_box::fun_decl_erased_frame_box_abi(fd, llbc)
        {
            continue;
        }
        let lookup_path = crate::front::mir::registered_path_for_fun_decl(llbc, fd).canonical_key();
        let (callable_path, impl_callable) = callable_rust_path(fd, llbc);
        let arg_rust_types = fd
            .signature
            .inputs
            .iter()
            .map(|ty| {
                let rust = shim_ty_to_rust(ty, llbc)?;
                rust_ty_catalog_ok(&rust).then_some(rust)
            })
            .collect::<Option<Vec<_>>>();
        let nullable_str_enum_args = fd
            .signature
            .inputs
            .iter()
            .map(|ty| crate::front::mir::tyref_nullable_str_enum(ty, llbc))
            .collect();
        let ret_rust_type = shim_return_ty(&fd.signature.output, llbc)
            .filter(|ret| rust_ty_catalog_ok(&ret.rust_type) || ret.rust_type == "()");
        let args_pack_instance_bits = fd
            .signature
            .inputs
            .iter()
            .map(|ty| tyref_packs_instance_bits(ty, llbc))
            .collect();
        let borrows_a_word = fd
            .signature
            .inputs
            .iter()
            .any(|ty| tyref_borrows_a_word(ty, llbc));
        // `l.ll_items()` is `l.items` (`rlist.py`): the callee's graph returns
        // the array it was passed, its Rust body the address of `items[0]`.
        let ret_lacks_instance_word =
            crate::front::mir::items_block_accessor_returns_its_block(&path)
                || match tyref_result_args(&fd.signature.output, llbc) {
                    Some((ok, _)) => result_lacks_instance_word(&ok, llbc),
                    None => result_lacks_instance_word(&fd.signature.output, llbc),
                };
        entries.push(LlbcFnCatalogEntry {
            path,
            lookup_path,
            callable_path,
            crate_name: crate_name.clone(),
            public: fd.item_meta.attr_info.public,
            is_generic: decl_is_generic(fd),
            is_method: decl_is_method(fd),
            is_unsafe: fd.signature.is_unsafe,
            arg_rust_types,
            ret_rust_type,
            impl_callable,
            nullable_str_enum_args,
            args_pack_instance_bits,
            borrows_a_word,
            ret_lacks_instance_word,
            trait_type_argc: provided_method_trait_type_argc(fd),
        });
    }
    entries
}

/// Clause 0 of a provided method's binder is the trait predicate on `Self`,
/// and its type arguments head the method's own (`FunctionDesc.cachedgraph`
/// keys the copy per class by them).
fn provided_method_trait_type_argc(fd: &FunDecl) -> usize {
    if !fd.is_trait_default() {
        return 0;
    }
    fd.generics
        .as_ref()
        .and_then(|generics| generics.trait_clauses.first())
        .map_or(0, |trait_self| trait_self.types.len())
}

/// Whether a borrowed `ty` crosses the residual ABI as the pointee's word: an
/// integer (`rint.py` `IntegerRepr`), or the object pointer a one-field key
/// wraps (`&StrKey`), where the Rust body would read the object header as the
/// key. A `&PyError` is rebuilt by [`error_handle_ref_ty`].
fn tyref_borrows_a_word(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::mir::tyref_borrow_is_its_word(ty, llbc)
        || matches!(
            crate::ty_shape_of(ty, llbc, &HashSet::new()),
            crate::pipeline::TyShape::BorrowedScalarAdt { .. }
        ) && !shim_ty_to_rust(ty, llbc).is_some_and(|rust| error_handle_ref_ty(&rust).is_some())
}

fn decl_is_method(fd: &FunDecl) -> bool {
    if fd.is_adt_constructor() {
        return true;
    }
    if fd.item_meta.trait_impl_id().is_some() {
        return true;
    }
    if fd.item_meta.has_impl_path_elem() {
        return true;
    }
    matches!(fd.first_arg_local_name().as_deref(), Some("self"))
}

fn shim_return_ty(ty: &TyRef, llbc: &Llbc) -> Option<ShimReturn> {
    if let Some((ok, err)) = tyref_result_args(ty, llbc) {
        let rust_type = shim_ty_to_rust(&ok, llbc)?;
        // `residual_result_*` is bounded on `E: ResidualError`. Emit that
        // path only when this artefact's `trait_impls` table has that impl
        // for `E` — the same fact the generated shim must satisfy to
        // compile, independent of how `E` is spelled.
        if !tyref_implements_residual_error(&err, llbc) {
            return None;
        }
        return Some(ShimReturn {
            rust_type,
            is_exc: true,
        });
    }
    Some(ShimReturn {
        rust_type: shim_ty_to_rust(ty, llbc)?,
        is_exc: false,
    })
}

/// Whether `ty` is an ADT whose LLBC `trait_impls` include
/// `ResidualError` — the bound [`residual_result_i64`] /
/// [`residual_result_f64`] / [`residual_result_void`] require.
///
/// [`residual_result_i64`]: majit_ir::helper_fnaddr::residual_result_i64
/// [`residual_result_f64`]: majit_ir::helper_fnaddr::residual_result_f64
/// [`residual_result_void`]: majit_ir::helper_fnaddr::residual_result_void
fn tyref_implements_residual_error(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(body) = tyref_body(ty, llbc) else {
        return false;
    };
    let Some(err_id) = tyexpr_nominal_adt_id(body, llbc) else {
        return false;
    };
    llbc.trait_impls_raw()
        .iter()
        .any(|row| residual_error_impl_self_adt(row, llbc) == Some(err_id))
}

fn residual_error_impl_self_adt(row: &serde_json::Value, llbc: &Llbc) -> Option<u64> {
    let impl_trait = row.get("impl_trait")?;
    let trait_id = impl_trait.get("id").and_then(serde_json::Value::as_u64)?;
    let decl = llbc.trait_by_id(trait_id)?;
    // Identity of the trait `residual_result_*` is generic over, the same
    // way `has_explicit_drop_impl` identifies `core::ops::drop::Drop`.
    if decl.item_meta.name_path() != "majit_ir::helper_fnaddr::ResidualError" {
        return None;
    }
    let self_ty = impl_trait
        .get("generics")?
        .get("types")?
        .as_array()?
        .first()?;
    tyexpr_nominal_adt_id(self_ty, llbc)
}

fn tyexpr_nominal_adt_id(v: &serde_json::Value, llbc: &Llbc) -> Option<u64> {
    let mut v = v;
    for _ in 0..24 {
        if let Some(id) = v.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            if let Some(adt) = llbc.dedup_to_adt_def_id(id) {
                return peel_alias_adt_id(adt, llbc);
            }
            v = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = v.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            v = &arr[1];
            continue;
        }
        break;
    }
    let adt = v.get("Adt")?.as_object()?;
    let id = crate::front::mir::type_decl_ref_adt_id(adt)?;
    peel_alias_adt_id(id, llbc)
}

fn peel_alias_adt_id(id: u64, llbc: &Llbc) -> Option<u64> {
    let td = llbc.type_by_id(id)?;
    if let TypeDeclKind::Alias(aliased) = &td.kind {
        return tyexpr_nominal_adt_id(alias_inner(aliased), llbc);
    }
    Some(id)
}

/// Charon stores a type alias as a `TyRef` or as `{"aliased_ty": <TyRef>}`
/// (`TypeDeclKind::Alias`, mir.rs `spill_payloads_of_adt`). `TyRef`'s
/// untagged `Other` arm accepts the wrapper object, so the `aliased_ty`
/// key has to be read before the body is parsed as a `TyRef`.
fn alias_tyref(body: &serde_json::Value) -> Option<TyRef> {
    serde_json::from_value(alias_inner(body).clone()).ok()
}

fn alias_inner(body: &serde_json::Value) -> &serde_json::Value {
    body.get("aliased_ty").unwrap_or(body)
}

/// Whether the residual converters would move the native bits of `ty` where
/// an `'r'` word names an instance.
///
/// `residual_value_to_word` / `residual_word_to_value` copy a value of at
/// most one word into the ABI word. For a pointer newtype those bits are
/// the instance address. A struct, tuple or payload enum that holds no
/// pointer is a `malloc`ed `GcStruct` on the translated side (`rclass.py`
/// `InstanceRepr`, `rtuple.py` `TupleRepr`), so its field bits are not an
/// address: `EvalActivationGuard { armed: true }` would reach
/// `getfield(armed)` as the pointer `1`.
fn tyref_packs_instance_bits(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(body) = tyref_body(ty, llbc).and_then(|body| peel_tyexpr(body, llbc)) else {
        return false;
    };
    let Some(adt) = body.get("Adt").and_then(serde_json::Value::as_object) else {
        return false;
    };
    if let Some(td) = adt
        .get("id")
        .and_then(serde_json::Value::as_u64)
        .and_then(|id| llbc.type_by_id(id))
    {
        // A transparent wrapper is its field: `GcRef(usize)` is the GCREF.
        if td.is_repr_transparent() {
            return false;
        }
        if let TypeDeclKind::Alias(aliased) = &td.kind {
            return alias_tyref(aliased).is_some_and(|ty| tyref_packs_instance_bits(&ty, llbc));
        }
    }
    pointer_free_size_align(body, llbc, 0).is_some_and(|(size, _)| (1..=8).contains(&size))
}

/// Whether no residual converter gives a result of type `ty` the `'r'` word
/// of an instance the translated caller can hold.
///
/// The caller's own graph would `malloc` a `GcStruct` for a struct, tuple or
/// payload enum (`rclass.py` `new_instance`, `rtuple.py` `newtuple`).
/// `residual_value_to_word` moves a value wider than one word into a native
/// box instead: no GC type id describes that box, so the collector neither
/// traces the references in it nor frees it. A one-word value that owns a
/// resource (a lock guard, a GC root handle) fits the word, but nothing on
/// the translated side runs its destructor.
fn result_lacks_instance_word(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_packs_instance_bits(ty, llbc) {
        return true;
    }
    if let Some(rust_ty) = shim_ty_to_rust(ty, llbc)
        && (managed_word_expr(&rust_ty, "").is_some()
            || option_pointer_none_null(&rust_ty).is_some())
    {
        return false;
    }
    let Some(body) = tyref_body(ty, llbc).and_then(|body| peel_tyexpr(body, llbc)) else {
        return false;
    };
    let Some(adt) = body.get("Adt").and_then(serde_json::Value::as_object) else {
        return false;
    };
    if adt.get("builtin").and_then(serde_json::Value::as_str) == Some("Tuple") {
        return adt
            .get("generics")
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
            .is_some_and(|elems| !elems.is_empty());
    }
    let Some(td) = adt
        .get("id")
        .and_then(serde_json::Value::as_u64)
        .and_then(|id| llbc.type_by_id(id))
    else {
        return false;
    };
    if let TypeDeclKind::Alias(aliased) = &td.kind {
        return alias_tyref(aliased).is_some_and(|ty| result_lacks_instance_word(&ty, llbc));
    }
    // An empty target names this artefact's host.
    if !matches!(
        td.size_align_for_target(llbc, ""),
        Ok(Some((Some(size), _))) if size <= 8
    ) {
        return true;
    }
    // A one-word std owner (`Box`, `Rc`) is the pointer it owns, and the
    // caller's drop of that pointer releases it.
    let std_owner = matches!(
        td.item_meta.name_path_str().split("::").next(),
        Some("alloc" | "core" | "std")
    );
    !std_owner && crate::front::mir::tyref_needs_drop_glue(ty, llbc)
}

/// Follow `Deduplicated` / `Value` wrappers to the type expression itself.
fn peel_tyexpr<'a>(mut v: &'a serde_json::Value, llbc: &'a Llbc) -> Option<&'a serde_json::Value> {
    for _ in 0..24 {
        if let Some(id) = v.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            v = llbc.dedup_body(id)?;
        } else if let Some([_, body]) = v
            .get("Value")
            .and_then(serde_json::Value::as_array)
            .map(Vec::as_slice)
        {
            v = body;
        } else {
            return Some(v);
        }
    }
    None
}

/// Byte size and alignment of a type whose every leaf is a scalar literal.
/// `None` when a leaf is a pointer, a type variable or an opaque type.
fn pointer_free_size_align(v: &serde_json::Value, llbc: &Llbc, depth: usize) -> Option<(u64, u64)> {
    if depth > 24 {
        return None;
    }
    let v = peel_tyexpr(v, llbc)?;
    if let Some(lit) = v.get("Literal").or_else(|| v.get("Scalar")) {
        let size = match crate::front::mir::charon_literal_to_ast_string(lit).as_str() {
            "bool" | "i8" | "u8" => 1,
            "i16" | "u16" | "f16" => 2,
            "i32" | "u32" | "f32" | "char" => 4,
            "i64" | "u64" | "isize" | "usize" | "f64" => 8,
            "i128" | "u128" | "f128" => 16,
            _ => return None,
        };
        return Some((size, size));
    }
    let adt = v.get("Adt")?.as_object()?;
    if adt.get("builtin").and_then(serde_json::Value::as_str) == Some("Tuple") {
        let elems = adt.get("generics")?.get("types")?.as_array()?;
        return aggregate_size_align(
            elems
                .iter()
                .map(|elem| pointer_free_size_align(elem, llbc, depth + 1)),
        );
    }
    let td = llbc.type_by_id(adt.get("id")?.as_u64()?)?;
    let field = |field: &majit_charon_reader::ullbc::FieldDecl| {
        pointer_free_size_align(tyref_body(&field.ty, llbc)?, llbc, depth + 1)
    };
    match &td.kind {
        TypeDeclKind::Struct(fields) => aggregate_size_align(fields.iter().map(field)),
        TypeDeclKind::Enum(variants) => {
            for payload in variants.iter().flat_map(|variant| &variant.fields) {
                field(payload)?;
            }
            // The tag's place depends on niches, so the size is the one
            // Charon recorded. An empty target names this artefact's host.
            match td.size_align_for_target(llbc, "") {
                Ok(Some((Some(size), Some(align)))) => Some((size, align)),
                _ => None,
            }
        }
        TypeDeclKind::Alias(aliased) => {
            pointer_free_size_align(alias_inner(aliased), llbc, depth + 1)
        }
        _ => None,
    }
}

/// `repr(Rust)` orders fields by alignment, so only the tail is padded.
fn aggregate_size_align(fields: impl Iterator<Item = Option<(u64, u64)>>) -> Option<(u64, u64)> {
    let (mut size, mut align) = (0u64, 1u64);
    for field in fields {
        let (field_size, field_align) = field?;
        size += field_size;
        align = align.max(field_align);
    }
    Some((size.next_multiple_of(align), align))
}

/// Whether an `'r'` slot of `descriptor` would carry the native bits of an
/// aggregate instead of its instance address.
fn args_pack_instance_bits_in_ref_word(
    entry: &LlbcFnCatalogEntry,
    descriptor: &CallDescriptor,
) -> bool {
    let Some(args) = &entry.arg_rust_types else {
        return false;
    };
    let mut classes = descriptor.arg_classes.chars().filter(|c| *c != 'v');
    args.iter().enumerate().any(|(i, ty)| {
        let class = classes.next();
        for _ in 1..rust_ty_abi_words(ty) {
            classes.next();
        }
        class == Some('r') && entry.args_pack_instance_bits.get(i) == Some(&true)
    })
}

/// Collect residual shim targets from policy-declined residual calls.
pub(crate) fn collect_residual_shim_targets(
    policy_declined: &HashSet<CallPath>,
    residual_call_descrs: &HashMap<CallPath, CallDescriptor>,
    bound_fnaddrs: &HashMap<CallPath, BoundFnAddr>,
    catalog: &[LlbcFnCatalogEntry],
) -> Vec<ResidualShimTarget> {
    let callable_templates: Vec<String> = catalog
        .iter()
        .map(|entry| strip_turbofish(&entry.callable_path))
        .collect();
    let mut by_path: HashMap<&str, &LlbcFnCatalogEntry> = HashMap::new();
    for (entry, callable) in catalog.iter().zip(&callable_templates) {
        by_path.entry(entry.path.as_str()).or_insert(entry);
        if entry.lookup_path != entry.path {
            by_path.entry(entry.lookup_path.as_str()).or_insert(entry);
        }
        if *callable != entry.path && *callable != entry.lookup_path {
            by_path.entry(callable.as_str()).or_insert(entry);
        }
    }
    let mut targets = Vec::new();
    let mut seen = HashSet::new();
    let mut residual_paths: Vec<&CallPath> = residual_call_descrs.keys().collect();
    residual_paths.extend(
        policy_declined
            .iter()
            .filter(|path| !residual_call_descrs.contains_key(*path)),
    );
    residual_paths.sort_by_key(|path| path.canonical_key());
    residual_paths.dedup_by_key(|path| path.canonical_key());
    for path in residual_paths {
        if bound_fnaddrs.contains_key(path) {
            continue;
        }
        let Some(descriptor) = residual_call_descrs.get(path) else {
            continue;
        };
        let key = path.canonical_key();
        if !seen.insert(key.clone()) {
            continue;
        }
        let (template_key, generic_rust_args) = split_instance_path(&key);
        let entry = lookup_catalog(&by_path, catalog, &key)
            .or_else(|| lookup_catalog(&by_path, catalog, &template_key));
        let Some(entry) = entry else {
            continue;
        };
        let rust_path = instantiated_callable_path(
            &entry.callable_path,
            entry.trait_type_argc,
            &generic_rust_args,
        );
        let subst = |ty: &str| substitute_type_vars(ty, &generic_rust_args);
        let arg_rust_types_subst = entry
            .arg_rust_types
            .as_ref()
            .map(|args| args.iter().map(|ty| subst(ty)).collect::<Vec<_>>());
        let ret_rust_type_subst = entry.ret_rust_type.as_ref().map(|ret| ShimReturn {
            rust_type: subst(&ret.rust_type),
            is_exc: ret.is_exc,
        });
        // Refused here, the call keeps its symbolic address and the callee's
        // own JitCode runs, which `malloc`s the instance.
        // The catalogue classified the declaration; a call at concrete types
        // can return a type that has its own conversion (`(T, T)` at rbigint).
        let result_has_managed_word = ret_rust_type_subst
            .as_ref()
            .is_some_and(|ret| managed_word_expr(&ret.rust_type, "").is_some());
        let result_lacks_word = descriptor.result_type == 'r'
            && entry.ret_lacks_instance_word
            && !result_has_managed_word;
        let unsupported_type = entry.borrows_a_word
            || result_lacks_word
            || args_pack_instance_bits_in_ref_word(entry, descriptor)
            || arg_rust_types_subst.is_none()
            || ret_rust_type_subst.is_none()
            || arg_rust_types_subst.as_ref().is_some_and(|args| {
                args.iter()
                    .any(|ty| type_var_placeholder_in(ty) || !rust_ty_convertible(ty))
                    || args.iter().map(|ty| rust_ty_abi_words(ty)).sum::<usize>()
                        != descriptor.arg_classes.chars().filter(|c| *c != 'v').count()
            })
            || ret_rust_type_subst.as_ref().is_some_and(|ret| {
                ret.rust_type != "()"
                    && (type_var_placeholder_in(&ret.rust_type)
                        || !rust_ty_convertible(&ret.rust_type))
            });
        let (arg_rust_types, ret_rust_type, result_is_exc) =
            match (&arg_rust_types_subst, &ret_rust_type_subst) {
                (Some(args), Some(ret)) if !unsupported_type => {
                    (args.clone(), ret.rust_type.clone(), ret.is_exc)
                }
                _ => (Vec::new(), String::new(), false),
            };
        targets.push(ResidualShimTarget {
            path: key,
            rust_path,
            arg_classes: descriptor.arg_classes.clone(),
            result_type: descriptor.result_type,
            arg_rust_types,
            ret_rust_type,
            result_is_exc,
            is_unsafe: entry.is_unsafe,
            is_generic: entry.is_generic,
            is_method: entry.is_method,
            public: entry.public,
            crate_name: entry.crate_name.clone(),
            unsupported_type,
            generic_rust_args,
            impl_callable: entry.impl_callable,
            nullable_str_enum_args: entry.nullable_str_enum_args.clone(),
            cell_words: Vec::new(),
        });
    }
    targets.sort_by(|a, b| a.path.cmp(&b.path));
    targets
}

fn lookup_catalog<'a>(
    by_path: &HashMap<&str, &'a LlbcFnCatalogEntry>,
    catalog: &'a [LlbcFnCatalogEntry],
    key: &str,
) -> Option<&'a LlbcFnCatalogEntry> {
    if let Some(entry) = by_path.get(key) {
        return Some(*entry);
    }
    // JitCode reloc / harvest spelling is `Owner::<impl Trait>::method`.
    // Catalog `callable_path` is UFCS `<Owner as Trait>::method`, with a
    // crate-qualified Self when the reloc stripped the crate segment.
    if let Some(ufcs) = impl_angle_path_to_ufcs(key) {
        if let Some(entry) = by_path.get(ufcs.as_str()) {
            return Some(*entry);
        }
        let mut ufcs_matches = catalog.iter().filter(|entry| {
            entry.callable_path == ufcs
                || ufcs_callable_matches_harvest(&entry.callable_path, &ufcs)
        });
        if let Some(first) = ufcs_matches.next()
            && ufcs_matches.next().is_none()
        {
            return Some(first);
        }
    }
    let suffix = format!("::{key}");
    let mut matches = catalog.iter().filter(|entry| {
        entry.path == key
            || entry.lookup_path == key
            || entry.callable_path == key
            || entry.path.ends_with(&suffix)
            || entry.lookup_path.ends_with(&suffix)
    });
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

/// `Owner::<impl Trait>::method` → `<Owner as Trait>::method`.
fn impl_angle_path_to_ufcs(key: &str) -> Option<String> {
    const MARKER: &str = "::<impl ";
    let mut depth = 0i32;
    let mut marker_at = None;
    let bytes = key.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => depth += 1,
            b'>' => depth -= 1,
            b':' if depth == 0 && key[i..].starts_with(MARKER) => {
                marker_at = Some(i);
                break;
            }
            _ => {}
        }
        i += 1;
    }
    let at = marker_at?;
    let owner = &key[..at];
    let after = &key[at + MARKER.len()..];
    depth = 0;
    let mut trait_end = None;
    let after_bytes = after.as_bytes();
    let mut j = 0usize;
    while j < after_bytes.len() {
        match after_bytes[j] {
            b'<' => depth += 1,
            b'>' => {
                if depth == 0 && after[j..].starts_with(">::") {
                    trait_end = Some(j);
                    break;
                }
                depth -= 1;
            }
            _ => {}
        }
        j += 1;
    }
    let trait_end = trait_end?;
    // `render_trait_impl` puts the impl's trait generic args (often Self)
    // on the harvest marker; `ufcs_callable_path` uses the trait
    // `name_path` without those args.
    let trait_ty = strip_trailing_generic_args(&after[..trait_end]);
    let method = &after[trait_end + ">::".len()..];
    if owner.is_empty() || trait_ty.is_empty() || method.is_empty() {
        return None;
    }
    Some(format!("<{owner} as {trait_ty}>::{method}"))
}

/// `Trait<Args>` → `Trait`. A trailing `>` with no matching `<` is left.
fn strip_trailing_generic_args(ty: &str) -> &str {
    let bytes = ty.as_bytes();
    if bytes.last() != Some(&b'>') {
        return ty;
    }
    let mut depth = 0i32;
    for (i, &b) in bytes.iter().enumerate().rev() {
        match b {
            b'>' => depth += 1,
            b'<' => {
                depth -= 1;
                if depth == 0 {
                    return &ty[..i];
                }
            }
            _ => {}
        }
    }
    ty
}

/// Harvest UFCS used a crate-stripped Self; catalog UFCS keeps the crate.
fn ufcs_callable_matches_harvest(callable: &str, harvest_ufcs: &str) -> bool {
    let Some((self_c, rest_c)) = split_ufcs_self_and_rest(callable) else {
        return false;
    };
    let Some((self_h, rest_h)) = split_ufcs_self_and_rest(harvest_ufcs) else {
        return false;
    };
    if rest_c != rest_h {
        return false;
    }
    self_c == self_h || self_c.ends_with(&format!("::{self_h}"))
}

fn split_ufcs_self_and_rest(path: &str) -> Option<(&str, &str)> {
    let rest = path.strip_prefix('<')?;
    rest.split_once(" as ")
}

/// UFCS `<Self as Trait>::method` for a trait-impl FunDecl, `Owner::method`
/// for an inherent impl (`Owner::<v0, v1>::method` when the impl is
/// generic), otherwise `name_path`. The bool is whether that
/// spelling is a Rust path the shim crate can name: an `Impl` path element
/// that was not rewritten is not. The returned path is the Rust-source
/// spelling ([`rust_source_callable_path`]); lookup keys stay on
/// `name_path` / `lookup_path`.
fn callable_rust_path(fd: &FunDecl, llbc: &Llbc) -> (String, bool) {
    if let Some(ufcs) = ufcs_callable_path(fd, llbc) {
        return (rust_source_callable_path(&ufcs), true);
    }
    if let Some(inherent) = crate::front::mir::inherent_callable_rust_path(llbc, fd) {
        let impl_meta = fnaddr_impl_meta(fd, llbc);
        let generic_owner = impl_meta
            .impl_self_ty
            .filter(|_| impl_meta.impl_type_argc > 0);
        let callable = match (generic_owner, inherent.rsplit_once("::")) {
            (Some(owner), Some((_, method))) => {
                format!("{}::{method}", type_to_turbofish_expr(&owner))
            }
            _ => inherent,
        };
        return (rust_source_callable_path(&callable), true);
    }
    (
        rust_source_callable_path(&fd.item_meta.name_path()),
        !fd.item_meta.has_impl_path_elem(),
    )
}

fn ufcs_callable_path(fd: &FunDecl, llbc: &Llbc) -> Option<String> {
    let impl_id = fd.item_meta.trait_impl_id()?;
    let row = llbc.trait_impl_by_id(impl_id)?;
    let impl_trait = row.get("impl_trait")?;
    let trait_id = impl_trait.get("id")?.as_u64()?;
    let trait_path = llbc.trait_by_id(trait_id)?.item_meta.name_path();
    if trait_path.is_empty() {
        return None;
    }
    let self_ty = impl_trait
        .get("generics")?
        .get("types")?
        .as_array()?
        .first()?;
    let self_path = crate::front::clause_spec::spec_type_name(self_ty, llbc, 0, false);
    if self_path.is_empty() || self_path.starts_with('?') {
        return None;
    }
    let name_path = fd.item_meta.name_path();
    let leaf = name_path.rsplit("::").next()?;
    Some(format!(
        "<{} as {}>::{}",
        rust_source_callable_path(&self_path),
        rust_source_callable_path(&trait_path),
        rust_source_callable_path(leaf)
    ))
}

/// Split a residual path into the FunDecl template and call-site type args.
/// `shared_opcode::popvalues::<pyre_interpreter::pyframe::PyFrame>` →
/// (`shared_opcode::popvalues`, [`pyre_interpreter::pyframe::PyFrame`]).
///
/// `::<` at depth 0 is the callee's instantiation. Nested `::<` inside a
/// type argument is depth > 0 because it sits in `<...>`. Harvest
/// `Owner::<impl Trait>::method` and Charon `::<Impl>` are path markers,
/// not turbofish.
fn split_instance_path(path: &str) -> (String, Vec<String>) {
    let bytes = path.as_bytes();
    let mut depth = 0usize;
    let mut turbofish_at = None;
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        match bytes[i] {
            b'<' => {
                depth += 1;
                i += 1;
            }
            b'>' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b':' if depth == 0 && bytes[i + 1] == b':' && bytes[i + 2] == b'<' => {
                if is_impl_path_marker(&bytes[i..]) {
                    i += 3;
                    continue;
                }
                turbofish_at = Some(i);
                i += 3;
            }
            _ => i += 1,
        }
    }
    let Some(at) = turbofish_at else {
        return (path.to_string(), Vec::new());
    };
    let template = path[..at].to_string();
    let rest = &path[at + 3..];
    let args = rest.strip_suffix('>').unwrap_or(rest);
    (template, split_top_level_generic_args(args))
}

/// `::<impl Trait>` (harvest / identity) or Charon's `::<Impl>` segment.
fn is_impl_path_marker(rest: &[u8]) -> bool {
    if rest.starts_with(b"::<impl ") {
        return true;
    }
    let Some(after) = rest.strip_prefix(b"::<Impl") else {
        return false;
    };
    after.is_empty() || after.starts_with(b">") || after.starts_with(b"::")
}

fn split_top_level_generic_args(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    for (i, ch) in args.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let piece = args[start..i].trim();
                if !piece.is_empty() {
                    out.push(piece.to_string());
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let piece = args[start..].trim();
    if !piece.is_empty() {
        out.push(piece.to_string());
    }
    out
}

/// Residual lookup path that names the monomorphic instance. Regular
/// `graphs_from` keeps the template/spec segments; only the residual
/// funcptr / shim table uses this spelling.
pub fn residual_instance_callpath(path: CallPath, generic_rust_args: &[String]) -> CallPath {
    if generic_rust_args.is_empty() {
        return path;
    }
    let mut segs = path.segments.clone();
    if let Some(last) = segs.last_mut() {
        let leaf = residual_template_leaf(last);
        *last = format!("{}::<{}>", leaf, generic_rust_args.join(", "));
    }
    path.with_segments(segs)
}

fn residual_template_leaf(last: &str) -> String {
    let (base, _) = split_instance_path(last);
    match base.split_once("__spec_") {
        Some((name, _)) => name.to_string(),
        None => base,
    }
}

/// Spell the instance `generic_rust_args` selects.
///
/// The first `trait_type_argc` arguments of a provided trait method are `Self`
/// and the trait's own, which UFCS spells as `<Self as Trait<..>>::method`.
/// Otherwise Charon numbers an impl's type parameters before the method's own,
/// so the leading arguments replace the type variables the owner in `callable`
/// names. The rest is the item's turbofish.
fn instantiated_callable_path(
    callable: &str,
    trait_type_argc: usize,
    generic_rust_args: &[String],
) -> String {
    if generic_rust_args.is_empty() {
        return rust_source_callable_path(callable);
    }
    let args: Vec<String> = generic_rust_args
        .iter()
        .map(|ty| rust_source_callable_path(ty))
        .collect();
    let with_args = |item: &str, sep: &str, args: &[String]| {
        if args.is_empty() {
            item.to_string()
        } else {
            format!("{item}{sep}<{}>", args.join(", "))
        }
    };
    let (trait_args, fn_args) = args.split_at(trait_type_argc.min(args.len()));
    if let Some((self_ty, trait_args)) = trait_args.split_first() {
        let template = rust_source_callable_path(&split_instance_path(callable).0);
        if let Some((trait_path, method)) = template.rsplit_once("::") {
            let item = format!(
                "<{self_ty} as {}>::{method}",
                with_args(trait_path, "", trait_args)
            );
            return with_args(&item, "::", fn_args);
        }
    }
    let owner_argc = fnaddr_publication::type_var_token_argc(callable).min(args.len());
    let item =
        rust_source_callable_path(&fnaddr_publication::substitute_type_vars(callable, &args));
    with_args(&item, "::", &args[owner_argc..])
}

/// `path` without the generic arguments of any of its segments. A UFCS head
/// and the impl path markers are not generic arguments.
fn strip_turbofish(path: &str) -> String {
    crate::model::split_qualified_path(path)
        .into_iter()
        .enumerate()
        .filter(|(index, seg)| {
            *index == 0 || !seg.starts_with('<') || seg.starts_with("<impl ") || seg == "<Impl>"
        })
        .map(|(_, seg)| seg)
        .collect::<Vec<_>>()
        .join("::")
}

/// Spell `path` as compilable Rust source. Each `::` segment that is a
/// keyword writable as a raw identifier becomes `r#kw`. `syn::parse_str::<syn::Ident>`
/// accepts ordinary idents and already-raw `r#…` forms and rejects
/// keywords; `crate` / `self` / `Self` / `super` / `_` cannot be raw and
/// stay as written. Angle-bracket segments (`<Impl>`, `<Self as Trait>`,
/// turbofish args) are left intact so UFCS / `::<Impl>` markers keep their
/// syntax. Lookup keys keep the LLBC spelling.
fn rust_source_callable_path(path: &str) -> String {
    crate::model::split_qualified_path(path)
        .into_iter()
        .map(|seg| rust_source_ident(&seg))
        .collect::<Vec<_>>()
        .join("::")
}

/// Ordinary ASCII idents skip `syn::parse_str` so they do not accumulate
/// in proc-macro2's thread-local source map.
fn rust_source_ident(seg: &str) -> String {
    if is_plain_ascii_ident(seg) {
        let ident = proc_macro2::Ident::new(seg, proc_macro2::Span::call_site());
        let ts = proc_macro2::TokenStream::from(proc_macro2::TokenTree::Ident(ident));
        return match syn::parse2::<syn::Ident>(ts) {
            Ok(_) => seg.to_string(),
            Err(_) => {
                if matches!(seg, "_" | "crate" | "self" | "Self" | "super") {
                    seg.to_string()
                } else {
                    format!("r#{seg}")
                }
            }
        };
    }
    // ASCII that cannot be an ident, and has no span-bearing punctuation.
    if seg.is_ascii()
        && !seg
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b == b'/' || b == b'#')
    {
        return seg.to_string();
    }
    if syn::parse_str::<syn::Ident>(seg).is_ok() {
        return seg.to_string();
    }
    syn::parse_str::<syn::Ident>(&format!("r#{seg}"))
        .map(|ident| ident.to_string())
        .unwrap_or_else(|_| seg.to_string())
}

fn is_plain_ascii_ident(seg: &str) -> bool {
    let mut bytes = seg.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Target `cfg` names Cargo exposes to a build script as `CARGO_CFG_*`.
///
/// Boolean flags (`unix`, `windows`) are present-or-absent. Key/value
/// options (`target_os=linux`) keep the cargo comma-separated list.
#[derive(Debug, Clone, Default)]
pub struct TargetCfg {
    names: BTreeSet<String>,
    values: BTreeMap<String, Vec<String>>,
}

impl TargetCfg {
    /// `CARGO_CFG_UNIX`, `CARGO_CFG_TARGET_OS`, … as cargo sets them on
    /// the build script for the crate being compiled.
    pub fn from_cargo_env() -> Self {
        let mut names = BTreeSet::new();
        let mut values = BTreeMap::new();
        for (key, value) in std::env::vars() {
            let Some(rest) = key.strip_prefix("CARGO_CFG_") else {
                continue;
            };
            let name = rest.to_ascii_lowercase();
            names.insert(name.clone());
            if !value.is_empty() {
                values.insert(name, value.split(',').map(str::to_string).collect());
            }
        }
        Self { names, values }
    }

    #[cfg(test)]
    fn from_names(names: &[&str]) -> Self {
        Self {
            names: names.iter().map(|name| (*name).to_string()).collect(),
            values: BTreeMap::new(),
        }
    }

    fn has_flag(&self, name: &str) -> bool {
        self.names.contains(&name.to_ascii_lowercase())
    }

    fn value_matches(&self, key: &str, value: &str) -> bool {
        self.values
            .get(&key.to_ascii_lowercase())
            .is_some_and(|vals| vals.iter().any(|item| item == value))
    }
}

/// Prefixes of the functions `#[pyre_function]` writes next to its item, with
/// the item's `cfg`. `__<name>_impl` is the remaining form.
const ATTRIBUTE_COPY_PREFIXES: [&str; 4] =
    ["__fastfunc_", "__unwrap_", "__run_", "__pyre_activation_"];

/// Crate and module paths `pyre-jit-trace` can name, from its Cargo.toml
/// dependencies and the `pub mod` tree of collected sources.
#[derive(Debug, Clone, Default)]
pub struct Nameability {
    pub reachable_crates: BTreeSet<String>,
    pub public_modules: BTreeSet<String>,
    /// `pub struct` / `enum` / `type` / `trait` paths from the same sources.
    /// Empty in unit-test fixtures that only populate modules.
    pub public_types: BTreeSet<String>,
    /// Module-level functions whose every definition has a `cfg` that is
    /// false for the target.
    pub absent_functions: BTreeSet<String>,
}

impl Nameability {
    pub fn from_cargo_and_sources(
        cargo_toml: &str,
        enabled_features: &BTreeSet<String>,
        source_paths: &[String],
    ) -> Self {
        Self::from_cargo_sources_and_cfg(
            cargo_toml,
            enabled_features,
            source_paths,
            &TargetCfg::from_cargo_env(),
        )
    }

    pub fn from_cargo_sources_and_cfg(
        cargo_toml: &str,
        enabled_features: &BTreeSet<String>,
        source_paths: &[String],
        target_cfg: &TargetCfg,
    ) -> Self {
        let reachable_crates = rustc_dep_crate_names(cargo_toml, enabled_features);
        let (public_modules, public_types, absent_functions) =
            items_from_sources(source_paths, target_cfg, enabled_features);
        Self {
            reachable_crates,
            public_modules,
            public_types,
            absent_functions,
        }
    }

    /// The function's whole module path is reachable and the item is public.
    pub fn can_name(&self, rust_path: &str, fn_public: bool) -> bool {
        if !fn_public {
            return false;
        }
        let template = strip_turbofish(rust_path);
        if let Some((self_ty, trait_ty)) = parse_ufcs_item(&template) {
            return self.can_name_item_path(self_ty)
                && self.can_name_item_path(trait_ty)
                && std_item_path_writable(self_ty)
                && std_item_path_writable(trait_ty);
        }
        !self.function_absent(&template) && self.can_name_item_path(&template)
    }

    /// `rust_path` is a function the target does not compile, or one that
    /// `#[pyre_function]` generates from such a function.
    fn function_absent(&self, rust_path: &str) -> bool {
        let Some((module, name)) = rust_path.rsplit_once("::") else {
            return false;
        };
        let source_name = ATTRIBUTE_COPY_PREFIXES
            .iter()
            .find_map(|prefix| name.strip_prefix(prefix))
            .or_else(|| name.strip_prefix("__")?.strip_suffix("_impl"))
            .unwrap_or(name);
        self.absent_functions
            .contains(&format!("{module}::{source_name}"))
    }

    fn can_name_item_path(&self, rust_path: &str) -> bool {
        let mut segments: Vec<String> = crate::model::split_qualified_path(rust_path)
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        if segments.is_empty() {
            return false;
        }
        segments.pop();
        if segments.is_empty() {
            return false;
        }
        // `module::Type::method`: the type is not a `pub mod`. A snake_case
        // last segment is a module and must itself be public.
        if segments.len() >= 2 {
            let module_prefix = segments.join("::");
            if !self.public_modules.contains(&module_prefix)
                && segment_is_type_name(segments.last().map(String::as_str).unwrap_or(""))
            {
                segments.pop();
            }
        }
        if segments.is_empty() {
            return false;
        }
        let crate_name = segments[0].as_str();
        if matches!(crate_name, "core" | "std" | "alloc") {
            return true;
        }
        if !self.reachable_crates.contains(crate_name) {
            return false;
        }
        let mut prefix = String::new();
        for (i, segment) in segments.iter().enumerate() {
            if i > 0 {
                prefix.push_str("::");
            }
            prefix.push_str(segment);
            if i == 0 {
                continue;
            }
            if !self.public_modules.contains(&prefix) {
                return false;
            }
        }
        true
    }
}

fn segment_is_type_name(seg: &str) -> bool {
    seg.chars()
        .find(|c| c.is_ascii_alphabetic())
        .is_some_and(|c| c.is_ascii_uppercase())
}

/// `<Self as Trait>::method` → (`Self`, `Trait`).
fn parse_ufcs_item(rust_path: &str) -> Option<(&str, &str)> {
    let rest = rust_path.strip_prefix('<')?;
    let (self_ty, after_as) = rest.split_once(" as ")?;
    let (trait_ty, _method) = after_as.split_once(">::")?;
    if self_ty.is_empty() || trait_ty.is_empty() {
        return None;
    }
    Some((self_ty, trait_ty))
}

fn rustc_dep_crate_names(
    cargo_toml: &str,
    enabled_features: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut crates = BTreeSet::new();
    let mut in_deps = false;
    for line in cargo_toml.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_deps = is_runtime_deps_header(trimmed);
            continue;
        }
        if !in_deps || trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some(name) = dep_line_crate_name(trimmed) else {
            continue;
        };
        if dep_line_is_optional(trimmed) && !optional_dep_enabled(&name, enabled_features) {
            continue;
        }
        crates.insert(name.replace('-', "_"));
    }
    crates
}

fn is_runtime_deps_header(header: &str) -> bool {
    if header == "[dependencies]" {
        return true;
    }
    header.starts_with("[target.") && header.ends_with(".dependencies]")
}

fn dep_line_crate_name(line: &str) -> Option<String> {
    let (name, _rest) = line.split_once('=')?;
    let name = name.trim();
    if name.is_empty() || name.contains('.') || name.contains('[') {
        return None;
    }
    Some(name.to_string())
}

fn dep_line_is_optional(line: &str) -> bool {
    line.contains("optional") && line.contains("true")
}

fn optional_dep_enabled(dep_name: &str, enabled_features: &BTreeSet<String>) -> bool {
    enabled_features.contains(dep_name) || enabled_features.contains(&dep_name.replace('-', "_"))
}

/// The public modules, the public types and the absent functions of the
/// collected sources.
fn items_from_sources(
    source_paths: &[String],
    target_cfg: &TargetCfg,
    enabled_features: &BTreeSet<String>,
) -> (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>) {
    let mut public_modules = BTreeSet::new();
    let mut public_types = BTreeSet::new();
    let mut present_functions = BTreeSet::new();
    let mut absent_functions = BTreeSet::new();
    for path in source_paths {
        let Some(crate_name) = crate_name_from_source_path(path) else {
            continue;
        };
        public_modules.insert(crate_name.clone());
        let module = crate::module_path::module_path_from_source_file(path);
        let parent = if module.is_empty() {
            crate_name
        } else {
            format!("{crate_name}::{module}")
        };
        let Ok(src) = std::fs::read_to_string(path) else {
            continue;
        };
        let Ok(file) = syn::parse_file(&src) else {
            continue;
        };
        for item in file.items {
            match item {
                syn::Item::Mod(module_item)
                    if public_item_cfg_holds(
                        &module_item.vis,
                        &module_item.attrs,
                        target_cfg,
                        enabled_features,
                    ) =>
                {
                    public_modules.insert(format!("{parent}::{}", module_item.ident));
                }
                syn::Item::Struct(item)
                    if public_item_cfg_holds(
                        &item.vis,
                        &item.attrs,
                        target_cfg,
                        enabled_features,
                    ) =>
                {
                    public_types.insert(format!("{parent}::{}", item.ident));
                }
                syn::Item::Enum(item)
                    if public_item_cfg_holds(
                        &item.vis,
                        &item.attrs,
                        target_cfg,
                        enabled_features,
                    ) =>
                {
                    public_types.insert(format!("{parent}::{}", item.ident));
                }
                syn::Item::Union(item)
                    if public_item_cfg_holds(
                        &item.vis,
                        &item.attrs,
                        target_cfg,
                        enabled_features,
                    ) =>
                {
                    public_types.insert(format!("{parent}::{}", item.ident));
                }
                syn::Item::Type(item)
                    if public_item_cfg_holds(
                        &item.vis,
                        &item.attrs,
                        target_cfg,
                        enabled_features,
                    ) =>
                {
                    public_types.insert(format!("{parent}::{}", item.ident));
                }
                syn::Item::Trait(item)
                    if public_item_cfg_holds(
                        &item.vis,
                        &item.attrs,
                        target_cfg,
                        enabled_features,
                    ) =>
                {
                    public_types.insert(format!("{parent}::{}", item.ident));
                }
                syn::Item::Fn(item) => {
                    let functions = if cfg_attrs_false_for_target(&item.attrs, target_cfg) {
                        &mut absent_functions
                    } else {
                        &mut present_functions
                    };
                    functions.insert(format!("{parent}::{}", item.sig.ident));
                }
                _ => {}
            }
        }
    }
    absent_functions.retain(|function| !present_functions.contains(function));
    (public_modules, public_types, absent_functions)
}

/// A `cfg` of the item is false for the target whatever the features are. The
/// features of the crate that owns the item are not known here.
fn cfg_attrs_false_for_target(attrs: &[syn::Attribute], target_cfg: &TargetCfg) -> bool {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg"))
        .filter_map(|attr| attr.parse_args::<syn::Meta>().ok())
        .any(|pred| target_cfg_value(&pred, target_cfg) == Some(false))
}

/// The value of `pred` as far as the target decides it; `None` when it also
/// depends on a feature or another flag.
fn target_cfg_value(pred: &syn::Meta, target_cfg: &TargetCfg) -> Option<bool> {
    match pred {
        syn::Meta::Path(path) => {
            let name = path.get_ident()?.to_string();
            matches!(name.as_str(), "unix" | "windows").then(|| target_cfg.has_flag(&name))
        }
        syn::Meta::NameValue(name_value) => {
            let key = name_value.path.get_ident()?.to_string();
            let syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(value),
                ..
            }) = &name_value.value
            else {
                return None;
            };
            key.starts_with("target_")
                .then(|| target_cfg.value_matches(&key, &value.value()))
        }
        syn::Meta::List(list) => {
            let nested = list
                .parse_args_with(
                    syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated,
                )
                .ok()?;
            let mut values = nested.iter().map(|pred| target_cfg_value(pred, target_cfg));
            // `all` is decided by one false predicate, `any` by one true one.
            let decisive = if list.path.is_ident("all") {
                false
            } else if list.path.is_ident("any") {
                true
            } else if list.path.is_ident("not") {
                return values.next()?.map(|value| !value);
            } else {
                return None;
            };
            let mut result = Some(!decisive);
            for value in values {
                if value == Some(decisive) {
                    return Some(decisive);
                }
                result = result.and(value);
            }
            result
        }
    }
}

fn public_item_cfg_holds(
    vis: &syn::Visibility,
    attrs: &[syn::Attribute],
    target_cfg: &TargetCfg,
    enabled_features: &BTreeSet<String>,
) -> bool {
    matches!(vis, syn::Visibility::Public(_)) && cfg_attrs_hold(attrs, target_cfg, enabled_features)
}

fn cfg_attrs_hold(
    attrs: &[syn::Attribute],
    target_cfg: &TargetCfg,
    enabled_features: &BTreeSet<String>,
) -> bool {
    for attr in attrs {
        if !attr.path().is_ident("cfg") {
            continue;
        }
        let syn::Meta::List(list) = &attr.meta else {
            return false;
        };
        let Ok(pred) = syn::parse2::<syn::Meta>(list.tokens.clone()) else {
            // Keep the item nameable when the predicate cannot be read, so a
            // host census does not drop a path this walk used to emit.
            continue;
        };
        if !cfg_pred_holds(&pred, target_cfg, enabled_features) {
            return false;
        }
    }
    true
}

fn cfg_pred_holds(
    meta: &syn::Meta,
    target_cfg: &TargetCfg,
    enabled_features: &BTreeSet<String>,
) -> bool {
    match meta {
        syn::Meta::Path(path) => {
            let Some(ident) = path.get_ident() else {
                return true;
            };
            let name = ident.to_string();
            if name == "test" || name == "doc" {
                return false;
            }
            target_cfg.has_flag(&name)
        }
        syn::Meta::NameValue(nv) => {
            let Some(ident) = nv.path.get_ident() else {
                return true;
            };
            let key = ident.to_string();
            let syn::Expr::Lit(expr_lit) = &nv.value else {
                return true;
            };
            let syn::Lit::Str(value) = &expr_lit.lit else {
                return true;
            };
            let value = value.value();
            if key == "feature" {
                return feature_cfg_enabled(enabled_features, &value);
            }
            target_cfg.value_matches(&key, &value)
        }
        syn::Meta::List(list) => {
            let Some(ident) = list.path.get_ident() else {
                return true;
            };
            let nested =
                match syn::punctuated::Punctuated::<syn::Meta, syn::Token![,]>::parse_terminated
                    .parse2(list.tokens.clone())
                {
                    Ok(pred) => pred,
                    Err(_) => return true,
                };
            match ident.to_string().as_str() {
                "all" => nested
                    .iter()
                    .all(|pred| cfg_pred_holds(pred, target_cfg, enabled_features)),
                "any" => nested
                    .iter()
                    .any(|pred| cfg_pred_holds(pred, target_cfg, enabled_features)),
                "not" => {
                    nested.len() == 1 && !cfg_pred_holds(&nested[0], target_cfg, enabled_features)
                }
                _ => true,
            }
        }
    }
}

fn feature_cfg_enabled(enabled_features: &BTreeSet<String>, name: &str) -> bool {
    enabled_features.contains(name)
        || enabled_features.contains(&name.replace('_', "-"))
        || enabled_features.contains(&name.replace('-', "_"))
}

fn crate_name_from_source_path(path: &str) -> Option<String> {
    let normalized = path.replace('\\', "/");
    let idx = normalized.rfind("/src/")?;
    let crate_dir = normalized[..idx].rsplit('/').next()?;
    Some(crate_dir.replace('-', "_"))
}

/// Filter targets and emit shim source plus the census.
pub fn emit_residual_shim_source(
    targets: &[ResidualShimTarget],
    nameability: &Nameability,
) -> (String, ResidualShimCensus) {
    let mut census = ResidualShimCensus::default();
    let mut emitted = Vec::new();
    for target in targets {
        if target.is_generic && target.generic_rust_args.is_empty() {
            census.generic += 1;
            continue;
        }
        // Call-site args must be Rust types the shim can turbofish.
        // A Charon `TraitType` JSON blob is not one (`spec_type_name`
        // spells an unresolved projection as `?TraitType`).
        if target
            .generic_rust_args
            .iter()
            .any(|ty| !rust_ty_convertible(ty))
        {
            census.generic += 1;
            continue;
        }
        if target.unsupported_type {
            census.unsupported_type += 1;
            continue;
        }
        if !target.impl_callable {
            census.unnameable += 1;
            continue;
        }
        if !nameability.can_name(&target.rust_path, target.public)
            || !target_types_nameable(target, nameability)
        {
            census.unnameable += 1;
            continue;
        }
        if shim_conversion_unsupported(target) {
            census.unsupported_type += 1;
            continue;
        }
        census.emitted += 1;
        emitted.push(target);
    }
    (generate_residual_shim_source(&emitted), census)
}

fn target_types_nameable(target: &ResidualShimTarget, nameability: &Nameability) -> bool {
    // `residual_word_to_value` / `residual_value_to_word` take `T` from the
    // callee signature (`getfunctionptr` of the function itself). A Ref
    // argument whose TypeDecl lives in another crate (`CodeObject`) is
    // unnameable here and must not refuse the shim. Pair-slice rebuilds
    // and object-GcArray helpers still write the item type.
    target.arg_rust_types.iter().all(|ty| {
        if rust_ty_written_in_shim(ty) {
            rust_type_nameable(ty, nameability)
        } else {
            true
        }
    }) && target
        .generic_rust_args
        .iter()
        .all(|ty| rust_type_nameable(ty, nameability))
}

fn rust_ty_written_in_shim(ty: &str) -> bool {
    rust_ty_abi_words(ty) == 2 || is_object_gcarray_slice(ty) || error_handle_ref_ty(ty).is_some()
}

fn rust_type_nameable(ty: &str, nameability: &Nameability) -> bool {
    named_paths_in_type(ty).into_iter().all(|path| {
        if !nameability.can_name(&path, true) {
            return false;
        }
        if !std_item_path_writable(&path) {
            return false;
        }
        let crate_name = path.split("::").next().unwrap_or("");
        if !nameability.public_types.is_empty()
            && nameability.public_modules.contains(crate_name)
            && !nameability.public_types.contains(&path)
        {
            return false;
        }
        true
    })
}

/// Charon spells `std::hash::RandomState` as `std::hash::random::RandomState`
/// (the defining module is private). A turbofish has to name the public path.
/// The same filter applies to a UFCS trait (`core::ops::deref::Deref`).
fn std_item_path_writable(path: &str) -> bool {
    let crate_name = path.split("::").next().unwrap_or("");
    if matches!(crate_name, "core" | "std" | "alloc") {
        std_type_path_writable(path)
    } else {
        true
    }
}

fn std_type_path_writable(path: &str) -> bool {
    let mut segs: Vec<&str> = path.split("::").collect();
    if segs.len() < 2 {
        return false;
    }
    segs.pop();
    let prefix = segs.join("::");
    matches!(
        prefix.as_str(),
        "std"
            | "std::hash"
            | "std::collections"
            | "std::collections::hash_map"
            | "std::vec"
            | "std::boxed"
            | "std::rc"
            | "std::sync"
            | "std::sync::atomic"
            | "std::cell"
            | "std::mem"
            | "std::ptr"
            | "std::ops"
            | "std::cmp"
            | "std::fmt"
            | "std::io"
            | "std::iter"
            | "std::slice"
            | "std::str"
            | "std::marker"
            | "std::any"
            | "std::borrow"
            | "std::alloc"
            | "std::ffi"
            | "std::path"
            | "std::convert"
            | "std::default"
            | "std::clone"
            | "std::option"
            | "std::result"
            | "core"
            | "core::hash"
            | "core::cell"
            | "core::mem"
            | "core::ptr"
            | "core::ops"
            | "core::cmp"
            | "core::fmt"
            | "core::iter"
            | "core::slice"
            | "core::str"
            | "core::marker"
            | "core::any"
            | "core::borrow"
            | "core::alloc"
            | "core::option"
            | "core::result"
            | "core::convert"
            | "core::default"
            | "core::clone"
            | "core::num"
            | "core::sync"
            | "core::sync::atomic"
            | "alloc"
            | "alloc::vec"
            | "alloc::boxed"
            | "alloc::rc"
            | "alloc::sync"
            | "alloc::rcs::rc"
            | "alloc::rcs::arc"
            | "alloc::collections"
    )
}

fn named_paths_in_type(ty: &str) -> Vec<String> {
    let mut paths = Vec::new();
    let mut current = String::new();
    for ch in ty.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == ':' {
            current.push(ch);
        } else if !current.is_empty() {
            if current.contains("::") {
                paths.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
    }
    if current.contains("::") {
        paths.push(current);
    }
    paths
}

fn shim_conversion_unsupported(target: &ResidualShimTarget) -> bool {
    let abi_words: usize = target
        .arg_rust_types
        .iter()
        .map(|ty| rust_ty_abi_words(ty))
        .sum();
    if target.arg_classes.chars().filter(|c| *c != 'v').count() != abi_words {
        return true;
    }
    if target.result_type != 'v' && target.ret_rust_type.is_empty() {
        return true;
    }
    if target
        .arg_rust_types
        .iter()
        .any(|ty| !rust_ty_convertible(ty))
    {
        return true;
    }
    if target.result_type != 'v'
        && target.ret_rust_type != "()"
        && !rust_ty_convertible(&target.ret_rust_type)
    {
        return true;
    }
    false
}

/// Empty table used when LLBC extraction writes placeholders.
pub fn empty_residual_shim_source() -> String {
    generate_residual_shim_source(&[])
}

pub fn generate_residual_shim_source(targets: &[&ResidualShimTarget]) -> String {
    let mut out = String::from(
        "// Generated residual-call shims. genc FunctionCodeGenerator analogue:\n\
         // every policy-declined residual callee gets a callable lltype ABI entry.\n\
         #[derive(Clone, Copy)]\n\
         pub struct ResidualShimAddr(pub *const ());\n\
         unsafe impl Sync for ResidualShimAddr {}\n\
         unsafe impl Send for ResidualShimAddr {}\n\n",
    );
    for (index, target) in targets.iter().enumerate() {
        out.push_str(&emit_one_shim(index, target));
        out.push('\n');
    }
    if targets.is_empty() {
        out.push_str("pub static GENERATED_RESIDUAL_SHIMS: &[(&str, ResidualShimAddr)] = &[];\n");
        return out;
    }
    out.push_str("pub static GENERATED_RESIDUAL_SHIMS: &[(&str, ResidualShimAddr)] = &[\n");
    for (index, target) in targets.iter().enumerate() {
        let ident = shim_ident(index, &target.path);
        for key in shim_table_keys(target) {
            out.push_str(&format!(
                "    (\"{}\", ResidualShimAddr({ident} as *const ())),\n",
                escape_path(&key)
            ));
        }
    }
    out.push_str("];\n");
    out
}

/// Reloc paths the runtime patcher looks up. Keep the catalog spelling,
/// the callable spelling, and the crate-stripped alias `canonical_key`
/// uses when the CallPath has no crate segment.
fn shim_table_keys(target: &ResidualShimTarget) -> Vec<String> {
    let mut keys = vec![target.path.clone()];
    if target.rust_path != target.path {
        keys.push(target.rust_path.clone());
    }
    if let Some((_, rest)) = target.path.split_once("::")
        && !rest.is_empty()
        && !keys.iter().any(|key| key == rest)
    {
        keys.push(rest.to_string());
    }
    keys
}

fn escape_path(path: &str) -> String {
    path.replace('\\', "\\\\").replace('"', "\\\"")
}

fn shim_ident(index: usize, path: &str) -> String {
    let mut ident = format!("__residual_shim_{index}_");
    for ch in path.chars() {
        if ch.is_ascii_alphanumeric() {
            ident.push(ch);
        } else {
            ident.push('_');
        }
    }
    ident
}

fn emit_one_shim(index: usize, target: &ResidualShimTarget) -> String {
    let ident = shim_ident(index, &target.path);
    let params = shim_params(&target.arg_classes);
    let ret_abi = shim_ret_abi(target.result_type);
    let body = shim_body(target);
    let ret_arrow = if ret_abi.is_empty() {
        String::new()
    } else {
        format!(" -> {ret_abi}")
    };
    format!(
        "#[allow(non_snake_case, unused_unsafe, clippy::unused_unit)]\n\
         unsafe extern \"C\" fn {ident}({params}){ret_arrow} {{\n{body}}}\n"
    )
}

fn shim_params(arg_classes: &str) -> String {
    arg_classes
        .chars()
        .filter(|c| *c != 'v')
        .enumerate()
        .map(|(i, class)| {
            let ty = match class {
                'f' | 'L' => "f64",
                _ => "i64",
            };
            format!("__a{i}: {ty}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn shim_ret_abi(result_type: char) -> &'static str {
    match result_type {
        'v' => "",
        'f' | 'L' => "f64",
        _ => "i64",
    }
}

fn shim_body(target: &ResidualShimTarget) -> String {
    let mut lines = String::new();
    let mut copy_outs = String::new();
    let mut args = Vec::new();
    let classes: Vec<char> = target.arg_classes.chars().filter(|c| *c != 'v').collect();
    let mut word_i = 0usize;
    for (i, rust_ty) in target.arg_rust_types.iter().enumerate() {
        if rust_ty_abi_words(rust_ty) == 2 {
            let ptr_word = format!("__a{word_i}");
            word_i += 1;
            let len_word = format!("__a{word_i}");
            word_i += 1;
            let conv = pair_slice_from_words(rust_ty, &ptr_word, &len_word);
            lines.push_str(&format!("    let __p{i}: {rust_ty} = {conv};\n"));
            args.push(format!("__p{i}"));
        } else if let Some(item) = object_gcarray_item(rust_ty) {
            let word = format!("__a{word_i}");
            word_i += 1;
            let conv = format!(
                "unsafe {{ ::majit_ir::helper_fnaddr::object_gcarray_slice::<{item}>({word}) }}"
            );
            lines.push_str(&format!("    let __p{i}: {rust_ty} = {conv};\n"));
            args.push(format!("__p{i}"));
        } else if let Some((mutable, elem)) = error_handle_ref_ty(rust_ty) {
            // Residual word is the instance GCREF (`error.py OperationError`
            // `self`). Rebuild a stack handle the same way
            // `emit_helper_call_target_fn` does, then pass a reference to it.
            let is_cell = target.cell_words.get(word_i) == Some(&true);
            let mut word = format!("__a{word_i}");
            word_i += 1;
            if is_cell {
                // `MutRef<T>` is a GC cell whose only field is the reference.
                // The callee may collect, so the cell is rooted and the
                // reference is copied in here and copied out after the call.
                // The field is one target word (`StructLayout::mut_ref_cell`).
                lines.push_str(&format!(
                    "    let __c{i} = ::majit_gc::shadow_stack::ShadowRoot::new(::majit_ir::GcRef({word} as usize));\n"
                ));
                word = format!("*({word} as usize as *const usize) as i64");
                if mutable {
                    copy_outs.push_str(&format!(
                        "    ::majit_gc::gc_write_barrier(__c{i}.get());\n    \
                         unsafe {{ *(__c{i}.get().0 as *mut usize) = ::majit_ir::helper_fnaddr::residual_value_to_word(__p{i}) as usize }};\n"
                    ));
                }
            }
            let bind = if mutable { "let mut" } else { "let" };
            lines.push_str(&format!(
                "    {bind} __p{i} = unsafe {{ ::majit_ir::helper_fnaddr::residual_word_to_value::<{elem}>({word}) }};\n"
            ));
            args.push(if mutable {
                format!("&mut __p{i}")
            } else {
                format!("&__p{i}")
            });
        } else {
            let class = classes.get(word_i).copied().unwrap_or('i');
            let word = format!("__a{word_i}");
            word_i += 1;
            let nullable_str = target
                .nullable_str_enum_args
                .get(i)
                .and_then(|shape| shape.as_ref());
            let conv = from_word_expr(rust_ty, class, &word, nullable_str);
            if nullable_str.is_some() || option_pointer_none_null(rust_ty).is_some() {
                lines.push_str(&format!("    let __p{i}: {rust_ty} = {conv};\n"));
            } else {
                lines.push_str(&format!("    let __p{i} = {conv};\n"));
            }
            args.push(format!("__p{i}"));
        }
    }
    let call_args = args.join(", ");
    let invoke = if target.is_unsafe {
        format!("unsafe {{ {}({call_args}) }}", target.rust_path)
    } else {
        format!("{}({call_args})", target.rust_path)
    };
    if target.result_type == 'v' && !target.result_is_exc {
        lines.push_str(&format!("    {invoke};\n{copy_outs}"));
        return lines;
    }
    let invoke = if copy_outs.is_empty() {
        invoke
    } else {
        lines.push_str(&format!("    let __called = {invoke};\n{copy_outs}"));
        "__called".to_string()
    };
    if target.result_is_exc {
        let packed = flatten_option_pointer_result(&invoke, &target.ret_rust_type);
        match target.result_type {
            'v' => lines.push_str(&format!(
                "    ::majit_ir::helper_fnaddr::residual_result_void({packed});\n"
            )),
            'f' | 'L' => lines.push_str(&format!(
                "    ::majit_ir::helper_fnaddr::residual_result_f64({packed})\n"
            )),
            _ => {
                let packed = map_ok_to_word(packed, &target.ret_rust_type);
                lines.push_str(&format!(
                    "    ::majit_ir::helper_fnaddr::residual_result_i64({packed})\n"
                ));
            }
        }
        return lines;
    }
    lines.push_str(&format!("    let __r = {invoke};\n"));
    lines.push_str(&format!(
        "    {}\n",
        into_word_expr(&target.ret_rust_type, target.result_type, "__r")
    ));
    lines
}

fn pair_slice_from_words(rust_ty: &str, ptr: &str, len: &str) -> String {
    let is_mut = rust_ty.starts_with("&mut [");
    let item = rust_ty
        .trim_start_matches("&mut [")
        .trim_start_matches("&[")
        .trim_end_matches(']');
    if is_mut {
        format!(
            "if {len} == 0 {{ &mut [] }} else {{ unsafe {{ ::core::slice::from_raw_parts_mut({ptr} as usize as *mut {item}, {len} as usize) }} }}"
        )
    } else {
        format!(
            "if {len} == 0 {{ &[] }} else {{ unsafe {{ ::core::slice::from_raw_parts({ptr} as usize as *const {item}, {len} as usize) }} }}"
        )
    }
}

fn from_word_expr(
    rust_ty: &str,
    class: char,
    word: &str,
    nullable_str: Option<&crate::front::mir::NullableStrEnum>,
) -> String {
    // A two-variant enum of one fieldless arm plus one string-family
    // payload is a nullable rstr `STR`. Rebuild it from that word with
    // the variant names the TypeDecl supplied; `residual_word_to_value`
    // would `ptr::read` the native enum from the STR.
    if let Some(shape) = nullable_str {
        return format!(
            "if {word} == 0 {{ {enum_path}::{fieldless} }} else {{ {enum_path}::{payload}(unsafe {{ ::pyre_interpreter::error::wtf8buf_from_residual_str({word}) }}) }}",
            enum_path = shape.enum_path,
            fieldless = shape.fieldless_variant,
            payload = shape.payload_variant,
        );
    }
    // `Option<*mut T>` / `Option<PyObjectRef>` is two native words; the
    // residual ABI is one `'r'` word with None as null, the packing
    // `ResidualFromI64 for Option<*mut T>` already implements.
    // `residual_word_to_value` would `ptr::read` the pair from that word
    // (`typeobject.py write_cell` `w_cell is None`).
    if option_pointer_none_null(rust_ty).is_some() {
        return format!(
            "unsafe {{ <{rust_ty} as ::majit_ir::helper_fnaddr::ResidualFromI64>::from_residual_i64({word}) }}"
        );
    }
    match class {
        'f' | 'L' => format!(
            "<{rust_ty} as ::majit_ir::helper_fnaddr::ResidualFromF64>::from_residual_f64({word})"
        ),
        _ if is_residual_int_word_ty(rust_ty) => format!(
            "unsafe {{ <{rust_ty} as ::majit_ir::helper_fnaddr::ResidualFromI64>::from_residual_i64({word}) }}"
        ),
        // `&PyError` / `&mut PyError` rebuilds a stack handle in `shim_body`
        // (`error.py OperationError` `self` is the instance GCREF). This arm
        // would copy that word as the Rust reference.
        _ => format!("unsafe {{ ::majit_ir::helper_fnaddr::residual_word_to_value({word}) }}"),
    }
}

fn into_word_expr(rust_ty: &str, class: char, value: &str) -> String {
    match class {
        'f' | 'L' => format!(
            "<{rust_ty} as ::majit_ir::helper_fnaddr::ResidualIntoF64>::into_residual_f64({value})"
        ),
        _ => {
            if let Some(word) = managed_word_expr(rust_ty, value) {
                word
            } else if let Some(null) = option_pointer_none_null(rust_ty) {
                format!(
                    "::majit_ir::helper_fnaddr::residual_value_to_word({value}.unwrap_or({null}))"
                )
            } else {
                format!("::majit_ir::helper_fnaddr::residual_value_to_word({value})")
            }
        }
    }
}

/// The word of a result whose type has its own conversion: an integer, an
/// `rbigint` instance, the `tuple2` of two of them, or an owned list header.
fn managed_word_expr(rust_ty: &str, value: &str) -> Option<String> {
    let convert = if is_residual_int_word_ty(rust_ty) {
        return Some(residual_into_i64_expr(rust_ty, value));
    } else if rust_ty_is_rbigint(rust_ty) {
        "::majit_rlib::rbigint::residual_rbigint_to_word"
    } else if rust_ty_is_rbigint_pair(rust_ty) {
        "::majit_rlib::rbigint::residual_rbigint_pair_to_word"
    } else if rust_ty_is_by_value_vec(rust_ty) {
        return Some(format!(
            "::majit_rlib::lltypesystem::rffi::write_raw_owned_header({value}) as i64"
        ));
    } else {
        return None;
    };
    Some(format!("{convert}({value})"))
}

/// Primitive integer / `bool` residual INT word.
///
/// `CallDescr.create_call_stub` (`descr.py`) returns
/// `rffi.cast(lltype.Signed, res)`. `ResidualIntoI64` is `self as i64`.
fn is_residual_int_word_ty(ty: &str) -> bool {
    matches!(
        ty.trim(),
        "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64" | "usize" | "bool"
    )
}

/// Two interned `rbigint` values. Identity is `tyref_is_rbigint` on each
/// tuple element (`rtuple.py` `newtuple`).
fn rust_ty_is_rbigint(ty: &str) -> bool {
    let ty = ty.trim();
    // A pointer or borrow already names the instance.
    !ty.starts_with(['*', '&']) && (ty == "rbigint::RBigInt" || ty.ends_with("::rbigint::RBigInt"))
}

fn rust_ty_is_rbigint_pair(ty: &str) -> bool {
    let ty = ty.trim();
    let Some(inner) = ty.strip_prefix('(').and_then(|s| s.strip_suffix(')')) else {
        return false;
    };
    let elems = split_top_level_generic_args(inner);
    elems.len() == 2 && elems.iter().all(|elem| rust_ty_is_rbigint(elem))
}

fn residual_into_i64_expr(rust_ty: &str, value: &str) -> String {
    format!("<{rust_ty} as ::majit_ir::helper_fnaddr::ResidualIntoI64>::into_residual_i64({value})")
}

fn map_ok_to_word(packed: String, rust_ty: &str) -> String {
    match managed_word_expr(rust_ty, "__ok") {
        Some(word) => format!("{packed}.map(|__ok| {word})"),
        None => packed,
    }
}

/// `Option<*mut T>` / `Option<PyObjectRef>` is two words (`PyObjectRef` is
/// already a nullable `*mut`). The residual ABI is one `'r'` word, so None
/// is the null pointer — the same packing `ResidualIntoI64 for Option<*mut T>`
/// uses. `residual_value_to_word` would otherwise box the pair.
fn option_pointer_none_null(ty: &str) -> Option<&'static str> {
    let inner = ty.strip_prefix("Option<")?.strip_suffix('>')?.trim();
    if inner.starts_with("*const ") {
        return Some("::core::ptr::null()");
    }
    if inner.starts_with("*mut ") || is_object_pointer_item(inner) {
        return Some("::core::ptr::null_mut()");
    }
    None
}

fn flatten_option_pointer_result(invoke: &str, ret_rust_type: &str) -> String {
    match option_pointer_none_null(ret_rust_type) {
        Some(null) => format!("{invoke}.map(|__opt| __opt.unwrap_or({null}))"),
        None => invoke.to_string(),
    }
}

fn shim_ty_to_rust(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    shim_ty(ty, llbc, 0, true)
}

fn shim_ty(ty: &TyRef, llbc: &Llbc, depth: usize, as_value: bool) -> Option<String> {
    if depth > 24 {
        return None;
    }
    let body = tyref_body(ty, llbc)?;
    shim_ty_value(body, llbc, depth, as_value)
}

fn tyref_body<'a>(ty: &'a TyRef, llbc: &'a Llbc) -> Option<&'a serde_json::Value> {
    match ty {
        TyRef::Inline { value: (_, v) } => Some(v),
        TyRef::Other(v) => Some(v),
        TyRef::Dedup { id } => llbc.dedup_body(*id),
    }
}

fn shim_ty_value(
    v: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
    as_value: bool,
) -> Option<String> {
    let obj = v.as_object()?;
    if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return shim_ty_value(llbc.dedup_body(id)?, llbc, depth + 1, as_value);
    }
    if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return shim_ty_value(&arr[1], llbc, depth + 1, as_value);
    }
    if let Some(index) = crate::front::clause_spec::type_var_index(v) {
        return Some(format!("__T{index}"));
    }
    if let Some(arr) = obj.get("TraitType").and_then(serde_json::Value::as_array)
        && arr.len() == 3
        && let Some(rust) = shim_trait_type(arr, llbc, depth, as_value)
    {
        return Some(rust);
    }
    if let Some(lit) = obj.get("Literal").or_else(|| obj.get("Scalar")) {
        let rendered = crate::front::mir::charon_literal_to_ast_string(lit);
        if rendered.starts_with("??") {
            return None;
        }
        return Some(rendered);
    }
    if let Some(r) = obj.get("Ref") {
        let arr = r.as_array()?;
        let inner = shim_ty_value(arr.get(1)?, llbc, depth + 1, false)?;
        let mutable = arr
            .get(2)
            .and_then(serde_json::Value::as_str)
            .is_some_and(|k| k.eq_ignore_ascii_case("Mut"));
        // `&[T]` / `&mut [T]`: the Slice arm returns `[T]`. Object-pointer
        // items on a shared slice are one `Ref` word (`object_gcarray_param`);
        // other one-word items are the two-word `rii` shape `pair_slice_param`
        // already emits for macros. `&mut [PyObjectRef]` stays unsupported.
        if let Some(item) = inner
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
        {
            if is_object_pointer_item(item) {
                if mutable {
                    return None;
                }
                return Some(format!("&{inner}"));
            }
            if is_pair_slice_item(item) {
                return Some(if mutable {
                    format!("&mut {inner}")
                } else {
                    format!("&{inner}")
                });
            }
            return None;
        }
        if is_wide_pointee(&inner) {
            return None;
        }
        return Some(if mutable {
            format!("&mut {inner}")
        } else {
            format!("&{inner}")
        });
    }
    if let Some(elem) = obj
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    {
        let inner = shim_ty_value(elem, llbc, depth + 1, true)?;
        if !is_pair_slice_item(&inner) && !is_object_pointer_item(&inner) {
            return None;
        }
        return Some(format!("[{inner}]"));
    }
    if let Some(rp) = obj.get("RawPtr") {
        let arr = rp.as_array()?;
        if arr.len() != 2 {
            return None;
        }
        let inner = shim_ty_value(&arr[0], llbc, depth + 1, false)?;
        if is_wide_pointee(&inner) {
            return None;
        }
        let mutable = arr[1]
            .as_str()
            .is_some_and(|k| k.eq_ignore_ascii_case("Mut"));
        return Some(if mutable {
            format!("*mut {inner}")
        } else {
            format!("*const {inner}")
        });
    }
    if let Some(adt) = obj.get("Adt").and_then(serde_json::Value::as_object) {
        return shim_adt(adt, llbc, depth, as_value);
    }
    None
}

fn shim_adt(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    depth: usize,
    as_value: bool,
) -> Option<String> {
    if adt.get("builtin").and_then(serde_json::Value::as_str) == Some("Tuple") {
        let args = adt_type_args(adt, llbc, depth)?;
        return match args.as_slice() {
            [] => Some("()".to_string()),
            // The translated tuple is a GC struct pointer (`rtuple.py`); a
            // one-word native tuple would pass its item, not that pointer.
            [_one] => None,
            _ => Some(format!("({})", args.join(", "))),
        };
    }
    if adt.get("builtin").and_then(serde_json::Value::as_str) == Some("Slice") {
        let args = adt_type_args(adt, llbc, depth)?;
        let inner = args.first()?;
        if !is_pair_slice_item(inner) && !is_object_pointer_item(inner) {
            return None;
        }
        return Some(format!("[{inner}]"));
    }
    if adt.get("builtin").is_some_and(|b| !b.is_null()) {
        return None;
    }
    let def_id = adt.get("id").and_then(serde_json::Value::as_u64)?;
    let td = llbc.type_by_id(def_id)?;
    if let TypeDeclKind::Alias(aliased) = &td.kind
        && let Some(aliased_ty) = alias_tyref(aliased)
    {
        return shim_ty(&aliased_ty, llbc, depth + 1, as_value);
    }
    let name = td.item_meta.name_path();
    let args = adt_type_args(adt, llbc, depth).unwrap_or_default();
    if name.ends_with("::Result") {
        if args.len() == 2 {
            return Some(format!("Result<{}, {}>", args[0], args[1]));
        }
        return None;
    }
    if name.ends_with("::Option") {
        if args.len() == 1 {
            let inner = &args[0];
            if inner.starts_with("*mut ")
                || inner.starts_with("*const ")
                || is_object_pointer_item(inner)
            {
                return Some(format!("Option<{inner}>"));
            }
        }
        return None;
    }
    if name.ends_with("::Vec") {
        if args.len() == 1 && vec_item_shim_ok(&args[0]) {
            return Some(format!("Vec<{}>", args[0]));
        }
        return None;
    }
    if name.contains('<') {
        return None;
    }
    if !td.item_meta.attr_info.public {
        return None;
    }
    // `CodeObject<C>` is one ABI word behind a Ref. Spelling the
    // instantiation lets the catalog keep the argument; the shim
    // infers `T` from the callee and does not write this path.
    if !args.is_empty() {
        return Some(format!("{name}<{}>", args.join(", ")));
    }
    // A residual-call argument is one ABI word. A value that fits in a
    // word is copied; a larger public ADT is the address of its storage
    // (RPython: a GcStruct argument is a pointer, a non-GC Struct is
    // `Ptr`). Catalog the VALUE type so `residual_word_to_value` can
    // `ptr::read` it from that address. `rust_ty_abi_words` stays 1.
    Some(name)
}

fn adt_type_args(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    depth: usize,
) -> Option<Vec<String>> {
    let types = adt
        .get("generics")
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)?;
    types
        .iter()
        .map(|t| {
            let ty: TyRef = serde_json::from_value(t.clone()).ok()?;
            shim_ty(&ty, llbc, depth + 1, true)
        })
        .collect()
}

fn rust_ty_catalog_ok(ty: &str) -> bool {
    rust_ty_convertible(ty) || type_var_placeholder_in(ty)
}

fn type_var_placeholder_in(ty: &str) -> bool {
    ty.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .any(is_type_var_placeholder)
}

fn is_type_var_placeholder(ty: &str) -> bool {
    ty.strip_prefix("__T")
        .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
}

fn substitute_type_vars(ty: &str, args: &[String]) -> String {
    let mut out = ty.to_string();
    for (i, arg) in args.iter().enumerate() {
        out = out.replace(&format!("__T{i}"), arg);
    }
    out
}

fn vec_item_shim_ok(inner: &str) -> bool {
    is_object_pointer_item(inner) || is_type_var_placeholder(inner)
}

fn shim_trait_type(
    arr: &[serde_json::Value],
    llbc: &Llbc,
    depth: usize,
    as_value: bool,
) -> Option<String> {
    let trait_id = traitref_decl_id(&arr[0], llbc)?;
    if let Some(bound) = llbc.unique_trait_assoc_value(trait_id, &arr[1]) {
        let ty: TyRef = serde_json::from_value(bound.clone()).ok()?;
        return shim_ty(&ty, llbc, depth + 1, as_value);
    }
    None
}

fn traitref_decl_id(v: &serde_json::Value, llbc: &Llbc) -> Option<u64> {
    let mut v = v;
    for _ in 0..8 {
        if let Some(id) = v.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            v = llbc.dedup_trait_body(id)?;
            continue;
        }
        if let Some(arr) = v.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            v = &arr[1];
            continue;
        }
        break;
    }
    v.get("trait_decl_ref")?
        .get("skip_binder")?
        .get("id")?
        .as_u64()
}

fn rust_ty_convertible(ty: &str) -> bool {
    let ty = ty.trim();
    if ty == "()" {
        return true;
    }
    if let Some(inner) = ty.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
        let inner = inner.trim().trim_end_matches(',');
        if inner.is_empty() {
            return true;
        }
        let elems = split_top_level_generic_args(inner);
        // `(T,)` is one native word, so the residual converter would pass
        // the item instead of the TupleRepr GcStruct pointer (`rtuple.py`).
        if elems.len() < 2 {
            return false;
        }
        return elems.iter().all(|elem| rust_ty_convertible(elem));
    }
    if matches!(
        ty,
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
            | "f64"
            | "f32"
    ) {
        return true;
    }
    if ty.starts_with("*mut ") || ty.starts_with("*const ") {
        return !is_wide_pointee(&ty[ty.find(' ').map(|i| i + 1).unwrap_or(0)..]);
    }
    if let Some(inner) = ty.strip_prefix("&mut ") {
        if inner.starts_with('[') && inner.ends_with(']') {
            return is_pair_slice_item(&inner[1..inner.len() - 1]);
        }
        return !is_wide_pointee(inner);
    }
    if let Some(inner) = ty.strip_prefix('&') {
        if inner.starts_with('[') && inner.ends_with(']') {
            let item = &inner[1..inner.len() - 1];
            return is_object_pointer_item(item) || is_pair_slice_item(item);
        }
        return !is_wide_pointee(inner);
    }
    if let Some(inner) = ty.strip_prefix("Option<").and_then(|s| s.strip_suffix('>')) {
        return inner.starts_with("*mut ")
            || inner.starts_with("*const ")
            || is_object_pointer_item(inner);
    }
    if rust_ty_vec_item(ty)
        .is_some_and(|inner| is_object_pointer_item(inner) || rust_ty_convertible(inner))
    {
        return true;
    }
    let last = ty.rsplit("::").next();
    if last == Some("GcRef") || last == Some("PyObjectRef") {
        return true;
    }
    // Named ADTs reach here after [`shim_adt`]: one ABI word, either the
    // value itself or the address of a larger by-value argument.
    !ty.is_empty() && !ty.contains('<') && !ty.contains('[') && !ty.contains('(')
}

fn rust_ty_vec_item(ty: &str) -> Option<&str> {
    let ty = ty.trim();
    ty.strip_prefix("Vec<")
        .or_else(|| ty.strip_prefix("alloc::vec::Vec<"))
        .and_then(|s| s.strip_suffix('>'))
}

fn rust_ty_is_by_value_vec(ty: &str) -> bool {
    rust_ty_vec_item(ty)
        .is_some_and(|inner| is_object_pointer_item(inner) || rust_ty_convertible(inner))
}

fn is_object_pointer_item(ty: &str) -> bool {
    let ty = ty.trim();
    if ty.rsplit("::").next() == Some("PyObjectRef") {
        return true;
    }
    let inner = if let Some(rest) = ty.strip_prefix("*mut ") {
        rest
    } else if let Some(rest) = ty.strip_prefix("*const ") {
        rest
    } else {
        return false;
    };
    inner.rsplit("::").next() == Some("PyObject")
}

fn object_gcarray_item(ty: &str) -> Option<&str> {
    let ty = ty.trim();
    let inner = ty.strip_prefix('&')?;
    if inner.starts_with("mut ") {
        return None;
    }
    let item = inner.strip_prefix('[')?.strip_suffix(']')?;
    is_object_pointer_item(item).then_some(item)
}

/// `&PyError` / `&mut PyError`: the residual word is the instance GCREF
/// (`error.py OperationError` `self`), not a pointer to a handle slot.
/// Returns `(mutable, elem_type)`.
fn error_handle_ref_ty(ty: &str) -> Option<(bool, &str)> {
    let ty = ty.trim();
    let (mutable, elem) = if let Some(elem) = ty.strip_prefix("&mut ") {
        (true, elem.trim())
    } else if let Some(elem) = ty.strip_prefix('&') {
        if elem.starts_with('[') || elem.starts_with("mut ") {
            return None;
        }
        (false, elem.trim())
    } else {
        return None;
    };
    (elem.rsplit("::").next() == Some("PyError")).then_some((mutable, elem))
}

fn is_object_gcarray_slice(ty: &str) -> bool {
    object_gcarray_item(ty).is_some()
}

fn is_pair_slice_item(ty: &str) -> bool {
    let ty = ty.trim();
    if is_object_pointer_item(ty) {
        return false;
    }
    ty.starts_with("*mut ")
        || ty.starts_with("*const ")
        || matches!(ty, "i64" | "u64" | "isize" | "usize" | "GCREF")
        || ty.rsplit("::").next() == Some("GCREF")
        || ty.rsplit("::").next() == Some("GcRef")
}

fn rust_ty_abi_words(ty: &str) -> usize {
    let ty = ty.trim();
    if is_object_gcarray_slice(ty) {
        1
    } else if ty.starts_with("&[") || ty.starts_with("&mut [") {
        2
    } else {
        1
    }
}

fn is_wide_pointee(ty: &str) -> bool {
    ty == "str"
        || ty.starts_with('[')
        || ty.contains("dyn ")
        || ty.rsplit("::").next() == Some("Wtf8")
        || ty.rsplit("::").next() == Some("Path")
}

fn tyref_result_args(ty: &TyRef, llbc: &Llbc) -> Option<(TyRef, TyRef)> {
    let body = tyref_body(ty, llbc)?;
    let adt = body.get("Adt")?.as_object()?;
    let def_id = adt.get("id").and_then(serde_json::Value::as_u64)?;
    let td = llbc.type_by_id(def_id)?;
    if !td.item_meta.name_path().ends_with("::Result") {
        return None;
    }
    let types = adt.get("generics")?.get("types")?.as_array()?;
    if types.len() != 2 {
        return None;
    }
    let ok = serde_json::from_value(types[0].clone()).ok()?;
    let err = serde_json::from_value(types[1].clone()).ok()?;
    Some((ok, err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use majit_ir::effectinfo::EffectInfo;
    use majit_ir::value::Type;

    fn rust_source_ident_via_string_parse(seg: &str) -> String {
        if syn::parse_str::<syn::Ident>(seg).is_ok() {
            return seg.to_string();
        }
        syn::parse_str::<syn::Ident>(&format!("r#{seg}"))
            .map(|ident| ident.to_string())
            .unwrap_or_else(|_| seg.to_string())
    }

    #[test]
    fn rust_source_ident_matches_the_string_parse() {
        const STRICT: &[&str] = &[
            "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum",
            "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod",
            "move", "mut", "pub", "ref", "return", "self", "Self", "static", "struct", "super",
            "trait", "true", "type", "unsafe", "use", "where", "while",
        ];
        const RESERVED: &[&str] = &[
            "abstract", "become", "box", "do", "final", "gen", "macro", "override", "priv", "try",
            "typeof", "unsized", "virtual", "yield",
        ];
        const WEAK: &[&str] = &["macro_rules", "raw", "safe", "union", "'static"];
        const EXTRA: &[&str] = &[
            "_",
            "foo",
            "_x1",
            "r#type",
            "0",
            "1a",
            "<Impl>",
            "<Self as Trait>",
            "a b",
            "",
            "é",
            "Vec<u8>",
            "&str",
        ];
        for seg in STRICT
            .iter()
            .chain(RESERVED)
            .chain(WEAK)
            .chain(EXTRA)
            .copied()
        {
            assert_eq!(
                super::rust_source_ident(seg),
                rust_source_ident_via_string_parse(seg),
                "seg={seg:?}"
            );
        }
    }

    fn sample_target() -> ResidualShimTarget {
        ResidualShimTarget {
            path: "pyre_object::function::w_method_new".into(),
            rust_path: "pyre_object::function::w_method_new".into(),
            arg_classes: "rrr".into(),
            result_type: 'r',
            arg_rust_types: vec![
                "*mut pyre_object::pyobject::PyObject".into(),
                "*mut pyre_object::pyobject::PyObject".into(),
                "*mut pyre_object::pyobject::PyObject".into(),
            ],
            ret_rust_type: "*mut pyre_object::pyobject::PyObject".into(),
            result_is_exc: false,
            is_unsafe: false,
            is_generic: false,
            is_method: false,
            public: true,
            crate_name: "pyre_object".into(),
            unsupported_type: false,
            generic_rust_args: Vec::new(),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
            cell_words: Vec::new(),
        }
    }

    #[test]
    fn collect_keeps_policy_declined_free_functions_without_fnaddr() {
        let path = CallPath::from_segments(["pyre_object", "function", "w_method_new"]);
        let mut declined = HashSet::new();
        declined.insert(path.clone());
        let mut descrs = HashMap::new();
        descrs.insert(
            path.clone(),
            CallDescriptor::from_signature(
                &[Type::Ref, Type::Ref, Type::Ref],
                Type::Ref,
                EffectInfo::default(),
            ),
        );
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "pyre_object::function::w_method_new".into(),
            lookup_path: "pyre_object::function::w_method_new".into(),
            callable_path: "pyre_object::function::w_method_new".into(),
            crate_name: "pyre_object".into(),
            public: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            arg_rust_types: Some(vec![
                "pyre_object::pyobject::PyObjectRef".into(),
                "pyre_object::pyobject::PyObjectRef".into(),
                "pyre_object::pyobject::PyObjectRef".into(),
            ]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "pyre_object::pyobject::PyObjectRef".into(),
                is_exc: false,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(
            &declined,
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].path, "pyre_object::function::w_method_new");
        assert_eq!(targets[0].arg_classes, "rrr");
        assert_eq!(targets[0].result_type, 'r');
    }

    #[test]
    fn collect_skips_a_bound_fnaddr() {
        let path = CallPath::from_segments(["pyre_object", "function", "w_method_new"]);
        let mut declined = HashSet::new();
        declined.insert(path.clone());
        let mut descrs = HashMap::new();
        descrs.insert(
            path.clone(),
            CallDescriptor::from_signature(&[Type::Ref], Type::Ref, EffectInfo::default()),
        );
        let mut fnaddrs = HashMap::<CallPath, BoundFnAddr>::new();
        fnaddrs.insert(path, BoundFnAddr { addr: 1, abi: "" });
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "pyre_object::function::w_method_new".into(),
            lookup_path: "pyre_object::function::w_method_new".into(),
            callable_path: "pyre_object::function::w_method_new".into(),
            crate_name: "pyre_object".into(),
            public: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            arg_rust_types: Some(vec!["pyre_object::pyobject::PyObjectRef".into()]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "pyre_object::pyobject::PyObjectRef".into(),
                is_exc: false,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(&declined, &descrs, &fnaddrs, &catalog);
        assert!(targets.is_empty());
    }

    #[test]
    fn impl_angle_path_to_ufcs_rewrites_harvest_reloc() {
        let harvest = "pyframe::PyFrame::<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>::load_global_value";
        assert_eq!(
            impl_angle_path_to_ufcs(harvest).as_deref(),
            Some(
                "<pyframe::PyFrame as pyre_interpreter::pyopcode::NamespaceOpcodeHandler>::load_global_value"
            )
        );
    }

    #[test]
    fn split_instance_path_keeps_harvest_impl_marker() {
        let harvest = "pyframe::PyFrame::<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>::load_global_value";
        let (template, args) = split_instance_path(harvest);
        assert_eq!(template, harvest);
        assert!(args.is_empty());
    }

    #[test]
    fn collect_matches_harvest_impl_path_to_ufcs_callable() {
        let path = CallPath::from_segments([
            "pyframe",
            "PyFrame",
            "<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>",
            "load_global_value",
        ]);
        let mut descrs = HashMap::new();
        descrs.insert(
            path,
            CallDescriptor::from_signature(
                &[Type::Ref, Type::Ref, Type::Int],
                Type::Ref,
                EffectInfo::default(),
            ),
        );
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "pyre_interpreter::pyopcode::NamespaceOpcodeHandler::load_global_value".into(),
            lookup_path: "pyre_interpreter::eval::<Impl>::<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>::load_global_value".into(),
            callable_path: "<pyre_interpreter::pyframe::PyFrame as pyre_interpreter::pyopcode::NamespaceOpcodeHandler>::load_global_value".into(),
            crate_name: "pyre_interpreter".into(),
            public: true,
            is_generic: false,
            is_method: true,
            is_unsafe: false,
            arg_rust_types: Some(vec![
                "&mut pyre_interpreter::pyframe::PyFrame".into(),
                "&str".into(),
                "usize".into(),
            ]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "pyre_object::pyobject::PyObjectRef".into(),
                is_exc: true,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(
            &HashSet::new(),
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 1);
        assert!(targets[0].path.contains("load_global_value"));
        assert_eq!(targets[0].arg_classes, "rri");
        assert!(targets[0].generic_rust_args.is_empty());
        assert_eq!(
            targets[0].rust_path,
            "<pyre_interpreter::pyframe::PyFrame as pyre_interpreter::pyopcode::NamespaceOpcodeHandler>::load_global_value"
        );
    }

    #[test]
    fn collect_spells_a_keyword_leaf_as_a_raw_ident() {
        let path = CallPath::from_segments(["pyre_interpreter", "error", "PyError", "async"]);
        let mut declined = HashSet::new();
        declined.insert(path.clone());
        let mut descrs = HashMap::new();
        descrs.insert(
            path,
            CallDescriptor::from_signature(
                &[Type::Ref, Type::Ref],
                Type::Int,
                EffectInfo::default(),
            ),
        );
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "pyre_interpreter::error::PyError::async".into(),
            lookup_path: "pyre_interpreter::error::PyError::async".into(),
            callable_path: "pyre_interpreter::error::PyError::async".into(),
            crate_name: "pyre_interpreter".into(),
            public: true,
            is_generic: false,
            is_method: true,
            is_unsafe: false,
            arg_rust_types: Some(vec![
                "&mut pyre_interpreter::error::PyError".into(),
                "pyre_object::pyobject::PyObjectRef".into(),
            ]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "bool".into(),
                is_exc: false,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(
            &declined,
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 1);
        assert!(
            targets[0].path.ends_with("::async"),
            "lookup key keeps the LLBC leaf: {}",
            targets[0].path
        );
        assert!(
            !targets[0].path.contains("r#async"),
            "lookup key is unescaped: {}",
            targets[0].path
        );
        let src = generate_residual_shim_source(&[&targets[0]]);
        assert!(
            src.contains("PyError::r#async("),
            "shim calls the raw ident: {src}"
        );
        assert!(
            src.contains(
                "let mut __p0 = unsafe { ::majit_ir::helper_fnaddr::residual_word_to_value::<pyre_interpreter::error::PyError>(__a0) };"
            ),
            "rebuilds a stack handle from the instance word: {src}"
        );
        assert!(
            src.contains("PyError::r#async(&mut __p0,"),
            "passes a reference to the stack handle: {src}"
        );
        let p0_line = src
            .lines()
            .find(|line| line.contains("let mut __p0"))
            .expect("emits __p0");
        assert!(
            !p0_line.contains("residual_word_to_value(__a0)"),
            "must not copy the instance word as &mut PyError: {p0_line}"
        );
    }

    #[test]
    fn generate_rebuilds_error_handle_refs_from_the_instance_word() {
        let mut target = sample_target();
        target.path = "owner::peek_error".into();
        target.rust_path = "owner::peek_error".into();
        target.arg_classes = "r".into();
        target.arg_rust_types = vec!["&mut pyre_interpreter::error::PyError".into()];
        target.ret_rust_type = "i64".into();
        target.result_type = 'i';
        let src = generate_residual_shim_source(&[&target]);
        assert!(
            src.contains(
                "let mut __p0 = unsafe { ::majit_ir::helper_fnaddr::residual_word_to_value::<pyre_interpreter::error::PyError>(__a0) };"
            ),
            "&mut PyError rebuilds a stack handle: {src}"
        );
        assert!(
            src.contains("owner::peek_error(&mut __p0)"),
            "&mut PyError is passed as &mut local: {src}"
        );
        assert!(
            !src.contains(
                "let __p0 = unsafe { ::majit_ir::helper_fnaddr::residual_word_to_value(__a0) }"
            ),
            "must not residual_word_to_value the reference type: {src}"
        );

        target.path = "owner::peek_error_shared".into();
        target.rust_path = "owner::peek_error_shared".into();
        target.arg_rust_types = vec!["&pyre_interpreter::error::PyError".into()];
        let src = generate_residual_shim_source(&[&target]);
        assert!(
            src.contains(
                "let __p0 = unsafe { ::majit_ir::helper_fnaddr::residual_word_to_value::<pyre_interpreter::error::PyError>(__a0) };"
            ),
            "&PyError rebuilds a stack handle: {src}"
        );
        assert!(
            src.contains("owner::peek_error_shared(&__p0)"),
            "&PyError is passed as &local: {src}"
        );
        assert!(
            !src.contains("let mut __p0"),
            "shared handle local is not mut: {src}"
        );
    }

    /// The word is the `MutRef<PyError>` cell when the call passes the cell:
    /// the shim reads the reference out of it and stores the final one back.
    #[test]
    fn generate_copies_an_error_handle_through_its_borrow_cell() {
        let mut target = sample_target();
        target.path = "owner::normalize".into();
        target.rust_path = "owner::normalize".into();
        target.arg_classes = "ir".into();
        target.arg_rust_types = vec!["i64".into(), "&mut pyre_interpreter::error::PyError".into()];
        target.ret_rust_type = "()".into();
        target.result_type = 'v';
        target.result_is_exc = true;
        target.cell_words = vec![false, true];
        let src = generate_residual_shim_source(&[&target]);
        let find = |needle: &str| {
            src.find(needle)
                .unwrap_or_else(|| panic!("{needle}: {src}"))
        };
        let root = find(
            "let __c1 = ::majit_gc::shadow_stack::ShadowRoot::new(::majit_ir::GcRef(__a1 as usize));",
        );
        let copy_in = find(
            "let mut __p1 = unsafe { ::majit_ir::helper_fnaddr::residual_word_to_value::<pyre_interpreter::error::PyError>(*(__a1 as usize as *const usize) as i64) };",
        );
        let call = find("let __called = owner::normalize(__p0, &mut __p1);");
        let barrier = find("::majit_gc::gc_write_barrier(__c1.get());");
        let copy_out = find(
            "*(__c1.get().0 as *mut usize) = ::majit_ir::helper_fnaddr::residual_value_to_word(__p1) as usize",
        );
        let publish = find("residual_result_void(__called)");
        let order = [root, copy_in, call, barrier, copy_out, publish];
        assert!(order.is_sorted(), "{order:?}: {src}");

        // The reference itself when the call passes that.
        target.cell_words = vec![false, false];
        let src = generate_residual_shim_source(&[&target]);
        assert!(!src.contains("ShadowRoot"), "{src}");
        assert!(
            src.contains("residual_word_to_value::<pyre_interpreter::error::PyError>(__a1)"),
            "{src}"
        );
    }

    #[test]
    fn generate_emits_extern_c_shim_and_table() {
        let target = sample_target();
        let src = generate_residual_shim_source(&[&target]);
        assert!(src.contains("extern \"C\""));
        assert!(src.contains("pyre_object::function::w_method_new"));
        assert!(src.contains("GENERATED_RESIDUAL_SHIMS"));
        assert!(
            src.contains("\"function::w_method_new\""),
            "crate-stripped reloc alias: {src}"
        );
        assert!(src.contains("residual_word_to_value"));
        assert!(src.contains("residual_value_to_word"));
        assert!(src.contains("__a0: i64, __a1: i64, __a2: i64"));
        assert!(src.contains("-> i64"));
    }

    #[test]
    fn collect_keeps_a_residual_descr_without_a_policy_decline() {
        let path = CallPath::from_segments(["pyre_object", "function", "w_method_new"]);
        let mut descrs = HashMap::new();
        descrs.insert(
            path,
            CallDescriptor::from_signature(
                &[Type::Ref, Type::Ref, Type::Ref],
                Type::Ref,
                EffectInfo::default(),
            ),
        );
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "pyre_object::function::w_method_new".into(),
            lookup_path: "pyre_object::function::w_method_new".into(),
            callable_path: "pyre_object::function::w_method_new".into(),
            crate_name: "pyre_object".into(),
            public: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            arg_rust_types: Some(vec![
                "pyre_object::pyobject::PyObjectRef".into(),
                "pyre_object::pyobject::PyObjectRef".into(),
                "pyre_object::pyobject::PyObjectRef".into(),
            ]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "pyre_object::pyobject::PyObjectRef".into(),
                is_exc: false,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(
            &HashSet::new(),
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 1);
    }

    #[test]
    fn collect_pair_slice_matches_rii_calldescr() {
        let path = CallPath::from_segments(["majit_rlib", "lltypesystem", "rvec", "ll_slice_copy"]);
        let mut declined = HashSet::new();
        declined.insert(path.clone());
        let mut descrs = HashMap::new();
        descrs.insert(
            path,
            CallDescriptor::from_signature(
                &[Type::Ref, Type::Int, Type::Int],
                Type::Void,
                EffectInfo::default(),
            ),
        );
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "majit_rlib::lltypesystem::rvec::ll_slice_copy".into(),
            lookup_path: "majit_rlib::lltypesystem::rvec::ll_slice_copy".into(),
            callable_path: "majit_rlib::lltypesystem::rvec::ll_slice_copy".into(),
            crate_name: "majit_rlib".into(),
            public: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            arg_rust_types: Some(vec!["*mut u8".into(), "&[i64]".into()]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "()".into(),
                is_exc: false,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(
            &declined,
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 1);
        assert!(!targets[0].unsupported_type);
        assert_eq!(targets[0].arg_classes, "rii");
        assert_eq!(targets[0].arg_rust_types.len(), 2);
    }

    #[test]
    fn collect_object_gcarray_slice_matches_rr_calldescr() {
        let path =
            CallPath::from_segments(["pyre_interpreter", "call", "builtin_code_call_positional"]);
        let mut declined = HashSet::new();
        declined.insert(path.clone());
        let mut descrs = HashMap::new();
        descrs.insert(
            path,
            CallDescriptor::from_signature(
                &[Type::Ref, Type::Ref],
                Type::Ref,
                EffectInfo::default(),
            ),
        );
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "pyre_interpreter::call::builtin_code_call_positional".into(),
            lookup_path: "pyre_interpreter::call::builtin_code_call_positional".into(),
            callable_path: "pyre_interpreter::call::builtin_code_call_positional".into(),
            crate_name: "pyre_interpreter".into(),
            public: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            arg_rust_types: Some(vec![
                "*mut pyre_object::pyobject::PyObject".into(),
                "&[*mut pyre_object::pyobject::PyObject]".into(),
            ]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "*mut pyre_object::pyobject::PyObject".into(),
                is_exc: true,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(
            &declined,
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 1);
        assert!(!targets[0].unsupported_type);
        assert_eq!(targets[0].arg_classes, "rr");
        assert_eq!(targets[0].arg_rust_types.len(), 2);
        assert_eq!(rust_ty_abi_words(&targets[0].arg_rust_types[1]), 1);
    }

    #[test]
    fn generate_rebuilds_a_pair_slice_from_two_abi_words() {
        let target = ResidualShimTarget {
            path: "majit_rlib::lltypesystem::rvec::ll_slice_copy".into(),
            rust_path: "majit_rlib::lltypesystem::rvec::ll_slice_copy".into(),
            arg_classes: "rii".into(),
            result_type: 'v',
            arg_rust_types: vec!["*mut u8".into(), "&[i64]".into()],
            ret_rust_type: "()".into(),
            result_is_exc: false,
            is_unsafe: false,
            is_generic: false,
            is_method: false,
            public: true,
            crate_name: "majit_rlib".into(),
            unsupported_type: false,
            generic_rust_args: Vec::new(),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
            cell_words: Vec::new(),
        };
        let src = generate_residual_shim_source(&[&target]);
        assert!(src.contains("from_raw_parts"));
        assert!(src.contains("__a0: i64, __a1: i64, __a2: i64"));
    }

    #[test]
    fn a_two_word_tuple_return_is_convertible() {
        assert!(rust_ty_convertible("(usize, u64)"));
        assert!(!rust_ty_convertible("(usize,)"));
        assert!(rust_ty_convertible("()"));
    }

    /// `getfunctionptr` of a translated graph: a residual whose Rust result
    /// is a two-word tuple still gets a shim that calls the function itself.
    /// `residual_value_to_word` packs that tuple as the `'r'` GcStruct word.
    #[test]
    fn collect_keeps_a_tuple_returning_translated_function() {
        let path = CallPath::from_segments([
            "pyre_interpreter",
            "pyopcode",
            "decode_instruction_forward_dispatch",
        ]);
        let mut declined = HashSet::new();
        declined.insert(path.clone());
        let mut descrs = HashMap::new();
        descrs.insert(
            path.clone(),
            CallDescriptor::from_signature(
                &[Type::Ref, Type::Int],
                Type::Ref,
                EffectInfo::default(),
            ),
        );
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "pyre_interpreter::pyopcode::decode_instruction_forward_dispatch".into(),
            lookup_path: "pyre_interpreter::pyopcode::decode_instruction_forward_dispatch".into(),
            callable_path: "pyre_interpreter::pyopcode::decode_instruction_forward_dispatch".into(),
            crate_name: "pyre_interpreter".into(),
            public: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            arg_rust_types: Some(vec![
                "&pyre_interpreter::pycode::CodeObject".into(),
                "usize".into(),
            ]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "(usize, u64)".into(),
                is_exc: false,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(
            &declined,
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 1);
        assert!(!targets[0].unsupported_type, "{:?}", targets[0]);
        assert_eq!(targets[0].ret_rust_type, "(usize, u64)");
        let src = generate_residual_shim_source(&[&targets[0]]);
        assert!(
            src.contains("decode_instruction_forward_dispatch"),
            "shim calls the function itself: {src}"
        );
        assert!(
            src.contains("residual_value_to_word"),
            "tuple result is packed as one residual word: {src}"
        );
        assert!(
            !src.contains("residual_value_to_word::<"),
            "tuple T is inferred from the callee: {src}"
        );
    }

    /// A one-element tuple is one native word; the translated caller expects
    /// a TupleRepr GcStruct pointer (`rtuple.py`).
    #[test]
    fn collect_marks_a_one_element_tuple_unsupported() {
        let result_path = CallPath::from_segments(["owner", "one_elem_tuple_result"]);
        let arg_path = CallPath::from_segments(["owner", "one_elem_tuple_arg"]);
        let mut declined = HashSet::new();
        declined.insert(result_path.clone());
        declined.insert(arg_path.clone());
        let mut descrs = HashMap::new();
        descrs.insert(
            result_path.clone(),
            CallDescriptor::from_signature(&[Type::Int], Type::Ref, EffectInfo::default()),
        );
        descrs.insert(
            arg_path.clone(),
            CallDescriptor::from_signature(&[Type::Ref], Type::Int, EffectInfo::default()),
        );
        let catalog = vec![
            LlbcFnCatalogEntry {
                args_pack_instance_bits: Vec::new(),
                borrows_a_word: false,
                ret_lacks_instance_word: false,
                trait_type_argc: 0,
                path: "owner::one_elem_tuple_result".into(),
                lookup_path: "owner::one_elem_tuple_result".into(),
                callable_path: "owner::one_elem_tuple_result".into(),
                crate_name: "owner".into(),
                public: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                arg_rust_types: Some(vec!["usize".into()]),
                ret_rust_type: Some(ShimReturn {
                    rust_type: "(usize,)".into(),
                    is_exc: false,
                }),
                impl_callable: true,
                nullable_str_enum_args: Vec::new(),
            },
            LlbcFnCatalogEntry {
                args_pack_instance_bits: Vec::new(),
                borrows_a_word: false,
                ret_lacks_instance_word: false,
                trait_type_argc: 0,
                path: "owner::one_elem_tuple_arg".into(),
                lookup_path: "owner::one_elem_tuple_arg".into(),
                callable_path: "owner::one_elem_tuple_arg".into(),
                crate_name: "owner".into(),
                public: true,
                is_generic: false,
                is_method: false,
                is_unsafe: false,
                arg_rust_types: Some(vec!["(usize,)".into()]),
                ret_rust_type: Some(ShimReturn {
                    rust_type: "usize".into(),
                    is_exc: false,
                }),
                impl_callable: true,
                nullable_str_enum_args: Vec::new(),
            },
        ];
        let targets = collect_residual_shim_targets(
            &declined,
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 2, "{targets:?}");
        for target in &targets {
            assert!(
                target.unsupported_type,
                "one-element tuple must be unsupported_type: {target:?}"
            );
        }
    }

    /// `EvalActivationGuard::enter` returns one `bool` in the word while the
    /// caller's `armed(&self)` dereferences it (`rclass.py` `InstanceRepr`).
    /// The same bits behind an `'i'` result are the value itself.
    #[test]
    fn collect_refuses_instance_bits_in_a_ref_word() {
        let path = CallPath::from_segments(["owner", "Guard", "enter"]);
        let entry = |ret, arg| LlbcFnCatalogEntry {
            path: "owner::Guard::enter".into(),
            lookup_path: "owner::Guard::enter".into(),
            callable_path: "owner::Guard::enter".into(),
            crate_name: "owner".into(),
            public: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            arg_rust_types: Some(vec!["owner::Guard".into()]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "owner::Guard".into(),
                is_exc: false,
            }),
            impl_callable: true,
            nullable_str_enum_args: vec![None],
            args_pack_instance_bits: vec![arg],
            borrows_a_word: false,
            ret_lacks_instance_word: ret,
            trait_type_argc: 0,
        };
        let unsupported = |arg_ty, ret_ty, entry| {
            let descrs = HashMap::from([(
                path.clone(),
                CallDescriptor::from_signature(&[arg_ty], ret_ty, EffectInfo::default()),
            )]);
            let targets = collect_residual_shim_targets(
                &HashSet::from([path.clone()]),
                &descrs,
                &HashMap::<CallPath, BoundFnAddr>::new(),
                &[entry],
            );
            assert_eq!(targets.len(), 1);
            targets[0].unsupported_type
        };
        assert!(unsupported(Type::Int, Type::Ref, entry(true, false)));
        assert!(unsupported(Type::Ref, Type::Int, entry(false, true)));
        assert!(!unsupported(Type::Int, Type::Int, entry(true, true)));
        assert!(!unsupported(Type::Ref, Type::Ref, entry(false, false)));
    }

    /// The declaration returns `(T, T)`, a tuple without a conversion; the
    /// call at `RBigInt` returns the `tuple2` of two instances.
    #[test]
    fn collect_judges_a_generic_result_at_the_call_types() {
        let base = CallPath::from_segments(["owner", "pair_of"]);
        let entry = LlbcFnCatalogEntry {
            path: "owner::pair_of".into(),
            lookup_path: "owner::pair_of".into(),
            callable_path: "owner::pair_of".into(),
            crate_name: "owner".into(),
            public: true,
            is_generic: true,
            is_method: false,
            is_unsafe: false,
            arg_rust_types: Some(vec!["usize".into()]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "(__T0, __T0)".into(),
                is_exc: false,
            }),
            impl_callable: true,
            nullable_str_enum_args: vec![None],
            args_pack_instance_bits: vec![false],
            borrows_a_word: false,
            ret_lacks_instance_word: true,
            trait_type_argc: 0,
        };
        let unsupported = |item: &str| {
            let path = residual_instance_callpath(base.clone(), &[item.to_string()]);
            let descrs = HashMap::from([(
                path.clone(),
                CallDescriptor::from_signature(&[Type::Int], Type::Ref, EffectInfo::default()),
            )]);
            let targets = collect_residual_shim_targets(
                &HashSet::from([path]),
                &descrs,
                &HashMap::<CallPath, BoundFnAddr>::new(),
                std::slice::from_ref(&entry),
            );
            assert_eq!(targets.len(), 1, "{targets:?}");
            targets[0].unsupported_type
        };
        assert!(!unsupported("majit_rlib::rbigint::RBigInt"));
        assert!(unsupported("usize"));
    }

    #[test]
    fn object_catalog_entries() {
        let llbc = crate::test_support::load_ullbc(crate::runtime_names::artifacts::OBJECT_ULLBC);
        let catalog = catalog_from_llbc(llbc);
        check_catalog_marks_results_without_an_instance_word(&catalog);
        check_catalog_marks_a_borrow_that_is_its_word(&catalog);
    }

    fn check_catalog_marks_results_without_an_instance_word(catalog: &[LlbcFnCatalogEntry]) {
        let packs = |leaf: &str| {
            catalog
                .iter()
                .find(|entry| entry.lookup_path.ends_with(leaf))
                .unwrap_or_else(|| panic!("catalog missing {leaf}"))
                .ret_lacks_instance_word
        };
        assert!(packs("EvalActivationGuard::enter"));
        // Three references: a native box would hide them from the collector.
        assert!(packs("functional::w_range_fields"));
        // The guard's destructor releases the lock.
        assert!(packs("interp_itertools::w_count_lock"));
        // The word would be `&items[0]`, and a `getarrayitem` on it would add
        // the header size a second time.
        assert!(packs("object_array::items_block_items_base"));
        assert!(packs("object_array::items_block_items_ptr"));
        // `GCREF` is a raw pointer: the word is the reference.
        assert!(!packs("gc_hook::rtyped_alloc"));
    }

    /// `rint.py` `IntegerRepr` has no field: the graph of a `Hasher` method
    /// receives the hash value, and `write_i64` returns the new one. The Rust
    /// body would read an address out of that value.
    fn check_catalog_marks_a_borrow_that_is_its_word(catalog: &[LlbcFnCatalogEntry]) {
        let borrows = |callable: &str| {
            catalog
                .iter()
                .find(|entry| entry.callable_path == callable)
                .unwrap_or_else(|| panic!("catalog missing {callable}"))
                .borrows_a_word
        };
        for hasher in ["IntKeyHasher", "ObjectKeyHasher", "StrKeyHasher"] {
            for method in ["finish", "write_i64"] {
                assert!(
                    borrows(&format!(
                        "<pyre_object::dictmultiobject::{hasher} as core::hash::Hasher>::{method}"
                    )),
                    "{hasher}::{method}"
                );
            }
        }
        for key in [
            "dictmultiobject::ObjectKey",
            "dictmultiobject::BytesKey",
            "celldict::StrKey",
            "identitydict::IdentityKey",
        ] {
            assert!(
                borrows(&format!("<pyre_object::{key} as core::cmp::PartialEq>::eq")),
                "{key}::eq"
            );
        }
        // `&self` of a strategy instance is a real pointer.
        assert!(!borrows(
            "<pyre_object::dictmultiobject::ObjectDictStrategy as pyre_object::dictmultiobject::DictStrategyMethods>::copy"
        ));
    }

    #[test]
    fn collect_refuses_a_borrow_that_is_its_word() {
        let path = CallPath::from_segments(["owner", "Hasher", "write_i64"]);
        let unsupported = |borrows_a_word| {
            let entry = LlbcFnCatalogEntry {
                path: "owner::Hasher::write_i64".into(),
                lookup_path: "owner::Hasher::write_i64".into(),
                callable_path: "owner::Hasher::write_i64".into(),
                crate_name: "owner".into(),
                public: true,
                is_generic: false,
                is_method: true,
                is_unsafe: false,
                arg_rust_types: Some(vec!["&mut owner::Hasher".into(), "i64".into()]),
                ret_rust_type: Some(ShimReturn {
                    rust_type: "()".into(),
                    is_exc: false,
                }),
                impl_callable: true,
                nullable_str_enum_args: vec![None, None],
                args_pack_instance_bits: vec![false, false],
                borrows_a_word,
                ret_lacks_instance_word: false,
                trait_type_argc: 0,
            };
            let descrs = HashMap::from([(
                path.clone(),
                CallDescriptor::from_signature(
                    &[Type::Int, Type::Int],
                    Type::Int,
                    EffectInfo::default(),
                ),
            )]);
            let targets = collect_residual_shim_targets(
                &HashSet::from([path.clone()]),
                &descrs,
                &HashMap::<CallPath, BoundFnAddr>::new(),
                &[entry],
            );
            assert_eq!(targets.len(), 1);
            targets[0].unsupported_type
        };
        assert!(unsupported(true));
        assert!(!unsupported(false));
    }

    /// The shim crate names the function; rustc infers `&CodeObject` from
    /// that signature. The TypeDecl lives in `rustpython_compiler_core`,
    /// which `pyre-jit-trace` does not name.
    #[test]
    fn emit_infers_unnameable_arg_types_from_the_callee() {
        let target = ResidualShimTarget {
            path: "pyre_interpreter::pyopcode::decode_instruction_forward_dispatch".into(),
            rust_path: "pyre_interpreter::pyopcode::decode_instruction_forward_dispatch".into(),
            arg_classes: "ri".into(),
            result_type: 'r',
            arg_rust_types: vec![
                "&rustpython_compiler_core::bytecode::CodeObject".into(),
                "usize".into(),
            ],
            ret_rust_type: "(usize, u64)".into(),
            result_is_exc: false,
            is_unsafe: false,
            is_generic: false,
            is_method: false,
            public: true,
            crate_name: "pyre_interpreter".into(),
            unsupported_type: false,
            generic_rust_args: Vec::new(),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
            cell_words: Vec::new(),
        };
        let nameability = Nameability {
            reachable_crates: BTreeSet::from(["pyre_interpreter".into()]),
            public_modules: BTreeSet::from(["pyre_interpreter::pyopcode".into()]),
            public_types: BTreeSet::new(),
            absent_functions: BTreeSet::new(),
        };
        let (src, census) = emit_residual_shim_source(&[target], &nameability);
        assert_eq!(census.emitted, 1, "{census:?} {src}");
        assert_eq!(census.unnameable, 0);
        assert!(src.contains("decode_instruction_forward_dispatch"), "{src}");
        assert!(
            !src.contains("rustpython_compiler_core"),
            "arg T is inferred, not written: {src}"
        );
        assert!(src.contains("residual_value_to_word"), "{src}");
    }

    /// The catalog of the interpreter artefact, harvested once and checked by
    /// the helpers it calls.
    #[test]
    fn interpreter_catalog_entries() {
        let llbc =
            crate::test_support::load_ullbc(crate::runtime_names::artifacts::INTERPRETER_ULLBC);
        let catalog = catalog_from_llbc(llbc);
        check_catalog_harvests_decode_instruction_forward_dispatch(&catalog);
        check_catalog_converts_object_gcarray_slice_of_object_refs(llbc, &catalog);
    }

    fn check_catalog_harvests_decode_instruction_forward_dispatch(catalog: &[LlbcFnCatalogEntry]) {
        let entry = catalog
            .iter()
            .find(|e| {
                e.path.ends_with("::decode_instruction_forward_dispatch")
                    || e.path == "decode_instruction_forward_dispatch"
            })
            .unwrap_or_else(|| panic!("catalog missing decode_instruction_forward_dispatch"));
        assert!(entry.public, "{entry:?}");
        assert!(entry.impl_callable, "{entry:?}");
        let ret = entry
            .ret_rust_type
            .as_ref()
            .unwrap_or_else(|| panic!("ret missing: {entry:?}"));
        assert_eq!(ret.rust_type, "(usize, u64)", "{entry:?}");
        assert!(!ret.is_exc);
        let args = entry
            .arg_rust_types
            .as_ref()
            .unwrap_or_else(|| panic!("args missing: {entry:?}"));
        assert_eq!(args.len(), 2, "{args:?}");
        assert!(
            args[0].contains("CodeObject") && rust_ty_convertible(&args[0]),
            "arg0 {} is not a convertible CodeObject ref",
            args[0]
        );
        assert_eq!(args[1], "usize", "{args:?}");
    }

    #[test]
    fn generate_rebuilds_an_object_gcarray_slice_from_one_ref_word() {
        let target = ResidualShimTarget {
            path: "pyre_interpreter::call::builtin_code_call_positional".into(),
            rust_path: "pyre_interpreter::call::builtin_code_call_positional".into(),
            arg_classes: "rr".into(),
            result_type: 'r',
            arg_rust_types: vec![
                "*mut pyre_object::pyobject::PyObject".into(),
                "&[*mut pyre_object::pyobject::PyObject]".into(),
            ],
            ret_rust_type: "*mut pyre_object::pyobject::PyObject".into(),
            result_is_exc: true,
            is_unsafe: false,
            is_generic: false,
            is_method: false,
            public: true,
            crate_name: "pyre_interpreter".into(),
            unsupported_type: false,
            generic_rust_args: Vec::new(),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
            cell_words: Vec::new(),
        };
        let src = generate_residual_shim_source(&[&target]);
        assert!(src.contains("object_gcarray_slice"));
        assert!(src.contains("__a0: i64, __a1: i64"));
        assert!(!src.contains("__a2"));
        assert!(src.contains("residual_result_i64"));
        assert!(!src.contains("from_raw_parts"));
    }

    #[test]
    fn generate_wraps_result_through_residual_error() {
        let mut target = sample_target();
        target.result_is_exc = true;
        let src = generate_residual_shim_source(&[&target]);
        assert!(src.contains("residual_result_i64"));
    }

    #[test]
    fn generate_sign_extends_narrow_integer_results() {
        let mut target = sample_target();
        target.result_type = 'i';
        target.ret_rust_type = "i32".into();
        let src = generate_residual_shim_source(&[&target]);
        assert!(
            src.contains(
                "<i32 as ::majit_ir::helper_fnaddr::ResidualIntoI64>::into_residual_i64(__r)"
            ),
            "plain i32 result uses ResidualIntoI64: {src}"
        );
        assert!(
            !src.contains("residual_value_to_word"),
            "plain i32 result must not byte-copy into a zeroed word: {src}"
        );

        target.ret_rust_type = "i8".into();
        target.result_is_exc = true;
        let src = generate_residual_shim_source(&[&target]);
        assert!(
            src.contains(
                "<i8 as ::majit_ir::helper_fnaddr::ResidualIntoI64>::into_residual_i64(__ok)"
            ),
            "Result<i8, _> Ok payload uses ResidualIntoI64: {src}"
        );
        assert!(
            src.contains("residual_result_i64"),
            "Result<i8, _> still goes through residual_result_i64: {src}"
        );
        assert!(
            src.contains(".map(|__ok|"),
            "Ok payload is mapped before residual_result_i64: {src}"
        );
    }

    #[test]
    fn only_a_by_value_rbigint_result_is_allocated() {
        let path = "majit_rlib::rbigint::RBigInt";
        assert_eq!(
            managed_word_expr(path, "__r").as_deref(),
            Some("::majit_rlib::rbigint::residual_rbigint_to_word(__r)")
        );
        for pointer in [format!("*mut {path}"), format!("&{path}")] {
            assert_eq!(managed_word_expr(&pointer, "__r"), None, "{pointer}");
        }
    }

    #[test]
    fn generate_interns_an_rbigint_pair_result_as_tuple2() {
        let mut target = sample_target();
        target.ret_rust_type =
            "(majit_rlib::rbigint::RBigInt, majit_rlib::rbigint::RBigInt)".into();
        target.result_is_exc = true;
        let src = generate_residual_shim_source(&[&target]);
        assert!(
            src.contains("::majit_rlib::rbigint::residual_rbigint_pair_to_word(__ok)"),
            "Result<(RBigInt, RBigInt), _> Ok payload interns as tuple2: {src}"
        );
        assert!(
            src.contains("residual_result_i64"),
            "Result<(RBigInt, RBigInt), _> still goes through residual_result_i64: {src}"
        );
        assert!(
            !src.contains("residual_value_to_word"),
            "native pair must not be boxed: {src}"
        );
    }

    #[test]
    fn generate_rebuilds_signed_int_args_from_the_int_register() {
        let mut target = sample_target();
        target.arg_classes = "ri".into();
        target.arg_rust_types = vec!["*mut pyre_object::pyobject::PyObject".into(), "i64".into()];
        let src = generate_residual_shim_source(&[&target]);
        assert!(
            src.contains(
                "<i64 as ::majit_ir::helper_fnaddr::ResidualFromI64>::from_residual_i64(__a1)"
            ),
            "i64 arg uses ResidualFromI64 (Signed register): {src}"
        );
        let p1_line = src
            .lines()
            .find(|line| line.contains("let __p1"))
            .expect("emits __p1");
        assert!(
            !p1_line.contains("residual_word_to_value"),
            "i64 arg must not ptr::read the Signed word as a GcStruct: {p1_line}"
        );
    }

    #[test]
    fn generate_rebuilds_option_object_pointer_arg_from_null_word() {
        let mut target = sample_target();
        target.path = "pyre_object::celldict::write_cell".into();
        target.rust_path = "pyre_object::celldict::write_cell".into();
        target.arg_classes = "rr".into();
        target.arg_rust_types = vec![
            "Option<pyre_object::pyobject::PyObjectRef>".into(),
            "pyre_object::pyobject::PyObjectRef".into(),
        ];
        target.ret_rust_type = "Option<pyre_object::pyobject::PyObjectRef>".into();
        target.is_unsafe = true;
        let src = generate_residual_shim_source(&[&target]);
        assert!(
            src.contains(
                "<Option<pyre_object::pyobject::PyObjectRef> as ::majit_ir::helper_fnaddr::ResidualFromI64>::from_residual_i64(__a0)"
            ),
            "Option<PyObjectRef> arg uses ResidualFromI64 (null word = None): {src}"
        );
        assert!(
            src.contains("__r.unwrap_or(::core::ptr::null_mut())"),
            "Option<PyObjectRef> result stays one nullable word: {src}"
        );
        let p0_line = src
            .lines()
            .find(|line| line.contains("let __p0"))
            .expect("emits __p0");
        assert!(
            !p0_line.contains("residual_word_to_value"),
            "Option arg must not ptr::read the pair from the residual word: {p0_line}"
        );
    }

    #[test]
    fn generate_flattens_result_option_object_pointer_to_null_word() {
        let mut target = sample_target();
        target.path = "owner::returns_option_object_ptr".into();
        target.rust_path = "owner::returns_option_object_ptr".into();
        target.arg_classes = "rri".into();
        target.arg_rust_types = vec![
            "*mut pyre_object::pyobject::PyObject".into(),
            "*mut pyre_object::pyobject::PyObject".into(),
            "owner::FieldlessOp".into(),
        ];
        target.ret_rust_type = "Option<*mut pyre_object::pyobject::PyObject>".into();
        target.result_is_exc = true;
        let src = generate_residual_shim_source(&[&target]);
        assert!(src.contains("residual_result_i64"), "{src}");
        assert!(
            src.contains(".map(|__opt| __opt.unwrap_or(::core::ptr::null_mut()))"),
            "Option<*mut PyObject> Ok payload is one nullable word: {src}"
        );
        assert!(
            !src.contains("residual_value_to_word"),
            "the boxed two-word Option must not be the result word: {src}"
        );
    }

    #[test]
    fn emit_counts_generic_method_unnameable_and_unsupported() {
        let mut generic = sample_target();
        generic.is_generic = true;
        generic.path = "a::generic".into();
        let mut method = sample_target();
        method.is_method = true;
        method.path = "a::method".into();
        method.rust_path = "a::method".into();
        let mut unnameable = sample_target();
        unnameable.public = false;
        unnameable.path = "a::hidden".into();
        unnameable.rust_path = "a::hidden".into();
        let mut unsupported = sample_target();
        unsupported.unsupported_type = true;
        unsupported.path = "a::bad".into();
        let nameability = Nameability {
            reachable_crates: BTreeSet::from(["pyre_object".into()]),
            public_modules: BTreeSet::from([
                "pyre_object::function".into(),
                "pyre_object::pyobject".into(),
            ]),
            public_types: BTreeSet::new(),
            absent_functions: BTreeSet::new(),
        };
        let (_src, census) = emit_residual_shim_source(
            &[generic, method, unnameable, unsupported, sample_target()],
            &nameability,
        );
        assert_eq!(census.generic, 1);
        assert_eq!(census.unsupported_type, 1);
        assert_eq!(census.unnameable, 2);
        assert_eq!(census.emitted, 1);
    }

    #[test]
    fn emit_skips_an_impl_item_the_catalog_could_not_rewrite() {
        let mut target = sample_target();
        target.impl_callable = false;
        target.path = "eval::<Impl>::hidden".into();
        target.rust_path = "pyre_interpreter::eval::<Impl>::hidden".into();
        let nameability = Nameability {
            reachable_crates: BTreeSet::from(["pyre_interpreter".into()]),
            public_modules: BTreeSet::from(["pyre_interpreter::eval".into()]),
            public_types: BTreeSet::new(),
            absent_functions: BTreeSet::new(),
        };
        let (_src, census) = emit_residual_shim_source(&[target], &nameability);
        assert_eq!(census.unnameable, 1);
        assert_eq!(census.emitted, 0);
    }

    #[test]
    fn nameability_reads_pub_mod_from_source_and_cargo_deps() {
        let dir = tempfile_dir();
        std::fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"x\"\n[dependencies]\npyre-object = { workspace = true }\n",
        )
        .unwrap();
        let src_dir = dir.join("pyre-object").join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(src_dir.join("lib.rs"), "pub mod function;\n").unwrap();
        std::fs::write(src_dir.join("function.rs"), "pub fn w_method_new() {}\n").unwrap();
        let cargo = std::fs::read_to_string(dir.join("Cargo.toml")).unwrap();
        let sources = vec![
            src_dir.join("lib.rs").to_string_lossy().into_owned(),
            src_dir.join("function.rs").to_string_lossy().into_owned(),
        ];
        let nameability = Nameability::from_cargo_and_sources(&cargo, &BTreeSet::new(), &sources);
        assert!(nameability.reachable_crates.contains("pyre_object"));
        assert!(nameability.public_modules.contains("pyre_object::function"));
        assert!(nameability.can_name("pyre_object::function::w_method_new", true));
        assert!(!nameability.can_name("pyre_object::function::w_method_new", false));
        assert!(nameability.can_name(
            "<pyre_object::function::Foo as pyre_object::function::Trait>::method",
            true
        ));
        assert!(!nameability.can_name(
            "<pyre_object::function::Foo as core::ops::deref::Deref>::deref",
            true
        ));
        assert!(nameability.can_name(
            "<pyre_object::function::Foo as core::ops::Deref>::deref",
            true
        ));
        assert!(nameability.can_name(
            "pyre_object::function::pop_n::<pyre_object::pyobject::PyObject>",
            true
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nameability_skips_a_module_whose_cfg_is_false_for_the_target() {
        let dir = tempfile_dir();
        std::fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"x\"\n[dependencies]\ndemo-crate = { path = \"demo-crate\" }\n",
        )
        .unwrap();
        let src_dir = dir.join("demo-crate").join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(
            src_dir.join("lib.rs"),
            "#[cfg(any(unix, windows))]\npub mod host_only;\npub mod always;\n",
        )
        .unwrap();
        std::fs::write(src_dir.join("host_only.rs"), "pub fn entry() {}\n").unwrap();
        std::fs::write(src_dir.join("always.rs"), "pub fn entry() {}\n").unwrap();
        let cargo = std::fs::read_to_string(dir.join("Cargo.toml")).unwrap();
        let sources = vec![
            src_dir.join("lib.rs").to_string_lossy().into_owned(),
            src_dir.join("host_only.rs").to_string_lossy().into_owned(),
            src_dir.join("always.rs").to_string_lossy().into_owned(),
        ];
        let unix = TargetCfg::from_names(&["unix"]);
        let wasm = TargetCfg::default();
        let named_unix =
            Nameability::from_cargo_sources_and_cfg(&cargo, &BTreeSet::new(), &sources, &unix);
        let named_wasm =
            Nameability::from_cargo_sources_and_cfg(&cargo, &BTreeSet::new(), &sources, &wasm);
        assert!(named_unix.public_modules.contains("demo_crate::host_only"));
        assert!(named_unix.can_name("demo_crate::host_only::entry", true));
        assert!(named_unix.can_name("demo_crate::always::entry", true));
        assert!(!named_wasm.public_modules.contains("demo_crate::host_only"));
        assert!(!named_wasm.can_name("demo_crate::host_only::entry", true));
        assert!(named_wasm.can_name("demo_crate::always::entry", true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nameability_skips_a_function_whose_cfg_is_false_for_the_target() {
        let dir = tempfile_dir();
        let src_dir = dir.join("demo-crate").join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(
            src_dir.join("clock.rs"),
            r#"
            #[cfg(all(unix, feature = "host_env"))]
            pub fn unix_only() {}
            #[cfg(unix)]
            pub fn everywhere() {}
            #[cfg(not(unix))]
            pub fn everywhere() {}
            #[cfg(any(windows, feature = "extra"))]
            pub fn by_feature() {}
            "#,
        )
        .unwrap();
        std::fs::write(src_dir.join("lib.rs"), "pub mod clock;\n").unwrap();
        let sources = ["lib.rs", "clock.rs"]
            .map(|name| src_dir.join(name).to_string_lossy().into_owned())
            .to_vec();
        let named = |target_cfg: TargetCfg| {
            Nameability::from_cargo_sources_and_cfg(
                "[dependencies]\ndemo-crate = { path = \"demo-crate\" }\n",
                &BTreeSet::new(),
                &sources,
                &target_cfg,
            )
        };
        let unix = named(TargetCfg::from_names(&["unix"]));
        let wasm = named(TargetCfg::default());
        for form in [
            "unix_only",
            "__fastfunc_unix_only",
            "__unwrap_unix_only",
            "__run_unix_only",
            "__pyre_activation_unix_only",
            "__unix_only_impl",
        ] {
            let path = format!("demo_crate::clock::{form}");
            assert!(unix.can_name(&path, true), "{path}");
            assert!(!wasm.can_name(&path, true), "{path}");
        }
        for name in ["everywhere", "by_feature", "__fastfunc_by_feature"] {
            let path = format!("demo_crate::clock::{name}");
            assert!(unix.can_name(&path, true), "{path}");
            assert!(wasm.can_name(&path, true), "{path}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn emit_instantiates_a_generic_callee_from_call_site_args() {
        let mut generic = sample_target();
        generic.is_generic = true;
        generic.generic_rust_args = vec!["pyre_object::pyobject::PyObject".into()];
        generic.rust_path =
            "pyre_object::function::w_method_new::<pyre_object::pyobject::PyObject>".into();
        let nameability = Nameability {
            reachable_crates: BTreeSet::from(["pyre_object".into()]),
            public_modules: BTreeSet::from([
                "pyre_object::function".into(),
                "pyre_object::pyobject".into(),
            ]),
            public_types: BTreeSet::new(),
            absent_functions: BTreeSet::new(),
        };
        let (src, census) = emit_residual_shim_source(&[generic], &nameability);
        assert_eq!(census.generic, 0);
        assert_eq!(census.emitted, 1);
        assert!(src.contains("w_method_new::<pyre_object::pyobject::PyObject>"));
    }

    /// A Charon `TraitType` blob is not a turbofish argument. The shim
    /// table skips it (`census.generic`) rather than emitting invalid Rust.
    #[test]
    fn emit_skips_a_charon_traittype_generic_arg() {
        let mut generic = sample_target();
        generic.is_generic = true;
        generic.path = "rordereddict_entries::entries_item_ptr".into();
        generic.rust_path = "pyre_object::rordereddict_entries::entries_item_ptr".into();
        generic.generic_rust_args = vec![
            r#"{"TraitType":[{"kind":{"Clause":{"Bound":[0,0]}}},0,{}]}"#.into(),
            "()".into(),
        ];
        generic.arg_classes = "i".into();
        generic.arg_rust_types = vec!["i64".into()];
        generic.result_type = 'i';
        generic.ret_rust_type = "i64".into();
        let nameability = Nameability {
            reachable_crates: BTreeSet::from(["pyre_object".into()]),
            public_modules: BTreeSet::from(["pyre_object::rordereddict_entries".into()]),
            public_types: BTreeSet::new(),
            absent_functions: BTreeSet::new(),
        };
        let (src, census) = emit_residual_shim_source(&[generic], &nameability);
        assert_eq!(census.generic, 1);
        assert_eq!(census.emitted, 0);
        assert!(!src.contains("TraitType"));
        assert!(!src.contains("entries_item_ptr::<"));
    }

    #[test]
    fn emit_skips_a_private_std_module_and_a_private_struct_in_turbofish() {
        let mut random_state = sample_target();
        random_state.path = "pyre_object::rordereddict::ll_dict_del_trampoline".into();
        random_state.rust_path = "pyre_object::rordereddict::ll_dict_del_trampoline::<pyre_object::identitydict::IdentityKey, *mut pyre_object::pyobject::PyObject, std::hash::random::RandomState>".into();
        random_state.generic_rust_args = vec![
            "pyre_object::identitydict::IdentityKey".into(),
            "*mut pyre_object::pyobject::PyObject".into(),
            "std::hash::random::RandomState".into(),
        ];
        random_state.is_generic = true;
        let mut private_struct = sample_target();
        private_struct.path = "pyre_object::rordereddict::ll_dict_lookup_trampoline".into();
        private_struct.rust_path = "pyre_object::rordereddict::ll_dict_lookup_trampoline::<pyre_object::dictmultiobject::StrLookupKey>".into();
        private_struct.generic_rust_args =
            vec!["pyre_object::dictmultiobject::StrLookupKey".into()];
        private_struct.is_generic = true;
        let nameability = Nameability {
            reachable_crates: BTreeSet::from(["pyre_object".into()]),
            public_modules: BTreeSet::from([
                "pyre_object".into(),
                "pyre_object::rordereddict".into(),
                "pyre_object::identitydict".into(),
                "pyre_object::pyobject".into(),
                "pyre_object::dictmultiobject".into(),
            ]),
            public_types: BTreeSet::from([
                "pyre_object::identitydict::IdentityKey".into(),
                "pyre_object::pyobject::PyObject".into(),
            ]),
            absent_functions: BTreeSet::new(),
        };
        let (_src, census) =
            emit_residual_shim_source(&[random_state, private_struct], &nameability);
        assert_eq!(census.emitted, 0, "{census:?}");
        assert_eq!(census.unnameable, 2);
        assert!(!std_type_path_writable("std::hash::random::RandomState"));
        assert!(std_type_path_writable("std::hash::RandomState"));
        assert!(std_type_path_writable("core::hash::BuildHasherDefault"));
        assert!(!std_type_path_writable("core::ops::deref::Deref"));
        assert!(std_type_path_writable("core::ops::Deref"));
    }

    #[test]
    fn collect_matches_a_trait_impl_method_by_registered_path() {
        let path = CallPath::for_impl_method("pyframe::PyFrame", "call_kw");
        let mut descrs = HashMap::new();
        descrs.insert(
            path.clone(),
            CallDescriptor::from_signature(
                &[Type::Ref, Type::Int],
                Type::Void,
                EffectInfo::default(),
            ),
        );
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "pyre_interpreter::eval::<Impl>::call_kw".into(),
            lookup_path: path.canonical_key(),
            callable_path:
                "<pyre_interpreter::pyframe::PyFrame as pyre_interpreter::pyopcode::OpcodeStepExecutor>::call_kw"
                    .into(),
            crate_name: "pyre_interpreter".into(),
            public: true,
            is_generic: false,
            is_method: true,
            is_unsafe: false,
            arg_rust_types: Some(vec![
                "&mut pyre_interpreter::pyframe::PyFrame".into(),
                "usize".into(),
            ]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "()".into(),
                is_exc: true,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(
            &HashSet::new(),
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].path, "pyframe::PyFrame::call_kw");
        assert!(targets[0].rust_path.contains(" as "));
        assert!(targets[0].rust_path.ends_with("::call_kw"));
        assert_eq!(targets[0].arg_classes, "ri");
        assert!(!targets[0].unsupported_type);
    }

    /// `Self` of a provided trait method is not a turbofish argument of the
    /// method: the instance is the UFCS item, and only the method's own
    /// arguments follow it.
    #[test]
    fn a_provided_trait_method_instance_is_a_ufcs_item() {
        let args = |tys: &[&str]| tys.iter().map(|ty| ty.to_string()).collect::<Vec<_>>();
        for (argc, instance, expected) in [
            (1, args(&["m::S"]), "<m::S as m::Tr>::copy"),
            (2, args(&["m::S", "i64"]), "<m::S as m::Tr<i64>>::copy"),
            (1, args(&["m::S", "i64"]), "<m::S as m::Tr>::copy::<i64>"),
            (0, args(&["m::S"]), "m::Tr::copy::<m::S>"),
            (1, args(&[]), "m::Tr::copy"),
        ] {
            assert_eq!(
                instantiated_callable_path("m::Tr::copy", argc, &instance),
                expected
            );
        }
    }

    #[test]
    fn collect_names_a_generic_instance_from_turbofish() {
        let path = CallPath::from_segments([
            "shared_opcode",
            "pop_n::<pyre_interpreter::pyframe::PyFrame>",
        ]);
        let mut descrs = HashMap::new();
        descrs.insert(
            path.clone(),
            CallDescriptor::from_signature(
                &[Type::Ref, Type::Int],
                Type::Ref,
                EffectInfo::default(),
            ),
        );
        let catalog = vec![LlbcFnCatalogEntry {
            args_pack_instance_bits: Vec::new(),
            borrows_a_word: false,
            ret_lacks_instance_word: false,
            trait_type_argc: 0,
            path: "pyre_interpreter::shared_opcode::pop_n".into(),
            lookup_path: "shared_opcode::pop_n".into(),
            callable_path: "pyre_interpreter::shared_opcode::pop_n".into(),
            crate_name: "pyre_interpreter".into(),
            public: true,
            is_generic: true,
            is_method: false,
            is_unsafe: false,
            arg_rust_types: Some(vec![
                "&mut pyre_interpreter::pyframe::PyFrame".into(),
                "usize".into(),
            ]),
            ret_rust_type: Some(ShimReturn {
                rust_type: "Vec<*mut pyre_object::pyobject::PyObject>".into(),
                is_exc: true,
            }),
            impl_callable: true,
            nullable_str_enum_args: Vec::new(),
        }];
        let targets = collect_residual_shim_targets(
            &HashSet::new(),
            &descrs,
            &HashMap::<CallPath, BoundFnAddr>::new(),
            &catalog,
        );
        assert_eq!(targets.len(), 1);
        assert_eq!(
            targets[0].generic_rust_args,
            vec!["pyre_interpreter::pyframe::PyFrame".to_string()]
        );
        assert_eq!(
            targets[0].rust_path,
            "pyre_interpreter::shared_opcode::pop_n::<pyre_interpreter::pyframe::PyFrame>"
        );
        assert!(targets[0].is_generic);
    }

    /// Charon lists the impl's type parameters before the method's own.
    #[test]
    fn impl_type_args_instantiate_the_owner_not_the_method() {
        let args: Vec<String> = ["a::Key", "*mut a::Object", "u8"].map(String::from).into();
        assert_eq!(
            instantiated_callable_path("a::Dict::<v0, v1>::clone", 0, &args[..2]),
            "a::Dict::<a::Key, *mut a::Object>::clone"
        );
        assert_eq!(
            instantiated_callable_path("a::Dict::<v0, v1>::map", 0, &args),
            "a::Dict::<a::Key, *mut a::Object>::map::<u8>"
        );
        assert_eq!(
            instantiated_callable_path("<a::Dict<v0, v1> as a::Copy>::copy", 0, &args[..2]),
            "<a::Dict<a::Key, *mut a::Object> as a::Copy>::copy"
        );
        assert_eq!(
            instantiated_callable_path("a::Plain::map", 0, &args[2..]),
            "a::Plain::map::<u8>"
        );
    }

    #[test]
    fn can_name_ignores_the_owner_type_arguments() {
        let nameability = Nameability {
            reachable_crates: ["a".to_string()].into(),
            public_modules: ["a".to_string(), "a::dict".to_string()].into(),
            public_types: BTreeSet::new(),
            absent_functions: BTreeSet::new(),
        };
        assert!(nameability.can_name("a::dict::Dict::<a::Key, *mut a::Object>::clone", true));
        assert!(nameability.can_name("a::dict::Dict::<a::Key>::map::<u8>", true));
        assert!(!nameability.can_name("a::hidden::Dict::<a::Key>::clone", true));
    }

    fn tempfile_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "pyre-residual-shim-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn empty_source_is_an_empty_table() {
        let src = empty_residual_shim_source();
        assert!(src.contains("GENERATED_RESIDUAL_SHIMS"));
        assert!(src.contains("&[]"));
    }

    #[test]
    fn rustc_dep_crate_names_skips_build_dependencies() {
        let toml = "[dependencies]\npyre-object = { workspace = true }\n\
                    [build-dependencies]\npyre-module = { workspace = true }\n";
        let names = rustc_dep_crate_names(toml, &BTreeSet::new());
        assert!(names.contains("pyre_object"));
        assert!(!names.contains("pyre_module"));
    }

    fn check_catalog_converts_object_gcarray_slice_of_object_refs(
        llbc: &majit_charon_reader::Llbc,
        entries: &[LlbcFnCatalogEntry],
    ) {
        let entry = entries
            .iter()
            .find(|entry| {
                entry.path == "pyre_interpreter::call::builtin_code_call_positional"
                    && !entry.is_method
            })
            .expect("builtin_code_call_positional FunDecl");
        assert!(!entry.is_generic);
        assert!(entry.public);
        let args = entry
            .arg_rust_types
            .as_ref()
            .expect("object-gcarray args convert");
        assert_eq!(args.len(), 2);
        assert_eq!(rust_ty_abi_words(&args[0]), 1);
        assert_eq!(rust_ty_abi_words(&args[1]), 1);
        assert!(args[1].starts_with("&["));
        assert!(is_object_gcarray_slice(&args[1]));
        // `Result<_, E>` is `is_exc` only when this artefact implements
        // `ResidualError` for `E` (`runtime_ops.rs` for the interpreter
        // carrier). A `Result` whose `E` has no such impl is refused.
        assert!(entry.ret_rust_type.as_ref().is_some_and(|ret| ret.is_exc));
        assert!(
            llbc.trait_impls_raw()
                .iter()
                .any(|row| { residual_error_impl_self_adt(row, llbc).is_some() }),
            "pyre-interpreter LLBC must carry ResidualError for the carrier"
        );
        let opcode_build_tuple = entries
            .iter()
            .find(|entry| entry.path.ends_with("::opcode_build_tuple") && !entry.is_method);
        if let Some(entry) = opcode_build_tuple {
            assert!(entry.is_generic);
            assert!(
                entry.arg_rust_types.is_some(),
                "TypeVar args catalog as placeholders"
            );
        }
        let make_pyerror = entries
            .iter()
            .find(|entry| entry.path.ends_with("::make_pyerror") && !entry.is_method);
        if let Some(entry) = make_pyerror {
            // The current owner takes `&Wtf8`, a Rust wide reference, rather
            // than the old by-value DisplayMessage. The one-word catalog must
            // refuse it; its explicit runtime adapter supplies the STR ABI.
            assert!(entry.arg_rust_types.is_none());
            assert!(entry.nullable_str_enum_args.iter().all(Option::is_none));
        }
    }

    fn interpreter_llbc() -> Option<&'static majit_charon_reader::Llbc> {
        crate::test_support::load_ullbc_if_present(
            crate::runtime_names::artifacts::INTERPRETER_ULLBC,
        )
    }

    fn type_decl_named<'a>(
        llbc: &'a majit_charon_reader::Llbc,
        suffix: &str,
    ) -> &'a majit_charon_reader::ullbc::TypeDecl {
        llbc.iter_type_decls()
            .find(|td| td.item_meta.name_path().ends_with(suffix))
            .unwrap_or_else(|| panic!("{suffix} TypeDecl"))
    }

    #[test]
    fn make_pyerror_rebuilds_display_message_from_the_str_word() {
        let Some(llbc) = interpreter_llbc() else {
            return;
        };
        let td = type_decl_named(llbc, "::DisplayMessage");
        let shape = crate::front::mir::type_decl_nullable_str_enum(td, llbc)
            .expect("DisplayMessage TypeDecl is a nullable STR enum");
        let mut target = sample_target();
        target.path = "pyre_interpreter::error::make_pyerror".into();
        target.rust_path = "pyre_interpreter::error::make_pyerror".into();
        target.arg_classes = "irriirrrr".into();
        target.arg_rust_types = vec![
            "pyre_interpreter::error::PyErrorKind".into(),
            "pyre_interpreter::error::DisplayMessage".into(),
            "*mut pyre_object::pyobject::PyObject".into(),
            "bool".into(),
            "bool".into(),
            "i32".into(),
            "*mut pyre_object::pyobject::PyObject".into(),
            "*mut pyre_object::pyobject::PyObject".into(),
            "*mut pyre_object::pyobject::PyObject".into(),
        ];
        target.ret_rust_type = "pyre_interpreter::error::PyError".into();
        target.crate_name = "pyre_interpreter".into();
        let mut args = vec![None; target.arg_rust_types.len()];
        args[1] = Some(shape.clone());
        target.nullable_str_enum_args = args;
        let src = generate_residual_shim_source(&[&target]);
        let expected = format!(
            "{}::{}(unsafe {{ ::pyre_interpreter::error::wtf8buf_from_residual_str(__a1) }})",
            shape.enum_path, shape.payload_variant
        );
        assert!(
            src.contains(&expected),
            "DisplayMessage is rebuilt from the STR word with TypeDecl names: {src}"
        );
        assert!(
            src.contains(&format!("{}::{}", shape.enum_path, shape.fieldless_variant)),
            "null word is the fieldless variant: {src}"
        );
        assert!(
            !src.contains("residual_word_to_value(__a1)"),
            "ptr::read of DisplayMessage from a STR frees a non-malloc Wtf8Buf: {src}"
        );
        assert!(
            !src.contains("display_message_from_residual_str"),
            "no DisplayMessage-named helper: {src}"
        );
    }

    #[test]
    fn nullable_str_enum_shim_uses_typedecl_variant_names() {
        let mut target = sample_target();
        target.arg_classes = "r".into();
        target.arg_rust_types = vec!["other_crate::AltMsg".into()];
        target.nullable_str_enum_args = vec![Some(crate::front::mir::NullableStrEnum {
            enum_path: "other_crate::AltMsg".into(),
            fieldless_variant: "Quiet".into(),
            payload_variant: "Said".into(),
        })];
        let src = generate_residual_shim_source(&[&target]);
        assert!(
            src.contains("other_crate::AltMsg::Quiet"),
            "null word is the fieldless variant from the TypeDecl: {src}"
        );
        assert!(
            src.contains(
                "other_crate::AltMsg::Said(unsafe { ::pyre_interpreter::error::wtf8buf_from_residual_str(__a0) })"
            ),
            "payload variant wraps the STR word: {src}"
        );
        assert!(
            !src.contains("residual_word_to_value(__a0)"),
            "ptr::read of the enum from a STR: {src}"
        );
    }

    #[test]
    fn second_nullable_str_enum_shares_niche_and_two_payload_does_not() {
        let Some(llbc) = interpreter_llbc() else {
            return;
        };
        let display = type_decl_named(llbc, "::DisplayMessage");
        let alt = type_decl_named(llbc, "::AltStrMessage");
        let two = type_decl_named(llbc, "::TwoPayloadStr");
        let display_shape =
            crate::front::mir::type_decl_nullable_str_enum(display, llbc).expect("DisplayMessage");
        let alt_shape =
            crate::front::mir::type_decl_nullable_str_enum(alt, llbc).expect("AltStrMessage");
        assert_ne!(display_shape.enum_path, alt_shape.enum_path);
        assert_eq!(
            crate::front::mir::tyref_to_value_type(
                &crate::front::mir::type_decl_adt_tyref(display.def_id),
                llbc
            ),
            crate::model::ValueType::Str
        );
        assert_eq!(
            crate::front::mir::tyref_to_value_type(
                &crate::front::mir::type_decl_adt_tyref(alt.def_id),
                llbc
            ),
            crate::model::ValueType::Str
        );
        assert!(crate::front::mir::type_decl_nullable_str_enum(two, llbc).is_none());
        let two_ty = crate::front::mir::type_decl_adt_tyref(two.def_id);
        assert_ne!(
            crate::front::mir::tyref_to_value_type(&two_ty, llbc),
            crate::model::ValueType::Str
        );
        let mut target = sample_target();
        target.arg_classes = "r".into();
        target.arg_rust_types = vec![alt_shape.enum_path.clone()];
        target.nullable_str_enum_args = vec![Some(alt_shape.clone())];
        let src = generate_residual_shim_source(&[&target]);
        assert!(src.contains(&format!(
            "{}::{}",
            alt_shape.enum_path, alt_shape.fieldless_variant
        )));
        assert!(src.contains(&format!(
            "{}::{}(unsafe {{ ::pyre_interpreter::error::wtf8buf_from_residual_str(__a0) }})",
            alt_shape.enum_path, alt_shape.payload_variant
        )));
    }

    #[test]
    fn option_of_non_pointer_type_is_declined_not_emitted_as_bare_option() {
        let Some(llbc) = interpreter_llbc() else {
            return;
        };
        let option_td = type_decl_named(llbc, "::Option");
        // `Option<&str>`: `adt_type_args` returns `None` for `&str`, so `args`
        // is empty. `shim_adt` must still decline `core::option::Option`
        // instead of falling through to `Some("core::option::Option")` and
        // boxing `Option<&str>` into a leaked raw pointer.
        let opt_ref_str = serde_json::json!({
            "Adt": {
                "id": { "Adt": option_td.def_id },
                "generics": {
                    "regions": [],
                    "types": [{ "Ref": ["Erased", { "Adt": { "id": { "Builtin": "Str" }, "generics": {} } }, "Shared"] }],
                    "const_generics": []
                }
            }
        });
        let ty: TyRef = serde_json::from_value(opt_ref_str).expect("valid Option<&str> TyRef");
        assert_eq!(
            shim_ty(&ty, llbc, 0, true),
            None,
            "Option<&str> must decline instead of returning bare core::option::Option"
        );
        // `Option<usize>`: `args` is `["usize"]`, not a pointer type.
        let opt_usize = serde_json::json!({
            "Adt": {
                "id": { "Adt": option_td.def_id },
                "generics": {
                    "regions": [],
                    "types": [{ "Literal": { "UInt": "Usize" } }],
                    "const_generics": []
                }
            }
        });
        let ty: TyRef = serde_json::from_value(opt_usize).expect("valid Option<usize> TyRef");
        assert_eq!(
            shim_ty(&ty, llbc, 0, true),
            None,
            "Option<usize> must decline instead of returning bare core::option::Option"
        );
    }
}
